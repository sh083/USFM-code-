#!/usr/bin/env python3
"""Evaluate saved V18.4 models; never train on validation or test patients.

Imports each run's original training_source_snapshot.py. Default: train/val.
--include-test --protocol-frozen uses the original one-time test entry point.
Patient predictions stay local; W&B receives source and aggregate metrics only.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def write_json(path, value):
    with Path(path).open('w') as handle:
        json.dump(value, handle, indent=2)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--include-test', action='store_true')
    parser.add_argument('--protocol-frozen', action='store_true')
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--wandb-mode', choices=['disabled', 'online'], default='disabled')
    cli = parser.parse_args()
    if cli.include_test and not cli.protocol_frozen:
        parser.error('--include-test requires --protocol-frozen after all model choices are fixed')
    if cli.bootstrap_repeats < 100 or cli.workers < 0:
        parser.error('Use at least 100 bootstrap repeats and nonnegative workers')
    root = cli.run_dir.resolve()
    output = cli.output_dir.resolve()
    config = read_json(root / 'config.json')
    source = root / 'training_source_snapshot.py'
    if digest(source) != config.get('source_sha256'):
        raise RuntimeError('Training source hash mismatch')
    if config.get('mode') != 'frame' or config.get('profile') != 'paper_v18_2':
        raise RuntimeError('Only paper_v18_2 frame runs are supported')
    if config.get('debug_max_train_batches', 0) or config.get('debug_max_eval_batches', 0):
        raise RuntimeError('Debug runs are not eligible for final reporting')
    if output.exists():
        raise RuntimeError('Output directory already exists; choose a new output directory')

    spec = importlib.util.spec_from_file_location('heart_original_snapshot', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    args = SimpleNamespace(**config)
    seeds = config['seeds']
    frozen_models = {}
    for seed in seeds:
        checkpoint = root / f'seed_{seed}' / 'best_patient_score.pth'
        selection_path = root / f'seed_{seed}' / 'validation_fusion_selection.json'
        selection = read_json(selection_path)
        if selection.get('checkpoint_sha256') != digest(checkpoint):
            raise RuntimeError(f'Seed {seed}: checkpoint differs from validation-selected checkpoint')
        if selection.get('selection_split') != 'validation':
            raise RuntimeError('Fusion was not selected on validation')
        frozen_models[str(seed)] = {
            'checkpoint_sha256': selection['checkpoint_sha256'],
            'fusion_weight': float(selection['selected_fusion_weight']),
        }

    # Audit membership against the recorded run, without changing any data.
    records = {s: module.scan_split(Path(args.data_dir), s) for s in ('train', 'val', 'test')}
    audit = module.audit_splits(records)
    if json.loads(json.dumps(module.json_ready(audit))) != read_json(root / 'data_split_audit.json'):
        raise RuntimeError('Data membership/count audit changed since training')
    duplicates = module.audit_exact_duplicate_leakage(records)
    if duplicates['cross_split_duplicate_groups']:
        raise RuntimeError('Cross-split byte-identical images found')

    if cli.include_test:
        status_path = root / 'LOCKED_INTERNAL_TEST_STATUS.json'
        if status_path.exists():
            status = read_json(status_path)
            if status.get('status') != 'completed':
                raise RuntimeError('Original test evaluation is incomplete; inspect it without deleting its lock')
            if status.get('source_sha256') != digest(source) or status.get('seeds') != seeds:
                raise RuntimeError('Existing test status does not match this run')
        else:
            # This opens test exactly through the original, audited entry point.
            subprocess.run([
                sys.executable, str(source), '--profile', args.profile,
                '--run_dir', str(root), '--eval_only', '--evaluate_test', '--final_test_once',
                '--bootstrap_repeats', str(cli.bootstrap_repeats), '--workers', str(cli.workers),
                '--wandb_mode', cli.wandb_mode,
            ], check=True)

    output.mkdir(parents=True)
    report = {
        'training_run': str(root), 'source_sha256': digest(source),
        'evaluator_sha256': digest(__file__), 'frozen_models': frozen_models,
        'test_included': cli.include_test, 'bootstrap_repeats': cli.bootstrap_repeats,
        'evaluation': 'No augmentation; all frames; mean probability per patient; no optimizer updates',
        'interpretation': {'train': 'resubstitution, descriptive', 'val': 'used for model selection, optimistic',
                           'test': 'held-out performance only if not used in earlier development'},
        'audit': audit, 'seeds': {},
    }
    write_json(output / 'protocol.json', report)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []
    for seed in seeds:
        module.set_seed(seed)
        model = module.make_model(args, seed=seed).to(device)
        checkpoint = torch.load(root / f'seed_{seed}' / 'best_patient_score.pth', map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        del checkpoint
        weight = frozen_models[str(seed)]['fusion_weight']
        seed_report = {}
        for split in ('train', 'val', 'test') if cli.include_test else ('train', 'val'):
            print(f'EVALUATE seed={seed} split={split}', flush=True)
            if split == 'test':
                # Reuse original test predictions instead of reopening inference.
                with np.load(root / f'test_predictions_seed_{seed}.npz', allow_pickle=False) as data:
                    result = {key: data[key] for key in ('patient_ids', 'patient_y', 'patient_prob', 'frame_y', 'frame_prob')}
                expected = read_json(root / f'test_metrics_seed_{seed}.json')
                if abs(expected['validation_selected_fusion_weight'] - weight) > 1e-12:
                    raise RuntimeError('Cached test fusion mismatch')
            else:
                dataset = module.FrameDataset(records[split], module.build_transform(
                    args.img_size, train=False, profile=args.profile,
                    hflip_probability=args.hflip_probability))
                loader = DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False,
                                    num_workers=cli.workers, pin_memory=device.type == 'cuda')
                result = module.evaluate_frame_model(
                    model, loader, device, hierarchical=args.hierarchical, fusion_weight=weight,
                    use_amp=device.type == 'cuda', tta_hflip=args.tta_hflip)
            patient = module.patient_metrics(result['patient_y'], result['patient_prob'])
            frame = module.patient_metrics(result['frame_y'], result['frame_prob'])
            if split == 'val':
                expected = read_json(root / f'seed_{seed}' / 'selected_validation_metrics.json')
                if not np.array_equal(patient['confusion_matrix'], expected['confusion_matrix']) or abs(patient['macro_auc'] - expected['macro_auc']) > 1e-5:
                    raise RuntimeError('Validation reproduction failed; do not interpret the new report')
            ci = module.bootstrap_ci(result['patient_y'], result['patient_prob'], cli.bootstrap_repeats, seed=seed)
            seed_report[split] = {'patient_metrics': patient, 'frame_metrics': frame, 'patient_bootstrap_95_ci': ci}
            # IDs/probabilities remain on the server, outside the W&B artifact.
            np.savez_compressed(output / f'{split}_patient_predictions_seed_{seed}.npz',
                                patient_ids=result['patient_ids'], patient_y=result['patient_y'], patient_prob=result['patient_prob'])
            for level, metrics in [('patient', patient), ('frame', frame)]:
                rows.append({'seed': seed, 'split': split, 'level': level,
                             **{k: metrics[k] for k in ('accuracy', 'macro_f1', 'macro_auc', 'balanced_accuracy', 'min_recall')}})
            module.log_metrics(f'{split} patient seed={seed}', patient)
            del result
        report['seeds'][str(seed)] = seed_report
        write_json(output / 'report.json', module.json_ready(report))
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    report['patient_seed_summary'] = {
        split: module.summarize_seed_metrics({s: report['seeds'][str(s)][split]['patient_metrics'] for s in seeds})
        for split in (('train', 'val', 'test') if cli.include_test else ('train', 'val'))
    }
    write_json(output / 'report.json', module.json_ready(report))
    with (output / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if cli.wandb_mode == 'online':
        import wandb
        with wandb.init(project=config.get('wandb_project', 'fetal-echo-3class'),
                        entity=config.get('wandb_entity'), dir=str(output),
                        group=config.get('wandb_group') or root.name,
                        job_type='frozen_split_evaluation', config={'test_included': cli.include_test, 'seeds': seeds}) as run:
            for row in rows:
                prefix = f"seed_{row['seed']}/{row['split']}/{row['level']}"
                for key in ('accuracy', 'macro_f1', 'macro_auc', 'balanced_accuracy', 'min_recall'):
                    run.summary[f'{prefix}/{key}'] = row[key]
            artifact = wandb.Artifact('heart-frozen-split-evaluation', type='results')
            for file in (output / 'report.json', output / 'metrics.csv', Path(__file__).resolve()):
                artifact.add_file(str(file))
            run.log_artifact(artifact).wait()
    print(f'Completed: {output}', flush=True)


if __name__ == '__main__':
    main()
