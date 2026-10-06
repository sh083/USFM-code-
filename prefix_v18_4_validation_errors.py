"""Number the 80 V18.4 focal validation error folders with a reversible map."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np

BASE = Path('/home/guozhong/mydirectory/USFM-master')
DATA = BASE / 'datasets/heart_split_2_patient_grouped_clean_top_only_v1'
RUN = BASE / 'checkpoints/heart_v18_4_frame448_focal_seed42'
AUDIT = BASE / 'v18_4_validation_prefix_20260912'
CLASSES = ['normal717', 'simple718', 'complex702']
CODES = {(0, 1): 'NS', (0, 2): 'NC', (1, 0): 'SN',
         (1, 2): 'SC', (2, 0): 'CN', (2, 1): 'CS'}
EXPECTED = {'NS': 3, 'NC': 5, 'SN': 9, 'SC': 41, 'CN': 2, 'CS': 20}


def fingerprint(folder):
    digest = hashlib.sha256()
    count = 0
    for path in sorted(folder.rglob('*')):
        if path.is_file():
            digest.update(str(path.relative_to(folder)).encode())
            digest.update(b'\0')
            with path.open('rb') as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    digest.update(block)
            count += 1
    return count, digest.hexdigest()


def status(value):
    temp = AUDIT / 'status.tmp'
    temp.write_text(json.dumps(value, indent=2))
    os.replace(temp, AUDIT / 'status.json')


def repair_review_links(rows, reverse=False):
    gallery = RUN / 'error_review_validation_20260910'
    replacements = [(row['new_path'], row['old_path']) if reverse else
                    (row['old_path'], row['new_path']) for row in rows]
    count = 0
    for link in gallery.glob('*/*/originals/*'):
        if not link.is_symlink():
            continue
        target = os.readlink(link)
        for source, destination in replacements:
            if target.startswith(source + '/'):
                updated = destination + target[len(source):]
                assert Path(updated).is_file()
                temporary = link.with_name(link.name + '.relink')
                temporary.symlink_to(updated)
                os.replace(temporary, link)
                count += 1
                break
    print('Updated original-image review links:', count)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--apply', action='store_true')
    group.add_argument('--undo', action='store_true')
    group.add_argument('--repair-links', action='store_true')
    args = parser.parse_args()
    if args.repair_links:
        rows = list(csv.DictReader((AUDIT / 'folder_mapping.csv').open()))
        repair_review_links(rows)
        return
    if args.undo:
        rows = list(csv.DictReader((AUDIT / 'folder_mapping.csv').open()))
        for row in rows:
            src, dst = Path(row['new_path']), Path(row['old_path'])
            if not src.is_dir() or dst.exists():
                raise RuntimeError(f'Cannot restore: {src}')
            assert fingerprint(src) == (int(row['files']), row['content_sha256'])
        for row in rows:
            Path(row['new_path']).rename(row['old_path'])
        repair_review_links(rows, reverse=True)
        status({'state': 'restored', 'folders': len(rows)})
        print('Restored', len(rows), 'original patient folder names')
        return
    arrays = np.load(RUN / 'validation_predictions_seed_42.npz', allow_pickle=False)
    ids, labels, probabilities = arrays['patient_ids'], arrays['patient_y'], arrays['patient_prob']
    predicted = probabilities.argmax(1)
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (labels, predicted), 1)
    report = json.loads((RUN / 'development_validation_only_report.json').read_text())['42']
    assert matrix.tolist() == report['validation_patient_metrics']['confusion_matrix']
    rows = []
    for (label, prediction), code in CODES.items():
        patients = sorted(str(ids[i]) for i in range(len(ids))
                          if labels[i] == label and predicted[i] == prediction)
        assert len(patients) == EXPECTED[code]
        for n, pid in enumerate(patients, 1):
            assert Path(pid).name == pid and '__' not in pid
            old = DATA / 'val' / CLASSES[label] / pid
            short_id = f'{code}{n:03d}'
            new = old.with_name(f'{short_id}__{pid}')
            if not old.is_dir() or old.is_symlink() or new.exists():
                raise RuntimeError(f'Unexpected source/destination: {old} -> {new}')
            rows.append(dict(short_id=short_id, original_patient_id=pid,
                             renamed_patient_id=new.name, class_folder=CLASSES[label],
                             old_path=str(old), new_path=str(new)))
    assert len(rows) == 80
    print('Verified error directions:', EXPECTED, flush=True)
    if not args.apply:
        print('Dry run only. Use --apply to rename.')
        return
    AUDIT.mkdir(exist_ok=False)
    for row in rows:
        row['files'], row['content_sha256'] = fingerprint(Path(row['old_path']))
    with (AUDIT / 'folder_mapping.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    status({'state': 'prepared', 'folders': len(rows)})
    completed = []
    try:
        for row in rows:
            Path(row['old_path']).rename(row['new_path'])
            completed.append(row)
        for row in rows:
            assert fingerprint(Path(row['new_path'])) == (row['files'], row['content_sha256'])
        status({'state': 'complete', 'folders': len(rows),
                'files': sum(row['files'] for row in rows), 'content_verified': True})
    except BaseException:
        for row in reversed(completed):
            Path(row['new_path']).rename(row['old_path'])
        status({'state': 'rolled_back', 'folders': len(completed)})
        raise
    print('Renamed 80 validation folders. Content hashes verified.', flush=True)
    print('Mapping:', AUDIT / 'folder_mapping.csv')


if __name__ == '__main__':
    main()
