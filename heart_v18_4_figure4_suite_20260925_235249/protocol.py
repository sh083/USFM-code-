"""Immutable experiment protocol and data provenance; Python 3.9+."""
from __future__ import annotations
import contextlib
import csv
import fcntl
import hashlib
import json
import os
import re
import tempfile
import uuid
from collections import Counter
from pathlib import Path

VERSION = '18.4-figure4.1'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
METHODS = {
    'full': dict(label='Full model', backbone='convnext_base', cbam=True, hierarchy=True, js=.05, loss='focal'),
    'no_cbam': dict(label='Without CBAM', backbone='convnext_base', cbam=False, hierarchy=True, js=.05, loss='focal'),
    'no_hierarchy': dict(label='Without hierarchy', backbone='convnext_base', cbam=True, hierarchy=False, js=0., loss='focal'),
    'no_js': dict(label='Without JS', backbone='convnext_base', cbam=True, hierarchy=True, js=0., loss='focal'),
    'ce_control': dict(label='CE control', backbone='convnext_base', cbam=True, hierarchy=True, js=.05, loss='cross_entropy'),
    'convnext_baseline': dict(label='Standard ConvNeXt-B', backbone='convnext_base', cbam=False, hierarchy=False, js=0., loss='cross_entropy'),
    'resnet50_baseline': dict(label='ResNet-50', backbone='resnet50', cbam=False, hierarchy=False, js=0., loss='cross_entropy'),
    'swin_t_baseline': dict(label='Swin-T', backbone='swin_t', cbam=False, hierarchy=False, js=0., loss='cross_entropy'),
}
for _name, _method in METHODS.items():
    _method['standard_head'] = _name.endswith('_baseline')
COMMON = dict(img_size=448, epochs=100, patience=18, batch_size=2, eval_batch_size=4,
              grad_accum=4, workers=4, encoder_lr=1e-5, head_lr=1e-4,
              weight_decay=1e-4, warmup_epochs=5, frames_per_patient_epoch=8,
              focal_gamma=1., label_smoothing=.05, class_weights=[1.,1.05,1.05],
              complexity_class_weights=[1.,1.1], hierarchical_weight=.2,
              training_fusion=.25, fusion_candidates=[0.,.1,.25,.5], ema_decay=.999,
              pretrained=True, bootstrap_repeats=5000, bootstrap_seed=3407,
              js_normalization='microbatch_chd_mean_original_v18_4',
              selection='0.7*patient_macro_f1+0.3*minimum_class_recall',
              primary_metric='macro_f1', class_names=['Normal','Simple (study-defined)','Complex'])

def read_json(path):
    return json.loads(Path(path).read_text())

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def write_json(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if exclusive:
        with path.open('x') as f:
            f.write(content); f.flush(); os.fsync(f.fileno())
    else:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.'+path.name)
        try:
            with os.fdopen(fd, 'w') as f:
                f.write(content); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)

@contextlib.contextmanager
def lock(path, shared=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        try:
            fcntl.flock(f, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another process owns this experiment/stage lock: '+str(path))
        try: yield
        finally: fcntl.flock(f, fcntl.LOCK_UN)

def source_signature():
    root = Path(__file__).resolve().parent
    return {p.name: sha256(p) for p in sorted(root.glob('*.py'))}

def canonical_patient_id(name):
    # Only the documented reversible review prefixes, not arbitrary '__' substrings.
    return re.sub(r'^(?:NS|NC|SN|SC|CN|CS)\d+__', '', name)

def scan_manifest(data_dir, class_dirs, identity_map=None):
    root = Path(data_dir).resolve()
    mapping = {}
    if identity_map:
        for r in csv.DictReader(Path(identity_map).open()):
            key = (r['split'], r['class_dir'], r['folder_id'])
            if key in mapping or not r['canonical_patient_id'].strip():
                raise ValueError('Duplicate/empty identity mapping')
            mapping[key] = r['canonical_patient_id'].strip()
    rows, seen_patients, hashes, counts, used_mapping = [], {}, {}, {}, set()
    for split in ('train','val','test'):
        counts[split] = {'patients':[0]*3, 'frames':[0]*3}
        for label, folder in enumerate(class_dirs):
            d = root/split/folder
            if not d.is_dir(): raise FileNotFoundError(d)
            loose = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS]
            if loose: raise ValueError('Images outside patient folders: '+str(d))
            for patient in sorted(p for p in d.iterdir() if p.is_dir()):
                key = (split,folder,patient.name)
                if mapping and key not in mapping: raise ValueError('Identity map does not cover every patient folder')
                pid = mapping[key] if mapping else canonical_patient_id(patient.name)
                if mapping: used_mapping.add(key)
                if not pid: raise ValueError('Empty canonical patient ID')
                if pid in seen_patients:
                    raise ValueError('Repeated canonical patient across folders/splits; resolve identity map first')
                seen_patients[pid] = (split,label)
                images = sorted(p for p in patient.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
                if not images: raise ValueError('Patient folder contains no images: '+str(patient))
                counts[split]['patients'][label] += 1
                counts[split]['frames'][label] += len(images)
                for p in images:
                    h = sha256(p)
                    if h in hashes and hashes[h] != split:
                        raise ValueError('Byte-identical image exists in different splits')
                    hashes[h] = split
                    rows.append(dict(split=split,label=label,patient_id=pid,
                                     path=p.relative_to(root).as_posix(),sha256=h,size=p.stat().st_size))
        if min(counts[split]['patients']) < 1: raise ValueError('Each split must contain all three classes')
    if mapping and used_mapping != set(mapping): raise ValueError('Identity map includes unknown patient folders')
    return dict(rows=rows, counts=counts, total_images=len(rows), unique_hashes=len(hashes),
                identity_map_sha256=sha256(identity_map) if identity_map else None)

def initialize(suite, data_dir, class_dirs, methods, seeds, wandb_config, common=None, identity_map=None):
    suite = Path(suite).resolve()
    if suite.exists(): raise FileExistsError('Use a new suite directory; existing data/protocol are never overwritten')
    if len(class_dirs)!=3 or len(set(class_dirs))!=3: raise ValueError('Exactly three unique class directories required')
    if not methods or len(set(methods))!=len(methods) or any(m not in METHODS for m in methods):
        raise ValueError('Unknown/duplicate experiment')
    if not seeds or len(set(seeds))!=len(seeds) or any(s<0 or s>=2**32 for s in seeds):
        raise ValueError('Unique nonnegative 32-bit seeds required')
    c = dict(COMMON); c.update(common or {})
    if min(c[k] for k in ['epochs','patience','batch_size','eval_batch_size','grad_accum','frames_per_patient_epoch']) < 1:
        raise ValueError('Positive training settings required')
    if c['workers']<0 or c['img_size']<32 or c['bootstrap_repeats']<100:
        raise ValueError('Invalid worker/image/bootstrap settings')
    if c['warmup_epochs']<0 or not 0<=c['ema_decay']<1 or not 0<=c['label_smoothing']<1:
        raise ValueError('Invalid warmup/EMA/smoothing settings')
    if any(w<=0 for w in c['class_weights']+c['complexity_class_weights']):raise ValueError('Weights must be positive')
    if len(c['class_weights'])!=3 or len(c['complexity_class_weights'])!=2:raise ValueError('Wrong class weight dimensions')
    if not c['fusion_candidates'] or any(not 0<=w<=1 for w in c['fusion_candidates']+[c['training_fusion']]):
        raise ValueError('Fusion weights must lie in [0,1]')
    manifest = scan_manifest(data_dir,class_dirs,identity_map)
    package = dict(version=VERSION, suite_id=uuid.uuid4().hex, data_dir=str(Path(data_dir).resolve()), class_dirs=list(class_dirs),
                   methods={m:METHODS[m] for m in methods}, seeds=list(seeds), common=c,
                   manifest_sha256=object_hash(manifest), source_sha256=source_signature(),
                   identity_map=str(Path(identity_map).resolve()) if identity_map else None,
                   wandb=wandb_config, reference_standard='prenatal expert diagnosis',
                   clinical_label_definition_requires_author_confirmation=True,
                   paired_estimand='mean per-seed metric difference on identical patients; not ensemble',
                   paired_ci='patient-stratified paired bootstrap conditional on fixed trained seeds',
                   internal_test_previously_seen_in_v18_4=True)
    suite.mkdir(parents=True)
    write_json(suite/'manifest.json',manifest,exclusive=True)
    write_json(suite/'protocol.json',package,exclusive=True)
    write_json(suite/'protocol_seal.json',{'sha256':object_hash(package)},exclusive=True)
    return package

def load_protocol(suite, check_data=True):
    suite = Path(suite)
    p = read_json(suite/'protocol.json')
    if object_hash(p) != read_json(suite/'protocol_seal.json')['sha256']:
        raise RuntimeError('Frozen protocol has changed; create a new suite for new settings')
    if source_signature() != p['source_sha256']:
        raise RuntimeError('Source changed since initialization; restore source or start a new suite')
    manifest = read_json(suite/'manifest.json')
    if object_hash(manifest) != p['manifest_sha256']: raise RuntimeError('Saved manifest was modified')
    if check_data:
        actual = scan_manifest(p['data_dir'],p['class_dirs'],p['identity_map'])
        if object_hash(actual) != p['manifest_sha256']:
            raise RuntimeError('Patient membership, labels, files, or bytes changed since initialization')
    return p,manifest

def run_dir(suite, method, seed):
    return Path(suite)/'runs'/method/f'seed_{seed}'

def result_valid(suite, p, method, seed):
    d = run_dir(suite,method,seed)
    r = read_json(d/'completed.json')
    if r['protocol_sha256'] != object_hash(p): raise RuntimeError('Run protocol mismatch')
    if r['method'] != method or r['seed'] != seed: raise RuntimeError('Run identity mismatch')
    required={'best.pt','validation_predictions.npz','validation_metrics.json','fusion_selection.json',
              'run_config.json','environment.json','history.csv'}
    if set(r['files'])!=required or r['method_config']!=p['methods'][method]:raise RuntimeError('Completed result schema/config mismatch')
    for name,digest in r['files'].items():
        if sha256(d/name) != digest: raise RuntimeError('Completed run file changed: '+str(d/name))
    selection=read_json(d/'fusion_selection.json')
    if selection['selected_weight']!=r['fusion_weight'] or selection['checkpoint_sha256']!=r['files']['best.pt']:
        raise RuntimeError('Fusion weight/checkpoint provenance mismatch')
    return r

def all_complete(suite, p):
    return all((run_dir(suite,m,s)/'completed.json').exists() for m in p['methods'] for s in p['seeds'])

def freeze(suite):
    suite=Path(suite)
    with lock(suite/'stage.lock'):
        p,_=load_protocol(suite)
        if (suite/'frozen.json').exists():
            frozen=read_json(suite/'frozen.json')
            validate_frozen(suite,p,frozen)
            return frozen
        if not all_complete(suite,p): raise RuntimeError('All prespecified methods and seeds must finish before freezing')
        runs={}
        for m in p['methods']:
            for s in p['seeds']:
                r=result_valid(suite,p,m,s)
                runs[f'{m}/{s}']=dict(completion_sha256=sha256(run_dir(suite,m,s)/'completed.json'),
                                     checkpoint_sha256=r['files']['best.pt'],fusion_weight=r['fusion_weight'])
        frozen=dict(protocol_sha256=object_hash(p),manifest_sha256=p['manifest_sha256'],runs=runs)
        write_json(suite/'frozen.json',frozen,exclusive=True)
        return frozen

def validate_frozen(suite,p,frozen):
    if frozen['protocol_sha256']!=object_hash(p) or frozen['manifest_sha256']!=p['manifest_sha256']:
        raise RuntimeError('Frozen protocol/data mismatch')
    expected={f'{m}/{s}' for m in p['methods'] for s in p['seeds']}
    if set(frozen['runs'])!=expected: raise RuntimeError('Frozen matrix incomplete')
    for m in p['methods']:
        for s in p['seeds']:
            r=result_valid(suite,p,m,s); f=frozen['runs'][f'{m}/{s}']
            if sha256(run_dir(suite,m,s)/'completed.json')!=f['completion_sha256'] or r['files']['best.pt']!=f['checkpoint_sha256'] or r['fusion_weight']!=f['fusion_weight']:
                raise RuntimeError('Frozen model or validation selection was modified')
