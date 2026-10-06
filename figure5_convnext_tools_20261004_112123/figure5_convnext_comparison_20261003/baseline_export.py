#!/usr/bin/env python3
"""Read-only frozen standard ConvNeXt -> paired Figure5 frame export and all-frame reproduction gate."""
from __future__ import annotations
import argparse, contextlib, csv, datetime, fcntl, hashlib, importlib, json, os
from pathlib import Path
import sys, tempfile
sys.dont_write_bytecode = True
import numpy as np
ROOT=Path(__file__).resolve().parent
SEEDS=[42,123,2026]
WEIGHTS={42:0.0,123:0.0,2026:0.0}
PROB_ATOL=1e-5
METRIC_ATOL=1e-5

def require(ok,message):
    if not ok: raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def oh(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def read(path):return json.loads(Path(path).read_text())

def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=str(path.parent),prefix='.',suffix='.tmp')
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def save_npz(path,**arrays):
    fd,tmp=tempfile.mkstemp(dir=str(Path(path).parent),suffix='.npz');os.close(fd)
    try:
        np.savez_compressed(tmp,**arrays);os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

@contextlib.contextmanager
def lock(path):
    with Path(path).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def frame_id(relative_path):return hashlib.sha256(relative_path.encode()).hexdigest()

def load_source(source):
    source=Path(source).resolve()
    require(source.is_dir(),'Original Figure4 source directory missing')
    require(source!=ROOT,'Keep exporter separate from original source')
    sys.path.insert(0,str(source))
    protocol=importlib.import_module('protocol')
    require(Path(protocol.__file__).resolve().parent==source,'Wrong protocol module imported')
    return protocol

def path_in(root,relative):
    path=(root/relative).resolve()
    require(path.is_relative_to(root.resolve()),'Manifest path escapes data directory')
    return path

def inspect_frozen(source,suite,check_images):
    pro=load_source(source)
    p,manifest=pro.load_protocol(suite,check_data=False)
    ref=read(ROOT/'figure4_reference.json')
    require(oh(p)==ref['protocol_sha256'],'Wrong experiment protocol: not Figure3/4 reference')
    frozen=read(suite/'frozen.json')
    require(frozen['protocol_sha256']==oh(p) and frozen['manifest_sha256']==p['manifest_sha256'],'Frozen identity mismatch')
    require(not p['common'].get('smoke_test',False),'Synthetic protocol is not permitted')
    method=p['methods']['convnext_baseline']
    require(method['backbone']=='convnext_base' and not method['hierarchy'] and not method['cbam'] and method['standard_head'] and method['loss']=='cross_entropy','Unexpected standard ConvNeXt configuration')
    rows=[r for r in manifest['rows'] if r['split']=='test']
    require(len(rows)>0,'No test frames')
    paths=[r['path'] for r in rows]
    require(len(set(paths))==len(paths),'Repeated frame path')
    labels={};counts={}
    for r in rows:
        require(r['label'] in (0,1,2),'Invalid label')
        pid=r['patient_id'];old=labels.setdefault(pid,r['label'])
        require(old==r['label'],'Conflicting patient labels');counts[pid]=counts.get(pid,0)+1
    require(len(labels)==369 and np.bincount(list(labels.values()),minlength=3).tolist()==[132,111,126],'Wrong test cohort')
    identities={}
    for seed in SEEDS:
        d=pro.run_dir(suite,'convnext_baseline',seed);completed=pro.result_valid(suite,p,'convnext_baseline',seed)
        f=frozen['runs'][f'convnext_baseline/{seed}']
        require(sha(d/'completed.json')==f['completion_sha256'],'Completion seal mismatch')
        require(completed['files']['best.pt']==f['checkpoint_sha256'],'Checkpoint seal mismatch')
        require(completed['fusion_weight']==f['fusion_weight']==WEIGHTS[seed],'Fusion weight changed')
        status=read(d/'test_status.json')
        require(status['status']=='completed' and status['frozen_sha256']==oh(frozen),'Original test is not frozen/completed')
        ph=sha(d/'test_predictions.npz');mh=sha(d/'test_metrics.json')
        require(ph==status['prediction_sha256']==ref['prediction_hashes'][f'convnext_baseline/{seed}'],'Prediction does not match Figure3/4')
        require(mh==status['metrics_sha256'],'Test metric hash mismatch')
        with np.load(d/'test_predictions.npz',allow_pickle=False) as a:
            rid=a['patient_ids'].astype(str)
            require(len(rid)==369 and len(set(rid))==369,'Reference ID duplicate')
            require(dict(zip(rid,a['patient_y'].tolist()))==labels,'Manifest/reference patients or labels differ')
        identities[str(seed)]=dict(checkpoint_sha256=f['checkpoint_sha256'],completion_sha256=f['completion_sha256'],fusion_weight=WEIGHTS[seed],prediction_sha256=ph,metrics_sha256=mh)
    if check_images:
        base=Path(p['data_dir']).resolve()
        for i,r in enumerate(rows):
            fp=path_in(base,r['path'])
            require(fp.is_file() and fp.stat().st_size==r['size'],'Missing/changed test frame')
            require(sha(fp)==r['sha256'],'Test image bytes differ from frozen manifest')
            if (i+1)%2000==0:print(f'Image audit: {i+1}/{len(rows)}',flush=True)
    identity=dict(protocol_sha256=oh(p),manifest_sha256=p['manifest_sha256'],frozen_sha256=oh(frozen),source_sha256=p['source_sha256'],runs=identities,test_rows_sha256=oh(rows),n_test_frames=len(rows))
    return pro,p,rows,identity,labels,counts

def exporter_hashes():
    return {n:sha(ROOT/n) for n in ['baseline_export.py','figure4_reference.json']}

def freeze(a):
    # The output directory must be new, outside all original experiment/source/data trees.
    require(not a.out.exists(),'Output already exists; reuse its export command or choose a new date directory')
    pro,p,rows,identity,labels,counts=inspect_frozen(a.source,a.suite,True)
    for forbidden in [a.source,a.suite,Path(p['data_dir']).resolve()]:
        require(not a.out.is_relative_to(forbidden),'Output must be outside original source/suite/data')
    a.out.mkdir(parents=True)
    plan=dict(version='figure5-convnext-export-v1',created_at=now(),study_timing='Post-hoc sensitivity analysis; fixed before its execution, not study-start preregistration',
        model='convnext_baseline',seeds=SEEDS,fusion_weights={str(k):v for k,v in WEIGHTS.items()},n_patients=369,class_counts=[132,111,126],
        source=str(a.source),suite=str(a.suite),original_identity=identity,exporter_hashes=exporter_hashes(),
        inference='Original test transform, eval/no_grad, original batch size and CUDA autocast, FP32 probabilities',
        aggregation='Original arithmetic mean of direct probabilities; fusion weight zero; hierarchical fields are schema-compatible copies, not an auxiliary branch',
        probability_atol=PROB_ATOL,metric_atol=METRIC_ATOL,prediction_mismatches_allowed=0,
        later_frame_sensitivity=dict(budgets=[1,2,4,8,16,'all'],repeats=100,sampling_seed=5102026,sampling='Nested without-replacement subsets shared across seeds; min(k,n_i), same 369 patients',bootstrap_repeats=5000,bootstrap_seed=3407,status='Not executed by this package'),
        interpretation='Prenatal expert reference; internal test previously inspected; no test-based model/fusion reselection')
    write(a.out/'analysis_plan.json',plan);write(a.out/'analysis_plan_seal.json',{'sha256':oh(plan)})
    write(a.out/'test_frame_manifest.json',{'rows':rows})
    with (a.out/'patient_frame_counts.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['patient_id','class_id','n_frames'])
        for pid in sorted(labels):w.writerow([pid,labels[pid],counts[pid]])
    write(a.out/'stage_status.json',{'step1':'completed','step2':'pending','step3':'pending','updated_at':now()})
    print('STEP 1 PASSED: sealed plan; original model, protocol and test-image hashes verified.',flush=True)

def load_plan(a,check_images=False):
    plan=read(a.out/'analysis_plan.json')
    require(oh(plan)==read(a.out/'analysis_plan_seal.json')['sha256'],'Analysis plan modified')
    require(plan['exporter_hashes']==exporter_hashes(),'Exporter or reference changed after sealing')
    require(plan['source']==str(a.source) and plan['suite']==str(a.suite),'Different source/suite paths')
    pro,p,rows,identity,labels,counts=inspect_frozen(a.source,a.suite,check_images)
    require(identity==plan['original_identity'],'Original artifacts changed after plan sealing')
    require(read(a.out/'test_frame_manifest.json')['rows']==rows,'Export manifest changed')
    return plan,pro,p,rows

def aggregate_export(arrays,weight,aggregate_frames):
    ids,y,d=aggregate_frames(arrays['frame_y'].tolist(),arrays['patient_ids'].tolist(),list(arrays['frame_direct_prob']))
    hi,hy,h=aggregate_frames(arrays['frame_y'].tolist(),arrays['patient_ids'].tolist(),list(arrays['frame_hierarchical_prob']))
    fi,fy,f=aggregate_frames(arrays['frame_y'].tolist(),arrays['patient_ids'].tolist(),list(arrays['frame_prob']))
    require(np.array_equal(ids,hi) and np.array_equal(ids,fi) and np.array_equal(y,hy) and np.array_equal(y,fy),'Aggregation alignment failure')
    return dict(patient_ids=ids,patient_y=y,patient_direct_prob=d,patient_hierarchical_prob=h,patient_prob=(1-weight)*d+weight*h),f

def compare_patients(got,reference,patient_metrics,atol=PROB_ATOL,metric_atol=METRIC_ATOL):
    report={'passed':True,'probability_atol':atol,'metric_atol':metric_atol,'comparisons':{}}
    require(len(set(got['patient_ids']))==len(got['patient_ids']),'Duplicate aggregated patient ID')
    for key in ['patient_ids','patient_y']:
        same=np.array_equal(got[key],reference[key]);report['comparisons'][key]=same;report['passed'] &= same
    if not report['passed']:return report
    for key in ['patient_direct_prob','patient_hierarchical_prob','patient_prob']:
        delta=np.abs(got[key].astype(float)-reference[key].astype(float))
        ok=bool(np.isfinite(delta).all() and (delta<=atol).all())
        report['comparisons'][key]={'passed':ok,'max_abs_difference':float(delta.max()),'n_entries_over_tolerance':int((delta>atol).sum())};report['passed'] &= ok
    mismatch=int((got['patient_prob'].argmax(1)!=reference['patient_prob'].argmax(1)).sum())
    report['argmax_mismatches']=mismatch;report['passed'] &= mismatch==0
    gm=patient_metrics(got['patient_y'],got['patient_prob']);rm=patient_metrics(reference['patient_y'],reference['patient_prob'])
    report['metric_comparisons']={}
    for key in ['accuracy','macro_f1','macro_auc','min_recall','ece_15','brier_score','recall','confusion_matrix']:
        ga=np.asarray(gm[key]);ra=np.asarray(rm[key]);delta=float(np.max(np.abs(ga-ra)))
        tol=0.0 if key in ['accuracy','macro_f1','min_recall','recall','confusion_matrix'] else metric_atol
        ok=bool(np.isfinite(ga).all() and np.isfinite(ra).all() and delta<=tol)
        report['metric_comparisons'][key]={'reproduced':ga.tolist(),'reference':ra.tolist(),'max_abs_difference':delta,'passed':ok};report['passed'] &= ok
    report['passed']=bool(report['passed'])
    return report

def validate_frames(arrays,rows,weight):
    n=len(rows)
    for k in ['frame_ids','patient_ids','frame_y']:require(arrays[k].shape==(n,),f'Wrong frame length: {k}')
    require(np.array_equal(arrays['frame_ids'],np.array([frame_id(r['path']) for r in rows])),'Frame identities/order mismatch')
    require(len(set(arrays['frame_ids']))==n,'Duplicate frame identity')
    require(np.array_equal(arrays['patient_ids'],np.array([r['patient_id'] for r in rows])),'Frame patient mapping mismatch')
    require(np.array_equal(arrays['frame_y'],np.array([r['label'] for r in rows])),'Frame label mismatch')
    for key in ['frame_direct_prob','frame_hierarchical_prob','frame_prob']:
        v=arrays[key];require(v.shape==(n,3) and np.isfinite(v).all() and (v>=0).all() and (v<=1+1e-6).all(),f'Invalid probabilities: {key}')
        require(np.allclose(v.sum(1),1,atol=2e-5,rtol=0),f'Probability sums invalid: {key}')
    require(np.allclose(arrays['frame_prob'],(1-weight)*arrays['frame_direct_prob']+weight*arrays['frame_hierarchical_prob'],atol=1e-7,rtol=0),'Frame fusion mismatch')

def verify_seed(a,seed,plan,pro,rows):
    core=importlib.import_module('model_core')
    d=a.out/f'seed_{seed}';cache=d/'frame_predictions.npz';receipt=read(d/'export_receipt.json')
    require(receipt['plan_sha256']==oh(plan) and receipt['seed']==seed,'Export receipt identity mismatch')
    require(receipt['frame_predictions_sha256']==sha(cache),'Frame cache hash changed')
    with np.load(cache,allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
    validate_frames(arrays,rows,WEIGHTS[seed])
    got,mean_fused=aggregate_export(arrays,WEIGHTS[seed],core.aggregate_frames)
    with np.load(pro.run_dir(a.suite,'convnext_baseline',seed)/'test_predictions.npz',allow_pickle=False) as f:
        ref={k:f[k] for k in f.files}
    report=compare_patients(got,ref,core.patient_metrics)
    linear_delta=float(np.max(np.abs(got['patient_prob']-mean_fused)))
    linear_mismatches=int((got['patient_prob'].argmax(1)!=mean_fused.argmax(1)).sum())
    report.update(seed=seed,checked_at=now(),n_patients=len(got['patient_y']),class_counts=np.bincount(got['patient_y'],minlength=3).tolist(),mean_fused_vs_original_order_max_difference=linear_delta,mean_fused_argmax_mismatches=linear_mismatches)
    report['passed'] &= linear_delta<=PROB_ATOL and linear_mismatches==0
    saved=read(pro.run_dir(a.suite,'convnext_baseline',seed)/'test_metrics.json')
    report['saved_metric_comparisons']={}
    for key in ['accuracy','macro_f1','macro_auc','min_recall','ece_15','brier_score','recall','confusion_matrix']:
        value=report['metric_comparisons'][key]['reproduced'] if 'metric_comparisons' in report else None
        ok=value is not None and bool(np.allclose(value,saved[key],atol=0 if key in ['accuracy','macro_f1','min_recall','recall','confusion_matrix'] else METRIC_ATOL,rtol=0))
        report['saved_metric_comparisons'][key]=ok;report['passed'] &= ok
    report['passed']=bool(report['passed'])
    save_npz(d/'reproduced_patient_predictions.npz',**got)
    write(d/'reproduction_report.json',report)
    require(report['passed'],f'Seed {seed} reproduction FAILED; see {d}/reproduction_report.json. Tolerances were not changed.')
    print(f"Seed {seed}: ALL-FRAME REPRODUCTION PASSED; {len(got['patient_y'])} patients, zero prediction changes.",flush=True)
    return report

def export(a):
    plan,pro,p,rows=load_plan(a,check_images=True)
    import torch
    engine=importlib.import_module('engine');core=importlib.import_module('model_core');models=importlib.import_module('models')
    device=torch.device(a.device)
    require(device.type in ('cuda','cpu'),'Only original CUDA or explicit CPU diagnostic mode supported')
    if device.type=='cuda':require(torch.cuda.is_available(),'CUDA unavailable')
    for seed in a.seeds:
        d=a.out/f'seed_{seed}';d.mkdir(exist_ok=True)
        with lock(d/'export.lock'):
            if (d/'export_receipt.json').exists():
                verify_seed(a,seed,plan,pro,rows);continue
            write(d/'status.json',{'stage':'export_started','seed':seed,'at':now()})
            core.set_seed(seed)
            model=models.make_model(p['methods']['convnext_baseline'],pretrained=False).to(device)
            ck=torch.load(pro.run_dir(a.suite,'convnext_baseline',seed)/'best.pt',map_location='cpu',weights_only=False)
            require(ck['identity']['protocol_sha256']==oh(p) and ck['identity']['method']=='convnext_baseline' and ck['identity']['seed']==seed,'Checkpoint identity mismatch')
            model.load_state_dict(ck['model'],strict=True);del ck
            model.eval()
            manifest={'rows':rows};loader=engine.loader_for(p,manifest,'test',seed)
            direct=[];hier=[];cursor=0
            with torch.no_grad():
                for images,ys,pids,paths in loader:
                    batch_rows=rows[cursor:cursor+len(ys)]
                    expected_paths=[str(Path(p['data_dir'])/r['path']) for r in batch_rows]
                    require(list(paths)==expected_paths and list(pids)==[r['patient_id'] for r in batch_rows] and ys.tolist()==[r['label'] for r in batch_rows],'Loader order/membership mismatch')
                    with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                        output=model(images.to(device,non_blocking=True))
                    dp,hp=core.prediction_components({k:v.float() for k,v in output.items()},False)
                    direct.append(dp.cpu().numpy());hier.append(hp.cpu().numpy());cursor+=len(ys)
                    if cursor%400==0 or cursor==len(rows):print(f'Seed {seed}: {cursor}/{len(rows)} frames',flush=True)
            require(cursor==len(rows),'Incomplete frame export')
            dp=np.concatenate(direct).astype(np.float32);hp=np.concatenate(hier).astype(np.float32)
            arrays=dict(frame_ids=np.array([frame_id(r['path']) for r in rows]),patient_ids=np.array([r['patient_id'] for r in rows]),frame_y=np.array([r['label'] for r in rows],dtype=np.int64),frame_direct_prob=dp,frame_hierarchical_prob=hp,frame_prob=(1-WEIGHTS[seed])*dp+WEIGHTS[seed]*hp)
            validate_frames(arrays,rows,WEIGHTS[seed])
            save_npz(d/'frame_predictions.npz',**arrays)
            write(d/'export_receipt.json',dict(plan_sha256=oh(plan),seed=seed,frame_predictions_sha256=sha(d/'frame_predictions.npz'),created_at=now(),n_frames=cursor,device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,torch=torch.__version__,cuda=torch.version.cuda,batch_size=p['common']['eval_batch_size'],autocast=device.type=='cuda'))
            verify_seed(a,seed,plan,pro,rows)
            write(d/'status.json',{'stage':'export_and_reproduction_passed','seed':seed,'at':now()})
            del model,arrays,dp,hp,direct,hier,loader
            if device.type=='cuda':torch.cuda.empty_cache()
    print('Requested seeds finished; run verify to create the all-three-seed gate.',flush=True)

def verify_all(a):
    with lock(a.out/'verify.lock'):
        gate=a.out/'READY_FOR_FRAME_SENSITIVITY.json'
        if gate.exists():gate.unlink() # Never leave a stale pass marker on a failed recheck.
        plan,pro,p,rows=load_plan(a,check_images=True)
        reports=[]
        for seed in SEEDS:
            with lock(a.out/f'seed_{seed}'/'export.lock'):
                reports.append(verify_seed(a,seed,plan,pro,rows))
        write(gate,dict(status='passed',verified_at=now(),plan_sha256=oh(plan),seeds=SEEDS,n_patients=369,class_counts=[132,111,126],n_frames=len(rows),
            artifacts={str(s):{n:sha(a.out/f'seed_{s}'/n) for n in ['frame_predictions.npz','reproduced_patient_predictions.npz','reproduction_report.json']} for s in SEEDS},
            meaning='Steps 1-3 completed. Frame-budget/subtype analyses have NOT been run.'))
        write(a.out/'stage_status.json',{'step1':'completed','step2':'completed','step3':'passed','updated_at':now()})
        print('ALL THREE SEEDS PASSED. READY_FOR_FRAME_SENSITIVITY.json created.',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['freeze','export','verify'])
    parser.add_argument('--source',type=Path,required=True,help='Original Figure4 code directory, read-only')
    parser.add_argument('--suite',type=Path,required=True,help='Frozen Figure4 checkpoint suite directory, read-only')
    parser.add_argument('--out',type=Path,required=True,help='New independent Figure5 output directory')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    a=parser.parse_args();a.source=a.source.resolve();a.suite=a.suite.resolve();a.out=a.out.resolve()
    require(len(set(a.seeds))==len(a.seeds),'Duplicate requested seeds')
    {'freeze':freeze,'export':export,'verify':verify_all}[a.command](a)

if __name__=='__main__':main()
