"""CPU-only nested frame sampling and paired conditional patient bootstrap."""
from pathlib import Path
import json,hashlib
import numpy as np

SEEDS=[42,123,2026]
WEIGHTS=np.array([.1,.1,0],dtype=np.float32)
BUDGETS=[1,2,4,8,16,'all']
METRICS=['macro_f1','accuracy','recall_normal','recall_isolated','recall_complex']

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def oh(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def arrays(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def load_verified(data,original,method="full",fusion_weights=WEIGHTS):
    plan=read(data/'analysis_plan.json');gate=read(data/'READY_FOR_FRAME_SENSITIVITY.json')
    require(oh(plan)==read(data/'analysis_plan_seal.json')['sha256']==gate['plan_sha256'],'Plan seal mismatch')
    require(gate['status']=='passed' and gate['seeds']==SEEDS,'Missing all-seed pass')
    require(plan['model']==method and plan['seeds']==SEEDS and plan['fusion_weights']=={str(s):round(float(w),8) for s,w in zip(SEEDS,fusion_weights)},'Wrong method/seeds/fusion')
    settings=plan['later_frame_sensitivity']
    require(settings['budgets']==BUDGETS and settings['repeats']==100 and settings['bootstrap_repeats']==5000,'Unexpected frozen sensitivity settings')
    ref=read(original/'analysis.json')
    require(plan['original_identity']['protocol_sha256']==ref['protocol_sha256'],'Wrong reference protocol')
    rows=read(data/'test_frame_manifest.json')['rows']
    require(oh(rows)==plan['original_identity']['test_rows_sha256'],'Frame manifest changed')
    ids_expected=np.array([hashlib.sha256(r['path'].encode()).hexdigest() for r in rows])
    patient_frame=np.array([r['patient_id'] for r in rows]);labels_frame=np.array([r['label'] for r in rows])
    require(len(rows)==gate['n_frames']==13015 and len(set(ids_expected))==len(rows),'Frame membership invalid')
    pids=np.array(sorted(set(patient_frame)));y=np.array([labels_frame[patient_frame==pid][0] for pid in pids])
    require(len(pids)==369 and np.bincount(y,minlength=3).tolist()==[132,111,126],'Wrong patient cohort')
    groups=[np.flatnonzero(patient_frame==pid) for pid in pids]
    for g in groups:require(len(set(labels_frame[g]))==1,'Conflicting patient labels')
    direct=[];hier=[];full=[];audit=[]
    for j,seed in enumerate(SEEDS):
        d=data/f'seed_{seed}'
        for name,digest in gate['artifacts'][str(seed)].items():require(sha(d/name)==digest,f'Gate artifact changed: {seed}/{name}')
        receipt=read(d/'export_receipt.json')
        require(receipt['plan_sha256']==oh(plan) and receipt['seed']==seed,'Receipt identity invalid')
        require(receipt['frame_predictions_sha256']==sha(d/'frame_predictions.npz'),'Receipt hash mismatch')
        report=read(d/'reproduction_report.json');require(report['passed'] and report['argmax_mismatches']==0,'Server reproduction failed')
        a=arrays(d/'frame_predictions.npz')
        require(np.array_equal(a['frame_ids'],ids_expected) and np.array_equal(a['patient_ids'],patient_frame) and np.array_equal(a['frame_y'],labels_frame),'Frame order or label mismatch')
        for name in ['frame_direct_prob','frame_hierarchical_prob','frame_prob']:
            z=a[name];require(z.shape==(len(rows),3) and np.isfinite(z).all() and (z>=0).all() and (z<=1+1e-6).all(),'Invalid frame probabilities')
            require(np.allclose(z.sum(1),1,atol=2e-5,rtol=0),'Non-normalized frame probabilities')
        require(np.allclose(a['frame_prob'],(1-fusion_weights[j])*a['frame_direct_prob']+fusion_weights[j]*a['frame_hierarchical_prob'],atol=1e-7,rtol=0),'Fusion changed')
        original_path=original/f'seed_{seed}.npz'
        require(sha(original_path)==ref['prediction_hashes'][f'{method}/{seed}'],'Original Figure3 prediction hash changed')
        old=arrays(original_path)
        require(np.array_equal(old['patient_ids'],pids) and np.array_equal(old['patient_y'],y),'Reference patient alignment failure')
        mean_d=np.stack([a['frame_direct_prob'][g].mean(0) for g in groups])
        mean_h=np.stack([a['frame_hierarchical_prob'][g].mean(0) for g in groups])
        prob=(1-fusion_weights[j])*mean_d+fusion_weights[j]*mean_h
        delta=float(np.max(np.abs(prob-old['patient_prob'])))
        require(delta<=plan['probability_atol'] and np.array_equal(prob.argmax(1),old['patient_prob'].argmax(1)),'Local all-frame reproduction failed')
        require(np.allclose(mean_d,old['patient_direct_prob'],atol=1e-5,rtol=0) and np.allclose(mean_h,old['patient_hierarchical_prob'],atol=1e-5,rtol=0),'Branch probability mismatch')
        audit.append({'seed':seed,'max_abs_probability_difference':delta,'prediction_mismatches':0,'frame_hash':sha(d/'frame_predictions.npz')})
        direct.append(a['frame_direct_prob']);hier.append(a['frame_hierarchical_prob']);full.append(prob)
    return dict(plan=plan,gate=gate,groups=groups,pids=pids,y=y,frame_ids=ids_expected,direct=np.stack(direct),hier=np.stack(hier),full=np.stack(full),audit=audit)

def nested_predictions(direct,hier,full,groups,repeats=100,sampling_seed=5102026,budgets=BUDGETS,fusion_weights=WEIGHTS):
    s,n,c=full.shape
    require(s==3 and c==3 and len(groups)==n,'Expected three models and three classes')
    rng=np.random.default_rng(sampling_seed)
    selection=np.full((repeats,n,16),-1,dtype=np.int32)
    prob=np.empty((s,repeats,len(budgets),n,3),dtype=np.float32)
    w=np.asarray(fusion_weights,dtype=np.float32)[:,None,None]
    for i,g in enumerate(groups):
        # Store one common ordering per repeat and patient; prefixes are nested.
        for r in range(repeats):selection[r,i,:min(16,len(g))]=rng.permutation(g)[:min(16,len(g))]
        for b,k in enumerate(budgets):
            if k=='all' or k>=len(g):
                # Use the original frame order for all available frames.
                prob[:,:,b,i,:]=full[:,None,i,:]
            else:
                ix=np.sort(selection[:,i,:k],axis=1)
                dp=direct[:,ix,:].mean(axis=2);hp=hier[:,ix,:].mean(axis=2)
                prob[:,:,b,i,:]=(1-w)*dp+w*hp
    require(np.isfinite(prob).all() and np.allclose(prob.sum(-1),1,atol=2e-5,rtol=0),'Invalid subset probabilities')
    return prob,selection

def metrics_from_cm(cm):
    cm=np.asarray(cm,dtype=np.float64)
    tp=np.diagonal(cm,axis1=-2,axis2=-1);rows=cm.sum(-1);cols=cm.sum(-2)
    rec=np.divide(tp,rows,out=np.zeros_like(tp),where=rows>0)
    den=rows+cols
    f1=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0).mean(-1)
    acc=tp.sum(-1)/cm.sum((-2,-1))
    return np.concatenate([f1[...,None],acc[...,None],rec],axis=-1)

def point_metrics(pred,y):
    shape=pred.shape[:-1];flat=pred.reshape(-1,len(y));codes=3*y[None,:]+flat
    offset=9*np.arange(len(flat))[:,None]
    cm=np.bincount((codes+offset).ravel(),minlength=9*len(flat)).reshape(*shape,3,3)
    return metrics_from_cm(cm),cm

def resample_weights(y,repeats,seed):
    rng=np.random.default_rng(seed);groups=[np.flatnonzero(y==c) for c in range(3)]
    require(all(len(g)>0 for g in groups),'Stratified bootstrap needs each class')
    weights=np.zeros((repeats,len(y)),dtype=np.int16)
    for r in range(repeats):
        ix=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
        weights[r]=np.bincount(ix,minlength=len(y))
    return weights

def paired_bootstrap(pred,y,weights,batch=100,progress=None):
    # Matrix multiplication exactly counts weighted outcomes for each fitted seed,
    # sampling repetition and budget. Metrics are evaluated BEFORE averaging.
    s,r,b,n=pred.shape
    require(weights.shape[1]==n and len(y)==n,'Bootstrap patient alignment invalid')
    codes=(3*y[None,:]+pred.reshape(-1,n)).T
    design=np.eye(9,dtype=np.float32)[codes].reshape(n,-1)
    out=np.empty((len(weights),b,5),dtype=np.float64)
    for start in range(0,len(weights),batch):
        stop=min(start+batch,len(weights))
        cm=(weights[start:stop].astype(np.float32)@design).reshape(stop-start,s,r,b,3,3)
        out[start:stop]=metrics_from_cm(cm).mean(axis=(1,2))
        if progress is not None and (stop%1000==0 or stop==len(weights)):progress(stop,len(weights))
    return out
