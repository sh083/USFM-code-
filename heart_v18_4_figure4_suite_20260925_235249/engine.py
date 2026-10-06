"""Training, validation-only selection, and frozen cached internal testing."""
from __future__ import annotations
import csv
import math
import os
import tempfile
import time
import sys
import platform
import importlib.metadata
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from model_core import (FrameRecord,FrameDataset,PatientBalancedSampler,FocalCrossEntropy,
    ExponentialMovingAverage,compute_loss,prediction_components,aggregate_frames,
    patient_metrics,json_ready,set_seed,seed_worker)
from models import make_model,transform
from protocol import (lock,read_json,write_json,sha256,object_hash,load_protocol,
    run_dir,result_valid,validate_frozen)
import wandb_support as wb

def atomic_torch_save(value,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='checkpoint-',suffix='.tmp')
    os.close(fd)
    try:
        with open(tmp,'wb') as f:
            torch.save(value,f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def atomic_npz(path,**arrays):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.npz'); os.close(fd)
    try:
        np.savez_compressed(tmp,**arrays); os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def records(p,manifest,split):
    return [FrameRecord(str(Path(p['data_dir'])/r['path']),r['label'],r['patient_id'])
            for r in manifest['rows'] if r['split']==split]

def loader_for(p,manifest,split,seed):
    c=p['common']; rec=records(p,manifest,split); train=split=='train'
    ds=FrameDataset(rec,transform(c['img_size'],train))
    sampler=PatientBalancedSampler(rec,c['frames_per_patient_epoch'],seed) if train else None
    if train and len(sampler)<c['batch_size']: raise ValueError('Not enough frames for training batch')
    return DataLoader(ds,batch_size=c['batch_size'] if train else c['eval_batch_size'],
                      sampler=sampler,shuffle=False,drop_last=train,num_workers=c['workers'],
                      pin_memory=torch.cuda.is_available(),persistent_workers=False,
                      worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(seed))

@torch.no_grad()
def evaluate(model,loader,device,hierarchy,weight):
    model.eval(); ys=[]; ids=[]; direct=[]; hierarchical=[]
    for images,y,pid,_paths in loader:
        with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            output=model(images.to(device,non_blocking=True))
        # Stable FP32 probabilities for every method; no half-precision summation.
        d,h=prediction_components({k:v.float() for k,v in output.items()},hierarchy)
        ys.extend(y.tolist()); ids.extend(pid)
        direct.extend(d.cpu().numpy()); hierarchical.extend(h.cpu().numpy())
    if not ys: raise RuntimeError('Empty evaluation loader')
    pid,y,d=aggregate_frames(ys,ids,direct)
    hid,hy,h=aggregate_frames(ys,ids,hierarchical)
    assert np.array_equal(pid,hid) and np.array_equal(y,hy)
    probs=(1-weight)*d+weight*h
    return dict(patient_ids=pid,patient_y=y,patient_prob=probs,
                patient_direct_prob=d,patient_hierarchical_prob=h),patient_metrics(y,probs)

def capture_rng():
    import random
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def restore_rng(r):
    import random
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'])
    if torch.cuda.is_available() and r['cuda']:torch.cuda.set_rng_state_all(r['cuda'])

def setup_optimizer(model,c):
    optimizer=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':c['encoder_lr']},
                                {'params':model.heads.parameters(),'lr':c['head_lr']}],
                               weight_decay=c['weight_decay'])
    def multiplier(epoch):
        if epoch<c['warmup_epochs']:return (epoch+1)/max(1,c['warmup_epochs'])
        progress=(epoch-c['warmup_epochs'])/max(1,c['epochs']-c['warmup_epochs'])
        return .02+.98*.5*(1+math.cos(math.pi*progress))
    return optimizer,torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)

def train_epoch(model,loader,device,method,c,optimizer,scaler,ema,criterion,seed,epoch):
    model.train();loader.generator.manual_seed(seed+epoch*100003);loader.sampler.set_epoch(epoch)
    optimizer.zero_grad(set_to_none=True);total_loss=0.;correct=0;n=0;updates=0;skipped=0
    for step,(images,y,_pid,_path) in enumerate(loader):
        images=images.to(device,non_blocking=True);y=y.to(device)
        with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            output=model(images)
            loss=compute_loss(output,y,criterion,method['hierarchy'],c['hierarchical_weight'],
                              c['complexity_class_weights'],method['js'])
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
        window_start=(step//c['grad_accum'])*c['grad_accum']
        window_size=min(c['grad_accum'],len(loader)-window_start)
        scaler.scale(loss/window_size).backward()
        if (step+1)%c['grad_accum']==0 or step+1==len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            previous_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
            if scaler.get_scale()>=previous_scale:
                updates+=1
                if ema:ema.update()
            else:skipped+=1
            optimizer.zero_grad(set_to_none=True)
        total_loss+=float(loss.detach())*len(y);correct+=int((output['logits'].argmax(1)==y).sum());n+=len(y)
    if n==0:raise RuntimeError('No training batches')
    return dict(loss=total_loss/n,accuracy=correct/n,optimizer_updates=updates,amp_skipped_updates=skipped)

def select_fusion(arrays,method,c):
    candidates=c['fusion_candidates'] if method['hierarchy'] else [0.]
    chosen=None;reports=[]
    for w in candidates:
        p=(1-w)*arrays['patient_direct_prob']+w*arrays['patient_hierarchical_prob']
        m=patient_metrics(arrays['patient_y'],p)
        key=(m['selection_score'],m['macro_f1'],m['min_recall'])
        reports.append(dict(weight=w,metrics=json_ready(m)))
        if chosen is None or key>chosen[0]:chosen=(key,w,p,m)
    _,w,prob,m=chosen
    return {**arrays,'patient_prob':prob},m,w,reports

def train_one(suite,method_name,seed,device_name='cuda',resume=False):
    suite=Path(suite)
    with lock(suite/'stage.lock',shared=True):
        # Must happen before any checkpoint/fusion/config write.
        if (suite/'frozen.json').exists():raise RuntimeError('Suite frozen: training and reselection are prohibited')
        p,manifest=load_protocol(suite)
        if method_name not in p['methods'] or seed not in p['seeds']:raise ValueError('Run is not in the registered matrix')
        d=run_dir(suite,method_name,seed);d.mkdir(parents=True,exist_ok=True)
        with lock(d/'run.lock'):
            if (d/'completed.json').exists():return result_valid(suite,p,method_name,seed)
            if any(x.exists() for x in [d/'last.pt',d/'best.pt',d/'run_config.json']) and not resume:
                raise RuntimeError('Incomplete run exists; pass --resume to continue it')
            return _train(suite,p,manifest,method_name,seed,device_name,resume)

def _train(suite,p,manifest,name,seed,device_name,resume):
    c=p['common'];method=p['methods'][name];d=run_dir(suite,name,seed)
    device=torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; choose --device cpu only for checks')
    identity=dict(protocol_sha256=object_hash(p),method=name,seed=seed,method_config=method)
    config=d/'run_config.json'
    if config.exists():
        if read_json(config)!=identity:raise RuntimeError('Resume configuration changed')
    else:write_json(config,identity,exclusive=True)
    set_seed(seed)
    train=loader_for(p,manifest,'train',seed);val=loader_for(p,manifest,'val',seed)
    model=make_model(method,pretrained=c['pretrained']).to(device)
    write_json(d/'environment.json',dict(python=sys.version,platform=platform.platform(),
        packages={k:importlib.metadata.version(k) for k in ['torch','torchvision','numpy','scikit-learn','Pillow']},
        cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        parameters_total=sum(x.numel() for x in model.parameters()),
        parameters_trainable=sum(x.numel() for x in model.parameters() if x.requires_grad)))
    optimizer,scheduler=setup_optimizer(model,c)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    ema=ExponentialMovingAverage(model,c['ema_decay']) if c['ema_decay'] else None
    criterion=FocalCrossEntropy(torch.tensor(c['class_weights'],device=device),
                               c['focal_gamma'] if method['loss']=='focal' else 0.,c['label_smoothing'])
    start=0;best=-1.;best_epoch=0;patience=0;history=[]
    run=wb.start(p,d,'training',f'{name}-seed{seed}',{**identity,**c,
                 'n_parameters':sum(x.numel() for x in model.parameters()),'test_used_for_selection':False})
    if resume and (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        if ck['identity']!=identity:raise RuntimeError('Resume checkpoint mismatch')
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        if ema:ema.load_state_dict({k:v.to(device) for k,v in ck['ema'].items()})
        start=ck['epoch'];best=ck['best'];best_epoch=ck['best_epoch'];patience=ck['patience'];history=ck['history']
        restore_rng(ck['rng']);del ck
    for epoch in range(start,c['epochs']):
        if patience>=c['patience']:break
        tic=time.time();lrs=[g['lr'] for g in optimizer.param_groups]
        train_m=train_epoch(model,train,device,method,c,optimizer,scaler,ema,criterion,seed,epoch)
        if ema:ema.apply()
        try:
            _,metrics=evaluate(model,val,device,method['hierarchy'],c['training_fusion'] if method['hierarchy'] else 0.)
            improved=metrics['selection_score']>best
            if improved:
                best=metrics['selection_score'];best_epoch=epoch+1;patience=0
                atomic_torch_save(dict(model=model.state_dict(),epoch=epoch+1,identity=identity,
                                       selection_metrics=json_ready(metrics)),d/'best.pt')
            else:patience+=1
        finally:
            if ema:ema.restore()
        scheduler.step()
        row=dict(epoch=epoch+1,train_loss=train_m['loss'],train_accuracy=train_m['accuracy'],
                 val_macro_f1=metrics['macro_f1'],val_macro_auc=metrics['macro_auc'],val_accuracy=metrics['accuracy'],
                 val_min_recall=metrics['min_recall'],val_selection_score=metrics['selection_score'],
                 val_recall_normal=float(metrics['recall'][0]),val_recall_simple=float(metrics['recall'][1]),
                 val_recall_complex=float(metrics['recall'][2]),val_ece=metrics['ece_15'],
                 encoder_lr=lrs[0],head_lr=lrs[1],seconds=time.time()-tic,
                 optimizer_updates=train_m['optimizer_updates'],amp_skipped_updates=train_m['amp_skipped_updates'])
        history.append(row)
        atomic_torch_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),ema=ema.state_dict() if ema else None,epoch=epoch+1,best=best,best_epoch=best_epoch,
            patience=patience,history=history,rng=capture_rng(),identity=identity),d/'last.pt')
        with (d/'history.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerows(history)
        wb.log(run,row,step=epoch+1)
        print(f'{name} seed={seed} epoch={epoch+1}: val F1={metrics["macro_f1"]:.4f}, minR={metrics["min_recall"]:.4f}',flush=True)
    checkpoint=torch.load(d/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model'])
    arrays,rep=evaluate(model,val,device,method['hierarchy'],c['training_fusion'] if method['hierarchy'] else 0.)
    if not np.array_equal(rep['confusion_matrix'],checkpoint['selection_metrics']['confusion_matrix']) or abs(rep['macro_auc']-checkpoint['selection_metrics']['macro_auc'])>1e-5:
        raise RuntimeError('Checkpoint reload failed validation consistency check')
    arrays,metrics,weight,candidates=select_fusion(arrays,method,c)
    atomic_npz(d/'validation_predictions.npz',**arrays)
    write_json(d/'validation_metrics.json',json_ready(metrics))
    write_json(d/'fusion_selection.json',dict(selection_split='val',selected_weight=weight,
               checkpoint_sha256=sha256(d/'best.pt'),candidates=candidates,protocol_sha256=object_hash(p)))
    result=dict(**identity,best_epoch=best_epoch,fusion_weight=weight,
                files={n:sha256(d/n) for n in ['best.pt','validation_predictions.npz','validation_metrics.json',
                       'fusion_selection.json','run_config.json','environment.json','history.csv']})
    write_json(d/'completed.json',result,exclusive=True)
    wb.log(run,{'selected/val_macro_f1':metrics['macro_f1'],'selected/fusion_weight':weight,'selected/epoch':best_epoch})
    wb.finish(run,d,[d/'history.csv',d/'validation_metrics.json',d/'fusion_selection.json',d/'environment.json'],f'figure4-{name}-seed{seed}')
    return result

def test_one(suite,name,seed,device_name='cuda'):
    suite=Path(suite)
    with lock(suite/'stage.lock',shared=True):
        p,manifest=load_protocol(suite)
        if not (suite/'frozen.json').exists():raise RuntimeError('Freeze the entire matrix before testing')
        frozen=read_json(suite/'frozen.json');validate_frozen(suite,p,frozen)
        if p['common'].get('smoke_test',False):raise RuntimeError('Synthetic/smoke protocols cannot produce final test reports')
        if name not in p['methods'] or seed not in p['seeds']:raise ValueError('Unknown run')
        d=run_dir(suite,name,seed)
        with lock(d/'run.lock'):
            status_path=d/'test_status.json';prediction=d/'test_predictions.npz'
            if status_path.exists():
                status=read_json(status_path)
                if status['frozen_sha256']!=object_hash(frozen):raise RuntimeError('Test freeze mismatch')
                if status['status']=='completed':
                    if sha256(prediction)!=status['prediction_sha256'] or sha256(d/'test_metrics.json')!=status['metrics_sha256']:
                        raise RuntimeError('Test cache was modified')
                    return read_json(d/'test_metrics.json')
                # Failed inference can resume only under identical immutable model/data/protocol.
            else:
                write_json(status_path,dict(status='started',frozen_sha256=object_hash(frozen)),exclusive=True)
            set_seed(seed);method=p['methods'][name];device=torch.device(device_name)
            model=make_model(method,pretrained=False).to(device)
            ck=torch.load(d/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model'])
            if ck['identity']['protocol_sha256']!=object_hash(p):raise RuntimeError('Model protocol mismatch')
            weight=frozen['runs'][f'{name}/{seed}']['fusion_weight']
            arrays,metrics=evaluate(model,loader_for(p,manifest,'test',seed),device,method['hierarchy'],weight)
            expected={r['patient_id'] for r in manifest['rows'] if r['split']=='test'}
            if set(arrays['patient_ids'])!=expected:raise RuntimeError('Incomplete test predictions')
            atomic_npz(prediction,**arrays);write_json(d/'test_metrics.json',json_ready(metrics))
            write_json(status_path,dict(status='completed',frozen_sha256=object_hash(frozen),
                prediction_sha256=sha256(prediction),metrics_sha256=sha256(d/'test_metrics.json')))
            run=wb.start(p,d,'frozen_internal_test',f'{name}-seed{seed}-test',
                         {'protocol_sha256':object_hash(p),'fusion_weight':weight,'seed':seed,'method':name})
            wb.log(run,{f'test/{k}':float(metrics[k]) for k in ['accuracy','macro_f1','macro_auc','min_recall','ece_15','brier_score']})
            wb.finish(run,d,[d/'test_metrics.json'],f'figure4-test-{name}-seed{seed}')
            return json_ready(metrics)
