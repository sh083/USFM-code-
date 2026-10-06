#!/usr/bin/env python3
"""Reproducible Figure 4 experiment runner. Run --help; see README_中文.md."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from protocol import (METHODS,COMMON,initialize,load_protocol,freeze,all_complete,
                      read_json,source_signature,write_json,object_hash,run_dir)

def add_wandb(a):
    a.add_argument('--wandb-mode',choices=['online','offline','disabled'],default='online')
    a.add_argument('--wandb-entity',default='sh2002083-zhengzhou-university')
    a.add_argument('--wandb-project',default='fetal-echo-3class')
    a.add_argument('--wandb-group',default='v18.4-figure4')

def wb_config(a):
    return dict(mode=a.wandb_mode,entity=a.wandb_entity,project=a.wandb_project,group=a.wandb_group)

def parser():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('init',help='Audit every file and freeze a new experiment protocol')
    a.add_argument('--suite',required=True);a.add_argument('--data-dir',required=True)
    a.add_argument('--class-dirs',nargs=3,default=['normal717','simple718','complex702'],metavar=('NORMAL','SIMPLE','COMPLEX'))
    a.add_argument('--identity-map',help='Optional complete CSV: split,class_dir,folder_id,canonical_patient_id')
    a.add_argument('--methods',nargs='+',choices=list(METHODS),default=list(METHODS))
    a.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026])
    for flag in ['epochs','patience','batch_size','eval_batch_size','grad_accum','workers','bootstrap_repeats']:
        a.add_argument('--'+flag.replace('_','-'),type=int,default=COMMON[flag])
    add_wandb(a)
    for name in ['train','evaluate-test','finalize','freeze','figure','status','sync-results']:
        a=sub.add_parser(name);a.add_argument('--suite',required=True)
        if name in ('train','evaluate-test','finalize'):a.add_argument('--device',default='cuda')
        if name in ('train','evaluate-test'):
            a.add_argument('--methods',nargs='+',choices=list(METHODS));a.add_argument('--seeds',nargs='+',type=int)
        if name=='train':a.add_argument('--resume',action='store_true')
        if name=='figure':a.add_argument('--split',choices=['val','test'],default='test')
        if name=='sync-results':add_wandb(a)
    a=sub.add_parser('publish-code',help='Upload this source package, not patient data, as a W&B code artifact')
    add_wandb(a);a.add_argument('--output-dir',required=True,help='Directory for the upload receipt')
    return p

def publish_code(a):
    import wandb_support as wb
    p=dict(wandb=wb_config(a),source_sha256=source_signature())
    d=Path(a.output_dir);run=wb.start(p,d,'code','v18.4-figure4-code',{'source_sha256':p['source_sha256']})
    if run is None:raise RuntimeError('No code upload occurred. Install/login to W&B and retry.')
    try:
        import wandb
        artifact=wandb.Artifact('heart-v18-4-figure4-code',type='code',metadata={'source_sha256':p['source_sha256']})
        root=Path(__file__).resolve().parent
        for x in sorted(root.iterdir()):
            if x.is_file() and x.suffix in {'.py','.md','.sh','.txt','.csv'}:artifact.add_file(str(x),name=x.name)
        logged=run.log_artifact(artifact)
        if run.settings.mode=='online':logged.wait()
        url=run.url if run.settings.mode=='online' else None
        mode=run.settings.mode;run.finish()
        write_json(d/'code_upload_receipt.json',dict(url=url,mode=mode,uploaded=mode=='online',source_sha256=p['source_sha256']))
        print('Uploaded: '+str(url) if mode=='online' else 'Code saved offline; not uploaded. Run wandb sync later.')
    except Exception:
        run.finish(exit_code=1);raise

def sync_results(a):
    """Upload local, aggregate results after an outage; does not rerun inference."""
    import csv
    import wandb_support as wb
    from protocol import result_valid,validate_frozen,sha256
    p,_=load_protocol(a.suite,check_data=False)
    upload_p=dict(p,wandb=wb_config(a));base=Path(a.suite)/'reuploads';base.mkdir(exist_ok=True)
    if (Path(a.suite)/'frozen.json').exists():validate_frozen(a.suite,p,read_json(Path(a.suite)/'frozen.json'))
    for m in p['methods']:
        for s in p['seeds']:
            d=run_dir(a.suite,m,s)
            if not (d/'completed.json').exists():continue
            result_valid(a.suite,p,m,s)
            run=wb.start(upload_p,base/m/f'seed_{s}','recovered-results',f'{m}-seed{s}-recovered',
                         {'original_protocol_sha256':object_hash(p),'method':m,'seed':s})
            if run is None:raise RuntimeError('W&B unavailable; local results unchanged')
            if (d/'history.csv').exists():
                with (d/'history.csv').open() as f:
                    for row in csv.DictReader(f):wb.log(run,{k:float(v) for k,v in row.items()})
            files=[d/'history.csv',d/'validation_metrics.json',d/'fusion_selection.json']
            if (d/'test_status.json').exists():
                status=read_json(d/'test_status.json')
                if status['status']=='completed':
                    frozen=read_json(Path(a.suite)/'frozen.json')
                    if status['frozen_sha256']!=object_hash(frozen) or sha256(d/'test_metrics.json')!=status['metrics_sha256'] or sha256(d/'test_predictions.npz')!=status['prediction_sha256']:
                        raise RuntimeError('Test result hash mismatch')
                    met=read_json(d/'test_metrics.json');wb.log(run,{f'test/{k}':met[k] for k in ['accuracy','macro_f1','macro_auc','min_recall']})
                    files.append(d/'test_metrics.json')
            wb.finish(run,base/m/f'seed_{s}',[x for x in files if x.exists()],f'recovered-{m}-seed{s}')
    from figure4 import analyze
    if all_complete(a.suite,p):
        for split in ('val','test'):
            if split=='test' and not all((run_dir(a.suite,m,s)/'test_status.json').exists() and
                    read_json(run_dir(a.suite,m,s)/'test_status.json')['status']=='completed' for m in p['methods'] for s in p['seeds']):continue
            directory=analyze(a.suite,split,upload=False);wb.upload_figures(upload_p,directory)

def main():
    a=parser().parse_args()
    if a.command=='publish-code':return publish_code(a)
    if a.command=='init':
        c={k:getattr(a,k) for k in ['epochs','patience','batch_size','eval_batch_size','grad_accum','workers','bootstrap_repeats']}
        if len(a.seeds)<3:raise ValueError('Use at least 3 seeds for the paper experiment matrix')
        if 'full' not in a.methods or len(a.methods)<2:raise ValueError('Full plus comparator(s) required')
        if a.bootstrap_repeats<5000:raise ValueError('Use at least 5000 replicates for the paper figure')
        initialize(a.suite,a.data_dir,a.class_dirs,a.methods,a.seeds,wb_config(a),c,a.identity_map)
        print('Frozen protocol:',Path(a.suite).resolve()/'protocol.json');return
    if a.command=='freeze':freeze(a.suite);print('All model checkpoints and validation fusion weights frozen.');return
    if a.command=='figure':
        from figure4 import analyze
        analyze(a.suite,a.split);return
    if a.command=='sync-results':return sync_results(a)
    p,_=load_protocol(a.suite,check_data=False)
    if a.command=='status':
        for m in p['methods']:
            for s in p['seeds']:
                d=run_dir(a.suite,m,s)
                state='trained' if (d/'completed.json').exists() else 'incomplete'
                if (d/'test_status.json').exists():state+='; test '+read_json(d/'test_status.json')['status']
                print(f'{m:22s} seed={s:<6} {state}')
        return
    import torch
    from engine import train_one,test_one
    from figure4 import analyze
    if a.command=='finalize':
        freeze(a.suite)
        for m in p['methods']:
            for s in p['seeds']:
                test_one(a.suite,m,s,a.device)
                if torch.cuda.is_available():torch.cuda.empty_cache()
        analyze(a.suite,'test');return
    methods=a.methods or list(p['methods']);seeds=a.seeds or p['seeds']
    if any(m not in p['methods'] for m in methods) or any(s not in p['seeds'] for s in seeds):raise ValueError('Requested run not in protocol')
    for m in methods:
        for s in seeds:
            if a.command=='train':train_one(a.suite,m,s,a.device,a.resume)
            else:test_one(a.suite,m,s,a.device)
            if torch.cuda.is_available():torch.cuda.empty_cache()
    if a.command=='train' and all_complete(a.suite,p):analyze(a.suite,'val')
    if a.command=='evaluate-test' and all((run_dir(a.suite,m,s)/'test_status.json').exists() and
            read_json(run_dir(a.suite,m,s)/'test_status.json')['status']=='completed' for m in p['methods'] for s in p['seeds']):
        analyze(a.suite,'test')

if __name__=='__main__':main()
