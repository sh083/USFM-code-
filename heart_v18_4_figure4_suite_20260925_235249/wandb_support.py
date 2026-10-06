"""W&B logging; never upload images, patient IDs, predictions or data manifests."""
from pathlib import Path
from protocol import write_json, object_hash

def start(p,directory,job,name,config):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    mode=p['wandb']['mode']
    if mode=='disabled': return None
    try:
        import wandb
        return wandb.init(project=p['wandb']['project'],entity=p['wandb'].get('entity') or None,
                          group=p['wandb']['group'],job_type=job,name=name,
                          id=object_hash({'protocol':object_hash(p),'job':job,'name':name})[:24],
                          resume='allow' if mode=='online' else None,mode=mode,dir=str(directory),config=config,
                          settings=wandb.Settings(init_timeout=60))
    except Exception as exc:
        # Local training/results remain recoverable even if W&B is unavailable.
        write_json(directory/'wandb_upload_failure.json',{'stage':'init','error_type':type(exc).__name__,
                   'message':'W&B unavailable. Install/login or sync later; no successful upload claimed.'})
        print('W&B unavailable; local outputs retained. See wandb_upload_failure.json',flush=True)
        return None

def log(run,payload,step=None):
    if run is not None:
        try: run.log(payload,step=step)
        except Exception as exc: print('W&B log failed:',type(exc).__name__,flush=True)

def finish(run,directory,files=(),artifact_name=None):
    if run is None: return
    directory=Path(directory)
    try:
        import wandb
        if files:
            artifact=wandb.Artifact(artifact_name or 'figure4-summary',type='results')
            for path in files:
                path=Path(path)
                if path.name in {'manifest.json'} or path.suffix=='.npz':
                    raise ValueError('Sensitive result type not eligible for W&B upload')
                artifact.add_file(str(path),name=path.name)
            logged=run.log_artifact(artifact)
            if run.settings.mode=='online':logged.wait()
        url=run.url if run.settings.mode=='online' else None
        mode=run.settings.mode
        run.finish()
        write_json(directory/'wandb_status.json',{'url':url,'mode':mode,
                   'upload_completed':mode=='online','offline_requires_sync':mode=='offline'})
    except Exception as exc:
        write_json(directory/'wandb_upload_failure.json',{'stage':'finish','error_type':type(exc).__name__})
        try: run.finish()
        except Exception: pass

def upload_figures(p,directory):
    directory=Path(directory)
    config={'protocol_sha256':object_hash(p),'n_seeds':len(p['seeds']),
            'seed_list':p['seeds'],'aggregation':'mean of per-seed metrics, not ensemble'}
    run=start(p,directory,'figure4',directory.name,config)
    if run is None: return
    try:
        import csv,wandb
        payload={}
        for name in ('metrics.csv','summary.csv','paired_differences.csv','paired_seed_differences.csv'):
            path=directory/name
            if path.exists():
                with path.open() as f:
                    reader=csv.reader(f); cols=next(reader); rows=list(reader)
                payload[name[:-4]]=wandb.Table(columns=cols,data=rows)
        png=directory/'figure4.png'
        if png.exists(): payload['Figure4']=wandb.Image(str(png))
        log(run,payload)
        files=[x for x in directory.iterdir() if x.name in
               {'figure4.png','figure4.pdf','figure4.svg','caption.txt','metrics.csv',
                'summary.csv','paired_differences.csv','paired_seed_differences.csv','analysis.json'}]
        finish(run,directory,files,'figure4-'+directory.name)
    except Exception as exc:
        write_json(directory/'wandb_upload_failure.json',{'stage':'figure','error_type':type(exc).__name__})
        try: run.finish()
        except Exception: pass
