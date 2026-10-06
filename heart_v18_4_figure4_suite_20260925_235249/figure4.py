"""Patient-level, seed-matched comparisons and an auditable four-panel figure."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from model_core import patient_metrics
from protocol import (load_protocol,read_json,write_json,object_hash,sha256,
                      result_valid,run_dir,validate_frozen,all_complete)
import wandb_support as wb

def validate_predictions(a):
    ids=np.asarray(a['patient_ids']).astype(str); y=np.asarray(a['patient_y']); p=np.asarray(a['patient_prob'])
    if ids.ndim!=1 or len(set(ids))!=len(ids) or len(ids)==0:raise ValueError('Empty or repeated patient IDs')
    if y.shape!=(len(ids),) or p.shape!=(len(ids),3):raise ValueError('Invalid prediction dimensions')
    if not np.isin(y,[0,1,2]).all() or set(y)!={0,1,2}:raise ValueError('All three reference classes are required')
    if not np.isfinite(p).all() or (p<0).any() or (p>1.00001).any() or not np.allclose(p.sum(1),1,atol=2e-5):
        raise ValueError('Invalid class probabilities')
    order=np.argsort(ids)
    return ids[order],y[order].astype(int),p[order]

def align_predictions(arrays,reference=None):
    ids,y,p=validate_predictions(arrays)
    if reference is not None:
        if not np.array_equal(ids,reference[0]) or not np.array_equal(y,reference[1]):
            raise ValueError('Paired comparisons require identical patients and reference labels')
    return ids,y,p

def f1_from_counts(c):
    tp=np.diagonal(c,axis1=-2,axis2=-1)
    den=c.sum(-1)+c.sum(-2)
    return np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den!=0).mean(-1)

def paired_bootstrap(y,predictions,methods,repeats=5000,seed=3407):
    """Predictions: methods x matched seeds x patients. Resample patients, not seeds/frames.

    Sampling is stratified by true class, conditional on observed class counts.
    The same sampled patients are used for ALL models/seeds in a replicate.
    """
    if 'full' not in methods or len(methods)<2:raise ValueError('Full model and at least one comparator required')
    y=np.asarray(y,dtype=int); pred=np.asarray(predictions,dtype=int)
    if pred.ndim!=3 or pred.shape[0]!=len(methods) or pred.shape[2]!=len(y):raise ValueError('Invalid matched matrix')
    if repeats<100:raise ValueError('At least 100 bootstrap replicates required (5000 for paper)')
    if not np.isin(pred,[0,1,2]).all():raise ValueError('Invalid predicted labels')
    groups=[np.flatnonzero(y==c) for c in range(3)]
    if any(len(g)==0 for g in groups):raise ValueError('Missing reference class')
    n_m,n_s,_=pred.shape
    encoded=3*y[None,None,:]+pred
    offsets=np.arange(n_m*n_s)[:,None]*9
    def metrics(idx):
        values=encoded[:,:,idx].reshape(n_m*n_s,-1)+offsets
        counts=np.bincount(values.ravel(),minlength=n_m*n_s*9).reshape(n_m,n_s,3,3)
        return f1_from_counts(counts).mean(1)
    point=metrics(np.arange(len(y))); ref=methods.index('full')
    rng=np.random.default_rng(seed); samples=np.empty((repeats,n_m))
    for b in range(repeats):
        idx=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
        score=metrics(idx); samples[b]=score[ref]-score
    family=n_m-1; rows=[]
    for j,m in enumerate(methods):
        if m=='full':continue
        lo,hi=np.quantile(samples[:,j],[.025,.975])
        flo,fhi=np.quantile(samples[:,j],[.025/family,1-.025/family])
        rows.append(dict(reference='full',comparator=m,delta_macro_f1=point[ref]-point[j],
                         ci95_low=lo,ci95_high=hi,family95_low=flo,family95_high=fhi,
                         n_patients=len(y),n_seeds=n_s,bootstrap_repeats=repeats,family_size=family))
    return rows

def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def render(p,metrics,summary,paired,directory,split):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                         'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,
                         'axes.spines.right':False,'savefig.dpi':300})
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    colors=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00']
    labels={m:v['label'] for m,v in p['methods'].items()}
    def seed_panel(ax,order,title):
        order=[m for m in order if m in p['methods']]
        for i,m in enumerate(order):
            values=np.array([r['macro_f1'] for r in metrics if r['method']==m])*100
            sd=values.std(ddof=1) if len(values)>1 else 0
            ax.errorbar(values.mean(),i,xerr=sd,fmt='D',color='black',capsize=4,markersize=5,zorder=3)
            offsets=np.linspace(-.15,.15,len(values)) if len(values)>1 else [0]
            for j,(value,offset) in enumerate(zip(values,offsets)):
                ax.scatter(value,i+offset,s=24,color=colors[j%len(colors)],zorder=4)
        ax.set(yticks=range(len(order)),yticklabels=[labels[m] for m in order],
               xlabel='Patient macro-F1 (%)',xlim=(0,100))
        ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_title(title,loc='left',fontweight='bold')
    seed_panel(axes[0,0],['convnext_baseline','resnet50_baseline','swin_t_baseline','full'],'A  Backbone baselines')
    seed_panel(axes[0,1],['no_cbam','no_hierarchy','no_js','ce_control','full'],'B  Component ablations')
    handles=[Line2D([0],[0],marker='o',ls='',color=colors[i%len(colors)],label=f'Seed {s}') for i,s in enumerate(p['seeds'])]
    handles.append(Line2D([0],[0],marker='D',color='black',label='Mean ± seed SD'))
    axes[0,0].legend(handles=handles,loc='lower left',fontsize=8)
    order=list(p['methods']);ax=axes[1,0]
    by_m={r['method']:r for r in summary}
    matrix=np.array([[by_m[m][f'recall_{c}_mean']*100 for c in ['normal','simple','complex']] for m in order])
    im=ax.imshow(matrix,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    ax.set(xticks=[0,1,2],xticklabels=['Normal','Simple*','Complex'],yticks=range(len(order)),yticklabels=[labels[m] for m in order])
    for i in range(len(order)):
        for j in range(3):ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='white' if matrix[i,j]>65 else 'black')
    ax.set_title('C  Class recall: mean across seeds (%)',loc='left',fontweight='bold')
    fig.colorbar(im,ax=ax,shrink=.65,label='Recall (%)')
    ax=axes[1,1];ax.axvline(0,color='gray',ls='--',lw=1)
    for i,r in enumerate(paired):
        x=100*r['delta_macro_f1']
        # Draw endpoints rather than xerr: a percentile interval need not contain the point estimate.
        ax.plot([100*r['family95_low'],100*r['family95_high']],[i,i],color='#56B4E9',lw=2)
        ax.plot([100*r['ci95_low'],100*r['ci95_high']],[i,i],color='#0072B2',lw=5)
        ax.scatter(x,i,color='black',s=26,zorder=4)
    ax.set(yticks=range(len(paired)),yticklabels=[labels[r['comparator']] for r in paired],
           xlabel='Full − comparator: macro-F1 difference (percentage points)')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    ax.set_title('D  Paired patient-bootstrap differences',loc='left',fontweight='bold')
    ax.legend(handles=[Line2D([0],[0],color='#0072B2',lw=5,label='Pointwise 95% CI'),
                       Line2D([0],[0],color='#56B4E9',lw=2,label='Bonferroni family 95% CI')],fontsize=8,loc='best')
    title='Internal test' if split=='test' else 'Development validation — used for model selection'
    fig.suptitle(f'Figure 4 | {title}\n{len(p["seeds"])} matched seeds; patient-level frame-mean predictions',fontsize=14)
    if p['common'].get('smoke_test',False):
        fig.text(.5,.5,'SYNTHETIC SOFTWARE TEST — NOT RESEARCH RESULTS',ha='center',va='center',
                 rotation=25,color='red',alpha=.5,fontsize=22)
    for ext in ('pdf','png','svg'):fig.savefig(Path(directory)/f'figure4.{ext}',bbox_inches='tight')
    plt.close(fig)

def analyze(suite,split='test',upload=True):
    if split not in ('val','test'):raise ValueError('split must be val or test')
    p,manifest=load_protocol(suite,check_data=False)
    if not all_complete(suite,p):raise RuntimeError('Incomplete experiment matrix: no paper figure will be generated')
    if len(p['seeds'])<2:raise ValueError('Figure 4 requires multiple seeds (recommended: 3 or 5)')
    if 'full' not in p['methods'] or len(p['methods'])<2:raise ValueError('Full model plus comparators required')
    frozen=None
    if split=='test':
        if p['common'].get('smoke_test',False):raise RuntimeError('Smoke protocol cannot produce a final test figure')
        frozen=read_json(Path(suite)/'frozen.json');validate_frozen(suite,p,frozen)
    expected={r['patient_id']:r['label'] for r in manifest['rows'] if r['split']==split}
    reference=None;metrics=[];pred=[];hashes={}
    for name in p['methods']:
        method_preds=[]
        for seed in p['seeds']:
            result_valid(suite,p,name,seed);d=run_dir(suite,name,seed)
            path=d/('test_predictions.npz' if split=='test' else 'validation_predictions.npz')
            if split=='test':
                status=read_json(d/'test_status.json')
                if status['status']!='completed' or status['frozen_sha256']!=object_hash(frozen) or status['prediction_sha256']!=sha256(path) or status['metrics_sha256']!=sha256(d/'test_metrics.json'):
                    raise RuntimeError('Missing, changed or nonfrozen test result')
            with np.load(path,allow_pickle=False) as a:ids,y,prob=align_predictions(a,reference)
            if dict(zip(ids,y))!=expected:raise ValueError('Prediction patients/labels do not match frozen manifest')
            reference=(ids,y);method_preds.append(prob.argmax(1))
            m=patient_metrics(y,prob)
            row=dict(method=name,seed=seed,n_patients=len(y),**{k:float(m[k]) for k in
                     ['accuracy','macro_f1','macro_auc','min_recall','ece_15','brier_score']})
            row.update({f'recall_{c}':float(m['recall'][i]) for i,c in enumerate(['normal','simple','complex'])})
            metrics.append(row);hashes[f'{name}/{seed}']=sha256(path)
        pred.append(method_preds)
    summary=[]
    for name in p['methods']:
        rows=[r for r in metrics if r['method']==name];r=dict(method=name,n_seeds=len(rows))
        for k in metrics[0]:
            if k in ('method','seed','n_patients'):continue
            a=np.array([x[k] for x in rows]);r[k+'_mean']=float(a.mean());r[k+'_sd']=float(a.std(ddof=1))
        summary.append(r)
    paired=paired_bootstrap(reference[1],pred,list(p['methods']),p['common']['bootstrap_repeats'],p['common']['bootstrap_seed'])
    directory=Path(suite)/'figures'/('test' if split=='test' else 'validation');directory.mkdir(parents=True,exist_ok=True)
    write_csv(directory/'metrics.csv',metrics);write_csv(directory/'summary.csv',summary);write_csv(directory/'paired_differences.csv',paired)
    per_seed=[];lookup={(r['method'],r['seed']):r for r in metrics}
    for m in p['methods']:
        if m=='full':continue
        for s in p['seeds']:
            per_seed.append(dict(reference='full',comparator=m,seed=s,
                delta_macro_f1=lookup['full',s]['macro_f1']-lookup[m,s]['macro_f1']))
    write_csv(directory/'paired_seed_differences.csv',per_seed)
    write_json(directory/'analysis.json',dict(protocol_sha256=object_hash(p),split=split,prediction_hashes=hashes,
        n_patients=len(reference[1]),class_counts=np.bincount(reference[1],minlength=3).tolist(),
        seeds=p['seeds'],estimand=p['paired_estimand'],bootstrap=p['paired_ci'],
        replicates=p['common']['bootstrap_repeats'],bootstrap_seed=p['common']['bootstrap_seed'],
        confidence='95% percentile pointwise; Bonferroni-adjusted percentile family intervals',
        uncertainty_limit='Conditional on fixed trained seeds and observed class counts; not a population training-seed CI',
        selection_split='val',internal_test_previously_seen=p['internal_test_previously_seen_in_v18_4']))
    caption=(f'Figure 4. Baselines and ablations on {"the internal test set" if split=="test" else "development validation (used for model selection)"}. '
        f'All methods use identical patients and {len(p["seeds"])} matched training seeds {p["seeds"]}. '
        'Frames are aggregated by arithmetic mean of class probabilities within each patient. '
        'A–B: each colored point is one independently trained seed; black diamonds and bars show mean ± sample SD across seeds, not confidence intervals. '
        'C: per-class recall averaged across seeds. Simple* denotes the study-defined simple finding group; the reference is prenatal expert diagnosis. '
        'D: full-model minus comparator macro-F1, averaged over matched seeds; intervals use the same class-stratified patient resample for every method and seed. '
        f'There are {p["common"]["bootstrap_repeats"]} bootstrap replicates. Dark intervals are pointwise 95%; light intervals use Bonferroni correction over all displayed comparisons. '
        'These intervals condition on the fixed trained seeds and observed class counts; seeds are not pooled as independent patients. No best-seed selection or seed ensemble is used. '
        'Without hierarchy removes both auxiliary supervision/fusion and the dependent JS term. CE control keeps class weights and label smoothing and changes focal gamma from 1 to 0. '
        'Baselines are torchvision ImageNet-1K backbones with their standard linear classifier under a common fine-tuning protocol; they are not separately hyperparameter-optimized. '
        'All checkpoints and fusion weights are selected on validation and frozen before this suite’s test inference. The internal test set had already been inspected during earlier v18.4 work; independent external validation is still needed.\n')
    if p['common'].get('smoke_test',False):caption='SYNTHETIC SOFTWARE TEST ONLY. NOT RESEARCH RESULTS.\n'+caption
    (directory/'caption.txt').write_text(caption)
    render(p,metrics,summary,paired,directory,split)
    if upload:wb.upload_figures(p,directory)
    print('Figure and statistics:',directory,flush=True)
    return directory
