#!/usr/bin/env python3
"""Paired frame-budget comparison; no training, threshold search or seed selection."""
import argparse, datetime, json, shutil, sys
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from comparison_core import (SEEDS, WEIGHTS, BUDGETS, METRICS, require, sha, oh,
    read, arrays, load_verified, nested_predictions, point_metrics,
    resample_weights, paired_bootstrap)

HERE = Path(__file__).resolve().parent
METHODS = ['full', 'convnext_baseline']

def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')

def contrast_summary(point, boot, budget_labels=BUDGETS):
    """Point [model,budget,metric]; bootstrap [model,replicate,budget,metric]."""
    difference = point[0] - point[1]
    paired = boot[0] - boot[1]
    interaction = difference - difference[-1:]
    paired_interaction = paired - paired[:, -1:, :]
    rows=[]
    for name, est, draws in [('full_minus_baseline', difference, paired),
                             ('difference_in_frame_effect', interaction, paired_interaction)]:
        lo, hi=np.quantile(draws,[.025,.975],axis=0)
        for b,budget in enumerate(budget_labels):
            for m,metric in enumerate(METRICS):
                rows.append(dict(contrast=name,budget=str(budget),metric=metric,
                    estimate=est[b,m],ci95_low=lo[b,m],ci95_high=hi[b,m]))
    return pd.DataFrame(rows)

def prepare_references(suite, destination):
    reference=read(HERE/'figure4_reference.json')
    for method in METHODS:
        d=destination/method;d.mkdir(parents=True)
        write(d/'analysis.json',reference)
        for seed in SEEDS:
            src=suite/'runs'/method/f'seed_{seed}'/'test_predictions.npz'
            require(sha(src)==reference['prediction_hashes'][f'{method}/{seed}'],
                    'Frozen Figure4 patient predictions changed: '+method)
            shutil.copy2(src,d/f'seed_{seed}.npz')

def run(full_cache, baseline_cache, suite, out):
    out=Path(out).resolve()
    for forbidden in [HERE,full_cache,baseline_cache,suite]:
        require(not out.is_relative_to(Path(forbidden).resolve()),'Use a separate output directory')
    require(not out.exists(),'Analysis output already exists; choose a new directory')
    expected=read(HERE/'comparison_reference.json')
    require(sha(HERE/'fixed_frame_selections_private.npz')==expected['selection_sha256'],
            'Stored original frame draws changed')
    require(sha(full_cache/'READY_FOR_FRAME_SENSITIVITY.json')==expected['full_gate_sha256'],
            'Not the original Full cache gate')
    out.mkdir(parents=True)
    write(out/'status.json',dict(status='running',completed=False))
    prepare_references(suite,out/'original_predictions_private')
    values=[load_verified(full_cache,out/'original_predictions_private'/'full'),
            load_verified(baseline_cache,out/'original_predictions_private'/'convnext_baseline',
                          method='convnext_baseline',fusion_weights=np.zeros(3,dtype=np.float32))]
    full,baseline=values
    require(full['plan']['original_identity']['protocol_sha256']==baseline['plan']['original_identity']['protocol_sha256'],
            'Models originate from different protocols')
    for key in ['pids','y','frame_ids']:
        require(np.array_equal(full[key],baseline[key]),'Cross-model alignment failed: '+key)
    fixed=arrays(HERE/'fixed_frame_selections_private.npz')
    require(np.array_equal(fixed['frame_ids'],full['frame_ids']) and
            np.array_equal(fixed['patient_ids'],full['pids']),'Original selection IDs differ')
    config=dict(created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        stage='Post-hoc model comparison fixed before executing baseline frame-budget outcomes',
        methods=METHODS,seeds=SEEDS,budgets=BUDGETS,repeats=100,bootstrap_repeats=5000,
        sampling_seed=5102026,bootstrap_seed=3407,n_patients=369,class_counts=[132,111,126],
        selection_sha256=sha(HERE/'fixed_frame_selections_private.npz'),
        input_gate_hashes=[sha(c/'READY_FOR_FRAME_SENSITIVITY.json') for c in [full_cache,baseline_cache]],
        code_hashes={n:sha(HERE/n) for n in ['run_comparison.py','comparison_core.py','baseline_export.py','plot_comparison.py','result_notebook.py','comparison_reference.json','figure4_reference.json']},
        estimand='Mean separately calculated seed/draw metrics, not seed ensembling',
        confidence='5000 identical class-stratified patient draws across methods/seeds/budgets/frame draws; pointwise exploratory percentile intervals',
        conditional_on='Fitted models, observed class counts, fixed 100 frame subsets',
        interaction='(Full_k-Full_all)-(Baseline_k-Baseline_all); positive means less loss relative to its own all-frame reference, not necessarily better absolute performance',
        multiplicity='No adjusted claims, no p-value search, no equivalence claims; report all budgets',
        main='Same 369 patients at every at-most-k budget',supplement='Same fixed >=16-frame patients at every budget')
    write(out/'analysis_plan.json',config);write(out/'analysis_plan_seal.json',dict(sha256=oh(config)))
    predictions=[];probabilities=[];counts=np.array([len(g) for g in full['groups']])
    for index,v in enumerate(values):
        prob,selection=nested_predictions(v['direct'],v['hier'],v['full'],v['groups'],
            fusion_weights=WEIGHTS if index==0 else np.zeros(3,dtype=np.float32))
        require(np.array_equal(selection,fixed['global_frame_indices']),
                'Not exactly the original Figure5 nested draws')
        probabilities.append(prob);predictions.append(prob.argmax(-1))
    np.savez_compressed(out/'subset_predictions_private.npz',probabilities=np.stack(probabilities),
        patient_ids=full['pids'],y=full['y'],methods=np.array(METHODS),seeds=SEEDS,
        budgets=np.array([str(k) for k in BUDGETS]))
    coverage=[]
    for budget in BUDGETS:
        used=counts if budget=='all' else np.minimum(counts,budget)
        coverage.append(dict(budget=str(budget),n_patients=len(counts),n_reaching_budget=int(len(counts) if budget=='all' else (counts>=budget).sum()),
            actual_min=int(used.min()),actual_median=float(np.median(used)),actual_max=int(used.max()),total_frames=int(used.sum())))
    pd.DataFrame(coverage).to_csv(out/'frame_budget_coverage.csv',index=False)
    all_summaries=[];all_contrasts=[]
    for cohort,mask in [('main_369',np.ones(len(counts),bool)),('strict_16',counts>=16)]:
        y=full['y'][mask]
        weights=resample_weights(y,5000,3407)
        points=[];boots=[];summaries=[];rounds=[]
        for index,method in enumerate(METHODS):
            pred=predictions[index][...,mask]
            metrics,_=point_metrics(pred,y)
            with threadpool_limits(limits=4):
                boot=paired_bootstrap(pred,y,weights,progress=lambda n,total:print(f'{cohort}/{method}: bootstrap {n}/{total}',flush=True))
            point=metrics.mean((0,1));points.append(point);boots.append(boot)
            ci=np.quantile(boot,[.025,.975],axis=0)
            delta=point-point[-1:];delta_ci=np.quantile(boot-boot[:,-1:,:],[.025,.975],axis=0)
            seed_mean=metrics.mean(1);draw_mean=metrics.mean(0)
            for b,budget in enumerate(BUDGETS):
                for m,metric in enumerate(METRICS):
                    summaries.append(dict(cohort=cohort,method=method,n_patients=len(y),budget=str(budget),metric=metric,
                        estimate=point[b,m],ci95_low=ci[0,b,m],ci95_high=ci[1,b,m],seed_sd=seed_mean[:,b,m].std(ddof=1),
                        frame_draw_sd=draw_mean[:,b,m].std(ddof=1),delta_vs_all=delta[b,m],
                        delta_ci95_low=delta_ci[0,b,m],delta_ci95_high=delta_ci[1,b,m]))
            for s,seed in enumerate(SEEDS):
                for r in range(100):
                    for b,budget in enumerate(BUDGETS):
                        rounds.append(dict(method=method,seed=seed,repeat=r,budget=str(budget),**dict(zip(METRICS,metrics[s,r,b]))))
            if cohort=='main_369':
                expected_f1=np.array([expected['all_frame_macro_f1'][method][str(s)] for s in SEEDS])
                require(np.allclose(metrics[:,0,-1,0],expected_f1,atol=1e-12,rtol=0),'Original Figure4 all-frame metrics not reproduced')
                if method=='full':
                    require(np.allclose(point[:,0],expected['full_budget_macro_f1'],atol=1e-12,rtol=0),'Original Full sensitivity not reproduced')
        point=np.stack(points);boot=np.stack(boots)
        contrasts=contrast_summary(point,boot);contrasts.insert(0,'cohort',cohort)
        frame=pd.DataFrame(summaries);all_summaries.append(frame);all_contrasts.append(contrasts)
        frame.to_csv(out/f'{cohort}_summary.csv',index=False)
        contrasts.to_csv(out/f'{cohort}_contrasts.csv',index=False)
        pd.DataFrame(rounds).to_csv(out/f'{cohort}_by_seed_repeat.csv',index=False)
        np.savez_compressed(out/f'{cohort}_paired_bootstrap_private.npz',patient_ids=full['pids'][mask],
            patient_multiplicities=weights,metric_draws=boot,methods=np.array(METHODS))
    pd.concat(all_summaries).to_csv(out/'all_cohort_summary.csv',index=False)
    pd.concat(all_contrasts).to_csv(out/'all_cohort_contrasts.csv',index=False)
    from plot_comparison import render
    render(out)
    from result_notebook import build
    build(out)
    write(out/'COMPLETE.json',dict(status='passed',original_full_curve_reproduced=True,
        original_all_frame_results_reproduced=True,same_frame_draws=True,methods=METHODS,seeds=SEEDS,
        analysis_plan_sha256=oh(config),files={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    write(out/'status.json',dict(status='completed',completed=True))
    print('COMPARISON COMPLETED:',out,flush=True)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full-cache',required=True,type=Path);p.add_argument('--baseline-cache',required=True,type=Path)
    p.add_argument('--suite',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();run(a.full_cache.resolve(),a.baseline_cache.resolve(),a.suite.resolve(),a.out)
