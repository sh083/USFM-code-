"""Vector and raster figures, rendered only from completed comparison tables."""
from pathlib import Path
import numpy as np
import pandas as pd

def render(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
        'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    labels=['1','2','4','8','16','all'];x=np.arange(6)
    methods=[('full','Full','#0072B2','o'),('convnext_baseline','Standard ConvNeXt-B','#D55E00','s')]
    def series(df,**filters):
        for k,v in filters.items():df=df[df[k]==v]
        return df.set_index('budget').loc[labels]
    def axis(ax):
        ax.set_xticks(x);ax.set_xticklabels(['1','2','4','8','16','All'])
        ax.set_xlabel('Maximum frames per patient');ax.grid(axis='y',alpha=.2)
    def curve(ax,t,col,marker,label):
        y=t.estimate.to_numpy()*100;lo=t.ci95_low.to_numpy()*100;hi=t.ci95_high.to_numpy()*100
        ax.plot(x,y,color=col,marker=marker,label=label)
        ax.fill_between(x,lo,hi,color=col,alpha=.12)
    def export(fig,name):
        for ext in ['png','pdf','svg']:fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)
    for cohort in ['main_369','strict_16']:
        summary=pd.read_csv(out/f'{cohort}_summary.csv',dtype={'budget':str})
        contrasts=pd.read_csv(out/f'{cohort}_contrasts.csv',dtype={'budget':str})
        fig,axs=plt.subplots(2,3,figsize=(13,8.3),layout='constrained')
        for ax,metric,title in zip(axs.flat[:4],['macro_f1','recall_normal','recall_isolated','recall_complex'],
                ['A  Macro-F1','B  Recall: Normal','C  Recall: Isolated VSD / vascular variants','D  Recall: Complex CHD']):
            for method,label,col,marker in methods:curve(ax,series(summary,method=method,metric=metric),col,marker,label)
            ax.set_title(title,loc='left',fontsize=10);ax.set_ylabel('Performance (%)');ax.set_ylim(0,101);axis(ax)
        axs[0,0].legend(fontsize=8)
        for ax,key,title in [(axs[1,1],'full_minus_baseline','E  Full minus standard ConvNeXt-B'),
                             (axs[1,2],'difference_in_frame_effect','F  Difference in frame effects')]:
            t=series(contrasts,contrast=key,metric='macro_f1')
            curve(ax,t,'#009E73','o','Paired contrast');ax.axhline(0,color='black',ls='--',lw=1)
            ax.set_title(title,loc='left',fontsize=10);ax.set_ylabel('Macro-F1 difference (percentage points)');axis(ax)
        n=int(summary.n_patients.iloc[0])
        fig.suptitle(f'Paired frame-budget comparison | {n} patients\nShading: pointwise conditional patient-bootstrap 95% CI; three seeds, 100 shared draws',fontsize=12)
        export(fig,'Figure5_paired_'+cohort)
    (out/'Figure_caption_EN.txt').write_text(
        'Paired frame-budget sensitivity of the Full and standard ConvNeXt-B models. '
        'The main analysis retains all 369 patients at every at-most-k budget; the supplement retains the same 365 patients with at least 16 frames. '
        'Both methods and all three seeds use exactly the same 100 nested frame subsets. '
        'Performance is averaged after metric calculation for each seed and draw; predictions are not ensembled across seeds. '
        'Shaded intervals are exploratory pointwise 95% class-stratified patient-bootstrap intervals conditional on the fitted models, class counts, and fixed frame draws. '
        'Panel F is (Full_k − Full_all) − (Baseline_k − Baseline_all); a positive value denotes less loss relative to its own all-frame reference and does not establish higher absolute performance. '
        'No equivalence, superiority across all budgets, or minimum clinical acquisition requirement is inferred.\n')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);render(p.parse_args().out)
