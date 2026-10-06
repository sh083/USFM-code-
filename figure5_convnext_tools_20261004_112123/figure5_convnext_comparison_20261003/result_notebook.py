"""Build a portable notebook containing actual rendered results, without a kernel dependency."""
import base64,json
from pathlib import Path

def build(out):
    out=Path(out)
    cells=[{'cell_type':'markdown','metadata':{},'source':[
        '# Full versus standard ConvNeXt-B: frame-budget sensitivity\n',
        'This notebook packages real analysis output after all reproduction checks pass. ',
        'Figures are embedded as Markdown attachments; code cells are provided for reloading tables and replotting, and have not been kernel-executed by this generator.\n',
        'Three frozen seeds per model; 100 identical nested draws; 5,000 paired patient bootstrap samples. ',
        'Pointwise intervals are conditional on fitted models, observed class composition, and stored draws. No seed ensemble or test-based reselection.']}]
    for name in ['Figure5_paired_main_369','Figure5_paired_strict_16']:
        cells.append({'cell_type':'markdown','metadata':{},'source':[f'## {name}\n',f'![{name}](attachment:{name}.png)'],
            'attachments':{name+'.png':{'image/png':base64.b64encode((out/(name+'.png')).read_bytes()).decode()}}})
    for source in ["from pathlib import Path\nimport pandas as pd\nOUT = Path.cwd()  # folder containing this notebook and result CSVs\nsummary = pd.read_csv(OUT / 'main_369_summary.csv')\nsummary[summary.metric == 'macro_f1']",
                   "contrasts = pd.read_csv(OUT / 'main_369_contrasts.csv')\ncontrasts[contrasts.metric == 'macro_f1']"]:
        cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':source.splitlines(True)})
    cells.append({'cell_type':'markdown','metadata':{},'source':[(out/'Figure_caption_EN.txt').read_text()]})
    for i,cell in enumerate(cells):cell['id']=f'result-cell-{i}'
    notebook=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)
    (out/'Figure5_Full_vs_ConvNeXt.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')

if __name__=='__main__':
    import sys
    build(Path(sys.argv[1]))
