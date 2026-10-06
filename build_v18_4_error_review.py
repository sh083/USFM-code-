"""Build a local-only validation error gallery; never modifies dataset labels."""
import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import zipfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

NAMES = ('Normal', 'Simple', 'Complex')
STYLE = '''body{font:16px Arial,sans-serif;margin:24px;color:#222;background:#fafafa}
a{color:#126a79}table{border-collapse:collapse;width:100%;background:white}th,td{padding:10px;text-align:left;border-bottom:1px solid #ddd}
.frames{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px}figure{margin:0;padding:8px;background:#fff;border:1px solid #ddd;border-radius:4px}img{width:100%;height:260px;object-fit:contain;background:#111}figcaption{font-size:13px;overflow-wrap:anywhere}input,select{padding:8px;margin:8px 12px 16px 0}h1{font-size:24px}p{line-height:1.5}'''


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    source = args.run_dir / 'validation_predictions_seed_42.npz'
    data = np.load(source, allow_pickle=False)
    config = json.loads((args.run_dir / 'config.json').read_text())
    val_root = Path(config['data_dir']).resolve() / 'val'
    ids, y, prob = data['patient_ids'], data['patient_y'], data['patient_prob']
    assert len(set(ids)) == len(ids) and prob.shape == (len(y), 3)
    assert np.isfinite(prob).all()
    pred = prob.argmax(1)
    lookup = {str(pid): i for i, pid in enumerate(ids)}
    groups = defaultdict(list)
    for path, label, scores in zip(data['frame_paths'], data['frame_y'], data['frame_prob']):
        path = Path(str(path)).resolve()
        rel = path.relative_to(val_root)
        pid = rel.parts[1]
        assert pid in lookup and int(label) == int(y[lookup[pid]])
        assert path.is_file()
        groups[pid].append((path, scores))
    assert set(groups) == set(lookup)
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    run_report = json.loads((args.run_dir / 'development_validation_only_report.json').read_text())['42']
    expected = run_report['validation_patient_metrics']
    assert matrix.tolist() == expected['confusion_matrix']
    errors = sorted(np.flatnonzero(y != pred), key=lambda i: (int(y[i]), int(pred[i]), -float(prob[i, pred[i]])))
    patients, frame_rows, index_rows = [], [], []
    counts = Counter()
    for i in errors:
        pid = str(ids[i]); true_name = NAMES[y[i]]; pred_name = NAMES[pred[i]]
        direction = f'{true_name}_to_{pred_name}'
        counts[direction] += 1
        case = out / direction / pid
        thumbs = case / 'thumbnails'; originals = case / 'originals'
        thumbs.mkdir(parents=True); originals.mkdir()
        frames = sorted(groups[pid], key=lambda item: str(item[0]))
        patient = dict(patient_id=pid, recorded_label=true_name, model_prediction=pred_name,
                       predicted_probability=float(prob[i, pred[i]]),
                       p_normal=float(prob[i, 0]), p_simple=float(prob[i, 1]), p_complex=float(prob[i, 2]),
                       frame_count=len(frames), direction=direction,
                       reviewer='', image_quality='', required_views_present='',
                       diagnostic_frame_numbers='', diagnosis_reference_checked='',
                       label_disagreement='', review_notes='')
        patients.append(patient)
        write_csv(case / 'review.csv', [patient])
        figures = []
        for n, (path, scores) in enumerate(frames, 1):
            name = f'frame_{n:04d}'
            image_file = thumbs / f'{name}.jpg'
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert('RGB')
                image.thumbnail((480, 480))
                image.save(image_file, quality=82)
            os.symlink(str(path), originals / f'{name}{path.suffix.lower()}')
            frame_rows.append(dict(patient_id=pid, frame_number=n, source_path=str(path),
                                   thumbnail=str(image_file.relative_to(out)),
                                   p_normal=float(scores[0]), p_simple=float(scores[1]), p_complex=float(scores[2])))
            figures.append(f'<figure><a href="thumbnails/{name}.jpg"><img loading="lazy" src="thumbnails/{name}.jpg" alt="Frame {n}"></a><figcaption>#{n:04d} | N {scores[0]:.3f} · S {scores[1]:.3f} · C {scores[2]:.3f}</figcaption></figure>')
        page = f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(pid)}</title><style>{STYLE}</style>
<a href="../../index.html">病例列表</a><h1>{html.escape(pid)}</h1><p>记录标签：{true_name} | 模型预测：{pred_name} | 概率：{prob[i,pred[i]]:.3f} | {len(frames)} 帧</p>
<a href="review.csv">复核表</a><div class="frames">{''.join(figures)}</div></html>'''
        (case / 'index.html').write_text(page, encoding='utf-8')
        index_rows.append(f'<tr data-direction="{direction}"><td><a href="{direction}/{pid}/index.html">{html.escape(pid)}</a></td><td>{true_name}</td><td>{pred_name}</td><td>{prob[i,pred[i]]:.3f}</td><td>{len(frames)}</td></tr>')
    write_csv(out / 'patient_review.csv', patients)
    write_csv(out / 'frame_manifest.csv', frame_rows)
    summary = dict(split='validation', seed=42, patients=len(ids), errors=len(errors),
                   error_frames=len(frame_rows), confusion_matrix=matrix.tolist(), directions=dict(counts),
                   predictions_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   source_run=str(args.run_dir), fusion_weight=run_report['selected_fusion_weight'],
                   thumbnails_are_resized=True, originals_are_server_only_symlinks=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    options = ''.join(f'<option value="{d}">{d} ({n})</option>' for d,n in sorted(counts.items()))
    index = f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V18.4 验证集误判复核</title><style>{STYLE}</style>
<h1>V18.4 验证集误判复核</h1><p>{len(ids)} 位患者 · {len(errors)} 位误判 · {len(frame_rows)} 帧</p>
<a href="patient_review.csv">患者复核表</a> | <a href="frame_manifest.csv">图像索引</a>
<div><select id="direction"><option value="">全部方向</option>{options}</select><input id="search" aria-label="患者编号" placeholder="患者编号"></div>
<table><thead><tr><th>患者编号</th><th>记录标签</th><th>模型预测</th><th>预测概率</th><th>帧数</th></tr></thead><tbody>{''.join(index_rows)}</tbody></table>
<script>function filter(){{const d=document.getElementById('direction').value;const q=document.getElementById('search').value.toLowerCase();document.querySelectorAll('tbody tr').forEach(r=>r.hidden=(d&&r.dataset.direction!==d)||!r.textContent.toLowerCase().includes(q));}}document.getElementById('direction').addEventListener('change',filter);document.getElementById('search').addEventListener('input',filter);</script></html>'''
    (out / 'index.html').write_text(index, encoding='utf-8')
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file() and not path.is_symlink():
                z.write(path, str(path.relative_to(out)))
    print(json.dumps(summary, indent=2)); print('Archive:', archive)


if __name__ == '__main__':
    main()
