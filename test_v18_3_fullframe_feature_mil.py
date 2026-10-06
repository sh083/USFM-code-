"""CPU regression tests; no clinical data and no pretrained downloads."""
import importlib.util
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

source = Path(__file__).with_name('train_heart_sci_level_v18_3_fullframe_feature_mil.py')
spec = importlib.util.spec_from_file_location('fullmil', source)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


class ToyEncoder(torch.nn.Module):
    feature_dim = 4

    def __init__(self, **kwargs):
        super().__init__()
        self.proj = torch.nn.Linear(3, 4)

    def forward(self, x):
        return self.proj(x.mean((-2, -1)))


m.ConvNeXtEncoder = ToyEncoder
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    data = root / 'data'
    data.mkdir()
    run = root / 'run'
    run.mkdir()
    records = {}
    for split in ('train', 'val', 'test'):
        records[split] = []
        for i in range(19):
            path = data / f'{split}_{i}.png'
            Image.new('RGB', (10, 8), (i * 10, 20, 30)).save(path)
            records[split].append(m.FrameRecord(str(path), 1, split))
    checkpoint = root / 'frame.pth'
    torch.save({'args': {'mode': 'frame', 'data_dir': str(data),
                        'architecture': 'plain', 'img_size': 448},
                'model_state_dict': {'encoder.' + k: v for k, v in ToyEncoder().state_dict().items()}},
               checkpoint)
    args = SimpleNamespace(frame_checkpoint=str(checkpoint), run_dir=str(run),
                           data_dir=str(data), architecture='plain', img_size=448,
                           feature_cache_dir=str(root / 'cache'), profile='paper_v18_2',
                           feature_batch_size=4, evaluate_test=False)
    train, val, test = m.build_loaders(records, args, 42)
    assert test is None
    assert next(iter(train))[0].shape == (1, 19, 4)
    entry = val.dataset.entries[0]
    saved = Path(entry['cache']).stat().st_mtime_ns
    m.build_loaders(records, args, 42)
    assert Path(entry['cache']).stat().st_mtime_ns == saved
    Image.new('RGB', (10, 8), (255, 0, 0)).save(records['val'][0].path)
    _, val2, _ = m.build_loaders(records, args, 42)
    assert val2.dataset.entries[0]['cache'] != entry['cache']
    model = m.AttentionMILClassifier(False, 2, 'plain')
    model.eval()
    x = torch.randn(1, 19, 4)
    for pooling in ('mean', 'attention'):
        model.pooling = pooling
        a = model(x)
        b = model(x[:, torch.randperm(19)])
        torch.testing.assert_close(a['logits'], b['logits'], atol=1e-6, rtol=1e-5)
        assert a['attention'].shape == (1, 19)
        torch.testing.assert_close(a['attention'].sum(1), torch.ones(1))
        a['logits'].sum().backward()
    checkpoint.write_bytes(b'changed')
    try:
        m.frozen_source(args, 42)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Changed checkpoint must fail')
print('PASS: all-frame bags, test lock, cache reuse/invalidation, pooling invariance/backward, source guard')
