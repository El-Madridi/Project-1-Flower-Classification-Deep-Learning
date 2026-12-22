"""Structural audit of completed FP1; no training or downloads."""
import json
import importlib
from pathlib import Path
import numpy as np
import torch

def main():
    for name in ('torchvision','pandas','matplotlib','sklearn','PIL','tqdm','reportlab','ipykernel'):
        importlib.import_module(name)
    print('Core imports: OK')
    assert torch.cuda.is_available(), 'CUDA unavailable'
    print('GPU:', torch.cuda.get_device_name(0))
    print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
    assert (torch.ones(2, device='cuda') + 1).cpu().tolist() == [2, 2]
    import common as C
    assert not C.DEBUG and C.PRETRAINED
    assert len(C.CLASS_NAMES) == 104
    for name, count in [('pool',12753),('test',3712)]:
        x = np.load(C.CACHE_DIR / f'{name}_X.npy', mmap_mode='r')
        y = np.load(C.CACHE_DIR / f'{name}_y.npy', mmap_mode='r')
        assert x.shape == (count,224,224,3) and x.dtype == np.uint8
        assert y.shape == (count,) and np.all((y >= 0) & (y < 104))
    split = json.loads((C.ART_DIR/'split.json').read_text())
    meta = json.loads((C.CACHE_DIR/'meta.json').read_text())
    assert split['fingerprint'] == meta['fingerprint'] and split['seed'] == 42
    tr, va = set(split['train']), set(split['val'])
    assert len(tr)==10198 and len(va)==2550 and not tr & va
    assert (tr | va) <= set(range(12753))
    assert json.loads((C.ART_DIR/'class_to_idx.json').read_text()) == C.CLASS_TO_IDX
    histories = C.all_histories()
    assert len(histories)==20 and sum(h['epochs_run'] for h in histories.values())==186
    for name,h in histories.items():
        folder=C.RUNS_DIR/name
        for f in [folder/'best.pt']+[folder/f'epoch_{i:02d}.pt' for i in range(1,h['epochs_run']+1)]:
            assert f.is_file() and f.stat().st_size>0, f
    rows=[json.loads(s) for s in (C.ART_DIR/'qwen'/'test_constrained_lines.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    assert len(rows)==3712 and {r['i'] for r in rows}==set(range(3712))
    print('20 runs, 186 epoch files, 3712 Qwen indices: OK')
    print('Qwen native inference not tested; saved-results workflow.')
    print('PREFLIGHT PASSED (structural checks only)')

if __name__=='__main__':
    main()
