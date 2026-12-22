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
    old = {r:h for r,h in histories.items() if not r.endswith('_extended10')}
    new = {r:h for r,h in histories.items() if r.endswith('_extended10')}
    assert len(old)==20 and sum(h['epochs_run'] for h in old.values())==186
    assert len(new)==3 and all(1<=h['epochs_run']<=10 for h in new.values())
    for name,h in histories.items():
        folder=C.RUNS_DIR/name
        for f in [folder/'best.pt']+[folder/f'epoch_{i:02d}.pt' for i in range(1,h['epochs_run']+1)]:
            assert f.is_file() and f.stat().st_size>0, f
    qd=C.ART_DIR/'qwen'
    prompt=json.loads((qd/'prompt_selection.json').read_text())['selected_prompt']
    rows=[json.loads(s) for s in (qd/f'test_{prompt}.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    assert len(rows)==3712 and {r['i'] for r in rows}==set(range(3712))
    print(f'{len(histories)} runs, {sum(h["epochs_run"] for h in histories.values())} epoch files, 3712 Qwen indices: OK')
    from collections import Counter
    audit = json.loads((qd/'merge_audit.json').read_text())
    assert audit['total_predictions'] == audit['unique_indices'] == len(rows)
    assert audit['missing_indices'] == audit['duplicate_indices'] == 0
    assert all(isinstance(r['out'], str) and float(r['sec']) >= 0 for r in rows)
    # Legacy local records have no GPU field; their provenance is in merge_audit.
    devices = Counter(r.get('gpu') or 'RTX 2050 (legacy)' for r in rows)
    assert devices['Tesla T4'] == audit['tesla_t4_predictions']
    assert sum(devices.values()) - devices['Tesla T4'] == audit['rtx2050_predictions']
    assert all('2050' in k or k == 'Tesla T4' for k in devices)
    print('Qwen mixed-device records:', dict(devices))
    print('No new inference in preflight.')
    print('PREFLIGHT PASSED (structural checks only)')

if __name__=='__main__':
    main()
