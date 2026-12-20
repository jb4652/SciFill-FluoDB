from pathlib import Path
import csv
import json
import numpy as np

root = Path(__file__).resolve().parent
for path, expected in ((root, 49851), (root / 'smoke', 1800)):
    with np.load(path / 'graph/graph.npz') as graph:
        assert graph['labels'].shape == (expected, 4)
        train = graph['split'][:, None] == 0
        obs, supervised, exam = (graph[k] for k in ('obs', 'train_sup', 'eval_mask'))
        assert np.array_equal(supervised | exam, train & obs)
        assert not np.any(supervised & exam)
        assert np.isfinite(graph['labels'][obs]).all()
        print(path.name, 'rows', expected, 'split sizes',
              np.bincount(graph['split']).tolist(), 'masked counts', exam.sum(0).tolist())

smoke = root / 'smoke'

def rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))

with np.load(smoke / 'graph/fill_preds.npz') as ensemble:
    assert ensemble['Pmean'].shape == ensemble['Pstd'].shape == (1800, 4)
    assert np.isfinite(ensemble['Pmean']).all() and (ensemble['Pstd'] >= 0).all()

for task in ['abs', 'emi', 'plqy', 'e_log']:
    data = smoke / 'flame_data' / task
    for subset in ('valid', 'test'):
        assert (data / f'{subset}_base.csv').read_bytes() == (data / f'{subset}_filled.csv').read_bytes()
    train_base = rows(data / 'train_base.csv')
    full = {(r['smiles'], r['solvent']): r[task] for r in rows(data / 'train_full.csv')}
    assert all(full[(r['smiles'], r['solvent'])] == r[task] for r in train_base)
    truth = rows(data / 'test_base.csv')
    for variant in ('base', 'filled'):
        preds = rows(smoke / 'flsf-small/flame_preds' / variant / f'{task}_test.csv')
        assert [(r['smiles'], r['solvent']) for r in truth] == [(r['smiles'], r['solvent']) for r in preds]
        assert np.isfinite([float(r[task]) for r in preds]).all()
    print(task, len(truth), 'FLSF predictions per variant align with truth')
