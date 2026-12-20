"""Add the literature scores after their ensemble files are generated."""
from pathlib import Path
import json
import numpy as np
from exam_r2 import PROPS, clip_prop, rmse_mae_r2

base = Path(__file__).resolve().parent / 'smoke'
path = base / 'models/exam_r2.json'
scores = json.loads(path.read_text())
with np.load(base / 'graph/graph.npz') as graph:
    labels, exam = graph['labels'], graph['eval_mask']
for name, filename in (('AC-HEN', 'fill_preds_achen.npz'), ('GNNACRec', 'fill_preds_gnn.npz')):
    with np.load(base / 'graph' / filename) as ensemble:
        prediction = ensemble['Pmean']
    assert prediction.shape == labels.shape and np.isfinite(prediction).all()
    for index, property_name in enumerate(PROPS):
        mask = exam[:, index]
        scores[property_name][name] = rmse_mae_r2(
            clip_prop(prediction[mask, index], index), labels[mask, index])
        print(property_name, name, scores[property_name][name])
path.write_text(json.dumps(scores, indent=2, allow_nan=False) + '\n')
