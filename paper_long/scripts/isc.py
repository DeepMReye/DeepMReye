"""Inter-subject correlation of the *measured* gaze, per labelled dataset: each
participant's per-TR gaze against the mean of the others' at the same TR index,
over the volumes all of them share, averaged over the two axes; median per
dataset. Which datasets share a stimulus clock (FINDINGS, "Viewing priors").

    .venv/bin/python paper_long/scripts/isc.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deepmreye import metrics, probe  # noqa: E402

recs = probe.load_or_build()
out = {}
for d in sorted({r["dataset"] for r in recs}):
    gaze = [np.nanmean(r["labels"], axis=1) for r in recs if r["dataset"] == d]   # [T, 2]
    T = min(len(g) for g in gaze)
    g = np.stack([x[:T] for x in gaze])
    vals = []
    for i in range(len(g)):
        others = np.nanmean(np.delete(g, i, axis=0), axis=0)
        vals.append(np.nanmean([metrics.pearson(g[i, :, a], others[:, a]) for a in range(2)]))
    out[d] = float(np.nanmedian(vals))
    print(f"  {d:<28} {out[d]:.3f}  (T = {T})")
json.dump(out, open(ROOT / "paper_long/data/extras/isc.json", "w"), indent=1)
