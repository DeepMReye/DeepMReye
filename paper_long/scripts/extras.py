"""The few measurements the long report needs that no analysis stage writes.

Everything is scored by :func:`deepmreye.probe.lodo` on the shipped protocol
and the full 2,060-participant corpus basis; nothing here is a second
implementation of the number. Four outputs, all under ``--out``:

full_metrics.json   every metric the probe reports (r, r_x, r_y, calibrated R2
                    and median error, gain), per dataset and both resolutions,
                    for ours, corpus PCA and the supervised voxel ridge, under
                    leave-one-dataset-out and inside each dataset (``within``).
datasets_meta.json  per labelled dataset: participants, TR, volumes, gaze SD
                    and the lag-1 autocorrelation of the per-TR gaze trace.
traces.npz          one participant per dataset (the one nearest the dataset's
                    median r), true gaze and our leave-one-dataset-out decoding,
                    calibrated to degrees on the dataset's other participants.
patterns.npz/json   where the frozen decoder reads gaze from: its activation
                    pattern (Haufe et al. 2014: each voxel's correlation with
                    the decoded gaze) against the encoding map (each voxel's
                    correlation with the measured gaze), on the template.

    .venv/bin/python paper_long/scripts/extras.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from deepmreye import metrics, probe  # noqa: E402
from deepmreye.datasource import resolve  # noqa: E402
from deepmreye.unsupervised import corpus_mask, load_basis  # noqa: E402
from unlabeled.common import (  # noqa: E402
    Context, corpus_sizes, labelled_files, ridge_auto, slicer, voxel_block,
)

KEYS = ("r", "r_x", "r_y", "r2", "euclid_median", "gain_x", "gain_y")


def folds_of(res):
    return {d: {"n": f["n"], **{k: {m: float(f[k][m]) for m in KEYS} for k in ("subtr", "1tr")}}
            for d, f in res["folds"].items()}


def full_metrics(ctx, recs, index, out):
    n = ctx.n
    arms = {"ours": (f"lrcca_n{n}", 32, 1), "ours, no context": (f"lrcca_n{n}", 32, 0),
            "corpus PCA": (f"cpca_n{n}", 64, 1),
            "ridge on voxels (3x3x3)": ("vox3", None, 1),
            "ridge on voxels (3x3x3), no context": ("vox3", None, 0)}
    rows, kept = {}, None
    t0 = time.time()
    for name, (block, k, lags) in arms.items():
        for split in ("lodo", "within"):
            res = probe.lodo(recs, slicer(index, block, k=k, lags=lags), split=split,
                             readout=ridge_auto if block == "vox3" else None, keep_predictions=(name == "ours" and split == "lodo"))
            rows.setdefault(name, {})[split] = {"folds": folds_of(res), "summary": res["summary"]}
            if "predictions" in res:
                kept = res
            print(f"  {name:<36} {split:<7} sub-TR {res['median_subtr']:.4f}  "
                  f"mean {res['summary']['subtr']['mean_r']:.4f}  [{time.time() - t0:5.0f}s]", flush=True)
            json.dump(rows, open(out / "full_metrics.json", "w"), indent=1)
    return kept


def lag1(x):
    x = x[np.isfinite(x)]
    if len(x) < 10 or x.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def datasets_meta(ctx, recs, out):
    meta = {}
    trs = {d["dataset"]: d["tr"] for d in json.load(open(ROOT / "results/unlabeled_value/corpus_stats.json"))["labelled"]}
    for d in sorted({r["dataset"] for r in recs}):
        members = [r for r in recs if r["dataset"] == d]
        per = {"sd_x": [], "sd_y": [], "lag1_x": [], "lag1_y": [], "volumes": [], "within_tr_sd": []}
        for r in members:
            lab = r["labels"].astype(np.float64)            # [T, 10, 2]
            tr_mean = np.nanmean(lab, axis=1)
            per["volumes"].append(len(lab))
            for a, ax in enumerate("xy"):
                per[f"sd_{ax}"].append(float(np.nanstd(lab[..., a])))
                per[f"lag1_{ax}"].append(lag1(tr_mean[:, a]))
            per["within_tr_sd"].append(float(np.nanmean(np.nanstd(lab, axis=1))))
        meta[d] = {"participants": len(members), "tr": float(trs.get(d, np.nan)),
                   **{k: float(np.nanmedian(v)) for k, v in per.items()},
                   "volumes_total": int(np.sum(per["volumes"]))}
    json.dump(meta, open(out / "datasets_meta.json", "w"), indent=1)
    return meta


def traces(recs, res, out):
    """The participant nearest each dataset's median r, calibrated to degrees on
    the dataset's other participants (as the probe calibrates R2 and error)."""
    preds = res["predictions"]
    by = {}
    for q in res["participants"]:
        by.setdefault(q["dataset"], []).append(q)
    arrays, info = {}, {}
    lookup = {(r["dataset"], r["subject"]): r for r in recs}
    for d, rows in sorted(by.items()):
        med = np.median([q["subtr"]["r"] for q in rows])
        pick = min(rows, key=lambda q: abs(q["subtr"]["r"] - med))
        key = (d, pick["subject"])
        others = [(preds[(d, q["subject"])], lookup[(d, q["subject"])]["labels"]) for q in rows
                  if q["subject"] != pick["subject"]]
        op = np.concatenate([p.reshape(-1, 10, 2)[:len(lab)].reshape(-1, 2) for p, lab in others])
        ot = np.concatenate([lab[:len(p)].reshape(-1, 2) for p, lab in others])
        ok = np.isfinite(op).all(1) & np.isfinite(ot).all(1)
        gain, offset = metrics.fit_affine(op[ok], ot[ok])
        pred = preds[key].reshape(-1, 10, 2)
        lab = lookup[key]["labels"][:len(pred)]
        arrays[f"{d}/true"] = lab.astype(np.float32)
        arrays[f"{d}/pred"] = (pred[:len(lab)] * gain + offset).astype(np.float32)
        info[d] = {"subject": pick["subject"], "r": pick["subtr"]["r"], "r_x": pick["subtr"]["r_x"],
                   "r_y": pick["subtr"]["r_y"], "median_r": float(med), "gain": gain.tolist()}
    np.savez_compressed(out / "traces.npz", **arrays)
    json.dump(info, open(out / "traces.json", "w"), indent=1)


def patterns(ctx, recs, out, per_dataset=8, max_trs=800, seed=0):
    """Activation pattern of the frozen decoder against the encoding map.

    The readout is fitted on every labelled participant (``probe.fit_readout``,
    the archive decoder). For a subset of participants, each voxel's Pearson
    correlation over the run with (a) the decoded per-TR gaze and (b) the
    measured per-TR gaze, averaged over participants within a dataset and then
    over datasets. (a) is the Haufe pattern of a linear decoder up to a per-
    voxel scale, which the per-voxel z-scoring of ``eye_block`` makes uniform.
    """
    sys.path.insert(0, str(ROOT))
    from scripts.anatomical_basis import template_block

    _m, bases, _meta = load_basis(ctx.basis_dir / f"basis_n{ctx.n}.npz")
    lr = bases["lr-cca"]
    feature = probe.incumbent(32, 1)
    # The shipped cache's records carry z in the 256-dim per-orbit layout.
    shipped = probe.load_or_build()
    predict = probe.fit_readout(shipped, feature)
    mask = ctx.mask.reshape(-1)
    rng = np.random.default_rng(seed)
    acc = {"pattern": {}, "encoding": {}}
    chosen = {}
    by_ds = {}
    for ds, path in labelled_files(ctx.root):
        by_ds.setdefault(ds, []).append(path)
    for ds, paths in sorted(by_ds.items()):
        picks = [paths[i] for i in sorted(rng.permutation(len(paths))[:per_dataset])]
        chosen[ds] = [p.stem for p in picks]
        for path in picks:
            with h5py.File(path, "r") as f:
                if "labels" not in f:
                    continue
                t = f["eye_block"].shape[-1]
                t_use = min(t, max_trs, len(f["labels"]))
                block = f["eye_block"][..., :t_use]
                lab = f["labels"][:t_use]
            if t_use < probe.MIN_TRS:
                continue
            x = block.reshape(-1, t_use).T[:, mask].astype(np.float64)        # [T, 14236]
            zl = (x - lr["mean"])[:, lr["left_index"]] @ lr["left_weights"][:, :32]
            zr = (x - lr["mean"])[:, lr["right_index"]] @ lr["right_weights"][:, :32]
            rec = {"z": np.stack([zl, zr], axis=1)}
            dec = predict(feature(rec)).reshape(t_use, 10, 2).mean(1)        # [T, 2] per-TR
            true = np.nanmean(lab, axis=1)
            ok = np.isfinite(true).all(1) & np.isfinite(dec).all(1)
            xs = x[ok]
            xs = (xs - xs.mean(0)) / (xs.std(0) + 1e-9)
            for name, target in (("pattern", dec[ok]), ("encoding", true[ok])):
                tz = (target - target.mean(0)) / (target.std(0) + 1e-9)
                corr = xs.T @ tz / len(tz)                                  # [14236, 2]
                acc[name].setdefault(ds, []).append(corr)
        print(f"  patterns: {ds} ({len(acc['pattern'].get(ds, []))} participants)", flush=True)
    maps = {}
    for name in acc:
        per_ds = [np.mean(v, axis=0) for _d, v in sorted(acc[name].items())]
        maps[name] = np.mean(per_ds, axis=0)                               # [14236, 2]
        maps[f"{name}_by_dataset"] = np.stack(per_ds)                       # [9, 14236, 2]
    tmpl, _g, keep = template_block()
    summary = {"participants": chosen, "datasets": sorted(acc["pattern"]),
               "spatial_r": {ax: float(np.corrcoef(maps["pattern"][:, a], maps["encoding"][:, a])[0, 1])
                             for a, ax in enumerate("xy")},
               "spatial_r_by_dataset": {
                   d: {ax: float(np.corrcoef(maps["pattern_by_dataset"][i][:, a],
                                             maps["encoding_by_dataset"][i][:, a])[0, 1])
                       for a, ax in enumerate("xy")}
                   for i, d in enumerate(sorted(acc["pattern"]))}}
    np.savez_compressed(out / "patterns.npz", pattern=maps["pattern"].astype(np.float32),
                        encoding=maps["encoding"].astype(np.float32),
                        pattern_by_dataset=maps["pattern_by_dataset"].astype(np.float32),
                        encoding_by_dataset=maps["encoding_by_dataset"].astype(np.float32),
                        mask=ctx.mask, template=tmpl.astype(np.float32), template_keep=keep,
                        left_index=lr["left_index"], right_index=lr["right_index"])
    json.dump(summary, open(out / "patterns.json", "w"), indent=1)
    print(f"  pattern-encoding spatial r: {summary['spatial_r']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "paper_long/data/extras"))
    ap.add_argument("--basis-dir", default=str(ROOT / "results/corpus_bases"))
    ap.add_argument("--only", default="metrics,patterns")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = resolve(None, download=False, quiet=True)
    ctx = Context(root=root, mask=corpus_mask(root), basis_dir=Path(a.basis_dir),
                  sizes=corpus_sizes(a.basis_dir))
    only = a.only.split(",")
    if "metrics" in only:
        recs, index = ctx.records([ctx.n], extra=[voxel_block(ctx.mask, 3)])
        datasets_meta(ctx, recs, out)
        res = full_metrics(ctx, recs, index, out)
        traces(recs, res, out)
        del recs
    if "patterns" in only:
        patterns(ctx, None, out)


if __name__ == "__main__":
    main()
