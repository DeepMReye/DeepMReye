"""The report's numeric tables, written as LaTeX fragments from the JSON snapshot,
so no number in a table is transcribed by hand. Also ``stats.json``: the
paired comparisons quoted in the text.

    .venv/bin/python paper_long/scripts/tables.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper_long" / "scripts"))
from figures import (  # noqa: E402
    ALL8, DATASETS, FULL, SCHEME_LABEL, SCHEMES, load, paired_boot, per_dataset_median, uv,
)

OUT = ROOT / "paper_long" / "tables"
NAME = {"dsL01_guided_fixations": "dsL01", "dsL02_pursuit": "dsL02", "dsL03_pursuit": "dsL03",
        "dsL04_pursuit": "dsL04", "dsL05_free_viewing": "dsL05", "dsL06_sequences": "dsL06",
        "dsL07_deepmreye_calib": "dsL07", "dsL08_studyforrest_movie": "dsL08",
        "dsL11_backtothefuture": "dsL11"}
PARADIGM = {"dsL01_guided_fixations": ("guided fixation", "target sequence", "DeepMReye 1.0, set 1"),
            "dsL02_pursuit": ("smooth pursuit", "as released", "DeepMReye 1.0, set 2"),
            "dsL03_pursuit": ("smooth pursuit", "as released", "DeepMReye 1.0, set 3"),
            "dsL04_pursuit": ("smooth pursuit", "as released", "DeepMReye 1.0, set 4"),
            "dsL05_free_viewing": ("free viewing / search", "as released", "DeepMReye 1.0, set 5"),
            "dsL06_sequences": ("fixation, nine EPI sequences", "as released", "DeepMReye 1.0, set 6"),
            "dsL07_deepmreye_calib": ("calibration task", "eye tracker", "OpenNeuro ds006833"),
            "dsL08_studyforrest_movie": ("feature film, 7T", "eye tracker", "OpenNeuro ds000113"),
            "dsL11_backtothefuture": ("feature film", "eye tracker", "OpenNeuro ds006642")}


def f3(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.3f}"


def f2(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.2f}"


def write(name, body):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(body)
    print(f"[+] tables/{name}.tex")


def t_datasets():
    meta, fm = load("extras", "datasets_meta.json"), load("extras", "full_metrics.json")
    isc = load("extras", "isc.json")
    rows = []
    for d in DATASETS:
        m, (par, lab, src) = meta[d], PARADIGM[d]
        rows.append(f"{NAME[d]} & {par} & {lab} & {src} & {m['participants']} & {m['tr']:.2f} & "
                    f"{int(m['volumes'])} & {m['sd_x']:.1f} / {m['sd_y']:.1f} & "
                    f"{m['lag1_x']:.2f} / {m['lag1_y']:.2f} & {isc[d]:.2f} \\\\")
    total_p = sum(meta[d]["participants"] for d in DATASETS)
    total_v = sum(meta[d]["volumes_total"] for d in DATASETS)
    rows.append(r"\midrule")
    rows.append(f"all & & & & {total_p} & & {total_v:,} in all & & & \\\\".replace(",", "{,}"))
    write("datasets", "\n".join(rows) + "\n")


def t_headline():
    fm = load("extras", "full_metrics.json")["ours"]["lodo"]
    rows = []
    for d in DATASETS:
        f = fm["folds"][d]
        cells = []
        for res in ("subtr", "1tr"):
            g = f[res]
            cells += [f3(g["r"]), f3(g["r_x"]), f3(g["r_y"]), f2(g["r2"]), f2(g["euclid_median"])]
        rows.append(f"{NAME[d]} & {f['n']} & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    for stat, fn in (("median", np.median), ("mean", np.mean)):
        cells = []
        for res in ("subtr", "1tr"):
            for k, fmt in (("r", f3), ("r_x", f3), ("r_y", f3), ("r2", f2), ("euclid_median", f2)):
                cells.append(fmt(float(fn([fm["folds"][d][res][k] for d in DATASETS]))))
        rows.append(f"{stat} & 337 & " + " & ".join(cells) + r" \\")
    write("headline", "\n".join(rows) + "\n")


def t_arms():
    """Every arm on all nine datasets: sub-TR median, mean; 1-TR median, mean."""
    grid = uv("readout_grid.json")
    g = {(r["base"], r["readout"]): r for r in grid}
    fpca = {r["arm"]: r for r in uv("foldpca_full.json")}
    sc = uv("corpus_scaling.json")
    tune = uv("tuning.json")
    best_cpca = max((r for r in tune if r["arm"] == "corpus-pca"), key=lambda r: r["subtr"])
    rows = [
        ("\\textbf{ours}: cross-orbit basis, $k=32$, $\\pm$1 TR", g[(f"lr-cca:32 @ N={FULL}", "ridge, +-1 TR")],
         "corpus", "ridge"),
        ("ours, no temporal context", g[(f"lr-cca:32 @ N={FULL}", "ridge, no context")], "corpus", "ridge"),
        ("corpus PCA, $k=64$, $\\pm$1 TR", g[(f"corpus PCA:64 @ N={FULL}", "ridge, +-1 TR")], "corpus", "ridge"),
        (f"corpus PCA, best of {len([r for r in tune if r['arm'] == 'corpus-pca'])} settings "
         f"($k={best_cpca['k']}$, $\\pm${best_cpca['lags']} TR)", best_cpca, "corpus", "ridge"),
        ("PCA of the labelled scans, $k=64$, $\\pm$1 TR", fpca["fold-pca:64+lags1"], "labelled scans", "ridge"),
        ("ridge on voxels, 2$\\times$2$\\times$2, $\\pm$1 TR", g[("voxels 2x2x2", "ridge, +-1 TR")], "--", "ridge"),
        ("ridge on voxels, 3$\\times$3$\\times$3, $\\pm$1 TR", g[("voxels 3x3x3", "ridge, +-1 TR")], "--", "ridge"),
        ("ridge on voxels, 2$\\times$2$\\times$2, no context", g[("voxels 2x2x2", "ridge, no context")], "--",
         "ridge"),
        ("ridge on voxels, 3$\\times$3$\\times$3, no context", g[("voxels 3x3x3", "ridge, no context")], "--",
         "ridge"),
        ("PLS-64 on voxels, then ridge", g[("voxels 3x3x3", "PLS-64 then ridge, +-1 TR")], "--", "PLS + ridge"),
        ("MLP on voxels", g[("voxels 3x3x3", "MLP, +-1 TR")], "--", "MLP"),
        ("stride-4 voxels (233), $\\pm$1 TR", sc["raw+lags1"], "--", "ridge"),
    ]
    out = []
    for i, (label, r, unl, ro) in enumerate(rows):
        if i in (5,):
            out.append(r"\midrule")
        out.append(f"{label} & {unl} & {f3(r['subtr'])} & {f3(r['subtr_mean'])} & {f3(r['1tr'])} & "
                   f"{f3(r['1tr_mean'])} \\\\")
    write("arms", "\n".join(out) + "\n")


def t_grid():
    grid = uv("readout_grid.json")
    bases = [f"lr-cca:32 @ N={FULL}", f"corpus PCA:64 @ N={FULL}", "voxels 3x3x3", "voxels 2x2x2"]
    readouts = ["ridge, +-1 TR", "ridge, no context", "ridge, +-2 TR", "least squares, +-1 TR",
                "PLS-64 then ridge, +-1 TR", "MLP, +-1 TR"]
    label = {"ridge, +-1 TR": "ridge, $\\pm$1 TR (protocol)", "ridge, no context": "ridge, no context",
             "ridge, +-2 TR": "ridge, $\\pm$2 TR", "least squares, +-1 TR": "least squares, $\\pm$1 TR",
             "PLS-64 then ridge, +-1 TR": "PLS-64 then ridge", "MLP, +-1 TR": "MLP (256, 256)"}
    g = {(r["base"], r["readout"]): r for r in grid}
    out = []
    for ro in readouts:
        cells = []
        for b in bases:
            r = g.get((b, ro))
            cells.append("--" if r is None else f"{f3(r['subtr'])} ({f3(r['subtr_mean'])}) / {f3(r['1tr'])}")
        out.append(f"{label[ro]} & " + " & ".join(cells) + r" \\")
    write("readout_grid", "\n".join(out) + "\n")


def t_schemes(stats):
    rows = uv("scheme_participants.json")
    arms = [f"lr-cca:32+lags1@{FULL}", f"corpus-pca:64+lags1@{FULL}", "labeled-pca:64+lags1", "voxels:2+lags1",
            "voxels:3+lags1"]
    out = []
    stats["schemes"] = {}
    for s in SCHEMES:
        cells = []
        for a in arms:
            med = per_dataset_median(rows, a, s)
            cells.append(f"{f3(float(np.median(list(med.values()))))} / {f3(float(np.mean(list(med.values()))))}")
        sups = ["voxels:2+lags1", "voxels:3+lags1"]
        best = max(sups, key=lambda a: np.mean(list(per_dataset_median(rows, a, s).values())))
        pt, lo, hi, wins, n = paired_boot(rows, arms[0], best, s)
        stats["schemes"][s] = {"best_supervised": best, "delta_mean": pt, "ci": [lo, hi], "datasets_better": wins}
        out.append(f"{SCHEME_LABEL[s]} & " + " & ".join(cells) +
                   f" & {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] & {wins}/{n} \\\\")
    write("schemes", "\n".join(out) + "\n")


def t_dme1():
    rows = {r["arm"]: r for r in uv("dme1_table.json")}
    held = ["dsL07_deepmreye_calib", "dsL08_studyforrest_movie", "dsL11_backtothefuture"]
    arms = [("DeepMReye 1.0 [six datasets]", "DeepMReye 1.0"), ("ridge on voxels, $\\pm$1 TR", "ridge on voxels, +-1 TR"),
            ("ridge on voxels, no context", "ridge on voxels, no context"),
            ("PLS-64 on voxels", "PLS-64 on voxels, +-1 TR"), ("MLP on voxels", "MLP on voxels, +-1 TR"),
            ("\\textbf{ours}", "ours: frozen bilateral basis")]
    out = []
    for label, key in arms:
        f = rows[key]["folds"]
        per = [f3(f[d]["subtr"]["r"]) for d in held]
        mean = {m: float(np.mean([f[d]["subtr"][m] for d in held])) for m in ("r", "r_x", "r_y", "r2", "euclid_median")}
        tr1 = float(np.mean([f[d]["1tr"]["r"] for d in held]))
        out.append(f"{label} & " + " & ".join(per) + f" & {f3(mean['r'])} & {f3(mean['r_x'])} & {f3(mean['r_y'])} & "
                   f"{f2(mean['r2'])} & {f2(mean['euclid_median'])} & {f3(tr1)} \\\\")
    write("dme1", "\n".join(out) + "\n")


def t_scaling():
    draws, tr = uv("scaling_draws.json"), uv("corpus_transfer.json")
    sizes = sorted({int(n) for s in draws.values() for n in s})
    seeds = sorted(draws, key=int)
    out = []
    for arm, label in (("lr-cca:32+lags1", "ours"), ("corpus-pca:64+lags1", "corpus PCA")):
        for key, kl in (("subtr_mean", "sub-TR, mean"), ("subtr", "sub-TR, median"), ("1tr_mean", "1-TR, mean"),
                        ("1tr", "1-TR, median")):
            cells = []
            for n in sizes:
                v = np.array([draws[s][str(n)][arm][key] for s in seeds])
                lo, hi = np.percentile(v, [2.5, 97.5])
                cells.append(f"{f3(v.mean())} {{\\scriptsize[{f3(lo)}, {f3(hi)}]}}")
            cells.append(f"\\textbf{{{f3(tr[f'{arm}@{FULL}']['lodo'][key])}}}")
            out.append(f"{label}, {kl} & " + " & ".join(cells) + r" \\")
        out.append(r"\midrule")
    write("scaling", "\n".join(out[:-1]) + "\n")


def t_labelled(stats):
    ours, vox, sup = uv("label_datasets.json"), uv("label_datasets_voxels.json"), uv("label_datasets_supervised.json")
    ms = [1, 2, 4, 6, 8]

    def mean_of(rows, arm, m):
        v = [r["subtr_mean"] for r in rows if r["arm"] == arm and r["datasets"] == m]
        return (float(np.mean(v)), len(v)) if v else (np.nan, 0)

    def paired(arm, m):
        a = {r["seed"]: r["subtr_mean"] for r in vox if r["arm"] == arm and r["datasets"] == m}
        b = {r["seed"]: r["subtr_mean"] for r in vox if r["arm"] == "voxels:3+lags1" and r["datasets"] == m}
        shared = sorted(set(a) & set(b))
        return float(np.mean([a[k] - b[k] for k in shared])) if shared else np.nan

    arms = [("ours", ours, f"lr-cca:32+lags1@{FULL}"), ("corpus PCA", ours, f"corpus-pca:64+lags1@{FULL}"),
            ("PCA of labelled scans", sup, "fold-pca:64+lags1"), ("ridge on voxels (3$\\times$3$\\times$3, $\\pm$1)", vox,
                                                                  "voxels:3+lags1")]
    out = []
    for label, rows, arm in arms:
        cells = []
        for m in ms:
            v, n = mean_of(rows, arm, m)
            cells.append(f"{f3(v)} {{\\scriptsize({n})}}")
        out.append(f"{label} & " + " & ".join(cells) + r" \\")
    out.append(r"\midrule")
    for label, arm in (("PLS-64, paired $\\Delta$", "voxels:3 pls:64+lags1"), ("MLP, paired $\\Delta$", "voxels:3 mlp+lags1"),
                       ("ridge 3$^3$, no context, paired $\\Delta$", "voxels:3+lags0"),
                       ("ridge 2$^3$, no context, paired $\\Delta$", "voxels:2+lags0")):
        out.append(f"{label} & " + " & ".join(f"{paired(arm, m):+.3f}" for m in ms) + r" \\")
    # ours minus ridge, every draw
    stats["labelled_lead"] = {}
    cells = []
    for m in ms:
        a = {r["seed"]: r["subtr_mean"] for r in ours if r["arm"] == f"lr-cca:32+lags1@{FULL}" and r["datasets"] == m}
        b = {r["seed"]: r["subtr_mean"] for r in vox if r["arm"] == "voxels:3+lags1" and r["datasets"] == m}
        d = np.array([a[k] - b[k] for k in sorted(set(a) & set(b))])
        stats["labelled_lead"][m] = {"mean": float(d.mean()), "min": float(d.min()), "max": float(d.max()),
                                     "n": int(len(d))}
        cells.append(f"{d.mean():+.3f} {{\\scriptsize[{d.min():+.2f}, {d.max():+.2f}]}}" if len(d) > 1
                     else f"{d.mean():+.3f}")
    out.append(r"\midrule")
    out.append("ours $-$ ridge, mean [range of draws] & " + " & ".join(cells) + r" \\")
    write("labelled", "\n".join(out) + "\n")


def t_spread():
    rows = uv("label_spread.json")
    out = []
    for arm, label in ((f"lr-cca:32+lags1@{FULL}", "ours"), ("voxels:3+lags1", "ridge on voxels")):
        for T in (8, 16, 32):
            cells = []
            for m in (1, 2, 4, 8):
                v = [r["subtr_mean"] for r in rows if r["arm"] == arm and r["total"] == T and r["datasets"] == m]
                vol = [r["training_volumes"] for r in rows if r["arm"] == arm and r["total"] == T and r["datasets"] == m]
                cells.append(f"{f3(np.mean(v))} {{\\scriptsize({np.mean(vol) / 1000:.0f}k)}}")
            out.append(f"{label}, $T={T}$ & " + " & ".join(cells) + r" \\")
        out.append(r"\midrule")
    write("spread", "\n".join(out[:-1]) + "\n")


def t_fewshot():
    few, fs = uv("fewshot.json"), uv("fewshot_supervised.json")
    ks = [0, 1, 2, 4, 8, 16, None]
    arms = [("ours, a new readout on the $K$", few, f"lr-cca:32+lags1@{FULL}"),
            ("ours, frozen output refitted on the $K$", few, f"frozen+calib|lr-cca:32+lags1@{FULL}"),
            ("corpus PCA", few, f"corpus-pca:64+lags1@{FULL}"),
            ("PCA of the study's own scans, $k=32$", few, "own-pca:32+lags1"),
            ("PCA of the $K$ participants' scans, $k=64$", fs, "labeled-pca:64+lags1"),
            ("PCA of the other datasets' scans", fs, "fold-pca:64+lags1"),
            ("ridge on every voxel (2$\\times$2$\\times$2)", fs, "voxels+lags1"),
            ("stride-4 voxels", few, "raw+lags1")]
    out = []
    for label, rows, arm in arms:
        cells = []
        for k in ks:
            v = [r for r in rows if r["arm"] == arm and r["shots"] == k]
            cells.append("--" if not v else f"{f3(np.mean([r['subtr'] for r in v]))} / {f3(np.mean([r['subtr_mean'] for r in v]))}")
        out.append(f"{label} & " + " & ".join(cells) + r" \\")
    write("fewshot", "\n".join(out) + "\n")


def t_confidence():
    c = uv("confidence.json")["participant_summary"]
    label = {"agreement": "\\textbf{orbit agreement}", "decoded sd": "s.d.\\ of the decoded gaze",
             "random-basis agreement": "agreement through a random basis",
             "canonical agreement": "agreement of the raw canonical variates", "volumes": "run length",
             "oracle": "oracle (true $r$)"}
    out = []
    for k in ("agreement", "decoded sd", "random-basis agreement", "canonical agreement", "volumes", "oracle"):
        v = c[k]
        keep = [v.get(f"keep{p}") for p in (80, 50)]
        cells = [f2(v["spearman"]), f2(v["auroc_worst20"])] + \
            [f"{f3(x[0])} / {f3(x[1])}" if isinstance(x, list) else "--" for x in keep]
        out.append(f"{label[k]} & " + " & ".join(cells) + r" \\")
    rnd = c["random"]
    out.append("random (200 draws) & & & " + " & ".join(f"{f3(rnd[f'keep{p}'][0])} / {f3(rnd[f'keep{p}'][1])}"
                                                        for p in (80, 50)) + r" \\")
    write("confidence", "\n".join(out) + "\n")


def t_tuning():
    tune = uv("tuning.json")
    out = []
    for arm, label in (("corpus-pca", "corpus PCA"), ("lr-cca", "ours")):
        for lags in (0, 1, 2):
            rows = {r["k"]: r for r in tune if r["arm"] == arm and r["lags"] == lags and not r["whiten"]
                    and r["grid"] == "protocol"}
            ks = [16, 24, 32, 48, 64, 96, 128, 192, 256]
            out.append(f"{label}, $\\pm${lags} TR & " + " & ".join(f3(rows[k]["subtr"]) if k in rows else "--"
                                                                  for k in ks) + r" \\")
    write("tuning", "\n".join(out) + "\n")


def t_temporal():
    """Temporal stages on the lag-0 readout of each decoder: median / mean
    sub-TR, 1-TR median; paired mean difference from the decoder's own +-1 TR
    readout [95% CI], datasets up / down."""
    ts = uv("temporal_stages.json")
    A, C = ts["arms"], ts["comparisons"]
    rows = [("$\\pm$1 TR readout (protocol)", "{d}, +-1 TR readout", "{d}, shipped (+-1 TR readout)"),
            ("lag-0 readout, value repeated", "{d}, lag 0 + repeat", None),
            ("lag 0 + linear interpolation", "{d}, lag 0 + linear interpolation", None),
            ("lag 0 + cubic spline", "{d}, lag 0 + cubic spline", None),
            ("lag 0 + GP (Mat\\'ern-3/2), ML length scale", "{d}, lag 0 + GP matern32, per study", None),
            ("lag 0 + GP, length scale $\\leq$ 2\\,s", "{d}, lag 0 + GP matern32, per study, length scale <= 2 s", None),
            ("lag 0 + stage chosen on the other datasets", "{d}, lag 0 + stage chosen on the other datasets", None)]
    out = []
    for dec, label in (("ours", "\\textbf{ours}"), ("supervised 2x2x2", "ridge on voxels, $2^3$"),
                       ("supervised", "ridge on voxels, $3^3$")):
        out.append(f"\\multicolumn{{5}}{{@{{}}l}}{{{label}}} \\\\")
        for lab, tmpl, alt in rows:
            arm = (alt if (alt and dec == "ours") else tmpl).format(d=dec)
            if arm not in A:
                continue
            summ = A[arm]["summary"]
            if summ is None:            # 2x2x2 +-1 TR: the protocol's numbers, from the readout grid
                g = next(r for r in uv("readout_grid.json") if r["base"] == "voxels 2x2x2" and r["readout"] == "ridge, +-1 TR")
                summ = {"subtr": g["subtr"], "subtr_mean": g["subtr_mean"], "1tr": g["1tr"]}
            c = C[arm]["subtr"]
            delta = "--" if "+-1 TR" in arm or "shipped" in arm else \
                f"{c['delta_mean']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] & {c['up']}/{c['down']}"
            if delta == "--":
                delta = "-- & --"
            out.append(f"\\quad {lab} & {f3(summ['subtr'])} / {f3(summ['subtr_mean'])} & {f3(summ['1tr'])} & {delta} \\\\")
    write("temporal", "\n".join(out) + "\n")


def main():
    stats = {}
    t_temporal()
    t_datasets()
    t_headline()
    t_arms()
    t_grid()
    t_schemes(stats)
    t_dme1()
    t_scaling()
    t_labelled(stats)
    t_spread()
    t_fewshot()
    t_confidence()
    t_tuning()
    rows = uv("scheme_participants.json")
    for b in ("voxels:2+lags1", "voxels:3+lags1", f"corpus-pca:64+lags1@{FULL}", "labeled-pca:64+lags1"):
        pt, lo, hi, wins, n = paired_boot(rows, f"lr-cca:32+lags1@{FULL}", b, ALL8)
        stats[f"lead_all8_vs_{b}"] = {"mean": pt, "ci": [lo, hi], "datasets": f"{wins}/{n}"}
    json.dump(stats, open(OUT / "stats.json", "w"), indent=1, default=float)
    print(json.dumps(stats, indent=1, default=float))


if __name__ == "__main__":
    main()
