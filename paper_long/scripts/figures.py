"""Every figure of the long report, from the JSON snapshot in ``paper_long/data``.

Nothing here scores anything: the numbers come from ``scripts/analysis_unlabeled.py``
(``data/unlabeled_value``), the closed experiments of September
(``data/lrcca_variants``, on the earlier 2,000-participant draw), the
DeepMReye 1.0 evaluation (``data/dme1``), the archive decoding
(``data/decoded``) and ``paper_long/scripts/extras.py`` (``data/extras``).
Panels shared with the COSYNE figure are imported from
``scripts/figure_unlabeled.py`` rather than redrawn.

    .venv/bin/python paper_long/scripts/figures.py            # all
    .venv/bin/python paper_long/scripts/figures.py --only 3,4
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from figure_unlabeled import (  # noqa: E402
    _mean_ci, panel_confidence, panel_labelled, panel_spread,
)
from figure_archive import panel_qa, panel_trials, panel_traces  # noqa: E402
from unlabeled.common import keep_most_confident  # noqa: E402

DATA = ROOT / "paper_long" / "data"
OUT = ROOT / "paper_long" / "figures"

C_OURS, C_OURS_LIGHT = "#0072B2", "#56B4E9"
C_SUP, C_CPCA, C_FPCA, C_CNN = "#D55E00", "#009E73", "#CC79A7", "#000000"
C_PLS, C_RAW, C_REF = "#E69F00", "#999999", "#444444"
INK, MUTED = "#1a1a1a", "#666666"
DASHED = (0, (3, 1.6))
W = 6.5            # the report's text width, inches

DATASETS = ["dsL01_guided_fixations", "dsL02_pursuit", "dsL03_pursuit", "dsL04_pursuit",
            "dsL05_free_viewing", "dsL06_sequences", "dsL07_deepmreye_calib",
            "dsL08_studyforrest_movie", "dsL11_backtothefuture"]
SHORT = {"dsL01_guided_fixations": "L01 fixation", "dsL02_pursuit": "L02 pursuit",
         "dsL03_pursuit": "L03 pursuit", "dsL04_pursuit": "L04 pursuit",
         "dsL05_free_viewing": "L05 free viewing", "dsL06_sequences": "L06 sequences",
         "dsL07_deepmreye_calib": "L07 calibration", "dsL08_studyforrest_movie": "L08 film, 7T",
         "dsL11_backtothefuture": "L11 film"}
DS_COLOUR = dict(zip(DATASETS, ["#4C72B0", "#55A868", "#8FBC8F", "#2E8B57", "#C44E52",
                                "#8172B2", "#CCB974", "#64B5CD", "#DA8BC3"]))
ALL8 = "other datasets, all eight"
FULL = 2060


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.4, "axes.labelsize": 7.6, "axes.titlesize": 8.0,
        "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.4,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": "#888888",
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
        "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def load(*parts):
    return json.load(open(DATA.joinpath(*parts)))


def uv(name):
    return load("unlabeled_value", name)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#e6e6e6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def title(ax, letter, text):
    ax.set_title(f"{letter}   {text}", loc="left", fontweight="bold", pad=4)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=170)
    plt.close(fig)
    print(f"[+] {name}")


def logx(ax, ticks, labels=None, base=10):
    ax.set_xscale("log", base=base)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels or [f"{t:,}" for t in ticks])
    ax.minorticks_off()


def per_dataset_median(rows, arm, scheme=ALL8, res="subtr"):
    out = {}
    for d in DATASETS:
        v = [r[res] for r in rows if r["scheme"] == scheme and r["arm"] == arm and r["dataset"] == d
             and np.isfinite(r[res])]
        if v:
            out[d] = float(np.median(v))
    return out


def paired_boot(rows, a, b, scheme, n_boot=2000, seed=0, res="subtr"):
    """Mean over datasets of a - b (per-dataset medians), participants resampled
    within each dataset, the same participants for both arms."""
    rng = np.random.default_rng(seed)
    by = {}
    for r in rows:
        if r["scheme"] == scheme and r["arm"] in (a, b) and np.isfinite(r[res]):
            by.setdefault(r["dataset"], {}).setdefault(r["subject"], {})[r["arm"]] = r[res]
    pairs = {d: np.array([[v[a], v[b]] for v in subs.values() if a in v and b in v]) for d, subs in by.items()}
    pairs = {d: p for d, p in pairs.items() if len(p)}

    def stat(sample):
        return np.mean([np.median(p[:, 0]) - np.median(p[:, 1]) for p in sample.values()])
    point = stat(pairs)
    boots = []
    for _ in range(n_boot):
        boots.append(stat({d: p[rng.integers(0, len(p), len(p))] for d, p in pairs.items()}))
    wins = sum(np.median(p[:, 0]) > np.median(p[:, 1]) for p in pairs.values())
    return point, np.percentile(boots, 2.5), np.percentile(boots, 97.5), wins, len(pairs)


# --------------------------------------------------------------------------- #
# Figure 1: the corpus and the basis
# --------------------------------------------------------------------------- #

def fig_basis():
    pat = np.load(DATA / "extras" / "patterns.npz")
    tmpl, keep = pat["template"], pat["template_keep"]
    mask = pat["mask"]
    stats, cs = uv("basis_stats.json"), uv("corpus_stats.json")
    fig = plt.figure(figsize=(W, 1.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.2, 1, 1, 0.85], wspace=0.55)

    ax = fig.add_subplot(gs[0])
    z = int(np.argmax(mask.sum(axis=(0, 1))))
    flat = np.zeros(mask.size, dtype=int)
    idx = np.nonzero(mask.reshape(-1))[0]
    flat[idx[pat["left_index"]]] = 1
    flat[idx[pat["right_index"]]] = 2
    side = flat.reshape(mask.shape)[:, :, z]
    img = np.where(keep[:, :, z], tmpl[:, :, z], np.nan)
    ax.imshow(img.T, origin="lower", cmap="gray", interpolation="nearest")
    for s, colour in ((1, C_OURS), (2, C_SUP)):
        ax.contour((side == s).T.astype(float), levels=[0.5], colors=[colour], linewidths=0.8)
    ax.axvline(23.5, color="white", lw=0.5, ls=":")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.25, -0.06, "orbit A", color=C_OURS, transform=ax.transAxes, va="top", ha="center", fontsize=6.4,
            fontweight="bold")
    ax.text(0.75, -0.06, "orbit B", color=C_SUP, transform=ax.transAxes, va="top", ha="center", fontsize=6.4,
            fontweight="bold")
    title(ax, "a", f"eye crop (z = {z})")

    ax = fig.add_subplot(gs[1])
    trs = np.asarray(cs["corpus"]["tr"], dtype=float)
    ax.hist(trs, bins=np.arange(0.3, 3.6, 0.1), color=C_RAW, lw=0, label=f"corpus ({len(trs):,})")
    for d in cs["labelled"]:
        ax.plot([d["tr"]], [-30], marker="^", color=C_OURS, ms=3.4, mew=0, clip_on=False)
    ax.set_xlabel("TR (s)")
    ax.set_ylabel("participants")
    ax.set_xlim(0.3, 3.6)
    ax.set_ylim(-60, None)
    ax.legend(handles=[Patch(color=C_RAW, label=f"corpus ({len(trs):,})"),
                       Line2D([], [], marker="^", color=C_OURS, ls="none", ms=3.4, mew=0, label="labelled datasets")],
              loc="upper right", frameon=False, fontsize=5.6, handlelength=1.0, labelspacing=0.2)
    title(ax, "b", "acquisitions")
    grid(ax)

    ax = fig.add_subplot(gs[2])
    sizes = [10, 100, 400, FULL]
    cmap = plt.get_cmap("Blues")
    for i, n in enumerate(sizes):
        s = np.asarray(stats["spectrum"][str(n)])
        ax.plot(np.arange(1, len(s) + 1), s, color=cmap(0.35 + 0.65 * i / (len(sizes) - 1)), lw=1.1,
                label=f"N = {n:,}")
    ax.axvline(32, color="#bbbbbb", lw=0.6, ls=":")
    ax.text(33, 0.97, "k = 32", fontsize=6.0, color=MUTED, va="top")
    ax.set_xlabel("canonical pair")
    ax.set_ylabel("canonical correlation")
    ax.set_xlim(0, 65)
    ax.set_ylim(0, 1.03)
    ax.legend(loc="lower left", frameon=False, fontsize=5.6, handlelength=1.0, labelspacing=0.1, ncol=2,
              columnspacing=0.6)
    title(ax, "c", "cross-orbit spectrum")
    grid(ax)

    ax = fig.add_subplot(gs[3])
    al = stats["alignment_to_largest"]
    ns = sorted(int(n) for n in al)
    ax.plot(ns, [al[str(n)] for n in ns], color=C_OURS, marker="o", ms=3, mew=0)
    logx(ax, [10, 100, 1000], ["10", "100", "1,000"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("participants")
    ax.set_ylabel("overlap with N = 2,060")
    title(ax, "d", "convergence")
    grid(ax)
    save(fig, "fig01_basis")


# --------------------------------------------------------------------------- #
# Figure 2: decoded gaze, one participant per dataset
# --------------------------------------------------------------------------- #

def fig_traces(seconds=60):
    tr = np.load(DATA / "extras" / "traces.npz")
    info = load("extras", "traces.json")
    meta = load("extras", "datasets_meta.json")
    fig = plt.figure(figsize=(W, 5.6))
    outer = fig.add_gridspec(3, 3, hspace=0.55, wspace=0.34)
    for i, d in enumerate(DATASETS):
        true, pred = tr[f"{d}/true"], tr[f"{d}/pred"]           # [T, 10, 2] in degrees
        t_r = meta[d]["tr"]
        n_tr = min(len(true), max(20, int(round(seconds / t_r))))
        start = max(0, (len(true) - n_tr) // 2)
        sl = slice(start, start + n_tr)
        t = (np.arange(n_tr * 10) / 10.0) * t_r
        inner = outer[i // 3, i % 3].subgridspec(2, 1, hspace=0.08)
        for a, ax_name in enumerate(("x", "y")):
            ax = fig.add_subplot(inner[a])
            y_true = true[sl, :, a].reshape(-1)
            y_pred = pred[sl, :, a].reshape(-1)
            ax.plot(t, y_true, color=INK, lw=0.8, label="measured")
            ax.plot(t, y_pred, color=C_OURS, lw=0.9, alpha=0.9, label="decoded")
            ax.set_xlim(0, t[-1])
            ax.set_ylabel(f"{ax_name} (°)", labelpad=1)
            ax.tick_params(labelsize=6.0)
            if a == 0:
                ax.set_xticklabels([])
                ax.set_title(f"{SHORT[d]}   r = {info[d]['r']:.2f}", loc="left", fontsize=7.0, pad=2,
                             fontweight="bold")
            else:
                ax.set_xlabel("time (s)", labelpad=1)
            grid(ax)
    fig.legend(handles=[Line2D([], [], color=INK, lw=0.8, label="measured"),
                        Line2D([], [], color=C_OURS, lw=0.9, label="decoded, leave-one-dataset-out")],
               loc="upper center", ncol=2, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, 0.955))
    save(fig, "fig02_traces")


# --------------------------------------------------------------------------- #
# Figure 3: every dataset
# --------------------------------------------------------------------------- #

def arm_folds():
    """Per-dataset r (sub-TR, 1-TR) of every arm compared on all nine datasets."""
    grid_rows = uv("readout_grid.json")

    def g(base, readout):
        r = next(x for x in grid_rows if x["base"] == base and x["readout"] == readout)
        return {d: (f["subtr"], f["1tr"]) for d, f in r["folds"].items()}
    fold_pca = next(x for x in uv("foldpca_full.json") if x["arm"] == "fold-pca:64+lags1")
    dme = {r["arm"]: r for r in uv("dme1_table.json")}["DeepMReye 1.0"]["folds"]
    dme6 = load("dme1", "score_1to5.json")
    arms = {
        "ours": g(f"lr-cca:32 @ N={FULL}", "ridge, +-1 TR"),
        "corpus PCA": g(f"corpus PCA:64 @ N={FULL}", "ridge, +-1 TR"),
        "PCA of labelled scans": {d: (f["subtr"], f["1tr"]) for d, f in fold_pca["folds"].items()},
        "supervised ridge (2x2x2)": g("voxels 2x2x2", "ridge, +-1 TR"),
        "supervised PLS": g("voxels 3x3x3", "PLS-64 then ridge, +-1 TR"),
        "DeepMReye 1.0 (held out)": {d: (f["subtr"]["r"], f["1tr"]["r"]) for d, f in dme.items()},
    }
    f6 = dme6["folds"].get("dsL06_sequences") if "folds" in dme6 else None
    if f6:
        arms["DeepMReye 1.0 (held out)"]["dsL06_sequences"] = (f6["subtr"], f6["1tr"])
    return arms


ARM_STYLE = {"ours": (C_OURS, "o", 4.2), "corpus PCA": (C_CPCA, "s", 3.0),
             "PCA of labelled scans": (C_FPCA, "D", 2.8), "supervised ridge (2x2x2)": (C_SUP, "o", 3.2),
             "supervised PLS": (C_PLS, "^", 3.0), "DeepMReye 1.0 (held out)": (C_CNN, "x", 3.6)}


def fig_datasets():
    arms = arm_folds()
    schemes = uv("scheme_participants.json")
    order = sorted(DATASETS, key=lambda d: arms["ours"][d][0])
    fig = plt.figure(figsize=(W, 2.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.0, 0.12, 1.05], wspace=0.12)
    for j, (res, label) in enumerate(((0, "sub-TR"), (1, "1-TR"))):
        ax = fig.add_subplot(gs[j])
        ys = np.arange(len(order))
        for name, folds in arms.items():
            colour, marker, ms = ARM_STYLE[name]
            pts = [(folds[d][res], y) for d, y in zip(order, ys) if d in folds]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="none", marker=marker, color=colour, ms=ms,
                    mew=0.9 if marker == "x" else 0, label=name, zorder=4 if name == "ours" else 3)
        ax.set_yticks(ys)
        ax.set_yticklabels([SHORT[d] for d in order] if j == 0 else [])
        ax.set_xlim(0.05, 1.0)
        ax.set_xlabel(f"gaze r, {label}")
        grid(ax, "x")
        for y in ys:
            ax.axhline(y, color="#f0f0f0", lw=0.5, zorder=0)
        title(ax, "ab"[j], f"every dataset, {label}")
        if j == 1:
            ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="none", fontsize=5.6,
                      handlelength=1.0, labelspacing=0.2, borderaxespad=0.2)
    ax = fig.add_subplot(gs[3])
    ours = {f"{r['dataset']}/{r['subject']}": r["subtr"] for r in schemes
            if r["scheme"] == ALL8 and r["arm"] == f"lr-cca:32+lags1@{FULL}"}
    sup = {f"{r['dataset']}/{r['subject']}": r["subtr"] for r in schemes
           if r["scheme"] == ALL8 and r["arm"] == "voxels:2+lags1"}
    keys = [k for k in ours if k in sup and np.isfinite(ours[k]) and np.isfinite(sup[k])]
    for d in DATASETS:
        kk = [k for k in keys if k.startswith(d + "/")]
        ax.scatter([sup[k] for k in kk], [ours[k] for k in kk], s=5, color=DS_COLOUR[d], lw=0, alpha=0.8,
                   label=SHORT[d].split(" ", 1)[0])
    ax.plot([-0.2, 1], [-0.2, 1], color="#bbbbbb", lw=0.6, zorder=0)
    above = np.mean([ours[k] > sup[k] for k in keys])
    ax.text(0.04, 0.96, f"{100 * above:.0f}% of {len(keys)} participants\nabove the diagonal",
            transform=ax.transAxes, va="top", fontsize=6.0, color=MUTED)
    ax.set_xlim(-0.2, 1)
    ax.set_ylim(-0.2, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("supervised ridge (2x2x2), sub-TR r")
    ax.set_ylabel("ours, sub-TR r")
    ax.legend(loc="lower right", frameon=False, fontsize=5.2, ncol=2, handletextpad=0.1, columnspacing=0.5,
              markerscale=1.6, labelspacing=0.15, borderaxespad=0.1)
    title(ax, "c", "every participant")
    save(fig, "fig03_datasets")


# --------------------------------------------------------------------------- #
# Figure 4: corpus size
# --------------------------------------------------------------------------- #

def draw_curves(draws, arm, key):
    sizes = sorted({int(n) for s in draws.values() for n in s}, key=int)
    seeds = sorted(draws, key=int)
    vals = np.array([[draws[s][str(n)][arm][key] for n in sizes] for s in seeds])
    return sizes, vals


def fig_scaling():
    draws, scaling = uv("scaling_draws.json"), uv("corpus_scaling.json")
    transfer = uv("corpus_transfer.json")
    grid_rows = uv("readout_grid.json")
    sup = {k: max(x[k] for x in grid_rows if x["base"].startswith("voxels") and x["readout"] == "ridge, +-1 TR")
           for k in ("subtr", "subtr_mean", "1tr", "1tr_mean")}
    sup_1tr_best = max(x["1tr"] for x in grid_rows if x["base"].startswith("voxels"))
    sup_1tr_mean_best = max(x["1tr_mean"] for x in grid_rows if x["base"].startswith("voxels"))
    fpca = next(x for x in uv("foldpca_full.json") if x["arm"] == "fold-pca:64+lags1")
    fig = plt.figure(figsize=(W, 3.9))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.36)
    panels = [("subtr_mean", "sub-TR, mean over datasets", sup["subtr_mean"], None),
              ("subtr", "sub-TR, median over datasets", sup["subtr"], None),
              ("1tr_mean", "1-TR, mean over datasets", sup["1tr_mean"], sup_1tr_mean_best)]
    for j, (key, label, sup_line, sup_best) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        for arm, colour in (("corpus-pca:64+lags1", C_CPCA), ("lr-cca:32+lags1", C_OURS)):
            sizes, vals = draw_curves(draws, arm, key)
            m = vals.mean(0)
            lo, hi = np.percentile(vals, [2.5, 97.5], axis=0)
            full = transfer[f"{arm}@{FULL}"]["lodo"][key]
            ax.fill_between(sizes, lo, hi, color=colour, alpha=0.18, lw=0)
            ax.plot(sizes + [FULL], list(m) + [full], color=colour, marker="o", ms=2.6, mew=0,
                    label="ours (lr-cca)" if arm.startswith("lr") else "corpus PCA")
        ax.axhline(sup_line, color=C_SUP, lw=1.0, label="supervised ridge, same readout")
        if sup_best is not None and sup_best > sup_line + 1e-6:
            ax.axhline(sup_best, color=C_SUP, lw=0.8, ls=DASHED, label="supervised, best readout")
        ax.axhline(fpca[key], color=C_FPCA, lw=0.9, ls=(0, (1, 1.2)), label="PCA of labelled scans")
        logx(ax, [10, 100, 1000], ["10", "100", "1,000"])
        ax.set_xlim(8, FULL * 1.35)
        ax.set_xlabel("unlabelled participants")
        if j == 0:
            ax.set_ylabel("gaze r")
            ax.legend(loc="lower right", frameon=False, fontsize=5.4, handlelength=1.4, labelspacing=0.15)
        if j == 2:
            ax.legend(handles=[Line2D([], [], color=C_SUP, lw=0.8, ls=DASHED, label="supervised, no context")],
                      loc="lower right", frameon=False, fontsize=5.4, handlelength=1.6)
        title(ax, "abc"[j], label)
        grid(ax)
    # d: per dataset, mean of draws
    ax = fig.add_subplot(gs[1, 0:2])
    sizes = sorted({int(n) for s in draws.values() for n in s})
    seeds = sorted(draws, key=int)
    ends = []
    for d in DATASETS:
        vals = np.array([[draws[s][str(n)]["lr-cca:32+lags1"]["folds"][d]["subtr"] for n in sizes] for s in seeds])
        full = scaling[f"lr-cca:32+lags1@{FULL}"]["folds"][d]["subtr"]
        ys = list(vals.mean(0)) + [full]
        ax.plot(sizes + [FULL], ys, color=DS_COLOUR[d], lw=1.0, marker="o", ms=2.0, mew=0)
        ends.append((full, d))
    placed = []
    for y, d in sorted(ends):
        y_lab = max(y, placed[-1] + 0.046) if placed else y
        placed.append(y_lab)
        ax.text(FULL * 1.15, y_lab, SHORT[d], fontsize=5.6, color=DS_COLOUR[d], va="center")
    logx(ax, [10, 100, 400, 800, FULL], ["10", "100", "400", "800", "2,060"])
    ax.set_xlim(8, FULL * 3.2)
    ax.set_xlabel("unlabelled participants")
    ax.set_ylabel("gaze r, sub-TR (mean of 20 draws)")
    title(ax, "d", "every dataset improves")
    grid(ax)
    # e: participants against TRs at a fixed row count (2,000 draw)
    ax = fig.add_subplot(gs[1, 2])
    tro, more = load("lrcca_variants", "tradeoff.json"), load("lrcca_variants", "more_trs.json")
    rows = sorted(tro.values(), key=lambda r: r["n_subjects"])
    ax.plot([r["n_subjects"] for r in rows], [r["subtr"] for r in rows], color=C_OURS, marker="o", ms=3, mew=0,
            label="96,000 volumes, split")
    ax.plot([2000], [more["2000 participants x 384 TRs"]["subtr"]], marker="^", color=C_OURS_LIGHT, ms=4, mew=0,
            ls="none", label="2,000 x 384 volumes")
    logx(ax, [125, 250, 500, 1000, 2000], ["125", "250", "500", "1k", "2k"])
    ax.set_xlabel("participants, 96k volumes")
    ax.set_ylabel("gaze r, sub-TR median")
    ax.legend(loc="lower right", frameon=False, fontsize=5.4, handlelength=1.2, labelspacing=0.15)
    title(ax, "e", "participants or volumes")
    grid(ax)
    save(fig, "fig04_scaling")


# --------------------------------------------------------------------------- #
# Figure 5: labelled data
# --------------------------------------------------------------------------- #

def mean_by(rows, arm, xkey, key="subtr_mean"):
    xs = sorted({r[xkey] for r in rows if r["arm"] == arm and r[xkey] is not None})
    return xs, [float(np.mean([r[key] for r in rows if r["arm"] == arm and r[xkey] == x])) for x in xs], \
        next((r[key] for r in rows if r["arm"] == arm and r[xkey] is None), None)


def fig_labelled():
    fig = plt.figure(figsize=(W, 4.0))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    panel_labelled(ax, uv("label_datasets.json"), uv("label_datasets_voxels.json"))
    ds_rows = uv("label_datasets.json")
    for arm, rows, colour, label in ((f"corpus-pca:64+lags1@{FULL}", ds_rows, C_CPCA, "corpus PCA"),
                                     ("fold-pca:64+lags1", uv("label_datasets_supervised.json"), C_FPCA,
                                      "PCA of labelled scans")):
        ms = sorted({r["datasets"] for r in rows if r["arm"] == arm})
        ys = [np.mean([r["subtr_mean"] for r in rows if r["arm"] == arm and r["datasets"] == m]) for m in ms]
        ax.plot(ms, ys, color=colour, lw=1.0, marker="s", ms=2.4, mew=0, ls=DASHED, zorder=3, label=label)
    ax.set_title("a   labelled datasets", loc="left", fontweight="bold", pad=4)
    ax.set_ylabel("gaze r, mean over datasets")
    handles = [Line2D([], [], color=C_OURS, marker="o", ms=3, mew=0, label="ours"),
               Line2D([], [], color=C_SUP, marker="o", ms=3, mew=0, label="supervised ridge"),
               Line2D([], [], color=C_RAW, lw=0.8, marker="o", ms=1.8, mew=0, label="other supervised"),
               Line2D([], [], color=C_CPCA, ls=DASHED, marker="s", ms=2.4, mew=0, label="corpus PCA"),
               Line2D([], [], color=C_FPCA, ls=DASHED, marker="s", ms=2.4, mew=0, label="PCA of labelled scans")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=5.4, handlelength=1.6,
              labelspacing=0.15)
    ax.set_ylim(0.40, 0.76)

    ax = fig.add_subplot(gs[0, 1])
    panel_spread(ax, uv("label_spread.json"))
    ax.set_ylabel("gaze r, mean over datasets")
    ax.set_title("b   datasets or participants", loc="left", fontweight="bold", pad=4)

    ax = fig.add_subplot(gs[1, 0])
    budget, fbud = uv("label_budget.json"), uv("foldpca_budget.json")
    ticks = [1, 2, 4, 8, 16, 32, 64]
    for arm, rows, colour, ls, label in (
            (f"lr-cca:32+lags1@{FULL}", budget, C_OURS, "-", "ours, N = 2,060"),
            ("lr-cca:32+lags1@10", budget, C_OURS_LIGHT, "-", "ours, N = 10"),
            ("fold-pca:64+lags1", fbud, C_FPCA, DASHED, "PCA of labelled scans"),
            ("raw", budget, C_RAW, "-", "stride-4 voxels (233)")):
        xs, ys, full = mean_by(rows, arm, "budget")
        ax.plot(xs + [64], ys + [full], color=colour, ls=ls, marker="o", ms=2.4, mew=0, label=label)
    logx(ax, ticks, ["1", "2", "4", "8", "16", "32", "all"], base=2)
    ax.set_xlabel("labelled participants per training dataset")
    ax.set_ylabel("gaze r, mean over datasets")
    ax.legend(loc="lower right", frameon=False, fontsize=5.4, handlelength=1.6, labelspacing=0.15)
    title(ax, "c", "labelled participants per dataset")
    grid(ax)

    ax = fig.add_subplot(gs[1, 1])
    few, fsup = uv("fewshot.json"), uv("fewshot_supervised.json")
    for arm, rows, colour, ls, label in (
            (f"lr-cca:32+lags1@{FULL}", few, C_OURS, "-", "ours, new readout"),
            (f"frozen+calib|lr-cca:32+lags1@{FULL}", few, C_OURS_LIGHT, "-", "ours, frozen output refitted"),
            (f"corpus-pca:64+lags1@{FULL}", few, C_CPCA, DASHED, "corpus PCA"),
            ("labeled-pca:64+lags1", fsup, C_FPCA, DASHED, "PCA of the K participants' scans"),
            ("voxels+lags1", fsup, C_SUP, "-", "supervised ridge, every voxel"),
            ("raw+lags1", few, C_RAW, "-", "stride-4 voxels")):
        xs, ys, full = mean_by(rows, arm, "shots")
        xs, ys = [x for x in xs if x > 0], [y for x, y in zip(xs, ys) if x > 0]
        if full is not None:
            xs, ys = xs + [64], ys + [full]
        ax.plot(xs, ys, color=colour, ls=ls, marker="o", ms=2.4, mew=0, label=label)
    zero = next(r["subtr_mean"] for r in few if r["arm"] == f"lr-cca:32+lags1@{FULL}" and r["shots"] == 0)
    ax.axhline(zero, color=C_OURS, lw=0.8, ls=(0, (1, 1.2)))
    ax.text(64, zero + 0.004, "frozen decoder (K = 0)", fontsize=5.6, color=C_OURS, va="bottom", ha="right")
    logx(ax, [1, 2, 4, 8, 16, 64], ["1", "2", "4", "8", "16", "all"], base=2)
    ax.set_xlabel("labelled participants of the new study (K)")
    ax.set_ylabel("gaze r, mean over datasets")
    ax.legend(loc="lower right", frameon=False, fontsize=5.2, handlelength=1.6, labelspacing=0.12)
    title(ax, "d", "a new study's own labels")
    grid(ax)
    save(fig, "fig05_labelled")


# --------------------------------------------------------------------------- #
# Figure 6: where the transfer is lost
# --------------------------------------------------------------------------- #

SCHEMES = ["own run, first quarter", "own run, first half", "other participants, one",
           "other participants, all", "other datasets, one", ALL8]
SCHEME_LABEL = {"own run, first quarter": "own run, first quarter", "own run, first half": "own run, first half",
                "other participants, one": "one other participant", "other participants, all":
                "all other participants", "other datasets, one": "one other dataset",
                ALL8: "all eight other datasets"}
SCHEME_ARMS = [(f"lr-cca:32+lags1@{FULL}", "ours", C_OURS, "o"),
               (f"corpus-pca:64+lags1@{FULL}", "corpus PCA", C_CPCA, "s"),
               ("labeled-pca:64+lags1", "PCA of labelled scans", C_FPCA, "D"),
               ("voxels:2+lags1", "supervised ridge 2x2x2", C_SUP, "o"),
               ("voxels:3+lags1", "supervised ridge 3x3x3", C_PLS, "^")]


def scheme_means(rows):
    out = {}
    for scheme in SCHEMES:
        for arm, *_ in SCHEME_ARMS:
            med = per_dataset_median(rows, arm, scheme)
            out[(scheme, arm)] = float(np.mean(list(med.values())))
    return out


def fig_transfer():
    rows = uv("scheme_participants.json")
    means = scheme_means(rows)
    fig = plt.figure(figsize=(W, 4.1))
    gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.42, width_ratios=[1.35, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    ys = np.arange(len(SCHEMES))[::-1]
    for (arm, label, colour, marker), dy in zip(SCHEME_ARMS, np.linspace(-0.24, 0.24, len(SCHEME_ARMS))):
        ax.plot([means[(s, arm)] for s in SCHEMES], ys + dy, ls="none", marker=marker, color=colour,
                ms=3.4 if arm.startswith("lr") else 2.8, mew=0, label=label)
    ax.set_yticks(ys)
    ax.set_yticklabels([SCHEME_LABEL[s] for s in SCHEMES])
    for y in ys:
        ax.axhline(y, color="#f0f0f0", lw=0.5, zorder=0)
    ax.axhspan(ys[3] - 0.5, ys[0] + 0.5, color="#f7f7f7", zorder=-1)
    ax.text(0.99, ys[0] + 0.42, "inside one acquisition", transform=ax.get_yaxis_transform(), ha="right",
            va="top", fontsize=5.6, color=MUTED)
    ax.text(0.99, ys[4] + 0.42, "across acquisitions", transform=ax.get_yaxis_transform(), ha="right",
            va="top", fontsize=5.6, color=MUTED)
    ax.set_xlabel("gaze r, sub-TR, mean over datasets")
    ax.set_xlim(0.46, 1.0)
    ax.legend(loc="upper left", frameon=False, fontsize=5.4, handlelength=1.0, labelspacing=0.15)
    grid(ax, "x")
    title(ax, "a", "what the readout is trained on")

    # b: within vs LODO per dataset, ours and supervised
    ax = fig.add_subplot(gs[0, 1])
    ours_w = per_dataset_median(rows, f"lr-cca:32+lags1@{FULL}", "other participants, all")
    ours_l = per_dataset_median(rows, f"lr-cca:32+lags1@{FULL}", ALL8)
    sup_w = per_dataset_median(rows, "voxels:2+lags1", "other participants, all")
    sup_l = per_dataset_median(rows, "voxels:2+lags1", ALL8)
    order = sorted(DATASETS, key=lambda d: ours_w[d])
    for i, d in enumerate(order):
        for wv, lv, colour, dy in ((ours_w, ours_l, C_OURS, 0.15), (sup_w, sup_l, C_SUP, -0.15)):
            ax.annotate("", xy=(lv[d], i + dy), xytext=(wv[d], i + dy),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.15,head_length=0.3", lw=0.7, color=colour,
                                        shrinkA=0, shrinkB=0))
            ax.plot([wv[d]], [i + dy], "o", ms=2.2, color=colour, mew=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([SHORT[d].split(" ", 1)[0] for d in order], fontsize=6.0)
    ax.set_xlim(0.1, 1.0)
    ax.set_xlabel("sub-TR r: within (dot) to across (arrow)")
    ax.legend(handles=[Line2D([], [], color=C_OURS, label="ours"),
                       Line2D([], [], color=C_SUP, label="supervised")], loc="upper left", frameon=False,
              fontsize=5.4, handlelength=1.0)
    grid(ax, "x")
    title(ax, "b", "the cost of transfer")

    # c: within / pooled / LODO against corpus size (mean of datasets)
    ax = fig.add_subplot(gs[0, 2])
    ct = uv("corpus_transfer.json")
    ns = sorted({int(k.split("@")[1]) for k in ct})
    for arm, colour in (("corpus-pca:64+lags1", C_CPCA), ("lr-cca:32+lags1", C_OURS)):
        for split, ls in (("within", DASHED), ("lodo", "-")):
            ax.plot(ns, [ct[f"{arm}@{n}"][split]["subtr"] for n in ns], color=colour, ls=ls, marker="o", ms=2,
                    mew=0)
    logx(ax, [10, 100, 1000], ["10", "100", "1k"])
    ax.set_xlabel("unlabelled participants")
    ax.set_ylabel("sub-TR median r")
    ax.legend(handles=[Line2D([], [], color=MUTED, ls=DASHED, label="within dataset"),
                       Line2D([], [], color=MUTED, label="across datasets")], loc="lower right", frameon=False,
              fontsize=5.4, handlelength=1.5)
    grid(ax)
    title(ax, "c", "content or transfer")

    # d: rank, within and LODO (basis_overlap)
    ax = fig.add_subplot(gs[1, 1:])
    ranks = uv("basis_overlap.json")["ranks"]
    for arm, colour, kname in (("lr-cca", C_OURS, "ours"), ("corpus-pca", C_CPCA, "corpus PCA")):
        ks = sorted(int(k.split(":")[1].split("+")[0]) for k in ranks if k.startswith(arm + ":"))
        for split, ls, lab in (("within", DASHED, "within"), ("lodo", "-", "across"), ("shot1", (0, (1, 1.2)),
                                                                                       "one shot")):
            ys = [ranks[f"{arm}:{k}+lags1"].get(split, {}).get("subtr", np.nan) for k in ks]
            ax.plot(ks, ys, color=colour, ls=ls, marker="o", ms=2.2, mew=0, label=f"{kname}, {lab}")
    ax.set_xticks([8, 16, 24, 32, 48, 64])
    ax.set_xlabel("rank k")
    ax.set_ylabel("sub-TR median r")
    ax.legend(loc="lower right", frameon=False, fontsize=5.2, ncol=2, handlelength=1.6, labelspacing=0.12)
    grid(ax)
    title(ax, "d", "where along the spectrum gaze arrives")
    save(fig, "fig06_transfer")


# --------------------------------------------------------------------------- #
# Figure 7: the criterion (closed experiments, 2,000 draw)
# --------------------------------------------------------------------------- #

def fig_criterion():
    wh, sw2, beyond = load("lrcca_variants", "sweep_whiten.json"), load("lrcca_variants", "sweep2.json"), \
        load("lrcca_variants", "beyond.json")
    an, tc = load("lrcca_variants", "anatomical.json"), load("lrcca_variants", "temporal_contrast.json")
    tune = uv("tuning.json")
    inc = wh["lr-cca:32+lags1  [incumbent]"]
    fig = plt.figure(figsize=(W, 3.9))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42)

    ax = fig.add_subplot(gs[0, 0])
    keys = ["PLS    whiten=0  shrink=0.001", "a=0.25 whiten=0.25  shrink=0.001", "a=0.5  whiten=0.5  shrink=0.001",
            "a=0.75 whiten=0.75  shrink=0.001", "CCA    whiten=1  shrink=0.001"]
    xs = [0, 0.25, 0.5, 0.75, 1]
    for res, colour, label in (("subtr", C_OURS, "sub-TR"), ("1tr", C_OURS_LIGHT, "1-TR")):
        ax.plot(xs, [wh[k][res] for k in keys], color=colour, marker="o", ms=3, mew=0, label=label)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0\nPLS", ".25", ".5", ".75", "1\nCCA"])
    ax.set_xlabel("whitening exponent")
    ax.set_ylabel("gaze r, median")
    ax.legend(loc="center", frameon=False, fontsize=5.6)
    grid(ax)
    title(ax, "a", "whitening dose-response")

    ax = fig.add_subplot(gs[0, 1:])
    pca32 = next(r for r in tune if r["arm"] == "corpus-pca" and r["k"] == 32 and r["lags"] == 1
                 and not r["whiten"] and r["grid"] == "protocol")
    bars = [("random orthogonal", wh["random orthogonal:32"]["subtr"], C_RAW),
            ("variance, per orbit", beyond["orbit-variance:32"]["subtr"], C_CPCA),
            ("variance, whole mask*", pca32["subtr"], C_CPCA),
            ("dictionary learning", beyond["dict:32"]["subtr"], "#7f7f7f"),
            ("ICA, |kurtosis|", beyond["ica-kurtosis:32"]["subtr"], "#7f7f7f"),
            ("mirror-tied CCA", load("lrcca_variants", "sweep3.json")["mirror-total:32  shrink=0.01"]["subtr"],
             C_OURS_LIGHT),
            ("cross-orbit CCA (ours)", inc["subtr"], C_OURS)]
    ys = np.arange(len(bars))
    ax.barh(ys, [b[1] for b in bars], color=[b[2] for b in bars], height=0.62)
    for y, (_n, v, _c) in zip(ys, bars):
        ax.text(v + 0.006, y, f"{v:.3f}", va="center", fontsize=6.0, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in bars])
    ax.set_xlim(0.3, 0.84)
    ax.set_xlabel("gaze r, sub-TR median, k = 32 directions")
    grid(ax, "x")
    title(ax, "b", "subspace criteria at matched rank")

    ax = fig.add_subplot(gs[1, 0])
    for arm, colour, label in (("lr-cca", C_OURS, "ours"), ("corpus-pca", C_CPCA, "corpus PCA")):
        rows = sorted([r for r in tune if r["arm"] == arm and r["lags"] == 1 and not r["whiten"]
                       and r["grid"] == "protocol"], key=lambda r: r["k"])
        ax.plot([r["k"] for r in rows], [r["subtr"] for r in rows], color=colour, marker="o", ms=2.6, mew=0,
                label=label)
    logx(ax, [16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"], base=2)
    ax.set_xlabel("rank k")
    ax.set_ylabel("gaze r, sub-TR median")
    ax.legend(loc="lower right", frameon=False, fontsize=5.6)
    grid(ax)
    title(ax, "c", "a threshold in rank")

    ax = fig.add_subplot(gs[1, 1])
    bars = [("random, k = 3", 0.1611, C_RAW), ("translation, 3", an["trans_s0_avg"]["subtr"], C_CPCA),
            ("rotation, 3", an["rot_s0_avg"]["subtr"], C_OURS_LIGHT), ("random, k = 32", 0.4311, C_RAW),
            ("ours, k = 32", inc["subtr"], C_OURS)]
    ys = np.arange(len(bars))
    ax.barh(ys, [b[1] for b in bars], color=[b[2] for b in bars], height=0.62)
    for y, (_n, v, _c) in zip(ys, bars):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=6.0)
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in bars])
    ax.set_xlim(0, 0.95)
    ax.set_xlabel("gaze r, sub-TR median")
    grid(ax, "x")
    title(ax, "d", "an analytic eyeball basis")

    ax = fig.add_subplot(gs[1, 2])
    lam = [0, 0.25, 0.5, 0.75, 1]
    ax.plot(lam, [tc[f"lag-deflate  lambda={x:g}"]["subtr"] for x in lam], color=C_OURS, marker="o", ms=2.6,
            mew=0, label="deflate lag-1 agreement")
    win = [tc["multilag0  readout lags1"]["subtr"], tc["multilag1  readout lags1"]["subtr"],
           tc["multilag2  readout lags1"]["subtr"]]
    ax2 = ax.twiny()
    ax2.plot([0, 1, 2], win, color=C_SUP, marker="s", ms=2.6, mew=0, label="widen the CCA window")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["0", "±1", "±2"], fontsize=6.0)
    ax2.set_xlabel("CCA window (TRs)", fontsize=6.4, color=C_SUP, labelpad=1)
    ax2.tick_params(axis="x", colors=C_SUP)
    ax2.spines["top"].set_visible(True)
    ax2.spines["top"].set_color(C_SUP)
    ax.set_xlabel("deflation λ", color=C_OURS)
    ax.tick_params(axis="x", colors=C_OURS)
    ax.set_ylabel("gaze r, sub-TR median")
    ax.set_ylim(0.48, 0.80)
    grid(ax)
    ax.set_title("e   temporal contrast", loc="left", fontweight="bold", pad=22)
    save(fig, "fig07_criterion")


# --------------------------------------------------------------------------- #
# Figure 8: where the decoder reads from
# --------------------------------------------------------------------------- #

def fig_patterns():
    pat = np.load(DATA / "extras" / "patterns.npz")
    summ = load("extras", "patterns.json")
    mask, tmpl, keep = pat["mask"], pat["template"], pat["template_keep"]
    idx = np.nonzero(mask.reshape(-1))[0]

    def vol(v):
        out = np.full(mask.size, np.nan)
        out[idx] = v
        return out.reshape(mask.shape)
    area = mask.sum(axis=(0, 1))
    zs = [int(z) for z in np.argsort(area)[::-1][:12]]
    zs = sorted(zs)[1::4][:3]
    fig = plt.figure(figsize=(W, 3.7))
    gs = fig.add_gridspec(4, len(zs) + 1, width_ratios=[1] * len(zs) + [0.05], hspace=0.12, wspace=0.05)
    rows = [("pattern", 0, "decoder, x"), ("encoding", 0, "measured, x"),
            ("pattern", 1, "decoder, y"), ("encoding", 1, "measured, y")]
    for i, (name, a, label) in enumerate(rows):
        v = vol(pat[name][:, a])
        lim = np.nanpercentile(np.abs(v), 99)
        for j, z in enumerate(zs):
            ax = fig.add_subplot(gs[i, j])
            bg = np.where(keep[:, :, z], tmpl[:, :, z], np.nan)
            ax.imshow(bg.T, origin="lower", cmap="gray", interpolation="nearest", alpha=0.55)
            im = ax.imshow(v[:, :, z].T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                           interpolation="nearest", alpha=0.9)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j == 0:
                ax.set_ylabel(label, fontsize=6.8)
            if i == 0:
                ax.set_title(f"z = {z}", fontsize=6.6, pad=2)
        if i % 2 == 1:
            cax = fig.add_subplot(gs[i - 1:i + 1, -1])
            cb = fig.colorbar(im, cax=cax)
            cb.ax.tick_params(labelsize=5.6)
            cb.set_label("r with gaze " + "xy"[a], fontsize=6.0)
    fig.suptitle(f"spatial r between decoder and measured maps: x {summ['spatial_r']['x']:.2f}, "
                 f"y {summ['spatial_r']['y']:.2f}", fontsize=7.0, y=0.94)
    save(fig, "fig08_patterns")


# --------------------------------------------------------------------------- #
# Figure 9: temporal resolution
# --------------------------------------------------------------------------- #

TEMPORAL_ARMS = [  # (arm in temporal_stages.json, label)
    ("ours, lag 0 + repeat", "lag 0, value repeated"),
    ("ours, lag 0 + linear interpolation", "lag 0 + linear interpolation"),
    ("ours, lag 0 + cubic spline", "lag 0 + cubic spline"),
    ("ours, lag 0 + GP matern12, per study", "lag 0 + GP, Matern-1/2"),
    ("ours, lag 0 + GP matern32, per study", "lag 0 + GP, Matern-3/2"),
    ("ours, lag 0 + GP matern52, per study", "lag 0 + GP, Matern-5/2"),
    ("ours, lag 0 + GP se, per study", "lag 0 + GP, squared exp."),
    ("ours, lag 0 + GP matern32, per participant", "  ... fitted per participant"),
    ("ours, lag 0 + bilateral GP matern32", "  ... bilateral (orbit cross-cov.)"),
    ("ours, lag 0 + GP matern32, per study, length scale <= 2 s", "  ... length scale bounded, 2 s"),
    ("ours, lag 0 + GP matern32, train-gaze length scale", "  ... length scale from training gaze"),
    ("ours, lag 0 + GP matern32, oracle length scale", "  ... length scale from own gaze (oracle)"),
    ("ours, shipped + GP matern32 on its TR means", "shipped + GP on its TR means"),
    ("ours, average of shipped and lag 0 + GP matern32", "average of shipped and GP"),
    ("ours, lag 0 + stage chosen on the other datasets", "stage chosen on the other datasets"),
]


def fig_temporal():
    fm, meta = load("extras", "full_metrics.json"), load("extras", "datasets_meta.json")
    sa = load("lrcca_variants", "subtr_align.json")
    ts = uv("temporal_stages.json")
    from scipy.stats import spearmanr
    fig = plt.figure(figsize=(W, 5.0))
    gs = fig.add_gridspec(2, 2, wspace=0.62, hspace=0.5, width_ratios=[1.2, 1], height_ratios=[1, 1.35])
    ax = fig.add_subplot(gs[0, 0])
    cells = []
    for d in DATASETS:
        for a in "xy":
            cells.append((d, a, meta[d][f"lag1_{a}"], fm["ours"]["lodo"]["folds"][d]["1tr"][f"r_{a}"],
                          fm["ours"]["within"]["folds"][d]["1tr"][f"r_{a}"]))
    lag = np.array([c[2] for c in cells])
    lodo = np.array([c[3] for c in cells])
    within = np.array([c[4] for c in cells])
    for c in cells:
        ax.plot([c[2], c[2]], [c[3], c[4]], color="#cccccc", lw=0.6, zorder=1)
    ax.scatter(lag, within, s=12, facecolor="white", edgecolor=C_OURS, lw=0.8, zorder=3, label="within dataset")
    ax.scatter(lag, lodo, s=12, color=C_OURS, lw=0, zorder=4, label="across datasets")
    for c in cells:
        if c[0] in ("dsL06_sequences", "dsL08_studyforrest_movie", "dsL03_pursuit"):
            ax.annotate(f"{SHORT[c[0]].split(' ', 1)[0]}.{c[1]}", (c[2], c[3]), xytext=(3, -2),
                        textcoords="offset points", fontsize=5.4, color=MUTED)
    rho_l, p_l = spearmanr(lag, lodo)
    rho_w, p_w = spearmanr(lag, within)
    ax.text(0.03, 0.42, f"Spearman, 18 cells\nacross {rho_l:.2f} (p = {p_l:.2f})\nwithin {rho_w:.2f} (p = {p_w:.2f})",
            transform=ax.transAxes, va="top", fontsize=5.8, color=MUTED)
    ax.set_xlabel("lag-1 autocorrelation of the per-TR gaze")
    ax.set_ylabel("gaze r per axis, 1-TR")
    ax.legend(loc="center right", frameon=False, fontsize=5.6)
    grid(ax)
    title(ax, "a", "how fast gaze moves per TR")

    ax = fig.add_subplot(gs[0, 1])
    for key, colour, label in (("profile_lags0", C_OURS_LIGHT, "no context"), ("profile_lags1", C_OURS,
                                                                                "±1 TR context")):
        p = np.asarray(sa[key])
        ax.plot(np.arange(10), p / p.mean(), color=colour, marker="o", ms=2.4, mew=0, label=label)
    ax.axhline(1, color="#cccccc", lw=0.6)
    ax.set_xticks([0, 3, 6, 9])
    ax.set_xlabel("sample within the TR")
    ax.set_ylabel("r, relative to the TR mean")
    ax.legend(loc="lower center", frameon=False, fontsize=5.6)
    grid(ax)
    title(ax, "b", "within-TR profile (2,000 draw)")

    # c: every temporal stage on our decoder, paired against the shipped readout
    ax = fig.add_subplot(gs[1, 0])
    comp, arms = ts["comparisons"], ts["arms"]
    ys = np.arange(len(TEMPORAL_ARMS))[::-1]
    for y, (arm, label) in zip(ys, TEMPORAL_ARMS):
        c = comp[arm]["subtr"]
        colour = C_REF if "oracle" in arm else (C_OURS if "chosen" in arm else C_OURS_LIGHT)
        ax.plot(c["ci"], [y, y], color=colour, lw=1.0)
        ax.plot([c["delta_mean"]], [y], "o", color=colour, ms=3.2, mew=0)
        med = arms[arm]["summary"]["subtr"] - arms["ours, shipped (+-1 TR readout)"]["summary"]["subtr"]
        ax.text(1.02, y, f"{med:+.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=5.6,
                color=MUTED)
    ax.text(1.02, ys[0] + 1.0, "median", transform=ax.get_yaxis_transform(), va="center", fontsize=5.6,
            color=MUTED)
    ax.axvline(0, color="#999999", lw=0.7)
    ax.axvspan(-0.02, 0.02, color="#f2f2f2", zorder=-1)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _a, lab in TEMPORAL_ARMS], fontsize=5.8)
    ax.set_xlabel("Δ sub-TR r vs the shipped ±1 TR readout\n(mean over datasets, paired 95% CI)")
    ax.set_xlim(-0.085, 0.03)
    grid(ax, "x")
    title(ax, "c", "temporal stages on our decoder")

    # d: per dataset, the stages that matter
    ax = fig.add_subplot(gs[1, 1])
    show = [("ours, lag 0 + GP matern32, per study", "GP, ML length scale", C_SUP, "o"),
            ("ours, lag 0 + GP matern32, oracle length scale", "GP, oracle length scale", C_REF, "D"),
            ("ours, lag 0 + cubic spline", "cubic spline", C_OURS, "s"),
            ("supervised 2x2x2, lag 0 + stage chosen on the other datasets", "supervised: stage vs its ±1 TR",
             C_PLS, "^")]
    xs = np.arange(len(DATASETS))
    for i, (arm, label, colour, marker) in enumerate(show):
        per = comp[arm]["subtr"]["per_dataset"]
        ax.plot(xs + (i - 1.5) * 0.16, [per[d] for d in DATASETS], ls="none", marker=marker, color=colour,
                ms=3.0, mew=0, label=label)
    ax.axhline(0, color="#999999", lw=0.7)
    ax.axhspan(-0.02, 0.02, color="#f2f2f2", zorder=-1)
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[d].split(" ", 1)[0] for d in DATASETS], fontsize=5.8, rotation=90)
    ax.set_ylabel("Δ sub-TR r per dataset")
    ax.legend(loc="lower left", frameon=False, fontsize=5.4, labelspacing=0.15, handlelength=1.0)
    grid(ax)
    title(ax, "d", "per dataset")
    save(fig, "fig09_temporal")


# --------------------------------------------------------------------------- #
# Figure 10: the confidence
# --------------------------------------------------------------------------- #

def fig_confidence():
    conf = uv("confidence.json")
    fig = plt.figure(figsize=(W, 4.0))
    gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    for d in DATASETS:
        p = [q for q in conf["participants"] if q["dataset"] == d]
        ax.scatter([q["agreement"] for q in p], [q["r"] for q in p], s=4, lw=0, color=DS_COLOUR[d], alpha=0.8,
                   label=SHORT[d].split(" ", 1)[0])
    ax.set_xlabel("orbit agreement (no labels)")
    ax.set_ylabel("gaze r, sub-TR")
    s = conf["participant_summary"]["agreement"]
    ax.text(0.30, 0.04, f"Spearman {s['spearman']:.2f} within datasets\nAUROC worst fifth {s['auroc_worst20']:.2f}",
            transform=ax.transAxes, va="bottom", fontsize=5.6, color=MUTED)
    grid(ax)
    title(ax, "a", "every participant")

    ax = fig.add_subplot(gs[0, 1])
    panel_confidence(ax, conf)
    fracs = np.round(np.arange(1.0, 0.49, -0.05), 2)
    ax.plot(100 * fracs, [keep_most_confident(conf["participants"], "decoded sd", f)[1] for f in fracs],
            color=C_PLS, lw=0.9, ls=DASHED, label="s.d. of decoded gaze")
    ax.legend(loc="upper left", frameon=False, fontsize=5.0, handlelength=1.6, labelspacing=0.12)
    ax.set_ylabel("gaze r, mean over datasets")
    ax.set_title("b   participants kept", loc="left", fontweight="bold", pad=4)

    ax = fig.add_subplot(gs[0, 2])
    auroc = s["auroc_per_dataset"]
    ds = [d for d in DATASETS if d in auroc]
    ax.barh(range(len(ds)), [auroc[d] for d in ds], color=[DS_COLOUR[d] for d in ds], height=0.6)
    ax.axvline(0.5, color="#bbbbbb", lw=0.6, ls=":")
    ax.set_yticks(range(len(ds)))
    ax.set_yticklabels([SHORT[d] for d in ds], fontsize=5.8)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("AUROC, worst fifth")
    grid(ax, "x")
    title(ax, "c", "per dataset")

    ax = fig.add_subplot(gs[1, 0:2])
    med = conf["per_volume"]["median"]
    names = ["disagreement", "eccentricity", "sub-TR spread", "velocity", "feature step", "feature energy",
             "learned (ridge)", "learned (boosted trees)", "oracle"]
    ys = np.arange(len(names))
    for col, colour, label, dy in ((2, C_OURS_LIGHT, "keep 80%", 0.17), (3, C_OURS, "keep 50%", -0.17)):
        ax.barh(ys + dy, [med[n][col] for n in names], height=0.32, color=colour, label=label)
    ax.axvline(1.0, color="#bbbbbb", lw=0.6, ls=":")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{n}  (ρ {med[n][0]:.2f})" for n in names], fontsize=5.8)
    ax.set_xlabel("squared error of the volumes kept, relative to all (1 = random)")
    ax.set_xlim(0.2, 1.05)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="none", fontsize=5.6)
    grid(ax, "x")
    title(ax, "d", "per volume, nothing works")

    ax = fig.add_subplot(gs[1, 2])
    panel_qa(ax, load("decoded", "corpus_meta.json"))
    ax.set_title("e   unlabelled corpus, by QA", loc="left", fontweight="bold", pad=4)
    save(fig, "fig10_confidence")


# --------------------------------------------------------------------------- #
# Figure 11: DeepMReye 1.0
# --------------------------------------------------------------------------- #

def fig_dme1():
    rows = {r["arm"]: r for r in uv("dme1_table.json")}
    held = ["dsL07_deepmreye_calib", "dsL08_studyforrest_movie", "dsL11_backtothefuture"]
    arms = [("DeepMReye 1.0", "CNN [six datasets]", C_CNN), ("ridge on voxels, +-1 TR", "ridge, voxels", C_SUP),
            ("PLS-64 on voxels, +-1 TR", "PLS, voxels", C_PLS), ("MLP on voxels, +-1 TR", "MLP, voxels", C_RAW),
            ("ours: frozen bilateral basis", "ours", C_OURS)]
    fig = plt.figure(figsize=(W, 2.2))
    gs = fig.add_gridspec(1, 3, wspace=0.4, width_ratios=[1.35, 1, 1])
    ax = fig.add_subplot(gs[0])
    xs = np.arange(len(held) + 1)
    wbar = 0.15
    for i, (arm, label, colour) in enumerate(arms):
        v = [rows[arm]["folds"][d]["subtr"]["r"] for d in held]
        v.append(np.mean(v))
        ax.bar(xs + (i - 2) * wbar, v, width=wbar, color=colour, label=label)
    ax.set_xticks(xs)
    ax.set_xticklabels(["L07\ncalibration", "L08\nfilm, 7T", "L11\nfilm", "mean"], fontsize=6.2)
    ax.set_ylabel("gaze r, sub-TR")
    ax.legend(loc="upper right", frameon=False, fontsize=5.4, ncol=2, handlelength=1.0, columnspacing=0.6)
    ax.set_ylim(0, 0.95)
    grid(ax)
    title(ax, "a", "datasets the CNN never saw")

    ax = fig.add_subplot(gs[1])
    ours = uv("corpus_scaling.json")[f"lr-cca:32+lags1@{FULL}"]["folds"]
    cnn = load("dme1", "score_all9.json")
    folds = cnn["folds"] if "folds" in cnn else {}
    for d in DATASETS:
        if d not in folds:
            continue
        insample = d in DATASETS[:6]
        ax.plot([folds[d]["subtr"]], [ours[d]["subtr"]], marker="o" if not insample else "s",
                mfc="white" if insample else C_OURS, mec=C_OURS, ms=4, mew=0.8, ls="none")
        ax.annotate(SHORT[d].split(" ", 1)[0], (folds[d]["subtr"], ours[d]["subtr"]), xytext=(3, -3),
                    textcoords="offset points", fontsize=5.2, color=MUTED)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.6, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("CNN, sub-TR r")
    ax.set_ylabel("ours, sub-TR r")
    ax.legend(handles=[Line2D([], [], marker="s", mfc="white", mec=C_OURS, ls="none", label="CNN trained on it"),
                       Line2D([], [], marker="o", color=C_OURS, ls="none", label="neither saw it")],
              loc="lower right", frameon=False, fontsize=5.4)
    title(ax, "b", "all nine, in-sample marked")

    ax = fig.add_subplot(gs[2])
    c5 = load("dme1", "score_1to5.json")
    in6 = folds["dsL06_sequences"]["subtr"]
    out6 = c5["folds"]["dsL06_sequences"]["subtr"]
    bars = [("CNN, dsL06 in training", in6, "#bbbbbb"), ("CNN, dsL06 held out", out6, C_CNN),
            ("ours (never trained on it)", ours["dsL06_sequences"]["subtr"], C_OURS)]
    ax.bar(range(3), [b[1] for b in bars], color=[b[2] for b in bars], width=0.6)
    for i, (_n, v, _c) in enumerate(bars):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["CNN,\nin training", "CNN,\nheld out", "ours"], fontsize=6.2)
    ax.set_ylim(0, 1)
    ax.set_ylabel("dsL06 sub-TR r")
    grid(ax)
    title(ax, "c", "memorisation, measured")
    save(fig, "fig11_dme1")


# --------------------------------------------------------------------------- #
# Figure 12: viewing priors and the archive
# --------------------------------------------------------------------------- #

def fig_priors_archive():
    vp = uv("viewing_priors.json")
    isc = load("extras", "isc.json")
    sac = load("decoded", "saccades.json")
    fig = plt.figure(figsize=(W, 4.2))
    gs = fig.add_gridspec(2, 2, wspace=0.42, hspace=0.62)
    ax = fig.add_subplot(gs[0])
    ds = sorted(DATASETS, key=lambda d: isc[d])
    ax.barh(range(len(ds)), [isc[d] for d in ds], color=[DS_COLOUR[d] for d in ds], height=0.6)
    ax.set_yticks(range(len(ds)))
    ax.set_yticklabels([SHORT[d] for d in ds], fontsize=5.8)
    ax.set_xlabel("measured gaze, r with\nthe other viewers' mean")
    ax.set_xlim(-0.1, 1.05)
    grid(ax, "x")
    title(ax, "a", "shared clock")

    ax = fig.add_subplot(gs[1])
    shared = ["dsL01_guided_fixations", "dsL08_studyforrest_movie", "dsL11_backtothefuture"]
    get = {(r["arm"], r["prior"]): r for r in vp}
    for k, (arm, colour, label) in enumerate(((f"lr-cca:32+lags1@{FULL}", C_OURS, "ours"),
                                              ("voxels:2+lags1", C_SUP, "supervised"))):
        before = [get[(arm, "none")]["folds"][d]["subtr"] for d in shared]
        after = [get[(arm, "own+consensus")]["folds"][d]["subtr"] for d in shared]
        x = np.arange(len(shared)) + (k - 0.5) * 0.3
        ax.bar(x, before, width=0.28, color=colour, alpha=0.45)
        ax.bar(x, np.array(after) - np.array(before), bottom=before, width=0.28, color=colour, label=label)
    ax.set_xticks(range(len(shared)))
    ax.set_xticklabels(["L01", "L08", "L11"])
    ax.set_ylabel("sub-TR r (solid: + prior)")
    ax.legend(loc="upper right", frameon=False, fontsize=5.4)
    ax.set_ylim(0, 1)
    grid(ax)
    title(ax, "b", "others' decoded gaze")

    ax = fig.add_subplot(gs[2])
    panel_traces(ax, sac)
    ax.set_title("c   saccades, ds000119", loc="left", fontweight="bold", pad=4)
    ax = fig.add_subplot(gs[3])
    panel_trials(ax, sac)
    leg = ax.get_legend()
    if leg is not None:
        leg.set_bbox_to_anchor((0.0, 1.02, 1.0, 0.3))
        leg._loc = 3
    ax.set_title("d   trial by trial", loc="left", fontweight="bold", pad=30)
    save(fig, "fig12_priors_archive")


FIGURES = {1: fig_basis, 2: fig_traces, 3: fig_datasets, 4: fig_scaling, 5: fig_labelled, 6: fig_transfer,
           7: fig_criterion, 8: fig_patterns, 9: fig_temporal, 10: fig_confidence, 11: fig_dme1,
           12: fig_priors_archive}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default=",".join(str(k) for k in FIGURES))
    a = ap.parse_args()
    style()
    for k in (int(x) for x in a.only.split(",")):
        FIGURES[k]()


if __name__ == "__main__":
    main()
