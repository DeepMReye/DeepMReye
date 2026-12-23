# Long-form report

`main.pdf` is the full account of the project: data, method, protocol, every
result on the 2,060-participant corpus, the closed experiments, and the
protocol lessons. There is no page limit. `paper/` (the COSYNE abstract) is
separate and was not touched.

```
scripts/extras.py    new measurements for this report (per-dataset metrics, example
                     traces, activation patterns); writes data/extras/
scripts/isc.py       inter-subject correlation of the measured gaze -> data/extras/isc.json
scripts/figures.py   figures/fig01..fig12 from data/
scripts/tables.py    tables/*.tex (every numeric table) and tables/stats.json
build.sh             pdflatex + bibtex -> main.pdf
data/                snapshot of results/{unlabeled_value,lrcca_variants,dme1,decoded} (8 Oct 2026)
```

Rebuild from the snapshot (no recomputation):

```bash
.venv/bin/python paper_long/scripts/figures.py
.venv/bin/python paper_long/scripts/tables.py
paper_long/build.sh
```

`extras.py` needs the corpus on disk and `results/corpus_bases/`; it takes about 5 minutes.
It reproduces the protocol's calibration (0.7712 / 0.7207) before anything else.

Sections and figures marked "2,000 draw" are the September experiments on the earlier
random 2,000-participant corpus; everything else is on all 2,060.

## Next: the full paper (state in December 2026)

The COSYNE abstract (`paper/`) was not accepted. The full paper starts here. Everything is on
GitHub: this report and the abstract on `pytorch_unsup`, next to the method record (`FINDINGS.md`);
the package on `deepmreye-unsupervised` (v2.0.1). The numbers in this report come from the snapshot
in `data/` (8 October, full 2,060-participant corpus), so it rebuilds from a fresh clone.

What the full paper needs that the abstract did not have:
- **The nine labelled datasets, named and described**, with their acquisition and label source.
  The abstract named only studyforrest.
- **r and confidence intervals first, degrees of error second.** In the abstract's CNN table the
  error is measured after a per-dataset gain and offset fit, over three datasets, with no CI, and the
  0.08 deg difference reads as negligible. On r the gain is .483 -> .564 (sub-TR) and .581 -> .665
  (per TR). The headline is the transfer gain over supervised decoders (+0.10 with one labelled dataset).
- **Accuracy against gaze eccentricity.** Neither the abstract nor this report has it.
- **More labelled acquisitions, HCP first.** HCP is not on OpenNeuro, so it is not in the corpus, and
  it was never ingested as labelled data. The HCP 7T movie data has eye tracking for 176 participants
  and needs a data-use agreement. NKI naturalistic viewing and HBN PEER are the other two candidates
  (`docs/LITERATURE_2026-10-02.md`). The labelled-dataset curve is still rising at eight.
- **A scientific question, not only a tool.**

Repository housekeeping before the next release: `main` has moved on without us (Remi Gau,
November: keras 3, Python 3.13, ruff, Python 3.9 and 3.10 dropped, tag v0.5.0).
`deepmreye-unsupervised` last merged `main` on 14 October and its CI still tests on Python 3.9.
Expect conflicts in `pyproject.toml` and `.github/` on the next merge.

## Getting back on track

1. **Code.** Clone `git@github.com:deepmreye/deepmreye.git` and check out `pytorch_unsup`. It has
   the research scripts, `FINDINGS.md` and both papers. `deepmreye-unsupervised` is the user-facing
   package and carries no paper. Edit the papers only on `pytorch_unsup`: on the author's machine,
   other branches have ignored copies of `paper/` and `paper_long/`, and a checkout of
   `pytorch_unsup` overwrites them.
2. **Environment.** Run `uv venv && uv pip install -e ".[test]"`. `[tool.uv]` in `pyproject.toml`
   carries the scipy override that macOS 27 needs. Building the papers needs pdflatex and bibtex.
   The published-CNN baseline (`scripts/eval_dme1.py`) runs its predict stage in a second,
   TensorFlow venv (`.venv-tf`); its docstring says how to set that up.
3. **Papers, no data needed.** `paper_long/build.sh` builds the report. To redraw its figures and
   tables from `data/`, run `.venv/bin/python paper_long/scripts/figures.py` and then `tables.py`.
   `paper/build.sh` builds the abstract.
4. **Data.**
   - The corpus and the nine labelled datasets are in the public HuggingFace dataset
     `DeepMReye/eyeballs` (82 GB, of which the `dsL*` folders are 20 GB). The commands resolve
     `--data-dir`, then `$DEEPMREYE_DATA`, then `./data`, and otherwise download.
   - The published basis and decoder are in `DeepMReye/deepmreye-unsupervised`.
   - The author's `labeled_data/` (49 GB) holds the six DeepMReye datasets: the per-participant
     `.npz` sources plus one `.h5` per dataset. The same participants are on HuggingFace as
     `dsL01`-`dsL06`, so it needs no separate backup.
   - **`results/` (8.7 GB) is not backed up, on purpose.** Every number in both papers is in
     the JSON snapshots that are in the repo (`paper/data/`, `paper_long/data/`) and in `FINDINGS.md`.
     `results/` holds the large intermediates (bases, moments, caches, predictions); see
     "Recreating `results/`" below.
5. **Before quoting a number**, check out `deepmreye-unsupervised` and run
   `python -m deepmreye evaluate --check`. It must reproduce sub-TR 0.7712 (+-1 TR) and 0.7412
   (no context).

## Recreating `results/`

Run everything from the repository root on `pytorch_unsup`. Costs are for a 12-core M-series Mac with
48 GB. Steps 1-2 need the whole corpus (82 GB), and every later step needs the nine labelled folders.
Point `$DEEPMREYE_DATA` at a copy, or let the first command download into `./data`.

```bash
# 1. The bases at every corpus size, one streaming pass (~3 min for the full corpus)
#    -> results/corpus_bases/basis_n*.npz and results/basis.npz (the shipped basis)
python scripts/fit_corpus_basis.py
#    ... and 19 more random draws of each size for the scaling curve (~60 min)
for s in $(seq 1 19); do
  python scripts/fit_corpus_basis.py --seed $s --k 64 --shipped '' \
    --checkpoints 10 100 200 400 800 1600 --out-dir results/corpus_bases/draws/s$s
done

# 2. The labelled cache, then the headline check: it refuses to report unless the
#    protocol reproduces the published numbers
python -m deepmreye evaluate --basis results/basis.npz --build-cache
python -m deepmreye evaluate --basis results/basis.npz --calibrate

# 3. Every table and figure input -> results/unlabeled_value/*.json. Each stage is
#    skipped once its JSON exists, and the slow ones resume. --stages lists them;
#    paper/data/README.md gives each one's cost (from ~1 to ~90 min, a few hours in all).
python scripts/analysis_unlabeled.py

# 4. The published DeepMReye 1.0 CNN (weights: https://osf.io/mrhk9/, model_weights/,
#    into results/dme1/). Two venvs: see the docstring of scripts/eval_dme1.py.
.venv-tf/bin/python scripts/eval_dme1.py predict --weights results/dme1/datasets_1to6.h5 \
    --datasets dsL08_studyforrest_movie dsL11_backtothefuture --out results/dme1/pred_1to6.npz
.venv/bin/python scripts/eval_dme1.py score --pred results/dme1/pred_1to6.npz

# 5. Decoded gaze and orbit agreement for every participant on disk (~9 min)
#    -> results/decoded/corpus_gaze.h5 and corpus_meta.json
python scripts/decode_corpus.py --out results/decoded/corpus_gaze.h5

# 6. This report's extras -> paper_long/data/extras/
.venv/bin/python paper_long/scripts/extras.py
.venv/bin/python paper_long/scripts/isc.py
```

To refresh the papers from a rerun, copy the new JSON over the snapshots (`results/unlabeled_value/`
into `paper/data/unlabeled_value/` and `paper_long/data/unlabeled_value/`; likewise `dme1/`,
`decoded/` and `lrcca_variants/`), then rebuild as in step 3 of "Getting back on track".

Lower priority, because they back only the closed directions in `FINDINGS.md`:
- **`results/lrcca_variants/`**: `scripts/fit_lrcca_variants.py --lag1` (one corpus pass for the
  moments), then the sweep scripts. Each writes one JSON; the "What is in the package" list in
  `README.md` and the table in `FINDINGS.md` say which script writes which.
- **`results/subtr/`**: the from-scratch VoxelNet trials of August. Their code was removed in the
  minimal-package cleanup and survives only in commit `c545938`.
- **`results/archive/`**: superseded snapshots. Not needed.
