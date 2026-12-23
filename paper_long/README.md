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
   - **`results/` (8.7 GB) exists only on the author's machine** until it is uploaded.
     `FINDINGS.md` has every number, and `README.md` lists which script regenerates which file.
     The expensive parts to regenerate are `corpus_bases/` (20 draws), `lrcca_variants/` (a full
     corpus pass), `dme1/` (the CNN's predictions) and `subtr/`. `archive/` (superseded snapshots)
     and `labeled_cache.npz` (a cache) are not worth keeping.
5. **Before quoting a number**, check out `deepmreye-unsupervised` and run
   `python -m deepmreye evaluate --check`. It must reproduce sub-TR 0.7712 (+-1 TR) and 0.7412
   (no context).
