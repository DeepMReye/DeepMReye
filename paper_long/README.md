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
