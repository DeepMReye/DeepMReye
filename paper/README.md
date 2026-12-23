# COSYNE abstract

**Status (December 2026): submitted to COSYNE 2027, not accepted.** This directory is frozen as
submitted; the full paper starts from `paper_long/` (see "Next: the full paper" in
its README).

## Title (79 characters)
**A frozen bilateral basis from unlabelled fMRI decodes gaze without eye tracking**

## Constraints checked by `build.sh`
- **2 pages**, strictly. `build.sh` fails the build if `main.pdf` is longer.
- **Double-blind**: no names, affiliations or acknowledgments.
- **Title** <= 100 characters, sentence case.
- **Body** >= 12pt; **captions and references** >= 10pt (`\footnotesize` on a
  12pt base is exactly 10pt); **margins** >= 0.5in (set to 0.55in).

References are a running inline list rather than a `natbib` bibliography: five
entries set as a bibliography cost eight lines of a two-page limit and carry no
more information. `build.sh` still calls `bibtex`, harmlessly, so `main.bib`
stays the canonical record of what is cited.

## Build
```bash
./build.sh          # 3 pdflatex passes, then verifies the page count
```

## Figure
`figure_cosyne.pdf` is the three-panel figure in `main.tex`, one row: corpus size and
labelled datasets against the supervised voxel decoder with the same ridge readout, and the
label-free confidence (participants kept by orbit agreement). It is the whole of
`scripts/figure_unlabeled.py`, which no longer carries the earlier panels; the full
script as it stood on 5 October is `prev_2026-10-05/figure_unlabeled.py`. Its inputs
are snapshotted in `paper/data/` (see the README there), so a fresh clone can rebuild
it without regenerating anything:
```bash
python scripts/figure_unlabeled.py --results paper/data/unlabeled_value --out paper
```
Drop `--results` to read live output from `results/unlabeled_value`.

**The figure is authored at the printed width (7.4in).** Laying it out wider and
letting LaTeX scale it down turns 7pt type into 5.6pt on paper, which is how the
first draft of this figure became unreadable.

**Numbers are from the full corpus** (6 October 2026: all 2,060 eligible participants
of 652 datasets, the four evaluation participants removed; see `FINDINGS.md`, "The corpus
was refitted"). The text and figure on the earlier random 2,000 are
`prev_2026-10-05/main_v1_corpus.tex` and `figure_cosyne_v1_corpus.pdf` (data snapshot
`prev_2026-10-05/data_unlabeled_value_v1/`); the QA-gated text fitted by mistake the
night before is `prev_2026-10-05/main_qa_gated_corpus.tex`.

Earlier versions (panels `abcfge` of 16 September, the six-panel versions of 30 September to
5 October, the earlier-corpus and QA-gated texts) are in the `prev_*/` folders of the author's copy.
Only the abstract as submitted is in the repository: `main.tex`, `main.pdf`, `figure_cosyne.pdf`
and its inputs in `data/` (`.gitignore` here lists what is tracked).
