# Figure data

The JSON behind `figure_cosyne.pdf` and the numbers in `main.tex`, snapshotted
here so a fresh clone can rebuild the figure. `results/` is gitignored --- the
corpus and the sweep output are far too large for the repo, and `FINDINGS.md`
is the record of the numbers --- but the figure is a deliverable, so its inputs
travel with it.

`unlabeled_value/` is a copy of `results/unlabeled_value/` as written on
6 October 2026 by `scripts/analysis_unlabeled.py` on the full corpus of 2,060
(bases from `scripts/fit_corpus_basis.py`, seed 0 and 19 further draws), plus
`saccades.json` from
`scripts/decode_saccades.py`. The stage that writes each file is in the script's
docstring; rerun costs are for a 12-core M-series Mac with 48 GB.

| file | stage | used for | rerun |
|---|---|---|---|
| `corpus_scaling.json` | `scaling` | panel a (full-corpus point) | ~10 min |
| `scaling_draws.json` | `scaling-draws` | panel a (mean of 20 draws per size from N = 100, solid and dashed; 99% CI of the mean on the solid line) | ~45 min alone, after ~60 min of draw fits |
| `scheme_participants.json` | `schemes` | panel a (supervised line: the same ridge on 2x2x2 / 3x3x3 voxels, per participant); text (decoding schemes) | ~5 min for the corpus arms; the voxel arms are corpus-free |
| `reliable_participants.json` | `reliable` | panel a (dashed: 80% most reliable) | ~17 min |
| `label_datasets.json` | `datasets` | panel b (ours; 20 draws of the datasets below eight) | ~15 min |
| `label_datasets_voxels.json` | `datasets-voxels` | panel b (supervised: 20 draws; PLS, MLP at eight) | ~90 min, corpus-free |
| `label_spread.json` | `spread` | panel c (8 / 16 / 32 labelled participants from 1-8 datasets) | ~50 min |
| `confidence.json` | `confidence` | panel d; text (AUROC, per volume, pseudo-labels) | ~7 min |
| `corpus_stats.json`, `qa_examples/` | `corpus-stats` | text (Data section) | ~1 min |
| `readout_grid.json` | `readout-grid` | text ("no supervised decoder or readout we tried") | ~12 min for the corpus rows |
| `tuning.json` | `tune` | text (corpus PCA's best setting) | ~75 min |
| `foldpca_full.json` | `foldpca` | text (PCA of the labelled scans, 0.766) | corpus-free |
| `saccades.json` | `decode_saccades.py` | `figure_archive.pdf` a, b (draft; archived saccade studies) | ~1 min after `decode_corpus.py` |
| `corpus_meta.json` | `decode_corpus.py` | `figure_archive.pdf` c (agreement by QA) | ~9 min |

The rest (`basis_stats`, `corpus_transfer`, `transfer_gap`, `basis_overlap`,
`label_budget`, `label_datasets_supervised`, `fewshot`, `fewshot_supervised`,
`foldpca_budget`, `lodo_participants`, `viewing_priors`) back `FINDINGS.md`.
`lrcca_variants/` and `dme1/` are the v1 inputs of earlier figure versions; the
DeepMReye 1.0 numbers in the text (0.483 against 0.567) come from `dme1/`
and `scheme_participants.json`.

```bash
python scripts/figure_unlabeled.py --results paper/data/unlabeled_value --out paper
python scripts/figure_archive.py   --results paper/data/unlabeled_value --out paper
```
