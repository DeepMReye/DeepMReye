# COSYNE submission: what it claims, and what it leaves out

The abstract is `paper/main.tex` (`paper/README.md` has the formatting
constraints, `paper/build.sh` enforces the 2-page limit). This file is the
provenance note: which claims made it in, which were cut and why, and which
framings are off-limits because a measurement here contradicts them.

## The claim the paper makes

**Bilateral orbital covariance is a label-free behavioural channel; the
unlabelled corpus is what lets that criterion be estimated; and what the corpus
buys is transfer, not content.** Conjugate eye movement means gaze is the
component the two orbits share at each volume; a cross-orbit CCA over 2,000
unlabelled participants estimates that subspace with no labels; the frozen basis
then matches a fold-local *supervised* reference leave-one-dataset-out and beats
the published CNN on every fold neither model has seen.

Three pieces of evidence carry it, one per row of the figure's top half:

- **The two bases scale differently** --- variance ordering gains +0.03 over an
  80-fold corpus increase while the bilateral criterion gains +0.154 and loses to
  variance PCA below N ~ 800.
- **Read out inside a dataset, both bases hold the same r = 0.83**, and variance
  PCA has 0.80 of it at N = 25. So the scaling curve is a transferability curve.
- **The labelled-dataset axis is still rising at eight** while the corpus axis
  is flat from N = 800.

## What changed on 30 September 2026, and why

- **Panel b now gives variance PCA the same +-1 TR of context as the bilateral
  arm.** The earlier panel did not, which put the crossover at N ~ 400 and the
  final margin at 0.024. Matched, the crossover is near 800 and the margin is
  0.016, inside the noise floor. The text says so in as many words.
- **"The remaining ceiling is the acquisition" is gone.** That paragraph rested
  on the temporal envelope, which was drawn from leave-one-dataset-out scores;
  the same features read 0.830 with the readout fitted inside the dataset. It
  also quoted a ridge-vs-MLP pair (0.820 / 0.777) from an older protocol. The
  replacement paragraph uses the current one (within: ridge 0.830, MLP 0.815).
- **Two panels out, two in.** "Every fold" (now a clause in caption b) and
  "people, or rows?" (now one sentence) made way for "content, or transfer?" and
  "the labelled axis". Both old panels still render: `--panels abcfge`.

## What was cut from the abstract, and why

- **The labelled-participant budget curve** survives as a single sentence.
- **`gev-slow`**, the control that *degrades* with corpus size (-0.31), is the
  sharpest specificity control in the record and is deliberately **not** plotted:
  a line that collapses to 0.16 and moves non-monotonically reads to a reviewer
  as a bug. `corpus-pca` carries the control role in the figure instead.
- **Everything in "Trying to beat `lr-cca`"** except the criterion comparison
  (panel d), and all eighteen arms of September 2026 except the one clause about
  deep CCA. A label-free temporal stage reached 0.794 there; it loses two folds
  and is not in the paper.
- **The DeepMReye all-nine median (0.813)**, because it is scored partly on the
  model's own training data. It appears nowhere, in either direction.
- **The pooled-readout MLP (0.791 against ridge's 0.778).** It shows a
  non-linear readout can hold acquisition-specific maps when it has labels from
  each; interesting, but a second idea in a paragraph that needs one.

## The figure has no PCA arm (1 October, later)

The author's decision: the figure compares the frozen basis with supervision
only (`--panels nopqs`). PCA was shown beating the published CNN and the
supervised voxel decoder in earlier drafts, which distracts from the claim.
**The text keeps one sentence on both PCA controls** -- corpus PCA tuned to
0.762 with +0.03 of scaling, and a PCA of the labelled scans plus ridge at
0.766 -- because without it "beats supervision" would read as beating every
labelled-only pipeline, which it does not: the labelled-scan PCA pipeline is
level (0.766 against 0.770 median, 0.719 against 0.721 mean). If that sentence
goes, change "supervision" to "a supervised voxel decoder" wherever it appears.

## What changed on 7 October 2026: four panels, the mean over datasets

- **Every number in the figure and the Results is the mean over the nine
  held-out datasets** (one sentence at the head of Results says so). The
  summary keeps the median headline (0.771 / 0.835) for comparability. On the
  mean: 0.721 against the same ridge's 0.687 (+0.033 [0.017, 0.059], 8/9);
  0.745 against 0.707 on the 80% most reliable; best supervised 0.692 sub-TR,
  0.756 at 1-TR (ours 0.777); corpus PCA's best 0.712; keep-80% 0.745 against
  an oracle's 0.747 (the oracle pulls ahead below 80%: 0.775 against 0.756 at
  50%, so do not write "equal to the oracle at 50%").
- **Figure:** a and b share one axis; c (matched participants from 1-8
  datasets) is new; d is the confidence. No differences printed except the
  two brackets in b (+0.10 at one dataset, +0.03 at eight). Grey lines in b
  are the other supervised decoders, each drawn as the ridge's curve plus its
  paired difference (they have 2-4 draws against the ridge's 20).
- **DeepMReye 1.0 is now Table 1** (8 October): CNN, three supervised voxel
  decoders and ours on r, r_x, r_y, calibrated R2 and error, 1-TR r, and the
  nine-dataset mean. Calibrated error barely separates anyone (2.9-3.0
  degrees) and ours is *worse* than the CNN on `dsL07` error (2.92 against
  2.86), so the sentence says "leads on every metric" for the means only --
  do not extend it to every dataset and metric.
- **DeepMReye 1.0 per dataset** (was in the text), sub-TR (1-TR): calibration tasks
  0.743 (0.835) against 0.728 (0.812), studyforrest 0.285 (0.351) against
  0.097 (0.127), Back to the Future 0.672 (0.845) against 0.625 (0.805);
  mean 0.567 (0.677) against 0.483 (0.581). Not in the text: `dsL06` held out
  from the five-dataset checkpoint, 0.667 against 0.485.

## What changed on 6 October 2026: every eligible participant

- **The corpus is all 2,060 eligible participants** (652 datasets, 98,880
  volumes), minus nothing but the four evaluation participants that had been in
  the earlier random 2,000 under their source accessions (FINDINGS, "The
  corpus was refitted"). It is not gated on QA: 599 of its 652 datasets pass.
  Every number in `main.tex` is on it: 0.771 / 0.835 against the same ridge's
  0.747 / 0.784; lead +0.035 [0.020, 0.064] on the mean, 8 of 9 datasets;
  keep-80% 0.802 against an oracle's 0.804; corpus PCA's best setting
  0.761 (k = 64, +-2 TR). **Numbers elsewhere in this file before this section are on the
  earlier 2,000** (0.770 / 0.838) and must not be quoted next to these.
- **Panel a has intervals.** Corpus sizes are 10, 100, 200, 400, 800, 1,600 and
  2,060, each below the full corpus fitted on 20 random draws
  (`--stages scaling-draws`). The panel starts at 100 (author's choice): lines
  at the mean of draws, and a band on the all-participants line only, the 99%
  t confidence interval of that mean -- not the spread of draws, which is
  ~3x wider and is what the text's "95% of draws" refers to. The
  gain is quoted from 10 participants (+0.12, 0.647 -> 0.771) and the crossing
  of the same ridge at N ~ 450 on the mean curve. Small corpora are wide (95%
  of draws at N = 100: 0.54-0.70) and the mean is not monotone between 10 and
  100; do not describe the curve as rising from the first point.
- **A QA-gated corpus (1,865 / 570) was fitted the night before by mistake**
  and is archived (`results/archive/2026-10-06_*_qa_gated`,
  `paper/prev_2026-10-05/main_qa_gated_corpus.tex`); it is not what the author
  asked for. The Data section is back to "labelled on thumbnails".

## What changed on 5 October 2026

- **Panel a compares like with like**: the supervised line is the *same* ridge
  readout (+-1 TR, protocol penalty grid) on voxel block means, 0.747 (2x2x2);
  dashed lines repeat both on each dataset's 80% most reliable participants
  (0.802 against 0.768). PCA, the supervised band and the +-1 TR ablations are
  out of the figure.
- **Table 1: every base with every readout** (ridge +-1 / no context / +-2 TR,
  PLS-64, MLP; least squares in the caption). Ours is the best base under its
  best readout at sub-TR median, mean and 1-TR. On the sub-TR median under the
  same readout it trails corpus PCA by 0.005 with no context and ties it at
  +-2 TR -- do not claim "best in every row".

- **Figure is three panels in one row** (`--panels not`): corpus size, labelled
  datasets, and the confidence. The every-dataset scatter, the decoding-scheme
  stems and the published-CNN panel are now sentences.
- **A "Data" section** replaces "The question" (whose two sentences duplicated
  the summary; its citations moved there): 2,394 OpenNeuro datasets listed, 912
  with a QA sample, 697 pass; 2,064 eligible participants (654 datasets); the
  basis uses 2,000 from 649 datasets (597 passing QA); 9 labelled datasets, 337
  participants; 658 in all. Numbers from `corpus_stats.json`
  (`--stages corpus-stats`).
- **DeepMReye 1.0 is quoted as the mean over the three labelled datasets it
  was not trained on** (`dsL07`, `dsL08`, `dsL11`, one checkpoint): 0.483
  against 0.566. The earlier "0.671 vs 0.625" was the median over the same
  three, not an average.
- **`dsL06` is described as nine EPI sequences**, as in the DeepMReye paper's
  dataset 6, not "sequence memory".

**Do not write "manually checked" yet.** The label log attributes hand labels
to 191 of the 912 QA-labelled datasets (58 of the 649 in the corpus); 197 corpus
datasets carry auto-labeller labels and 342 carry labels of unrecorded origin,
and 52 corpus datasets (71 participants) failed QA. Details in
`corpus_stats.json` (`qa_label_sources`, `qa_provenance_by_accession`).

## What changed on 4 October 2026

- **A sixth panel, (f): a confidence without labels** (`--panels nopqst`). The
  shipped readout applied to each orbit alone; the correlation of the two
  decodings ranks participants. Plotted as accuracy against the share of each
  dataset's participants kept, with an oracle (sorted by true r), the same
  agreement through a random basis, and random picks. The bottom row now splits
  1.45 : 0.72 : 1.0 between the schemes, the CNN and this panel.
- **Text:** one sentence in the summary, one Results paragraph ("It knows
  which participants it fails on"), one caption clause. To stay at two pages:
  "The question" condensed to three lines; the spectrum clause after the
  crossover, the one-ridge-on-all-nine 0.778 parenthetical, the
  "which variate codes horizontal or vertical" clause and "Low rank buys the
  transfer..." are cut. The previous version is in `paper/prev_2026-10-04/`.
- Numbers: `confidence.json` (`--stages confidence`), snapshotted in
  `paper/data/unlabeled_value/`; the curve is computed in the figure script by
  the stage's own `keep_most_confident`.

## What changed on 1 October 2026

- **Figure** is now five panels (`--panels bimfe`): corpus size against the
  supervised decoder, labelled datasets with the shaded lead over supervision,
  the six decoding schemes as a full-height column, the criterion at matched
  rank, the published CNN. The canonical-spectrum and content-or-transfer
  panels are out; the spectrum is a clause in the text, and content-or-transfer
  is what the scheme panel shows against supervision.
- **The supervised decoder is quoted at its better resolution** (2x2x2): 0.747 /
  0.784 across datasets, crossing at N = 500.
- **"Beats supervision" is scoped to new datasets** everywhere, with the mean
  over datasets (+0.035, CI 0.021-0.065) and 8 of 9 datasets as the evidence.

## Claims to avoid --- each contradicted by a measurement here

- **Do not plot the frozen basis's within-dataset curve next to the supervised
  line.** It fits the readout on the test dataset's own participants (0.830),
  so it is not comparable to a supervised decoder trained on *other* datasets
  (0.747). Its fair counterpart, the voxel ridge fitted inside the dataset,
  reads 0.843. Tried on 5 October, removed.

- **Do not say the confidence predicts how well a new dataset will decode.**
  It ranks datasets at Spearman 0.17, and read as a Spearman-Brown ceiling it
  overestimates every dataset (`dsL08` 0.78 against 0.28): the map error is
  shared by both orbits. It ranks participants *within* a dataset.
- **Do not say it works per volume.** Orbit disagreement at a volume
  correlates 0.02 with that volume's error; nothing tried beats 0.14.
- **Do not say "within 0.002 of an oracle" at any fraction but 80%.** It is
  equal at 50%, 0.005 short at 60%, 0.004 at 75%. And the s.d. of the decoded
  trace ranks participants as well as agreement does; claim "a confidence that
  needs no labels", not "the only one".
- **Do not mention self-training as a use of it.** A student on the decoder's
  own (confident) labels reproduces the decoder exactly.

- **Do not say the bilateral basis beats variance PCA at N = 2,000.** With
  matched context it is +0.016, a tie by our own floor. Say it scales, that it is
  half the size, and that at matched rank it is +0.026 on the median and +0.049
  on the fold mean (0.770 / 0.721 against 0.744 / 0.672 for a whole-mask PCA at
  k = 32). The +0.077 quoted before 30 September was against variance inside one
  orbit and must not be used.
- **Do not say the bilateral basis needs fewer labels than PCA.** With 1, 2, 4,
  8 or 16 labelled participants of a new study the two are within 0.014; their
  predictions correlate at 0.96 and their errors at 0.92. The few-label claim
  that holds is for the frozen decoder as a whole: it is worth two to four of
  the new study's own labelled participants.
- **Do not say the corpus basis needs fewer labels than supervision.** A PCA of
  the K labelled participants' own scans, no unlabelled data anywhere, reads
  0.673 / 0.760 / 0.791 / 0.821 / 0.838 at K = 1 / 2 / 4 / 8 / 16 against
  0.682 / 0.728 / 0.789 / 0.812 / 0.826, and 0.843 against 0.830 with all of
  them. Do not use the stride-4 voxel arm as "supervised": it keeps 233 voxels.
- **Do say it beats supervision, and name the control.** Against a supervised
  decoder trained on the same labelled participants -- ridge on every eye voxel
  0.747 / 0.784 (2x2x2; 0.741 at 3x3x3), PLS 0.752, MLP 0.739 -- `lr-cca` reads
  0.770 / 0.837, and the
  lead grows to 0.11 on the fold mean with one labelled dataset, in every draw.
  Do not call the PCA of the labelled scans (0.766) "supervised": its basis
  sees no labels. It is the no-corpus reference, and it closes the gap from
  four datasets on.
- **Do not say it beats supervision without "on unseen datasets".** Trained and
  tested inside one acquisition -- a participant's own run, or a dataset's other
  participants -- a ridge on every voxel is level or ahead (own run: -0.045 on
  the mean, 0 of 9 datasets favour lr-cca). Across datasets lr-cca leads the
  supervised decoder at its better resolution (2x2x2): 0.770 / 0.837 against
  0.747 / 0.784, +0.035 on the mean [+0.021, +0.065], 8 of 9 datasets; the
  median lead (+0.024) has an interval that touches zero, so quote the mean or
  the dataset count. With one labelled dataset the lead is +0.097, 9 of 9.
- **Do say the corpus stands in for labelled datasets when they are scarce.**
  With one or two labelled datasets `lr-cca` leads a basis fitted on those
  datasets' own scans by 0.05 on the fold mean (0.584 / 0.661 against 0.532 /
  0.616), in all eight draws; +0.02 at four; level from six. This is the only
  accuracy advantage over supervision the data supports, and it is a fold-mean
  statement -- on the median it is +0.045, +0.021, then a tie.
- **Do not say the corpus adds information.** Within a dataset every basis reads
  0.83, and concatenating the corpus basis onto the fold-local one is *worse*
  than the fold-local one alone (0.761 vs 0.766). The defensible claims are
  transfer and no target-study data.
- **Do not put a rate on the labelled-dataset curve.** Four to eight datasets is
  +0.019 on the median with a flat step from four to six; "still rising" is what
  the data supports.
- **Do not say corpus diversity "purges scanner harmonics" or invoke domain
  shift.** Measured and false: proxy A-distance is -0.01, k-means against
  dataset identity scores ARI 0.043, and distance from the corpus does not
  predict the loss.
- **Do not invoke the temporal envelope, or attribute anything to
  hemodynamics.** It described what transfers, not what is decodable, and the
  eyeball signal is eyeball position.
- **Do not centre a submission on VICReg, JEPA, SwAV, deep CCA or an SSL
  leaderboard.** Nine such arms lost, and the supervised non-linear readout does
  not beat ridge even where transfer cannot confound it.
- **Do not call a sub-0.02 LODO difference a win.**

## If the story needs to grow

In order of strength: a tenth verified gaze dataset (the labelled-dataset curve
is the evidence that this is what accuracy scales with); few-shot calibration in
the target study, whose ceiling is the within-dataset 0.830 and which has not
been measured; the criterion-comparison panel promoted to its own result with
the whitening dose-response beside it; and the two one-line ingest additions ---
the per-participant anatomical mean and `SliceTiming`. See "What is left worth
trying" in `FINDINGS.md`.
