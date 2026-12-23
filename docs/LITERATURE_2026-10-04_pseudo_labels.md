# Pseudo-labels and confidence: literature, and what we measured

4 October 2026. Question: are there methods that use a model to label
unlabelled data and train on those labels, and does `lr-cca` have (or can it
get) a measure of how confident it is? Measurements are in `FINDINGS.md`,
"A confidence with no labels, and what pseudo-labels can do with it"
(`--stages confidence` -> `confidence.json`).

## Bottom line

- **`lr-cca` had no confidence; DeepMReye 1.0 did.** Its CNN had a second
  output trained to predict its own Euclidean error ("predicted error"), used
  to report the 80% most reliable participants (r = 0.89 within dataset) and to
  drop the 20-50% least reliable volumes.
- **Added: orbit agreement.** The shipped readout applied to each orbit alone
  gives two decodings that average exactly to the scored one; their correlation
  over a run is the confidence. No labels, no extra fitting. Per participant it
  matches knowing the answer: AUROC 0.93 for each dataset's worst fifth, and
  keeping the 80% most confident gives 0.802 against 0.804 for an oracle
  (0.770 all, 0.768 random).
- **It has two hard limits.** It cannot rank *datasets* (Spearman 0.17): the
  map error that makes a new dataset decode badly is shared by both orbits. And
  nothing ranks *volumes*: the best score, a learned error model trained like
  DME1's, reaches Spearman 0.14 and cuts 12% of the squared error by dropping
  half the volumes, where an oracle cuts 73%.
- **Self-training is a fixed point for a linear decoder.** Measured: a student
  fitted on the decoder's own labels reproduces it to four decimals, with all
  volumes or only the confident half. In the literature, self-training gains
  come from things this setting does not have (thresholded class labels,
  augmentation noise, students with different inputs). The linear form of the
  idea that does work, co-training with two views, is exactly what `lr-cca`
  already is (Kakade & Foster 2007).
- **What pseudo-labels need is information the decoder lacks.** Other viewers'
  decoded gaze as training targets: +0.004 on the fold mean; the same as a
  prior at test time: +0.021. The stimulus (saliency) and the task (a known
  target layout) are the other two sources; both are priors first.

## 1. Methods that train on their own labels

| family | how it works | why it helps there | what it means here |
|---|---|---|---|
| Self-training / pseudo-labelling; Noisy Student (Xie 2020) | a teacher labels unlabelled data; an equal-or-larger student is trained on labelled + pseudo-labelled data with dropout, stochastic depth and RandAugment; iterate | thresholded class labels are a non-linearity; noise forces the student to be invariant to augmentations; a bigger student generalises differently | the teacher's label is a linear function of the student's own features, so the student's best fit *is* the teacher. Measured: identical |
| Confidence rejection, theory (Oymak & Gulcu 2020) | sharp analysis of self-training a linear classifier on Gaussian mixtures | gains come from rejecting low-confidence samples *when the data have a margin*; without one the pseudo-labelled solution is parallel to the original and predicts identically | regression has no margin; our confident-half student is identical to the teacher |
| Semi-supervised regression: COREG (Zhou & Li 2005); UCVME (Dai et al. 2023); heteroscedastic pseudo-labels (NeurIPS 2025) | two kNN regressors with different metrics label for each other, confidence = MSE reduction on labelled neighbours; Bayesian co-trained models with uncertainty consistency and ensembling; a learned per-sample uncertainty by bi-level optimisation | all note regression pseudo-labels have no natural confidence and propagate errors; gains come from disagreement between *different* models | our two views are the orbits, and their disagreement per volume carries nothing (Spearman 0.02); per participant it is the confidence we ship |
| Co-training / multi-view (Blum & Mitchell 1998); multi-view regression via CCA (Kakade & Foster 2007) | two views, each sufficient for the label; with redundancy between views, CCA on unlabelled data then least squares in the low-dimensional space is near-optimal | the unlabelled data find the subspace the views agree on | **this is `lr-cca`**: orbits as views, CCA on 2,000 unlabelled participants, ridge on top. The iterative variant, co-regularised L/R readouts, was measured in September (0.760) |
| Gaze domain adaptation: PnP-GA (Liu et al. 2021) and PnP-GA+; UnReGA (Cai et al. 2023) | an ensemble of gaze networks adapts to a new domain using outlier predictions as noisy labels; source-free: minimise prediction variance on the target and supervise with pseudo-labels, plus image enhancement | deep image models whose features change during adaptation | our features are frozen and linear; the ensemble-variance idea is the per-volume disagreement that measured 0.02 |
| Weak supervision from geometry (Kothari et al. 2021, people looking at each other) | a physical constraint between two people's gaze makes pseudo-labels from video | the constraint is information the single-person model lacks | our analogue is other viewers of the same film: measured, +0.004 as targets, +0.021 as a prior |
| Test-time adaptation for regression: SSA (Adachi et al. 2024) | align the target's feature statistics to the source in the PCA subspace that matters for the output | removes covariate shift | same family as Euclidean alignment, which lost here (0.66-0.74 against 0.770) because paradigms differ in real gaze variance |
| Cross-subject EEG self-training (e.g. CSST) | adversarial alignment, then ensemble-refined pseudo-labels | classification, with a margin | no regression analogue |

## 2. Confidence: what exists

| method | what it estimates | here |
|---|---|---|
| DME1 predicted error | a second network output trained on the Euclidean error | the learned error model (ridge / boosted trees on six per-volume descriptors, nested LODO): Spearman 0.11 / 0.14 per volume |
| Deep ensembles; MC dropout | disagreement between models | a frozen linear readout has one model; the orbits are the two "members" we have |
| Ridge predictive variance (leverage) | distance of an input from the training rows | not run; its isotropic cousin, feature energy, is 0.11 per volume |
| Split-half reliability / noise ceiling | agreement of two independent measurements of the same signal | **orbit agreement**, with the Spearman-Brown ceiling `sqrt(2 rho / (1 + rho))` |
| Conformal prediction: locally weighted (Lei et al. 2018), conformalised quantile regression (Romano et al. 2019) | turns any score into intervals with guaranteed coverage | needs calibration data exchangeable with the test. Across datasets that fails (the ceiling misses by up to 0.5); inside a new study with a few labelled participants it would give honest per-participant intervals |

## 3. What would make pseudo-labels pay

Only labels that know something the decoder does not:

1. **Other viewers** of the same stimulus: done (consensus prior). Better as a
   prior than as training targets.
2. **The stimulus**: a saliency model on the film frames (Sugano-style
   calibration), bounded by other viewers' measured gaze (+0.06 on a
   well-decoded film). Needs the frames.
3. **The task**: snapping decoded gaze to a known target layout in fixation
   paradigms (PEER, HBN) is a hard, classification-like pseudo-label, the one
   case where the self-training theory above predicts a gain.
4. **A student that reads something the teacher cannot use linearly**: a
   non-linear model on raw voxels. Closed by the September arms (gaze is
   linearly accessible; non-linear readouts lose).

What the confidence *is* useful for: per-participant QC and exclusion in a new
study (DME1's 80% rule, at no cost), and picking which unlabelled participants
are worth anything at all. Dropping the least confident *labelled*
participants from the readout's training does nothing (0.773 against
0.767-0.773 for random drops).

## Sources

- [Frey, Nau et al. 2021, DeepMReye (Nat Neurosci); predicted error in Fig. 1c, 2 and Extended Data Figs 1, 4](https://www.nature.com/articles/s41593-021-00947-w) ([author PDF](https://doellerlab.com/wp-content/uploads/2021/11/211109_FreyNau-NatureNeuroscience.pdf))
- [Xie et al. 2020, Self-training with Noisy Student improves ImageNet classification](https://arxiv.org/pdf/1911.04252)
- [Oymak & Gulcu, Statistical and algorithmic insights for semi-supervised learning with self-training](https://arxiv.org/pdf/2006.11006)
- [Zhou & Li 2005, Semi-supervised regression with co-training (COREG, IJCAI)](https://ai.nju.edu.cn/lim/publications/ijcai05.pdf)
- [Dai, Li & Cheng 2023, UCVME: semi-supervised deep regression with uncertainty consistency and variational model ensembling (AAAI)](https://arxiv.org/abs/2302.07579)
- [Semi-supervised regression with heteroscedastic pseudo-labels (NeurIPS 2025)](https://arxiv.org/html/2510.15266)
- [Kakade & Foster 2007, Multi-view regression via canonical correlation analysis (COLT); see also Foster, Kakade & Zhang, multi-view dimensionality reduction via CCA](http://tongzhang-ml.org/papers/tr-multiviewcca.pdf)
- [Liu et al. 2021, Generalizing gaze estimation with outlier-guided collaborative adaptation (PnP-GA, ICCV)](https://arxiv.org/abs/2107.13780); [PnP-GA+ (TPAMI 2024)](https://www.computer.org/csdl/journal/tp/2024/05/10378867/1TmeI26EYOk)
- [Cai et al. 2023, Source-free adaptive gaze estimation by uncertainty reduction (UnReGA, CVPR)](https://openaccess.thecvf.com/content/CVPR2023/papers/Cai_Source-Free_Adaptive_Gaze_Estimation_by_Uncertainty_Reduction_CVPR_2023_paper.pdf)
- [Kothari et al. 2021, Weakly-supervised physically unconstrained gaze estimation (CVPR)](https://arxiv.org/pdf/2105.09803)
- [Adachi et al. 2024, Test-time adaptation for regression by subspace alignment](https://arxiv.org/pdf/2410.03263)
- [Rethinking self-training based cross-subject domain adaptation for SSVEP classification](https://arxiv.org/html/2601.21203)
- [Romano, Patterson & Candès 2019, Conformalized quantile regression](https://arxiv.org/pdf/1905.03222); [Lei et al. 2018 locally weighted conformal, as compared in](https://onlinelibrary.wiley.com/doi/am-pdf/10.1002/sta4.261)
- [Lakshminarayanan et al. 2017, Deep ensembles](https://arxiv.org/pdf/1612.01474)
