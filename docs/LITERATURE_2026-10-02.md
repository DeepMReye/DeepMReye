# What else is out there? Literature, viewing priors, and what we tested

2 October 2026. A survey of MR-based gaze decoding and of the "viewing prior"
literature, read against what this repo has already measured, with the
experiments run the same night. Numbers are sub-TR median over the nine
leave-one-dataset-out folds unless marked; "mean" is the mean over datasets.
Every number from this repo is regenerable (`FINDINGS.md`, "Viewing priors").

## Bottom line

1. **Nobody in the literature has a better zero-shot decoder to borrow.** The
   field is PEER (SVR on eye voxels, needs a per-participant calibration scan),
   DeepMReye (CNN, needs training data or its released weights), MRGazer
   (CNN in individual space) and MRGazerII (eye-movement *state*, not
   position). Every recent evaluation of a pretrained model on a new dataset
   reports individual-level correlations around 0.3; the frozen bilateral basis
   transfers at 0.77 here. lr-cca is not obviously beatable from the
   literature on its own terms -- and this repo has closed most of the
   representation and readout space directly.
2. **Viewing priors help, but only where viewers share a stimulus clock**, and
   on this corpus that is two films and one task whose labels *are* its
   targets. Measured tonight: other viewers' decoded gaze adds about +0.02 on
   the mean over datasets (+0.08 to +0.11 on the worst fold, the 7T film), for
   our decoder and for the supervised one alike. A perfect stimulus-derived
   prior is bounded at +0.06 on a well-decoded film.
3. **The largest untapped lever is still labelled acquisitions**, and three
   sizeable public ones are not in the corpus: HCP 7T movie watching (176
   participants with EyeLink), the NKI naturalistic-viewing EEG-fMRI set (22
   with EyeLink), and HBN's PEER calibration scans (target-labelled, three
   sites, two scanner models).

## 1. The field

| work | input | method | needs from the target study | reported |
|---|---|---|---|---|
| Tregellas et al. 2002 | EPI around eyes and optic nerve | local registration parameters | -- | detects pursuit vs rest |
| LaConte et al. 2006/2007, PEER | eye-orbit voxels | SVR per participant | a 1.5-min fixation calibration scan | TR-level gaze |
| Son et al. 2020 (Cereb Cortex) | PEER on HBN, 448 children | SVR | calibration scan | validated against eye tracking in 5 people; head motion is the main failure |
| Frey, Nau et al. 2021 (Nat Neurosci), DeepMReye | eyeball voxels, template space | 3-D CNN | training data, or released weights | sub-TR gaze in held-out participants |
| Wu et al. 2024 (J Neural Eng), MRGazer | eyeballs extracted in individual space | ResNet, no co-registration | training data | 2.04 deg vs 2.89 deg for the co-registration route |
| MRGazerII (2025) | 6 eyeball slices, HCP 7T movies | ResNet-CBAM + Transformer | training data | eye-movement *state*: accuracy 0.48; fixation r 0.28, blink r 0.46 |
| fMRI gaze during movies (Psychoradiology 2026; bioRxiv 2026.01.10) | eye mask, pretrained DeepMReye | none (zero-shot) | nothing | individual r about 0.24-0.37; **group-averaged r 0.73-0.90** |
| MoCET (Nat Commun 2025) | camera eye tracking, motion correction | -- | -- | pretrained DeepMReye failed on their data without fine-tuning (6.2 deg vs 0.5-0.9 deg retrained) |

What this says for us:

- **Zero-shot transfer is the open problem everywhere.** The two independent
  zero-shot evaluations of DeepMReye (MoCET; the 2026 movie paper) both find
  it weak on a new acquisition; that is the gap a frozen, corpus-fitted basis
  closes. It is worth citing both in the paper's motivation.
- **Group averaging is the literature's own viewing prior.** The 2026 paper
  gets r 0.73-0.90 by averaging decoded gaze across viewers of the same film,
  against about 0.3 per person. That is the stimulus-locked part of gaze, and
  it is what we turned into a per-participant prior below.
- **Individual-space processing** (MRGazer) is the one architectural claim we
  have not reproduced. This repo's registration-shift oracle found +0.011 of
  headroom, so expect little, but the 7T fold (`dsL08`, "worst registration
  in the corpus") is where it would show.
- **Eye-movement state** (MRGazerII: fixation / saccade / blink at
  tens-of-milliseconds) is a different target from position. Blink detection at
  r 0.46 is a cheap add-on if anyone needs it.

## 2. Viewing priors: four kinds

### 2a. Other viewers (inter-subject / consensus priors)

*Literature.* Films synchronise gaze across viewers (Hasson et al.; Dorr et
al. 2010, "Variability of eye movements when viewing dynamic natural
scenes"): adults fixate the same places at the same time, more so for edited
Hollywood film than for street scenes. The 2026 movie paper exploits exactly
this by averaging.

*Here.* Gaze is shared across participants at matched TRs in three datasets
only: `dsL01` (ISC 1.000 -- its labels are the target sequence), `dsL08`
studyforrest (0.70), `dsL11` Back to the Future (0.74). Everything else
randomises stimulus order per participant (ISC -0.01 to 0.11).

*Tested.* Each participant's decoded trace mixed with the mean of the
others' decoded traces -- label-free, applied after the readout:

| | median / 1-TR / mean | `dsL08` | `dsL11` |
|---|---|---|---|
| `lr-cca` | 0.770 / 0.837 / 0.721 | 0.283 | 0.671 |
| `lr-cca` + consensus | 0.776 / 0.839 / 0.742 | 0.360 | 0.691 |
| supervised voxels | 0.747 / 0.784 / 0.686 | 0.213 | 0.615 |
| supervised + consensus | 0.747 / 0.810 / 0.707 | 0.260 | 0.655 |

It helps both decoders equally, so it is a deployment option for any
shared-stimulus study, not an argument for the basis.

*Also tested, and worse:* denoising the *features* by their shared response
across viewers (SRM / multi-set CCA; Chen et al. 2015's shared response model,
hyperalignment). It is perfect on `dsL01` and hurts both films: what viewers'
eyeball features share is not mostly gaze, while what their decoded gaze
shares is.

### 2b. The stimulus (saliency priors)

*Literature.* Calibration-free gaze estimation from saliency is an
established idea: Sugano et al. (CVPR 2010; PAMI 2013) treat the video's
saliency map as a probability distribution over gaze and learn the eye-image
-> gaze map from it (about 3.5-6 deg); Chen and Ji (probabilistic gaze without
personal calibration); SalGaze (ICCVW 2019) personalises a gaze estimator with
saliency. Saliency models themselves: DeepGaze IIE / III (static images, with
scanpath history), and for video ViNet / OFF-ViNet, TMFI-Net, the AIM 2024
video saliency challenge (transformer-based winners on DHF1K-style data).

*Here.* The upper bound for any stimulus-derived prior is other viewers'
*measured* gaze at the same moment. Used as the prior:

| | decoded | prior only | decoded + prior |
|---|---|---|---|
| `dsL08` studyforrest, 7T | 0.281 | 0.614 | 0.484-0.562 |
| `dsL11` Back to the Future | 0.677 | 0.655 | **0.738** |

So on a well-decoded film a perfect prior adds +0.06, and on a poorly decoded
one it does most of the work. A real saliency model is well below this bound.
Two practical routes:

- **Normative eye tracking of the same film.** studyforrest has a separate lab
  group of 15 viewers with EyeLink on the same movie (Hanke et al. 2016, Sci
  Data); HBN and the NKI set share *The Present* and *Despicable Me*. A prior
  built from them is the bound above, minus timing alignment.
- **A video saliency model** (ViNet, TMFI-Net) run on the stimulus frames.
  Needs the frames, which for these two films are copyrighted and not in the
  corpus.

The original idea of Sugano et al. is the more interesting long-term one:
saliency as *weak supervision for the readout* on unlabelled naturalistic
datasets, i.e. calibrating the frozen basis's readout on a new film study with
no eye tracker at all. That turns every unlabelled movie fMRI dataset into a
weakly labelled one -- which is the labelled-acquisition axis again, the one
still rising.

### 2c. The task (known target layout)

PEER calibration and guided-fixation paradigms show targets on a known grid.
A prior that knows the grid (snap to it, or an HMM over target positions) will
look excellent on `dsL01` -- but `dsL01`'s labels *are* the targets, so the
gain there is circular. On the datasets with real eye tracking the layouts are
not discrete (`dsL07` calibration: 2,130 distinct 0.1-deg positions). Not worth
building for this corpus; worth knowing that **`dsL01` scores
following-the-target, not eye tracking**, and that it is 40% of the training
rows.

### 2d. Dynamics (scanpath / temporal priors)

Already measured in this repo (September): GP, OU, Wiener, splines, GRU and
transformer sequence decoders, and transformer priors pretrained on corpus
traces. The best label-free temporal stage was +0.024 and inconsistent across
folds; "a viewing prior from eight paradigms does not reach a ninth". DeepGaze
III's ablations point the same way: scene content beats scanpath history in
predicting the next fixation. Temporal priors without the stimulus are closed.

## 3. Other things we might be missing

| idea | literature | status here |
|---|---|---|
| Domain alignment of features per acquisition | Euclidean alignment (He & Wu 2019), Riemannian re-centering; the BCI standard for cross-subject transfer | **tested tonight: hurts** (0.657-0.744 vs 0.770) -- paradigms differ in gaze variance and whitening erases it |
| Shared-response / hyperalignment across viewers | Haxby 2011; Chen et al. 2015 (SRM) | **tested tonight: hurts on films** |
| Individual-space eyeball extraction | MRGazer 2024 | not tested; registration oracle says little headroom |
| Eye-movement state at sub-TR | MRGazerII 2025 | different target |
| Slice-timing sub-TR resolution | (PEER/DeepMReye use volume or learned sub-TR outputs) | blocked on storing `SliceTiming` at ingest (FINDINGS) |
| Self-supervised fMRI foundation models | BrainLM, Brain-JEPA | nine SSL encoders measured here; none beat the linear basis |
| **More labelled acquisitions** | HCP 7T movies (EyeLink, 176 participants, 931 valid runs); NKI naturalistic viewing EEG-fMRI (22, EyeLink); HBN PEER calibration (target labels, 3 sites, Trio + Prisma); studyforrest lab group | **not in the corpus; the axis that is still rising** |

## 4. Is lr-cca the best we can do?

On the representation: as far as this corpus and the literature can tell,
yes. Every linear basis holds the same gaze inside a dataset; non-linear
readouts, nine self-supervised encoders, deep CCA, temporal models,
alignment and denoising across viewers have all been measured and lost or
tied. The literature offers no zero-shot decoder that transfers better, and
two independent papers show the published CNN failing to.

On the system: no. Three levers remain, in order of expected size:

1. **Labelled acquisitions.** HCP 7T alone would add a 7T acquisition with
   ~180 participants -- the field strength where we are worst (`dsL08` 0.28).
   Ingest cost: HCP data-use agreement and the AWS bucket, then the existing
   pipeline.
2. **Stimulus priors for naturalistic studies**, as a deployment option: other
   viewers' decoded gaze now (+0.02 mean, +0.08-0.11 on the worst fold, ready
   to ship as `consensus_prior`), normative eye tracking or a video saliency
   model next (bounded at +0.06 on a good film, much more on a bad one).
3. **Saliency as weak supervision** for the readout on unlabelled film
   datasets (Sugano-style) -- the one idea here that could grow the labelled
   axis without new eye tracking.

## Sources

- [Frey, Nau et al. 2021, Magnetic resonance-based eye tracking using deep neural networks (Nat Neurosci)](https://www.nature.com/articles/s41593-021-00947-w)
- [Son et al. 2020, Evaluating fMRI-based estimation of eye gaze during naturalistic viewing (Cereb Cortex)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7132907)
- [Wu et al. 2024, MRGazer (J Neural Eng)](https://iopscience.iop.org/article/10.1088/1741-2552/ad6185) and [arXiv](https://arxiv.org/abs/2311.13372)
- [MRGazerII: camera-free decoding of eye movements from fMRI](https://journal.psych.ac.cn/xlkxjz/EN/abstract/abstract6955.shtml)
- [fMRI-based prediction of eye gaze during naturalistic movie viewing (bioRxiv 2026)](https://www.biorxiv.org/content/10.64898/2026.01.10.698820v1.full) and [Psychoradiology](https://academic.oup.com/psyrad/article/doi/10.1093/psyrad/kkag026/8719010)
- [Motion-corrected eye tracking (MoCET), Nat Commun 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12848023/)
- [Tregellas / LaConte, as cited in the DeepMReye preprint](https://www.biorxiv.org/content/10.1101/2020.11.30.401323v1.full)
- [Dorr et al. 2010, Variability of eye movements when viewing dynamic natural scenes](https://www.researchgate.net/publication/47156165_Variability_of_eye_movements_when_viewing_dynamic_natural_scenes)
- [Sugano et al., Calibration-free gaze sensing using saliency maps (CVPR 2010)](https://www.semanticscholar.org/paper/Calibration-free-gaze-sensing-using-saliency-maps-Sugano-Matsushita/5997a78a27c084c310109d0ea51286e3bbe88b1c) and [PAMI version](http://cvl.ist.osaka-u.ac.jp/user/matsushita/papers/Sugano_pami2011.pdf)
- [SalGaze, ICCVW 2019](https://openaccess.thecvf.com/content_ICCVW_2019/papers/GAZE/Chang_SalGaze_Personalizing_Gaze_Estimation_using_Visual_Saliency_ICCVW_2019_paper.pdf)
- [A probabilistic approach to online eye gaze tracking without personal calibration](https://www.researchgate.net/publication/269933318_A_Probabilistic_Approach_to_Online_Eye_Gaze_Tracking_Without_Personal_Calibration)
- [DeepGaze III (JoV)](https://jov.arvojournals.org/article.aspx?articleid=2778776)
- [AIM 2024 challenge on video saliency prediction](https://arxiv.org/pdf/2409.14827); [OFF-ViNet](https://www.researchgate.net/publication/380139049_OFF-ViNet_Optical_Flow-Based_Feature_Warping_ViNet_for_Video_Saliency_Prediction_Considering_Future_Prediction)
- [Fast shared response model for fMRI](https://arxiv.org/pdf/1909.12537); [hybrid hyperalignment](https://www.sciencedirect.com/science/article/pii/S1053811921002524)
- [He & Wu, Euclidean-space data alignment for BCI transfer](https://www.researchgate.net/publication/332747513_Transfer_Learning_for_Brain-Computer_Interfaces_A_Euclidean_Space_Data_Alignment_Approach); [systematic evaluation of EA](https://arxiv.org/pdf/2401.10746)
- [studyforrest simultaneous fMRI and eye gaze (Hanke et al. 2016)](https://www.nature.com/articles/sdata201692); [eye-movement labels incl. lab group](https://github.com/psychoinformatics-de/studyforrest-data-eyemovementlabels)
- [HCP 7T movie eye tracking, as used in Finn & Bandettini 2021](https://www.biorxiv.org/content/10.1101/2020.08.23.263723v1.full)
- [NKI naturalistic viewing EEG-fMRI dataset (Sci Data 2023)](https://www.nature.com/articles/s41597-023-02458-8)
- [HBN MRI protocol (PEER)](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/MRI_Protocol.html)
