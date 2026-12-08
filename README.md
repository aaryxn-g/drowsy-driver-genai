# Reenactment-Based Synthetic Video for Drowsiness Detection

Generative AI course project. Aaryan Gupta (2023A7PS0360U), BITS Pilani Dubai Campus.

A complete pipeline that detects driver fatigue from facial video, generates synthetic drowsy-driver
footage by transferring real eyelid behaviour onto synthetic identities, and measures how much of
the drowsiness signal actually survives the transfer.

---

## Headline results

| | Value |
|---|---|
| Binary alert vs drowsy, AUC | **0.938** [0.896, 0.972] |
| Average precision | 0.951 [0.917, 0.978] |
| False-alarm rate at the chosen operating point | **8.3%** at 79.0% drowsy recall |
| 3-class video accuracy, subject-independent | 61.2% [55.2, 67.3] |
| Published baseline on the same folds | 65.2% HM-LSTM, 57.8% human observers |
| Generator fidelity, PERCLOS rank correlation vs driver | **1.000** |
| Cross-dataset transfer, UTA to NTHU and back | 66.1% and 67.2%, AUC 0.883 and 0.733 |
| External validation, glasses effect on NTHU (paired, n=18) | p = 0.0028 |

Evaluation is leave-one-fold-out on UTA-RLDD's five official folds with subject-level folds
enforced in code. Every interval is a subject-level bootstrap. 373 tests pass.

<p align="center">
  <img src="phase7_writeup/figures/fig8_roc.png" width="600" alt="ROC curve, AUC 0.938">
</p>

---

## System architecture

```mermaid
flowchart TD
  A[Driver video] --> B[MediaPipe Face Landmarker<br/>478 landmarks, VIDEO mode]
  B --> C[Geometry<br/>EAR · MAR · head pose via solvePnP]
  C --> D[Per-subject normalisation<br/>openness from the subject's own alert video]
  D --> E[Closure events<br/>hysteresis + depth gate]
  E --> F[60 s windows, 30 s stride<br/>PERCLOS · blinks · velocities]
  F --> G[Gradient-boosted classifier<br/>subject-level folds]

  D -.->|drowsiness cue| H[Driving template<br/>per-frame eye ratios]
  I[Synthetic identity] --> J[LivePortrait reenactment<br/>stitching + eye retargeting]
  H --> J
  J --> K[Per-identity calibration<br/>transfer function]
  K --> L[Synthetic drowsy clip]
  L --> B
```

### Part 1: the detector

**Landmarks.** MediaPipe Face Landmarker, tasks API, 478 points with iris refinement, run in VIDEO
mode with one landmarker instance per video so tracking state never leaks between subjects.

**Geometry.** Eye aspect ratio following Soukupová and Čech, using six points per eye. Mouth aspect
ratio averaged over three vertical lip pairs rather than one, which makes it far less jumpy during
speech. Head pose from `cv2.solvePnP` against a six-point canonical face model, with the model
corrected to OpenCV's Y-down camera frame. The widely copied Y-up version returns a pitch near 180
degrees for a frontal face, which sits exactly on the angle wrap and destroys pitch variance during
an ordinary nod.

**Per-subject normalisation, the load-bearing idea.** EAR is rescaled to a 0 to 1 openness scale
against percentiles of that subject's own eye, so a threshold means the same thing for a wide-eyed
and a narrow-eyed driver. The open baseline is taken from the subject's **alert** recording and
reused for their drowsy recordings. Taking it within each video would silently rescale the problem
away, because a drowsy video may never contain a fully open eye. Independent work on this dataset
measures this choice at roughly forty accuracy points.

**Event detection.** A closure event opens when openness falls below 0.45 and closes when it rises
back above 0.60. The hysteresis gap stops a noisy signal hovering at one threshold from registering
dozens of events. An event must also reach at least 70% shut to count, otherwise a baseline drift
or a squint registers as one enormous microsleep. Events are banded into blinks (under 0.40 s),
long closures (under 1.00 s) and microsleep candidates.

**Features.** PERCLOS80 and PERCLOS70 (the fraction of time the eye is at least 80% or 70% closed),
mean and maximum openness, blink rate, mean blink duration, eyelid closing and reopening speeds,
long closures and microsleeps per minute, and head-pose variability. Aggregated over 60-second
windows at a 30-second stride, with windows below 70% tracking coverage dropped and counted rather
than silently averaged over the few tracked frames.

**Classification.** Histogram gradient boosting with a logistic-regression reference, trained on
UTA-RLDD's five official folds with every subject in exactly one fold. Window predictions are
combined to a video verdict by majority vote.

### Part 2: the generator

**Reenactment.** LivePortrait drives a still synthetic portrait from a real driver's video using
implicit keypoints, with the stitching and eye-retargeting modules enabled so eyelid motion can be
controlled independently of the rest of the face.

**Driving templates.** Rather than feeding whole driver videos, per-frame eye-closure ratios are
extracted from real drowsy clips into a template, so the drowsiness cue is separated from the
driver's identity, lighting and background before it reaches the generator.

**Per-identity calibration.** Commanding a given eye ratio does not produce the same measured
closure on every synthetic face. A calibration ramp sweeps each identity from open to fully shut
and fits a transfer function mapping commanded ratio to measured EAR, so a target PERCLOS can be
requested and actually hit.

<p align="center">
  <img src="phase2_generator/pilot/calibration/transfer_functions.png" width="520" alt="Per-identity eye transfer functions">
  <br><em>One transfer function per synthetic identity. The curves are close but not identical, which is why calibration is per identity.</em>
</p>

**Quality gates.** Each stage has a pre-registered pass criterion checked before the next stage is
built: Gate 3 on whether PERCLOS rises monotonically across the three label classes, Gate 4 on
whether a synthetic clip reproduces its driver's eye-closure statistic, and two QC pilots on the
production configuration.

### Part 3: evaluation

Subgroup auditing across skin tone (computed from the Individual Typology Angle in CIELAB rather
than self-declared), age, gender presentation and glasses. Every measured gap is compared against
a null built by shuffling the group labels, with subject-level bootstrap intervals and an explicit
power analysis. External validation runs the unchanged pipeline over 72 infrared NTHU-DDD videos
with 18 subjects recorded both with and without glasses.

---

## What the generator produces

The calibration sweep, one row per synthetic identity, from open to fully closed. These are
generated faces; no dataset participant appears anywhere in this repository.

<p align="center">
  <img src="phase2_generator/pilot/calibration/calibration_contact_sheet.jpg" width="680" alt="Four synthetic identities under a calibrated eye-closure sweep">
</p>

Getting there took three attempts, and the progression is the clearest single picture of the
engineering. Each point is one generated clip: the x axis is the real driver's eye-closure
statistic, the y axis is the synthetic clip's. Points on the dashed line mean the synthetic clip
reproduces its driver exactly.

<p align="center">
  <img src="phase7_writeup/figures/fig6_stage_c_scatter.png" width="560" alt="Three generator stages against ground truth">
</p>

- **Orange, the first pilot.** Flat near zero. The generated eyes barely close no matter how drowsy
  the driver is.
- **Green, eye retargeting alone.** No better. Turning the retargeting module on is not enough.
- **Blue, calibrated.** On the line, across the full range, up to PERCLOS 0.76.

That is a rank correlation of 1.000 against ground truth. The generator reproduces the cue it was
asked to reproduce.

---

## What the project establishes

**1. Fidelity on the conditioned cue does not imply label utility.** This is the central result.
The generator reproduces each driver's eye-closure statistic almost exactly, and the detector still
reads the synthetic clips 22.4 points worse than the real clips that drove them. Three candidate
mechanisms were pre-registered and tested, and all three were rejected. Measuring both axes
separately is what makes the dissociation visible.

**2. Subgroup fairness claims need far more subjects than this field usually has.** Detecting a
10-point gap at 80% power needs roughly 110 subjects per group. With 60 subjects the study has 16
to 25% power, so a null result carries no information about fairness. The closest published work on
bias in drowsiness detection reports no subgroup accuracy numbers at all.

**3. Pairing recovers what recruiting cannot.** A paired 18-subject measurement on NTHU-DDD finds a
real glasses effect at p = 0.0028 that the unpaired audit scored as nothing. Design beats sample
size here.

**4. The eye-closure feature transfers across datasets and sensors; the decision threshold does
not.** Trained on one dataset and tested on the other, the model clears its bar in both directions.
But the UTA-trained model calls 82% of NTHU videos drowsy and the NTHU-trained model calls 21% of
UTA videos drowsy. Ranking transfers, calibration must be redone per deployment.

**5. Roughly one driver in seven shows no eyelid signal at all.** Eight of 60 subjects have no
PERCLOS rise between alert and drowsy. Few-shot personalisation at k = 1, 2, 4 and 8 did not change
it. This is a ceiling on every eye-based detector on this dataset, not a property of this model.

---

## How the Generative AI course concepts were used

- **The four evaluation axes for synthetic data**, fidelity, diversity, utility via
  train-on-synthetic-test-on-real, and privacy. This project measures fidelity and utility
  independently and shows that they come apart. That dissociation is the central contribution.
- **Conditional generation.** Clips are conditioned on an identity and on a drowsiness cue drawn
  from a real driver, not sampled unconditionally.
- **Identity and motion disentanglement.** Reenactment only works when expression and head motion
  separate cleanly from identity, which is exactly what the stitching and retargeting modules are
  for, and where the residual failure appears to live.
- **Privacy as a motivation for synthetic data.** The source datasets cannot be redistributed,
  which is precisely the problem synthetic data is meant to solve, encountered in practice.
- **Responsible-AI evaluation.** Chance baselines from label shuffling, subject-level bootstrap
  intervals, and an explicit power analysis rather than a bare fairness metric.

---

## Repository layout

```
phase0_scoping/            literature, dataset access, compute plan, dataset decision
phase1_baseline/           the detector
  src/                     extraction, geometry, blinks, aggregation, subgroups, detector, audits
  tests/                   373 tests
  results/                 every CSV and JSON the report cites
phase2_generator/          the reenactment generator
  gen/                     pipeline, calibration, QC gates, stage runners
  pilot/                   pilot runs, synthetic identities, contact sheets, per-stage results
phase3_synthetic_dataset/  dataset construction
phase4_retraining_sweep/   real-to-synthetic ratio sweep
phase5_stress_test/        cross-dataset and sensor stress tests
phase6_responsible_ai/     fairness, false alarms, privacy
phase7_writeup/
  report.md                full report, ~19,900 words, every number sourced to a file
  sota_comparison.md       literature evidence pack
  figures/                 figures 1 to 11, generated from committed results only
docs/                      project plan, prompt libraries, provenance records
scripts/                   server setup and run scripts
PROJECT_TRACKER.md         decision log: every design choice with its reason and date
```

Start with `phase7_writeup/report.md`. `PROJECT_TRACKER.md` is the decision log, including every
pre-registered criterion and its outcome.

---

## Reproducing

```bash
# Python 3.13
cd phase1_baseline
pip install -r requirements.txt
PYTHONNOUSERSITE=1 python -m pytest tests -q
```

With the datasets in place:

```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 python -m src.extract --root <path-to-UTA-RLDD>
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 python -m src.detector
```

Both environment variables matter. A user-site package shadowing the pinned environment was found
to move a headline accuracy by up to 2.7 points through floating-point CSV parsing alone, and
single-threaded fitting removes run-to-run variation in the gradient-boosted model. Figures
regenerate with `python phase7_writeup/make_figures.py`.

---

## Data, licensing and privacy

This project uses **UTA-RLDD** (60 subjects, 180 videos) and **NTHU-DDD** (72 videos, 18 subjects,
infrared). Both are licensed for research use only and **neither may be redistributed**.

No video, frame, per-frame feature table, annotation file or participant image appears in this
repository. Only aggregate per-video and per-window features and the results computed from them.
Every face image here is a generated synthetic identity.

Access must be requested from the dataset owners. See
`phase0_scoping/dataset_access_requests.md`.
