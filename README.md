# Reenactment-Based Synthetic Video for Drowsiness Detection

**What transfers, what does not, and why not.**

Generative AI course project. Aaryan Gupta (2023A7PS0360U), BITS Pilani Dubai Campus.

---

## What this project is

Driver fatigue datasets are small and demographically skewed. The idea was to close that gap
synthetically: take real drowsy drivers, transfer their eyelid behaviour onto demographically
varied synthetic identities with a face-reenactment model, add the generated clips to the
training set, and measure whether the detector's subgroup accuracy gaps shrink.

Two things had to be true for that to work. The subgroup gap had to be measurable, and the
generated clips had to carry the drowsiness label they were built from. Both were tested before
the retraining sweep was built, and **neither held**. What the project delivers instead is a
working detector, a working generator, and a measured account of exactly why the premise fails.

The headline is not an accuracy number. It is that **fidelity on the conditioned cue does not
imply label utility**: the generator reproduces each driver's eye-closure statistic at a rank
correlation of 1.000 against ground truth, and the detector still reads its clips 22.4 points
worse than the real clips that drove them.

---

## Results

| | Value |
|---|---|
| Binary alert vs drowsy, AUC | **0.938** [0.896, 0.972] |
| Average precision | 0.951 [0.917, 0.978] |
| False-alarm rate at chosen operating point | **8.3%** at 79.0% drowsy recall |
| 3-class video accuracy (subject-independent) | 61.2% [55.2, 67.3] |
| Published baseline on the same folds | 65.2% (HM-LSTM), 57.8% (human observers) |
| Synthetic-vs-real label-consistency loss | 22.4 points, against a pre-registered allowance of 10 |
| Generator fidelity, PERCLOS rank correlation | 1.000 |

Evaluation is leave-one-fold-out on UTA-RLDD's five official folds, with subject-level folds
enforced in code. Every confidence interval is a subject-level bootstrap.

<p align="center">
  <img src="phase7_writeup/figures/fig8_roc.png" width="600" alt="ROC curve, AUC 0.938"><br>
  <em>Binary discrimination is where the detector is strong. The three-class boundary is what is hard.</em>
</p>

### What the project establishes

**1. Driver fidelity is not label consistency.** The final generator configuration reproduces the
driver's eye-closure statistic almost exactly, and the detector still classifies the synthetic
clips at 42.6% against 65.0% for the real clips that drove them. Three candidate mechanisms for
that loss were pre-registered and all three were rejected. The loss is robust and its cause is
unidentified. Said plainly rather than papered over.

**2. Sixty subjects cannot establish the gap the method was meant to close.** No demographic axis
shows a gap larger than shuffling the group labels produces, for the primary detector. Detecting
a 10-point gap at 80% power would need roughly 110 subjects per group; this study had 16 to 25%
power. The null is a power failure, not evidence of fairness.

**3. That claim is demonstrated, not asserted.** A paired 18-subject measurement on NTHU-DDD finds
a real glasses effect at p = 0.0028 that the same audit scored as nothing. Pairing within subject
recovered what recruiting more subjects was supposed to buy.

**4. The feature itself transfers; the threshold does not.** Trained on one dataset and tested on
the other, a model on seven eye-level features passes its pre-registered bar in both directions
(66.1% and 67.2%, AUC 0.883 and 0.733). But the UTA-trained model calls 82% of NTHU videos drowsy
and the NTHU-trained model calls 21% of UTA videos drowsy. Ranking transfers, calibration does not.

**5. One driver in seven never shows drowsiness in their eyelids.** Eight of the 60 subjects have
no PERCLOS rise at all between alert and drowsy, and the detector gets 0 of their 40 drowsy videos
right. Few-shot personalisation at k = 1, 2, 4 and 8 did not move that figure. This is a ceiling
set by the data, tested deliberately and not broken.

<p align="center">
  <img src="phase2_generator/pilot/calibration/calibration_contact_sheet.jpg" width="640" alt="Four synthetic identities under a calibrated eye-closure sweep"><br>
  <em>The generator: one calibrated eye-closure sweep across the four synthetic identities.
  These are generated faces. No dataset participant appears anywhere in this repository.</em>
</p>

---

## How the Generative AI course concepts were used

- **Synthetic data evaluation axes.** The course frames synthetic data on fidelity, diversity,
  utility (train-on-synthetic-test-on-real) and privacy. This project measures fidelity and
  utility independently and shows that they come apart. That dissociation is the central result.
- **Conditional generation.** Clips are conditioned on an identity and on a drowsiness cue taken
  from a real driver, rather than sampled unconditionally.
- **Identity and motion disentanglement.** Face reenactment only works if expression and head
  motion separate cleanly from identity. The failure mode found here, calm synthetic faces reading
  as drowsy, is a disentanglement-leakage story.
- **Privacy as a motivation for synthetic data.** The project ran into this for real: the source
  datasets cannot be redistributed, which is precisely the problem synthetic data is supposed to
  solve.
- **Responsible-AI evaluation.** Subgroup auditing with chance baselines from label shuffling,
  subject-level bootstrap intervals, and an explicit power analysis.

---

## Repository layout

```
phase0_scoping/          literature, dataset access, compute plan, dataset decision
phase1_baseline/         the detector
  src/                   extraction, geometry, blinks, aggregation, subgroups, detector, audits
  tests/                 373 tests, all passing
  results/               every CSV and JSON the report cites
  requirements.txt
phase2_generator/        the reenactment generator
  gen/                   pipeline, calibration, QC gates, stage runners
  pilot/                 pilot runs, synthetic identities, contact sheets, per-run results
phase3_synthetic_dataset/  not run, see note inside
phase4_retraining_sweep/   not run, see note inside
phase5_stress_test/        not run, see note inside
phase6_responsible_ai/     folded into the report, see note inside
phase7_writeup/
  report.md              the full report, ~19,900 words
  sota_comparison.md     literature evidence pack behind the comparison section
  figures/               figures 1 to 11, all generated from committed results only
  make_figures.py
docs/                    project plan, prompt libraries, provenance records
scripts/                 server setup and run scripts
PROJECT_TRACKER.md       decision log: every design choice, with its reason and date
CLAUDE.md                project context and standing rules
drowsy_driver_project_plan.md   the original eight-phase plan, kept for comparison
```

**Start with `phase7_writeup/report.md`.** Every number in it names the file it came from.
`PROJECT_TRACKER.md` is the decision log, including pre-registered criteria and declared
deviations.

---

## What was and was not delivered

The original plan ran to eight phases over nineteen weeks. Phases 0, 1, 2 and 7 were delivered.
Phases 3, 4 and 5 were not, and the reason is a result rather than a shortfall.

Phase 2.4 was a pre-registered quality gate placed before Phase 3 specifically to stop the project
if the generated clips did not carry their labels. It fired. Building a real-to-synthetic ratio
sweep on clips that classify 22.4 points worse than their drivers would have produced a chart of
noise. Separately, Phase 1.3 found no subgroup gap exceeding a chance baseline, which removes the
quantity Phase 4 was meant to shrink.

Phase 6's fairness, false-alarm and limitations content was folded into the report. Phase 5's
cross-dataset component was eventually run and appears as Section 4.4.

Five pre-registered stop rules fired during the project: three were honoured outright and two were
followed by declared deviations, all recorded in `PROJECT_TRACKER.md`.

---

## Reproducing the results

```bash
# Python 3.13
cd phase1_baseline
pip install -r requirements.txt
PYTHONNOUSERSITE=1 python -m pytest tests -q        # 373 tests
```

Feature extraction and training need the datasets, which are not in this repository. With them in
place:

```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 python -m src.extract --root <path-to-UTA-RLDD>
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 python -m src.detector
```

`PYTHONNOUSERSITE=1` and `OMP_NUM_THREADS=1` are not optional. A user-site package shadowing the
pinned environment was found to move a headline accuracy by up to 2.7 points through floating-point
CSV parsing alone, and single-threaded fitting removes run-to-run variation in the gradient-boosted
model. Both are documented in report Section 7.2.

Figures regenerate from committed results with `python phase7_writeup/make_figures.py`.

---

## Data, licensing and privacy

This project uses **UTA-RLDD** (60 subjects, 180 videos) and **NTHU-DDD** (72 videos, 18 subjects,
infrared). Both are licensed for research use only and **neither may be redistributed**.

No video, frame, per-frame feature table, annotation file or participant image is in this
repository. Only aggregate per-video and per-window features, and the results computed from them.
Every face image here is a generated synthetic identity.

Access must be requested from the dataset owners directly. See
`phase0_scoping/dataset_access_requests.md`.

---

## Honest notes

- The three-class task is hard and 61.2% reflects that. The binary AUC of 0.938 is the number that
  describes what the detector actually does well.
- The generator's label-consistency failure is unexplained. Three mechanisms were tested and
  rejected; a fourth was not found.
- Five specification errors made during the final verification work are recorded in report
  Section 7.2 rather than quietly corrected.
- Known open items: a GRU sequence model, the night-infrared stress test, and a second-annotator
  agreement check.
