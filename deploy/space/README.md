---
title: Driver Drowsiness Detector
emoji: 👁️
colorFrom: indigo
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Fatigue detection from facial video, running in your browser
---

# Driver drowsiness detector

A subject-independent driver fatigue detector, running entirely client side. Generative AI
course project, BITS Pilani Dubai Campus.

The pipeline is the research one: MediaPipe facial landmarks, eye aspect ratio rescaled
against a per-person alert baseline, closure-event detection with hysteresis and a depth
gate, 60-second window features, and a gradient-boosted classifier trained on UTA-RLDD with
subject-level folds.

Held-out performance of this model (five official folds, no subject in both training and
test): **AUC 0.937** [95% CI 0.891, 0.975], false-alarm rate **8.3%** at **77.4%** drowsy recall.

**Calibration is not optional.** Eye aspect ratio is not comparable between people, so the
detector rescales it against percentiles of each person's own eye measured while alert.
Published work on the same dataset measures that one choice at roughly forty accuracy
points. The camera tab spends its first 60 seconds doing it; the upload tab asks for an
alert clip alongside the clip to score.

Everything runs in the browser. No frame, feature or result is uploaded, stored or logged;
this is a static page with no server behind it. The landmark model (`face_landmarker.task`)
is bundled; the MediaPipe WebAssembly runtime loads from jsDelivr.

## How this deployment differs from the paper's model

- **Feature set `no_head`.** The paper's restricted model also uses four head-pose features
  computed with OpenCV's `solvePnP`, which cannot be reproduced in the browser. This Space
  uses the other 11 eye features. Decided by a rule fixed before looking (drop AUC < 0.02):
  the held-out AUC fell from 0.9376 to 0.9374, false alarms stayed at 8.3%, recall went from
  79.0% to 77.4% (one drowsy video of 62).
- **Uncorrected eye aspect ratio.** The training table uses EAR multiplied by cos(yaw), with
  yaw from the same `solvePnP`. The browser uses plain EAR. Measured cost, scoring held-out
  folds with features built from uncorrected EAR by a model trained on corrected EAR (what
  this page does): AUC 0.9374 to 0.9368, false alarms 8.3% to 6.7%, recall 77.4% to 79.0%.
- **One model, all 60 subjects.** The deployed classifier is refitted on every subject (a
  five-seed ensemble, averaged, as evaluated). Its own scores on UTA-RLDD are not test
  results; the figures above are the held-out ones.
- **Threshold 0.503**, Youden's J on the pooled held-out video scores. It was chosen on video
  scores (the mean over a video's 60 s windows); the live tab scores a single trailing
  window, which is noisier.

## Checked, not assumed

- The JSON model evaluated by `model.js` matches scikit-learn's `predict_proba` on all 3,495
  windows of the training table to 2.2e-16 (`phase1_baseline/tests/test_space_model_parity.py`).
- `features.js`, given the same landmarks, reproduces the training table's 11 features
  exactly on 280 windows from 15 videos, and the Python pipeline exactly on three generated
  clips kept outside the repository (`phase1_baseline/tests/test_space_features_parity.py`).

## Limits

Research prototype, not a driver-monitoring product. Measured limits are on the "How it
works" tab: infrared tracking, thresholds that do not transfer between datasets, eight of 60
subjects with no eyelid signal, and one fairness flag. On held-out data this model flagged
the alert video of 3 of 9 female-presenting drivers against 2 of 51 male-presenting (gap
above the label-shuffle null's 95th percentile, p 0.021, but not after correcting for the
three groupings tested). With nine people it is not established; it is reported because it
is the deployed model.

## Generated faces are misread

The detector does not work on AI-generated faces, and this Space ships no example clips for
that reason. On the project's 144 LivePortrait clips it agreed with the intended alert or
drowsy state 42.6% of the time, against 65.0% on the real recordings that drove them: eye
level transfers to the generated face, blink kinematics do not. That failure is the
project's central finding, so a generated clip uploaded here will usually be misread. Use
the **Live camera** tab on a real face; that is where the detector works.

## Data

Trained on UTA-RLDD and validated on NTHU-DDD, both licensed for research use only and
neither redistributed here. No dataset participant's face, no dataset frame and no motion
taken from a participant appears anywhere in this Space.

Code and full report: https://github.com/aaryxn-g/drowsy-driver-genai
