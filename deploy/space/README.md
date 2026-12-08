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

Held-out performance: **AUC 0.938**, false-alarm rate **8.3%** at **79.0%** drowsy recall.

**Calibration is not optional.** Eye aspect ratio is not comparable between people, so the
detector rescales it against percentiles of each person's own eye measured while alert.
Published work on the same dataset measures that one choice at roughly forty accuracy
points. The camera tab spends its first 60 seconds doing it; the upload tab asks for an
alert clip alongside the clip to score.

Everything runs in the browser. No frame, feature or result is uploaded, stored or logged;
this is a static page with no server behind it.

Research prototype, not a driver-monitoring product. Three measured limits are listed on the
"How it works" tab.

Trained on UTA-RLDD and validated on NTHU-DDD, both licensed for research use only and
neither redistributed here. Every face in the example clips is a generated synthetic
identity.

Code and full report: https://github.com/aaryxn-g/drowsy-driver-genai
