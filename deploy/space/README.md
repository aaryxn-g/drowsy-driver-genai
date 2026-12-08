---
title: Driver Drowsiness Detector
emoji: 👁️
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: mit
short_description: Fatigue detection from facial video, with per-person calibration
---

# Driver drowsiness detector

Live demo of a subject-independent fatigue detector built for a Generative AI course
project at BITS Pilani Dubai Campus.

The pipeline is the research one, unchanged: MediaPipe facial landmarks, eye aspect ratio
rescaled against a per-person alert baseline, closure-event detection, 60-second window
features, and a gradient-boosted classifier trained on UTA-RLDD with subject-level folds.

Held-out performance: **AUC 0.938**, false-alarm rate **8.3%** at **79.0%** drowsy recall.

**The calibration step is not optional.** Eye aspect ratio is not comparable between
people, so the detector rescales it against percentiles of each person's own eye measured
while alert. Published work on the same dataset measures that single choice at roughly
forty accuracy points. The webcam tab spends its first 60 seconds doing it; the upload tab
asks for an alert clip alongside the clip to score.

Research prototype, not a driver-monitoring product. Video is processed in memory and
discarded; nothing is stored or logged.

Trained on UTA-RLDD and validated on NTHU-DDD. Both are licensed for research use only and
neither is redistributed here. No dataset participant appears in this Space.

Code and full report: https://github.com/aaryxn-g/drowsy-driver-genai
