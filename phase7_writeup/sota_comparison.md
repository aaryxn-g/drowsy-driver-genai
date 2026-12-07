# SOTA comparison: evidence pack

Status: research notes, not report prose. Compiled 2026-12-06. Used for report Section 2.7 on 2026-12-07.

**Resolutions, 2026-12-07.** (1) rs-11352853 full text read (Research Square PDF): the task is BINARY,
y in {Alert, Drowsy}; the unit is a 720-frame sequence at 15 fps (48 s); five subject-grouped folds of the
authors' own; subject 42 (alert recordings only) excluded from evaluation, not Participant 23 as guessed in
2.1 below. 90.93% is read against our 85.9% binary, not our 3-class figure. The text does not say how
low-vigilant recordings were used, nor whether calibration data are held out of evaluation. (2) The two
[secondhand] rows (MobileNetV2 94.03%, SVM + LBP-TOP 82%) are DROPPED from the report: the citing page
(PMC13667639) returned a bot check, so the primary sources could not be identified or read.
Purpose: supply Section 2.4 and a new SOTA subsection with a defensible comparison, and
correct the current single-row table (Ghoddoosian 2019 only).

Every number below is marked **[verified]** if it was read from the paper itself, or
**[secondhand]** if it was read from another paper's related-work section and still needs a
primary source before it goes in the report. Do not put a [secondhand] number in the report
without checking it.

---

## 1. The central problem: most reported numbers are not comparable to ours

Our figure is 62.1% three-class, video-level, subject-independent, on UTA-RLDD's five official
folds. Published drowsiness numbers in the 95-99% range are almost always measuring a different
quantity. The four axes that have to be stated for any comparison to mean anything:

| Axis | Ours | Typical high-scoring paper |
|---|---|---|
| Task | 3-class (alert / low vigilant / drowsy) | 2-class (eye open / closed) |
| Prediction unit | 60 s window, majority vote to video | single frame or single cropped eye |
| Split protocol | subject-disjoint, official folds | random image split, subjects in train and test |
| Label source | self-reported KSS per video | per-image eye state, objectively visible |

A frame-level eye-state classifier is not a drowsiness detector. It is one feature of one.

### 1.1 Hard evidence that the 98-99% figures are protocol artefacts

This is the most useful citation in the whole pack, because it quantifies the collapse rather
than asserting it.

*Beyond aggregate scores: deployment-aware and non-compensatory benchmarking of vision-based
eye-state recognition models for driver monitoring*, arXiv 2606.08123. **[verified]**

Subject-disjoint MRL split, 26/6/5 participants. Same models, clean test set versus zero-shot
transfer to RT-BENE:

| Model | Clean MRL accuracy | Zero-shot RT-BENE accuracy |
|---|---|---|
| ShuffleNetV2 | 0.9793 | 0.2216 |
| MobileNetV3-Large | 0.9899 | 0.8219 |
| DeiT-Tiny | 0.9875 | 0.9456 |

Macro-F1 across six models: 0.9566 to 0.9794 clean, 0.2066 to 0.7771 zero-shot.
ShuffleNetV2 Macro-F1 goes 0.9566 to 0.2066.

Also useful: under mild Gaussian noise MobileNetV3-Large Macro-F1 falls from 0.9794 to 0.4612.
And on a Jetson Nano, none of the six models passed their safety screen, so their eligible set
was empty.

**How to use it.** One sentence in the SOTA subsection: a 98% eye-state number can become a 22%
number under a change of test set, so headline accuracy on a clean in-domain split does not
transfer and is not a number our 62.1% should be read against.

---

## 2. UTA-RLDD results, the only genuinely comparable set

| Work | Task | Protocol | Reported | Status |
|---|---|---|---|---|
| Ghoddoosian et al., CVPRW 2019, HM-LSTM (arXiv 1904.07312) | 3-class, video | 5 folds, subject-independent, 60 subjects | **65.2%** | [verified], already cited |
| Human observers, same paper | 3-class, video | n/a | **57.8%** | [verified], already cited |
| Adaptive-normalisation BiLSTM (Research Square rs-11352853) | not stated | 5-fold subject-grouped, 59 subjects | **90.93%** | [verified] from abstract, see 2.1 |
| MobileNetV2 | not stated | not stated | 94.03% | [secondhand], via PMC13667639 ref [31] |
| SVM + LBP-TOP | not stated | not stated | 82% (and 90% on DROZY) | [secondhand], via PMC13667639 ref [40] |

**Ours, for the same table:** 62.1% 3-class video-level restricted, 62.9% full feature set,
85.9% / 86.6% binary, 53.5% per-video without windows. 95% CI on 62.1% is [56.0, 68.3] and
contains 65.2%.

### 2.1 The adaptive-normalisation paper, and why it matters more than the others

*Subject-Independent Driver Fatigue Detection Using Facial Geometric Features and Adaptive
Normalisation*, Research Square rs-11352853 v1. Preprint, not peer reviewed.

UTA-RLDD, 59 subjects, five-fold subject-grouped cross-validation. Feature set is close to a
superset of ours: EAR for both eyes plus their difference, MAR, temporal derivatives of EAR and
MAR, PERCLOS, head-pose angles. Eleven dimensions, BiLSTM classifier.

Their normalisation ablation, **[verified]** from the abstract:

| Normalisation | Accuracy |
|---|---|
| No target-subject calibration | 50.50% |
| Population-level normalisation | 57.50% |
| Per-subject alert-state calibration, 300 s | 90.89% |
| Per-subject alert-state calibration, full | 90.93% |
| Frozen DINOv2 representation + BiLSTM | 55.35% |

**Why this is the single most valuable find.** Our load-bearing invariant is that the
eye-openness baseline comes from each subject's own alert video and is reused across their three
recordings. We committed to that on reasoning. This paper measures it independently and puts it
at roughly 40 accuracy points, on the same dataset, under a comparable subject-grouped protocol.
It also shows population-level normalisation recovering only 7 of those 40 points, which is the
exact failure mode our design avoids.

**Caveats that must be stated if we cite it.**
1. Preprint, no peer review.
2. The abstract does not state the number of classes. If the task is binary, 90.93% should be
   read against our 86.6%, not our 62.1%, and the remaining gap is about 4 points rather than 29.
   **This has to be resolved before the number goes in a comparison table.** Get the full text.
3. 59 subjects, not 60. Likely the same Participant 23 exclusion that arXiv 2511.19519 makes for
   insufficient face size. Worth noting, since we kept all 60.
4. Prediction unit not stated in the abstract.

**Where it goes in the report.** Section 2.1, as independent corroboration of the invariant. And
in the SOTA table once the class count is resolved.

### 2.2 A weaker personalisation result, useful as contrast

*Improving Driver Drowsiness Detection via Personalized EAR/MAR Thresholds and CNN-Based
Classification*, arXiv 2604.22479. **[verified]**

5-second neutral calibration, thresholds set at 75% of the subject's mean EAR and 140% of mean
MAR. Gains: eye state 91.70% to 93.23%, yawning 95.90% to 97.23%. So about 1.5 and 1.3 points.

Two things to note. The abstract claims 2-3% improvement, which does not match its own tables.
And the paper does not describe a subject-wise split, so participants likely appear in both train
and test.

**Why keep it.** It is the contrast that makes 2.1 interpretable. Personalising a *threshold* on a
frame classifier buys 1.5 points. Personalising the *feature normalisation* under a
subject-disjoint protocol buys about 40. Those are different interventions and the difference is
the point we are making about per-subject baselines.

---

## 3. NTHU-DDD results, for the external-validation section

| Work | Method | Evaluation-set accuracy | Status |
|---|---|---|---|
| Yu et al. | 3D-DCNN spatial features, feature fusion | 72.60% | [secondhand], from LMDF Table III |
| Park et al. | DDD Network features + SVM | 73.06% | [secondhand], from LMDF Table III |
| MSTN | CNN spatial features + LSTMs | 85.52% | [secondhand], from LMDF Table III |
| LMDF (arXiv 1801.02325) | Multi-granularity CNN + 3-layer LSTM | **90.05%** at ~37 fps | [verified] |
| Two-stream multi-feature network (arXiv 2010.06235) | not read | not read | **could not fetch, rate limited** |

Note for the writeup: we do not train or test a detector on NTHU, so none of these are our
competitors. They belong in a short paragraph establishing what the dataset's own benchmark
looks like, and in the cross-dataset section if that experiment gets run.

---

## 4. The closest prior work on our actual fairness question

*Detecting inter-sectional accuracy differences in driver drowsiness detection algorithms*,
arXiv 1904.12631. **[verified]**

Trained on NTHU-drowsy, DROZY and CEW. Tested on a self-built South African set of 30,348 images
spanning light to dark skin tones.

- Held-out accuracy across models: 85.3% to 98.7%.
- NTHU and DROZY trained models fall to roughly 50% on the South African set, which the authors
  describe as guessing. They say these models "failed entirely."
- CEW-trained models degrade only marginally, no number given in the text.
- They propose a PCA grid plus error-overlay saliency visualisation that needs no demographic
  metadata.

**The important observation for us.** Despite the title, the paper does not perform an
intersectional analysis. It reports no subgroup-level accuracy numbers at all. The evidence for
the dark-skin failure is qualitative: saliency maps and a PCA grid. Gender is present in their
test set but not analysed.

**What this means for our contribution.** The closest published work on demographic bias in
drowsiness detection does not produce the quantity we produce. Our Section 3 computes per-subgroup
F1 with subject-level bootstrap CIs, compares every gap against a label-shuffling chance baseline,
and reports the power calculation showing what 60 subjects can and cannot detect. That is a
stronger epistemic position than a qualitative saliency argument, even though our headline is a
null. Say so plainly in the SOTA subsection: the field's existing fairness claims on this task are
largely unquantified, and the reason a null is worth reporting is that nobody has established the
alternative either.

---

## 5. Frame-rate problem, flagged for verification

*Blinking Beyond EAR: a stable eyelid angle metric for driver drowsiness detection and data
augmentation*, arXiv 2511.19519, November 2025. **[verified]**

Working on the same 182 UTA-RLDD videos, the authors report that **169 of the 182 videos have
variable frame rates, which prior work treats as constant.** They also exclude Participant 23 for
insufficient face size.

PERCLOS80 is a fraction of time, not of frames. If our extraction took a constant FPS from the
container header rather than using per-frame presentation timestamps, every PERCLOS value carries
a per-video bias. See `docs/next_experiments.md`, experiment 0, for the check.

Their other contribution, the Eyelid Angle metric: the angle between planes fitted to the upper
and lower eyelid landmarks from MediaPipe's 3D mesh, with the two eyes combined by a
yaw-dependent visibility weighting. They argue EAR is viewpoint-dependent and report ELA mean
absolute error of 2.8 degrees under a vertical camera sweep and 3.3 degrees horizontal, against a
60 degree ground truth. Relevant to our Section 2.5 finding, since a viewpoint-robust openness
measure is one candidate explanation for the eight subjects whose eyelid signal vanishes. Not
something to implement now, but it belongs in Section 9.

---

## 6. What to actually write

Add a subsection, suggested 2.7 or a short section before 3, roughly 700 words:

1. Open with the comparability table from Section 1 of this file. State the four axes.
2. Give the 2606.08123 collapse numbers as the evidence that clean in-domain accuracy does not
   transfer. One table, three rows.
3. Give the UTA-RLDD table from Section 2, ours included, with the protocol columns filled in and
   the unverified rows either resolved or dropped.
4. Give the rs-11352853 normalisation ablation and say what it means for our invariant.
5. Close with the Section 4 observation: the closest fairness work on this task is qualitative,
   which is why a quantified null is worth having.

Do not claim we beat anything. The honest framing is that our windowed detectors sit in a CI that
contains the published baseline, and that the interesting result is elsewhere.

---

## 7. Source list

- Ghoddoosian et al., *A Realistic Dataset and Baseline Temporal Model for Early Drowsiness
  Detection*, CVPRW 2019. https://arxiv.org/pdf/1904.07312
- *Subject-Independent Driver Fatigue Detection Using Facial Geometric Features and Adaptive
  Normalisation*, Research Square. https://www.researchsquare.com/article/rs-11352853/v1
- *Beyond aggregate scores: deployment-aware and non-compensatory benchmarking of vision-based
  eye-state recognition models for driver monitoring*. https://arxiv.org/pdf/2606.08123
- *Improving Driver Drowsiness Detection via Personalized EAR/MAR Thresholds and CNN-Based
  Classification*. https://arxiv.org/pdf/2604.22479
- *Blinking Beyond EAR: A Stable Eyelid Angle Metric for Driver Drowsiness Detection and Data
  Augmentation*. https://arxiv.org/html/2511.19519v1
- *Long-term Multi-granularity Deep Framework for Driver Drowsiness Detection* (LMDF).
  https://arxiv.org/html/1801.02325
- *Detecting inter-sectional accuracy differences in driver drowsiness detection algorithms*.
  https://arxiv.org/pdf/1904.12631
- *A Subject-Independent Temporal Framework for Behavioural Eye-Based Driver Drowsiness
  Detection*. https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/ (NTHU only, 4 drivers; source of
  the two [secondhand] UTA-RLDD numbers)
- *Robust Two-Stream Multi-Feature Network for Driver Drowsiness Detection*,
  https://arxiv.org/html/2010.06235.pdf. Not read, fetch was rate limited.
