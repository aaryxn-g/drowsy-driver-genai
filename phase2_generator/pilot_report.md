# Phase 2 pilot: does reenactment preserve eye closure? (Gate 4)

2026-11-28. Generator LivePortrait `9b294b3`, fp16, V100, torch 2.11.0+cu126. 4 SDXL identities
× 8 driving clips = 32 clips. Nothing beyond these 32 was generated.

## Verdict

**Gate 4 fails on both pre-registered criteria.** Both criteria and the 0.8 / 0.5 thresholds
were committed in `56e6f9e` (pre-rewrite `9cde00e`) before any correlation existed.

| Criterion | Spearman ρ, all clips [95% CI, resampling driving clips] | n | Pearson r | Threshold |
|---|---|---|---|---|
| **PRIMARY**: own-clip baseline | **−0.59** [−0.89, 0.20] | 29 | −0.46 | fail (< 0.5) |
| **ADDED**: production per-identity baseline | **0.52** [−0.33, 0.91] | 32 | 0.10 | fail (< 0.8; primary not in band) |

Scaling up needs both criteria at 0.8 or above, or both in [0.5, 0.8) with a tuning round in
between. Neither holds. Three clips (syn01, syn02 and syn03 driven by `drv_39_0`) were
unmeasurable under the own-clip policy: the synthetic eye barely moved, so Phase 1 refused a
degenerate baseline. They are counted, not dropped.

## Why: what transfers and what does not

**Eyelid movement transfers. Sustained closure does not.**

- Frame-by-frame, synthetic and driving EAR series correlate at 0.92 to 0.97 on most clips
  (median per identity 0.92 to 0.93). Blinks and closures happen at the right moments.
- The level the eye sits at does not follow the driver. Driver mean openness falls from 0.83
  to 0.15 across the eight clips; synthetic mean openness stays between 0.54 and 0.94:

| Driving clip | Driver PERCLOS80 | Driver mean openness | Synthetic mean openness (mean of 4) | Synthetic PERCLOS80, production (mean of 4) |
|---|---|---|---|---|
| drv_39_0 | 0.010 | 0.83 | 0.92 | 0.000 |
| drv_14_10 | 0.030 | 0.84 | 0.94 | 0.015 |
| drv_08_5 | 0.060 | 0.98 | 0.90 | 0.007 |
| drv_15_0 | 0.098 | 0.77 | 0.54 | 0.127 (visibly failed clip, see below) |
| drv_26_5 | 0.180 | 0.55 | 0.71 | 0.088 |
| drv_33_5 | 0.296 | 0.39 | 0.80 | 0.043 |
| drv_50_10 | 0.555 | 0.26 | 0.79 | 0.016 |
| drv_13_10 | 0.683 | 0.15 | 0.65 | 0.063 |

PERCLOS80 counts time spent at least 80% closed, so it measures exactly the sustained state that
is lost. The two drowsiest drivers, at 0.56 and 0.68, produce synthetic clips that score 0.02 and
0.06: a drowsy driver becomes an alert-looking synthetic. **If these clips were used for
training, drowsy-labelled synthetic clips would look alert, and nothing in the pipeline would
flag it.** This pilot was run to catch exactly that failure.

Why LivePortrait does this is not established here. The pipeline adds the driver's expression
change since frame 0 to the source's open eyes, so a large sustained delta should close them. The
motion extractor appears not to carry long closures, perhaps because talking-head training data
rarely contains them. That is a hypothesis, not a finding.

## The primary criterion cannot pass, even with perfect reenactment

Control C runs the real driving faces through the same crop, re-encode, extractor and own-clip
policy, with no reenactment at all. It scores **ρ = −0.24** against ground truth. The same crops
scored with each subject's alert-video baseline reproduce ground truth at **ρ = 0.98**, so the
crop is faithful and the loss comes from the own-clip policy itself. This is the failure CLAUDE.md
already describes: a within-clip percentile rescales drowsiness away, because a drowsy clip may
never contain an open eye. Synthetic own-clip against driving own-clip is ρ = 0.87: under the same
policy, the synthetic reproduces what the real face gives.

So the primary criterion fails here as a measurement, not as a verdict on reenactment. Only the
added production criterion is informative about transfer, and that one fails for the reason
above. Whether to drop or replace the primary criterion is your decision. If it changes, that
change happens after these results and must be recorded as such.

## Diagnostics (POST-HOC, not pre-registered)

Requested after the raw EAR traces of 5 clips had been seen. They explain the gate; they do not
decide it. The driving side uses the original source frames with the subject's alert baseline;
the synthetic side uses the production per-identity baseline, fixed across that identity's 8
clips.

| | Spearman ρ (all 32) | Pearson r | Per identity ρ |
|---|---|---|---|
| D1 mean openness, synthetic vs driving | 0.61 | 0.42 | 0.55 to 0.67 |
| D2 openness range p90 − p2 | 0.36 | 0.44 | 0.29 to 0.43 |
| D4 PERCLOS80, synthetic rescaled to own p2/p90 | −0.48 | −0.43 | −0.60 to −0.24 |
| D3 compression factor against driver PERCLOS | 0.93 | 0.83 | 0.91 to 0.95 |

- **D3 is not constant.** Synthetic range divided by driving range averages 1.00, but runs from
  0.23 to 2.13 (CV 0.48; per identity CV 0.45 to 0.55), and it rises with driver drowsiness. On
  alert clips the synthetic moves less than the driver (about 0.3 to 0.5). On drowsy clips it
  moves more (about 2.0), because the driver's eye sits near closed with little range while the
  synthetic keeps blinking around an open level. By the criterion you set, a variable factor is
  **not correctable by normalisation**.
- Raw-EAR closure depth (synthetic p90 − p2 over driving p90 − p2) is steadier: median 0.57,
  range 0.42 to 0.91, CV 0.23. The synthetic eye closes about 40% less deeply in EAR terms.
- **D4 is not new information.** Phase 1's baseline already is the p2/p90 rescale
  (`config.EAR_CLOSED_PERCENTILE` = 2, `EAR_OPEN_PERCENTILE` = 90), so D4 had to reproduce the
  primary measurement. It does: max |D4 − A| = 0.0000 over the 29 measurable clips; the three
  extra rows are the clips the primary could not score. It confirms the code path; it does not
  estimate what a per-identity baseline recovers. The production criterion does that, at 0.52.
- Blink rate, synthetic vs driving: Spearman 0.30 (Pearson 0.49). Mean reopening speed: 0.29
  (Pearson 0.27, n = 25 clips with a measurable reopening). Both are measured with the own-clip
  baseline; the production-baseline versions were not computed.

## Tracking fairness

Face detection rate is **100% on all 32 clips, for every identity**. There is no per-identity
tracking difference to report. Four studio-lit identities cannot show one, and the full run should
re-check under varied lighting.

## Clips where generation visibly failed

From `pilot/results/gate4_contact_sheet.jpg`, six frames per clip:

- **`drv_15_0` × all four identities.** The driver (wearing a cap) leans far back, and the
  synthetic head shrinks with heavy warping: smeared hair for syn01, a duplicated grey ghost of
  syn03's hair bun, and a bright halo around syn04's head. This clip also supplies the one
  synthetic PERCLOS above 0.1.
- **syn04 × `drv_08_5`**: a faint halo around the head in the middle frames.
- **`drv_13_10` × all four**: eyes visibly open in every sampled frame while the driver's are
  near closed for the whole minute. The rendering is clean; the content is wrong.
- No output is frozen, black, or short. Frame counts match the driving clips exactly. syn03's
  high "frozen fraction" (up to 0.69) is a metric artefact: her face is smaller in frame and
  darker, so the same motion produces smaller pixel differences. Her frame-level EAR correlation
  (0.93) matches the other identities.

## Method notes and caveats

- **Baselines.** The primary criterion uses each clip's own p2/p90, and this pilot shows that
  policy cannot recover PERCLOS. The production policy pools p2/p90 over all 8 of an identity's
  clips, because the alert-driven clip alone can be degenerate (syn01 × `drv_39_0`, EAR span
  0.012). **Open design question for the full run:** try a dedicated alert-driven baseline clip
  per identity first, fall back to pooling, and record which was used. Every identity here used
  pooling (`baseline_source` = `fallback:any-class` in `features_P_synthetic_production.csv`).
- **Start nudge.** Each driving clip starts on an open-eye frame, because LivePortrait applies
  expression relative to the first driving frame. Six clips met tier 1 (openness ≥ 0.85, nudges
  of −3.9 to +3.4 s). `drv_50_10` and `drv_13_10` needed tier 2 (≥ 0.75, nudges of about −9 s),
  because a deep-drowsy minute may never reach 0.85. Ground truth is re-measured on the exact
  frames cut (`perclos80_cut`): 0.555 and 0.683, against window values of 0.502 and 0.750.
- **Frame rate.** LivePortrait writes `int(fps)`, so a 29.97 fps driver becomes 29 fps. That
  shifts blink timing by about 3% and leaves PERCLOS, the measured quantity, unaffected. Most
  crops here were written at 30.0 fps and came out at 30.
- **Identities.** They are fictional SDXL people (prompts and seeds in `pilot/identities/`). The
  measured ITA band disagreed with the prompt for 5 of 16 candidates; the "deep dark brown" prompt
  measured anywhere from −13.5° to +40.2° across seeds. Seed 1 is the only seed that puts all four
  in their target band. The full run must bin identities by measured ITA, not by prompt.
- **Small n.** There are 8 driving clips, so the 32 points are 8 driving values seen 4 times. CIs
  resample driving clips, and per-identity correlations rest on 7 or 8 points each.
- **Leakage invariant.** A synthetic clip's `fold` is its driving subject's fold, because it
  carries that real person's motion. `pilot_manifest.check_manifest` enforces this.
- **Licences.** LivePortrait code is MIT. InsightFace buffalo_l weights are for non-commercial
  research. SDXL base is CreativeML Open RAIL++-M.

## What would have to change

These are options, not a plan. Any tuning round is your call under the gate rule.

1. **LivePortrait eye retargeting** (`--flag-eye-retargeting`, marked WIP by its authors). It sets
   each output frame's eye-open ratio from the driving frame's absolute ratio instead of a delta
   from frame 0, which is aimed at the sustained level this pilot loses. **I'd try this first.**
2. **Non-relative motion** (`--no-flag-relative-motion`): copies the driver's absolute expression,
   at some cost in identity preservation.
3. **A different generator, or a post-hoc eyelid controller** that drives eye closure explicitly
   from the driver's measured openness.

Whatever is tried, keep the control-C comparison. It is what separates "reenactment fails" from
"the measurement fails".

## Files

`pilot/results/`: `gate4_summary.csv` (all correlations), `gate4_clips.csv` (per clip, every
variant and diagnostic), `gate4_per_identity.csv`, `gate4_compression.csv`,
`gate4_control_crop_subject_baseline.csv`, `gate4_scatter.png` (primary),
`gate4_scatter_production.png` (added criterion), `gate4_contact_sheet.jpg`.
Manifests: `pilot/synthetic_manifest.csv` (Phase 1 shape plus provenance) and
`pilot/driving_manifest.csv`. Code: `gen/`; tests: `tests/test_pilot_manifest.py`.

---

# Eye-retargeting test (2026-11-28): FAILED both criteria

Pre-registered in `e269b21` (pre-rewrite `2eff5ae`) before any retargeted clip existed. syn01 × the same 8 drivers,
LivePortrait flags identical to the pilot except `--flag-eye-retargeting`. The results are paired
with syn01's pilot clips on the same drivers. Files: `pilot/results/retarget_*`.

| | Eye retargeting | Pilot syn01 (paired) | Criterion |
|---|---|---|---|
| **C1** production PERCLOS80 Spearman vs ground truth | **0.595** | 0.452 | ≥ 0.8: **fail** |
| **C2** \|Spearman(D3 compression, driver PERCLOS)\| | **0.881** | 0.952 | < 0.5: **fail** |
| own-clip PERCLOS80 Spearman (Gate 4 primary policy) | −0.524 | −0.643 (n = 7) | — |
| D1 mean openness Spearman | 0.190 | 0.619 | — |
| D2 openness range Spearman | 0.429 | 0.333 | — |
| blink rate Spearman | 0.214 | 0.378 (n = 7) | — |

The two drowsiest drivers:

| | drv_50_10 | drv_13_10 |
|---|---|---|
| Driver PERCLOS80 (ground truth) | 0.555 | 0.683 |
| Driver mean openness | 0.256 | 0.154 |
| Synthetic PERCLOS80, pilot → retargeted | 0.015 → 0.021 | 0.066 → 0.020 |
| Synthetic mean openness, pilot → retargeted | 0.817 → 0.697 | 0.635 → 0.779 |
| Frame-level EAR correlation, pilot → retargeted | 0.920 → 0.970 | 0.936 → 0.938 |

**The two-pass test was not run.** Its pre-registration (`544f319` (pre-rewrite `f077a57`)) made it conditional on this
test passing C1 and C2.

## Why retargeting cannot fix it

Retargeting sets each frame's eye opening from the driver's **absolute eye-close ratio, as
LivePortrait measures it** (`c_eyes_lst` in the driving template). Compared with Phase 1 openness
on the same frames (`pilot/results/retarget_lp_eye_ratio_check.csv`):

- Within a clip, LivePortrait's ratio follows the lids: frame correlation 0.44 to 0.92.
- Across clips, it carries **no drowsiness level**. Its Spearman with driver PERCLOS is **0.05**,
  against −0.79 for Phase 1's openness. The deep-drowsy `drv_13_10` driver (Phase 1 median
  openness 0.085) reads a median ratio of 0.375, higher than the fully alert `drv_39_0` at 0.301.

LivePortrait's ratio is an absolute aperture with no per-driver normalisation, so a narrow-eyed
alert driver and a closing-eyed drowsy one look the same. This is the problem Phase 1 solves with
per-subject alert-video baselines. Retargeting copies its target faithfully; the target simply
does not contain the information.

Also as predicted from the code, the head is still in every clip (frozen fraction 0.85 to 0.99;
see `retarget_contact_sheet.jpg`), and no clip shows rendering failures. Even `drv_15_0` renders
cleanly, because the driver's lean no longer reaches the output.

## Throughput

337 to 387 s per 60 s clip (209 s for the 15 fps clip), the same as the pilot (329 to 406 s). An
earlier progress note in the conversation implied retargeting was slower; it was not.

## An option that the library supports as it stands (not built)

LivePortrait accepts a driving **template `.pkl`** in place of a video, and the template carries
`c_eyes_lst`. One could write a template whose eye targets come from **Phase 1's per-driver
normalised openness**, mapped onto the source identity's eye-ratio range, with no change to
LivePortrait's code. Two problems remain:

- The openness-to-ratio mapping is a design decision that would itself need validating.
- With relative motion, retargeting still drops head pose and mouth, so this would have to be
  combined with the two-pass route (pass 2 driven by the edited template) to meet C3.

# Final attempt: calibrated eye targets (Stages A–C)

Pre-registered in `dbd9e0a` (pre-rewrite `8bd22c1`) before anything was built. The rule: if it
fails, Phase 2 generation stops and the project pivots, with no further tuning round.

**Verdict: FAILED at Stage C, on C2 (−0.548 against the bar |ρ| < 0.5). C1 passed at 1.000.
Stage D was not run.**

## Stage A, calibration: passed

The calibration driver was a 9th driver, `34_10` at 60 s (subject 34, not a test subject). Each
identity got a 600-frame eye ramp from its source ratio down to 0. Spearman between commanded
ratio and Phase 1 EAR was 0.998 to 1.000, and closure depth 0.90 to 0.97, for all four
identities. Details: `pilot/calibration/transfer_summary.csv` and `transfer_functions.png`.

## Stage B, targets: written

For each test driver, Phase 1 openness on the exact cut frames went through syn01's isotonic
inverse into `c_eyes_lst` of a copy of that driver's template. Motion and lip entries are
unchanged.

- The fraction of frames with openness < 0.2 reproduces `perclos80_cut` for every driver.
- `drv_08_5` is above its own alert-video open level 54% of the time, so its target is clipped to
  fully open for half the clip.

Summary: `pilot/calibration/stage_b/stage_b_targets.csv`. The per-frame series and the templates
are not in the repo, because they are derived from real drivers.

## Stage C: syn01 × the 8 test drivers

| Measure (Spearman vs driver) | Pilot | Retargeting only | **Calibrated** |
|---|---|---|---|
| **C1** production PERCLOS80 vs ground truth (≥ 0.8) | 0.452 | 0.595 | **1.000 PASS** |
| **C2** D3 compression vs driver PERCLOS (\|ρ\| < 0.5) | 0.952 | 0.881 | **−0.548 FAIL** |
| own-clip PERCLOS80 (not a criterion) | −0.643 | −0.524 | 1.000 |
| D1 mean openness | 0.619 | 0.190 | 1.000 |
| D2 openness range | 0.333 | 0.429 | 0.976 |
| blink rate | 0.378 | 0.214 | 0.988 |

| Driver | Ground truth | Pilot | Retarget | **Calibrated** | D3 | EAR frame corr |
|---|---|---|---|---|---|---|
| drv_39_0 | 0.010 | 0.000 | 0.000 | 0.012 | 1.03 | 0.86 |
| drv_14_10 | 0.030 | 0.015 | 0.003 | 0.034 | 1.00 | 0.92 |
| drv_08_5 | 0.060 | 0.008 | 0.007 | 0.067 | 0.73 | 0.89 |
| drv_15_0 | 0.098 | 0.101 | 0.085 | 0.112 | 1.00 | 0.98 |
| drv_26_5 | 0.180 | 0.077 | 0.081 | 0.198 | 1.00 | 0.79 |
| drv_33_5 | 0.296 | 0.043 | 0.018 | 0.349 | 1.00 | 0.64 |
| **drv_50_10** | **0.555** | 0.015 | 0.021 | **0.585** | 0.98 | 0.60 |
| **drv_13_10** | **0.683** | 0.066 | 0.020 | **0.763** | 0.92 | 0.48 |

**The two drowsiest drivers**, reported individually as pre-registered:

- `drv_50_10` comes out at 0.585 against a ground truth of 0.555, where the pilot gave 0.015.
- `drv_13_10` comes out at 0.763 against 0.683, where the pilot gave 0.066.

Both now look drowsy (`results/stage_c_contact_sheet.jpg`). Detection is 1.0 on every clip, and
no clip has a rendering failure.

## Observations (POST-HOC, not pre-registered; they do not change the verdict)

- **D3 is close to 1 for every clip except one.** Seven of the eight values lie between 0.92 and
  1.03; `drv_08_5` is 0.73, where its target was clipped at fully open. C2's rank correlation is
  therefore taken over values that barely vary. Its negative sign comes from `drv_08_5`
  (low PERCLOS, low D3) and `drv_13_10` (high PERCLOS, D3 0.92).
- **C2 was designed to catch a different failure.** It was meant to detect compression that grows
  with drowsiness, which is what the pilot (0.952) and the retargeting test (0.881) showed. This
  attempt removed that failure, and C2 still fails as written. The bar was fixed in advance, and
  I am not reinterpreting it.
- **Two residual weaknesses grow with drowsiness:**
  - Synthetic PERCLOS overshoots on the drowsiest clip (0.763 vs 0.683).
  - Frame-level EAR correlation falls from 0.86–0.98 on alert drivers to 0.48 on `drv_13_10`.
- **The head is frozen** (frozen fraction 0.83 to 0.98), as with retargeting alone. That is
  because each frame is `x_s + Δ_eyes`. These clips carry no head-nod or yawn cues; restoring
  them was Stage D's purpose.
- **Throughput:** 191 to 211 s per 60 s clip (102 s for the 15 fps clip). Running two GPUs in
  parallel was faster than the earlier sequential runs.

Files: `results/stage_c_{clips,summary}.csv`, `stage_c_verdict.json`, `stage_c_scatter.png`,
`stage_c_contact_sheet.jpg`. Code: `gen/stage_c.py`, `gen/pilot_generate.py --variant calibrated`.


# Confirmation run: fresh identities and drivers

Pre-registered in `7473a6b` before any driver was chosen; drivers fixed in `4e6b50f` before
generation. **Verdict: PASS.** syn02 and syn03 each pass C1–C3, which is the governing rule; the
pooled 16 clips also pass. Per the pre-registration, Stage D runs next, unchanged.

**How to read this pass.** The final attempt had said there would be no further round, and C2
and C3 were written after Stage C was seen; Stage C scored under them passes too. So this shows
the unchanged Stage C generator replicates on two new identities and eight new drivers. It is not
an independent pre-registered success, and Stage C stays recorded as failed under its own rule.

## Selection

Existing rule, with the 8 Stage C subjects and calibration subject 34 excluded at subject level.
The pool was 2,587 windows from 50 subjects. The blind exclusion (openness above the alert
baseline on > 25% of the cut) skipped 2 candidates during selection; pool-wide, before nudging,
it would flag 483 windows. A further 9 candidates had no valid open-eye start, 8 of them at the
0.75 target. The deepest-drowsy minutes therefore cannot be drivers: LivePortrait needs an open
first frame. The drowsiest admitted driver is 0.713, with a tier-2 start.

## Criteria

| | syn02 | syn03 | pooled | bar |
|---|---|---|---|---|
| C1 Spearman PERCLOS80 | 1.000 | 1.000 | 0.994 | ≥ 0.8 |
| C2 median \|err\| | 0.018 | 0.012 | 0.015 | ≤ 0.10 |
| C2 drowsiest max \|err\| | 0.060 | 0.027 | 0.060 | ≤ 0.15 |
| C3 median D3 | 0.984 | 0.987 | 0.986 | 0.80–1.25 |
| C3 drowsiest min D3 | 0.844 | 0.843 | 0.843 | ≥ 0.70 |
| **verdict** | **PASS** | **PASS** | PASS | both identities |

No identity dependence: the two identities agree to within 0.03 on every per-clip PERCLOS.

| Driver | Ground truth | syn02 | syn03 | D3 syn02 / syn03 | EAR frame corr syn02 / syn03 |
|---|---|---|---|---|---|
| drv_47_0 | 0.010 | 0.014 | 0.012 | 1.35 / 1.16 | 0.94 / 0.95 |
| drv_28_0 | 0.030 | 0.041 | 0.038 | 1.03 / 1.00 | 0.97 / 0.97 |
| drv_01_0 | 0.060 | 0.075 | 0.071 | 0.99 / 0.99 | 0.96 / 0.97 |
| drv_24_5 | 0.100 | 0.116 | 0.112 | 0.99 / 0.99 | 0.97 / 0.99 |
| drv_59_5 | 0.180 | 0.201 | 0.195 | 0.98 / 1.00 | 0.97 / 0.98 |
| drv_32_10_1 | 0.293 | 0.350 | 0.295 | 0.81 / 0.81 | 0.93 / 0.93 |
| **drv_56_10** | **0.471** | 0.492 | 0.488 | 0.84 / 0.84 | 0.66 / 0.67 |
| **drv_42_10** | **0.713** | 0.773 | 0.740 | 0.85 / 0.95 | 0.70 / 0.74 |

## What the criteria do not show

- **The old C2 would fail harder here.** ρ(D3, driver PERCLOS) is −0.91 (syn02) and −0.81
  (syn03), against −0.55 in Stage C. D3 sits at about 0.99 on alert and low-vigilant drivers and
  drops to 0.81–0.95 on drowsy ones. That is a real, mild amplitude compression that grows with
  drowsiness, so the Stage C post-hoc note that the old C2 was rank noise over constant values
  is weakened. The new C3 passes it because the drop stays above 0.70.
- **One-directional bias.** Synthetic PERCLOS is above ground truth on 16 of 16 clips, by
  +0.019 on average and up to +0.06 on the drowsiest. It is small, but it is systematic.
- **Timing degrades on the drowsiest.** Frame EAR correlation is 0.93–0.99 up to drv_32_10_1, and
  0.66–0.74 on the two drowsiest. That is better than Stage C's 0.48, but on different drivers.
- **No head or mouth cues.** The frozen fraction is 0.80–0.99, as in Stage C, which is Stage D's
  job. The contact sheet (`results/confirm_contact_sheet.jpg`) shows sustained closures on the
  drowsy drivers, no artefacts, and a still head.
- **Throughput:** 99–245 s per clip on one V100.

Files: `results/confirm_clips.csv`, `confirm_verdict.json`, `confirm_contact_sheet.jpg`,
`pilot/confirm/{driving_clips,targets}.csv`, `selection.json`. Code: `gen/confirm.py`.


# Stage D: two-pass (head and mouth restored)

Run as in `dbd9e0a`; the addendum `536927a` was committed before generation. syn01 × the 8 Stage C
drivers. Pass 1 is the pilot clip, used as the source video. Pass 2 is driven by the Stage B
calibrated template, with flags as in Stage C. In LivePortrait's code each frame is
`x_s(i) + Δ_eyes(i)`: head and mouth come from pass 1, and the eye state from the target.

**Verdict: PASS on C1–C4.** It is narrow on the drowsiest clips: max |err| is 0.144 against a
bar of 0.15.

| | Stage C (1 pass) | **Stage D (2 pass)** | bar |
|---|---|---|---|
| C1 Spearman PERCLOS80 | 1.000 | **1.000** | ≥ 0.8 |
| C2 median \|err\| | 0.016 | **0.021** | ≤ 0.10 |
| C2 drowsiest max \|err\| | 0.080 | **0.144** | ≤ 0.15 |
| C3 median D3 | 0.996 | **1.002** | 0.80–1.25 |
| C3 drowsiest min D3 | 0.921 | **0.795** | ≥ 0.70 |
| C4 pitch_std: SD ratio / median clip ratio vs pilot | — | **1.53 / 1.18** | ≥ 0.5 / ≥ 0.5 |
| C4 mar_p95: SD ratio / median clip ratio vs pilot | — | **1.00 / 1.04** | ≥ 0.5 / ≥ 0.5 |
| old rank C2 (not applied) | −0.548 | −0.119 | — |

## Per clip, paired against Stage C

| Driver | GT | PERCLOS C → D | \|err\| C → D | D3 C → D | EAR corr C → D | frozen C → D | sharpness pilot / C / D |
|---|---|---|---|---|---|---|---|
| drv_39_0 | 0.010 | 0.012 → 0.012 | 0.002 → 0.002 | 1.03 → 0.97 | 0.86 → 0.87 | 0.98 → 0.00 | 13.6 / 11.0 / 8.5 |
| drv_14_10 | 0.030 | 0.034 → 0.044 | 0.004 → 0.014 | 1.00 → 1.06 | 0.92 → 0.90 | 0.93 → 0.01 | 11.5 / 11.1 / 8.0 |
| drv_08_5 | 0.060 | 0.067 → 0.072 | 0.007 → 0.012 | 0.73 → 0.76 | 0.89 → 0.87 | 0.90 → 0.00 | 11.6 / 11.9 / 8.1 |
| drv_15_0 | 0.098 | 0.112 → 0.126 | 0.014 → 0.028 | 1.00 → 1.01 | 0.98 → 0.93 | 0.84 → 0.00 | 11.3 / 11.1 / 7.8 |
| drv_26_5 | 0.180 | 0.198 → 0.179 | 0.018 → 0.001 | 1.00 → 1.04 | 0.79 → 0.80 | 0.85 → 0.00 | 11.4 / 10.5 / 7.9 |
| drv_33_5 | 0.296 | 0.349 → **0.484** | 0.053 → **0.189** | 1.00 → 1.03 | 0.64 → 0.58 | 0.92 → 0.00 | 11.4 / 10.9 / 7.6 |
| **drv_50_10** | 0.555 | 0.585 → **0.700** | 0.030 → **0.144** | 0.98 → 0.99 | 0.60 → 0.56 | 0.95 → 0.00 | 11.4 / 10.4 / 7.5 |
| **drv_13_10** | 0.683 | 0.763 → **0.816** | 0.080 → **0.133** | 0.92 → **0.80** | 0.48 → 0.47 | 0.95 → 0.00 | 11.0 / 10.3 / 7.4 |

| Driver | pitch_std drv / pilot / C / D | mar_p95 drv / pilot / C / D |
|---|---|---|
| drv_08_5 | 2.98 / 1.67 / 0.41 / 2.36 | 0.077 / 0.227 / 0.004 / 0.228 |
| drv_13_10 | 1.39 / 1.03 / 0.44 / 1.09 | 0.006 / 0.005 / 0.004 / 0.005 |
| drv_14_10 | 0.42 / 0.43 / 0.30 / 0.51 | 0.040 / 0.003 / 0.003 / 0.004 |
| drv_15_0 | 1.14 / 3.69 / 0.27 / 5.35 | 0.006 / 0.010 / 0.004 / 0.011 |
| drv_26_5 | 22.0 / 1.05 / 0.44 / 1.24 | 0.010 / 0.005 / 0.004 / 0.006 |
| drv_33_5 | 1.13 / 0.61 / 0.44 / 0.61 | 0.010 / 0.004 / 0.004 / 0.004 |
| drv_39_0 | 0.82 / 0.67 / 0.27 / 0.68 | 0.013 / 0.007 / 0.004 / 0.006 |
| drv_50_10 | 1.16 / 1.00 / 0.54 / 1.33 | 0.006 / 0.007 / 0.004 / 0.007 |

## What the pass costs, and what it does not fix

- **The head is back.** The frozen fraction falls from 0.83–0.98 to 0.000–0.005, and pitch_std
  returns to pilot level. That is the purpose of Stage D, and it works.
- **Eye accuracy degrades with drowsiness.** Alert clips are essentially unchanged. The
  overshoot grows on drowsy ones: drv_33_5 errs by 0.189, against 0.053 in Stage C. It is not
  one of the two drowsiest, so it falls outside C2's per-clip condition, but it is the worst
  clip. The drowsiest clear C2 by 0.006. 7 of 8 clips overshoot.
- **The second pass costs image quality.** Face sharpness is about 30% below the pilot on every
  clip, and the skin is visibly smoothed. No geometric warping, tearing or eye or mouth
  misplacement is visible on the contact sheet (pilot / C / D rows per driver) or in
  full-resolution crops. Blur that is uniform across synthetic clips is a possible
  "synthetic" shortcut for the detector, and needs a Phase 3 QC check against real clips.
- **Head and mouth inherit pass 1's faults.** The pitch_std Spearman against the driver is 0.62
  (pilot 0.71). The mar_p95 Spearman against the driver is −0.07 (pilot −0.12): mouth motion is
  present (C4), but it does not follow the driver. drv_08_5's mouth is three times the driver's,
  and drv_15_0's head moves five times the driver's. C4 measures against the pilot, not the
  driver, so it passes these. **A yawn cue is therefore not validated.** drv_26_5's driver
  pitch_std of 22 is probably a tracking outlier on the real clip.
- **Throughput:** 214–491 s per 60 s clip on two V100s in parallel, about twice Stage C.

Files: `results/stage_d_{clips.csv,verdict.json,contact_sheet.jpg}`. Code: `gen/stage_d.py`,
`gen/pilot_generate.py --variant stage_d`.

# Phase 3 QC pilot batch (2026-12-01): STOP

Pre-registered in `ebab1c3`; the 8 test drivers and the baseline driver were fixed in `7c545a4`, before any clip
was generated. Two-pass generation exactly as in Stage D: syn01–syn04 × (8 test drivers + 1 baseline driver),
36 clips. Each identity's eye baseline comes only from its own clip on the baseline driver (drv_30_5_t150,
ground truth 0.060); every identity's baseline source is `alert`.

**One generation failure, an infrastructure fault:** syn03 × drv_40_10 ran out of GPU memory because another user's
job on the shared server held 29.9 GiB of GPU 0. The clip was re-run, unchanged, once a GPU was free. All 36 clips were
scored together, so no verdict was computed on a partial set.

## Verdict under the pre-registered rule

Gate: a test clip is rejected if |PERCLOS80 − driver `perclos80_cut`| > 0.10.

| Driver PERCLOS bin | Clips | Rejected | Rate |
|---|---|---|---|
| [0, 0.10) | 16 | 0 | 0% |
| [0.10, 0.30) | 8 | 0 | 0% |
| **[0.30, 1]** | **8** | **3** | **37.5%** |
| Overall | 32 | 3 | 9.4% |

The drowsy bin is above the 25% limit, so the result is **STOP**, and nothing further is generated under this pre-registration. By
identity: syn01 1, syn02 1, syn03 0, syn04 1.

The pre-registration expected about 12 clips in the drowsy bin. Selection produced only 2 drivers at or above 0.30 (0.455 and 0.665),
so there are 8; drv_05_10 (0.273) fell just below the line. With 8 clips the threshold is 3 rejections, and that is exactly
what was observed.

## Where the rejections are

All three rejected clips are on one driver, **drv_04_5_t270** (ground truth 0.665, class low_vigilant):

| Identity | PERCLOS | Error | Face detection | pitch_std |
|---|---|---|---|---|
| syn01 | 0.770 | +0.105 | 0.63 | 27.8 |
| syn02 | 0.905 | +0.240 | 0.13 | 6.9 |
| syn03 | 0.634 | −0.032 (passed) | **0.07** | 10.4 |
| syn04 | 0.977 | +0.312 | 0.58 | 7.7 |

On the contact sheet, this driver turns the head down and to the side for most of the clip. All four synthetic faces
follow it into near-profile, with warped hair at the edge, and MediaPipe loses the face. This is the drv_15_0-style head
breakage. The syn03 clip "passes" the gate on 7% of its frames: the gate has no minimum coverage, so a clip that is
barely measurable can be accepted. A low_vigilant driver with a ground truth of 0.665 also suggests that the real-face
PERCLOS on this window is itself inflated by looking down.

The other driver in the drowsy bin, drv_38_10 (0.455), is accurate on all four identities (errors 0.004–0.006).

**Head breakage by driver:** drv_04_5 affects 4 of 4 clips (sustained, with detection collapsing). drv_60_5 affects 0 of 4 on the
metrics, but shows a single tilted-back frame with a hair artefact on syn03 at full detection. All other drivers: none.

## POST-HOC, not pre-registered; does not change the verdict

- **Pooled-baseline sensitivity:** 2 of 32 rejected, and 2 of 8 in the drowsy bin, which is exactly 25% and so does not exceed
  the limit. The governing baseline is the dedicated-clip one, and it stops.
- Leaving out drv_04_5 would give 0 of 4 rejected in the drowsy bin. That is a definition chosen after seeing the result, on 4 clips
  from one driver. It is not evidence that the gate passes.
- **Overshoot persists:** synthetic PERCLOS is above the ground truth on 27 of 32 test clips. The mean signed error is +0.007, +0.055 and +0.081
  across the three bins, growing with drowsiness as in Stage D. drv_05_10 (0.273) misses by 0.064–0.086 on all four
  identities, close to the gate.
- **Sharpness is identity-dependent** (syn01 about 7.5, syn03 about 74 in Laplacian variance), so it can only be compared within
  an identity.

Files: `results/qc_{clips.csv,verdict.json,contact_sheet.jpg}`, `qc/qc_manifest.csv`, `qc/targets.csv`.
Code: `gen/qc_pilot.py`.

# Phase 3 QC RE-PILOT (2026-12-01/02): STOP, and Phase 2 generation ends

Pre-registered in `58fd932`. Head-pose screen fitted and committed in `038f577`; drivers fixed in `e802f7d`.
The generator is unchanged (Stage D two-pass). The fixes cover only the test: (1) a driver head-pose screen;
(2) a detection floor of 0.90; (3) at least 3 drowsy drivers. The pre-registration says a stop here ends Phase 2 generation
permanently, with no third pilot.

## Screen (FIX 1)

Fitted on 2 known-bad drivers and 23 clean ones, so it is a coarse screen, not a validated classifier. It is an OR rule:
- `yaw_off_frac` > 0.244 catches drv_15_0 (0.408 against a clean maximum of 0.081);
- `pitch_down_frac` > 0.028 catches drv_04_5 (0.039 against a clean maximum of 0.018, a thin margin).

Head-down is positive pitch; references are the median of the first 30 frames.
pitch_std, pitch_range, nose_y_drift and detection_rate_cut do not separate the two groups (detection is 1.0 on all 25). In selection the
screen rejected 0 candidates. There were 17 no-nudge skips and none for FIX 3: all three drowsy targets qualified
on their first admissible candidate (cut 0.314, 0.488, 0.714).

## Verdict

| Driver PERCLOS bin | Clips | Rejected | Rate |
|---|---|---|---|
| [0, 0.10) | 12 | 0 | 0% |
| [0.10, 0.30) | 8 | 4 | 50% |
| **[0.30, 1]** | **12** | **7** | **58.3%** |
| Overall | 32 | 11 | 34.4% |

**STOP** (limit 25%). By identity: syn01 3, syn02 2, syn03 3, syn04 3. **Every rejection is due to PERCLOS error. There were none for
detection:** detection is 1.0 on all 36 clips, including all four baselines. The contact sheet shows frontal, intact faces on every
driver, with no head breakage. The screen and floor did their job. The failure is the generator's eye level.

Signed PERCLOS error (synthetic − driver), test clips:

| Driver | Cut | syn01 | syn02 | syn03 | syn04 |
|---|---|---|---|---|---|
| drv_17_0 | 0.010 | +0.004 | +0.003 | +0.004 | +0.003 |
| drv_52_0 | 0.030 | +0.011 | +0.007 | +0.012 | +0.013 |
| drv_37_10 | 0.062 | +0.044 | +0.003 | +0.076 | +0.051 |
| drv_07_10 | 0.101 | +0.038 | +0.050 | +0.026 | +0.044 |
| drv_41_5 | 0.203 | **+0.245** | **+0.115** | **+0.200** | **+0.221** |
| drv_35_10 | 0.314 | **+0.158** | **+0.119** | **+0.176** | **+0.166** |
| drv_31_5 | 0.488 | +0.057 | +0.052 | +0.056 | +0.058 |
| drv_46_10 | 0.714 | **+0.204** | −0.001 | **+0.211** | **+0.200** |

The rejects sit on three drivers, and on each one they are consistent across identities: the error is driver-dependent, not identity-dependent.
Synthetic PERCLOS exceeds the driver's on 31 of 32 test clips; the mean signed error is +0.019, +0.117 and +0.121 by bin. This is the
overshoot already seen in the confirmation run (16/16), Stage D (worst +0.189) and the QC pilot (27/32), now large
enough to fail the gate. drv_41_5 and drv_35_10 had the two highest pitch_std values in the selection (12.6, 8.5), yet passed the screen
and rendered without visible breakage; whether driver head motion drives the overshoot is untested.

## POST-HOC, not deciding

- Pooled-baseline sensitivity: 5/12 rejected in the drowsy bin (41.7%), so it also stops.
- Two pass-1 clips (syn01 and syn02 × drv_35_10) failed on their first attempt and succeeded on an identical retry. The first
  attempt's logs were overwritten by the retry, so the cause is not recorded. Both clips scored at detection 1.0.

## Measurement caveat on the real data (for the write-up)

drv_04_5 is labelled low_vigilant yet measures PERCLOS 0.665. Pose correction undoes yaw, not pitch, so a lowered head
inflates EAR-based closure. `pitch_confounded` rises across classes on the real UTA-RLDD videos: 2/60 (3.3%) alert,
6/60 (10.0%) low vigilant, 8/62 (12.9%) drowsy. Part of the real PERCLOS–drowsiness association may therefore be head pitch.
This is a limitation of the Phase 1 features themselves, not only of the synthetic data.

Files: `results/qc2_{clips.csv,verdict.json,contact_sheet.jpg}`, `results/head_screen_fit.csv`, `head_screen_rule.json`,
`qc2/{driving_clips.csv,selection.json,qc_manifest.csv,targets.csv}`. Code: `gen/head_screen.py`, `gen/qc_pilot.py --batch qc2`.

# POST-HOC label-consistency check (2026-12-02): FAIL

**This is post hoc. It does not overturn the QC stop, Phase 2 generation stays ended, and nothing was generated.** The decision rule was
committed in `75b3fc5` before any prediction was computed. The existing Phase 1.3 restricted detector (no_mouth, 60 s
windows, 3-class, seeds 0–4) predicts every synthetic clip already scored under a subject-level baseline (144 clips, 7
stages, baseline-driver clips included). It also predicts each of the 34 real driving cuts, summarised exactly as a
training window is. For every clip, the detector is trained on all folds except the driving subject's fold (asserted;
no synthetic row is ever trained on). Agreement = prediction equals the driver video's class, as the mean over seeds; the driving agreement
is paired over the same clip list.

**Rule: PASS if synthetic agreement >= driving agreement − 10 points (HGB, all clips).**

| | Clips | Synthetic | Driving (paired) | Gap |
|---|---|---|---|---|
| **HGB, all clips (deciding)** | 144 | **42.8%** | **67.2%** | **−24.4** → **FAIL** |
| HGB, calibrated generator only | 104 | 47.7% | 70.0% | −22.3 |
| logreg, all clips (not deciding) | 144 | 52.1% | 54.2% | −2.1 |
| logreg, calibrated only | 104 | 63.5% | 55.8% | +7.7 |

**HGB by subgroup (synthetic / driving):**
- *By stage:* Gate 4 pilot 33/60; retarget 18/60; Stage C 38/60; confirmation 53/55; Stage D 35/60; QC 47/73; QC re-pilot 51/78.
- *By driver-PERCLOS bin:* [0, 0.10) 34/70; [0.10, 0.30) 44/56; [0.30, 1] 57/74.
- *By true class:* alert 38/76; low_vigilant 26/64; drowsy 58/64.
- *By identity:* the gap runs from −19 to −29, so every identity fails.

**Gate-failed clips:**
- The 14 test clips the QC gate actually rejected (QC + re-pilot) are classified correctly at 57%, against 50% for their drivers (logreg 50/50). So clips that failed driver fidelity carried their labels about as well as their drivers did, which was not well.
- Under the gate applied post hoc to the earlier stages, failed clips score 39%, against 88% for their drivers.
- The gate-PASSED QC clips score 54%, against 79% for their drivers.

So fidelity to the driver's PERCLOS is not what makes or breaks label consistency.

**Confusion, HGB, synthetic (rows = true class; 5 seeds pooled; columns alert / low_vigilant / drowsy):** alert 68 / 72 / 40;
low_vigilant 60 / 59 / 106; drowsy 90 / 44 / 181. On the real drivers: alert 36 / 9 / 0; low_vigilant 4 / 30 / 16; drowsy
10 / 17 / 48. Synthetic alert clips spread across all three classes, and a drowsy-labelled synthetic clip is called alert 29%
of the time (real: 13%).

**Why the two models disagree (diagnostic, after the result).** Synthetic − driver per feature, in training-set SD, with Spearman against the driver:
- *Eye level carries over moderately:* the PERCLOS family and mean openness have shifts of about 0.05 SD and ρ 0.72–0.77.
- *Blink dynamics do not carry over:* closing speed −0.63 SD (ρ 0.24), reopening speed ρ 0.11, blink duration +0.52 SD (ρ 0.54).
- *Head and framing are only loosely tied:* pitch_std, pitch_centered_std, nose_y_drift and face_scale_drift all have ρ ≈ 0.5.

HGB can split on blink kinematics and head features, where the synthetic clips depart from their drivers. Logistic regression leans more on the
PERCLOS family, which transfers. The logreg result is not deciding, and its baseline agreement on the real drivers is low (54%),
so it does not rescue the clips. It does locate the problem: the generator reproduces how closed the eyes are, but not
how they move.

> **Weakened 2026-12-03 by the post-hoc velocity ablation below.** The feature-level transfer measurements in this
> paragraph stand. The inference that HGB fails *because* it depends on eyelid velocity does not: removing the velocity
> features leaves the gap at −20.0, permuting them costs the detector 2.5 points, and the level-only gap shrinks mainly
> because driving agreement falls, not because synthetic agreement rises.

**Under the pre-declared rule this is a FAIL:** the clips do not carry their labels as the real footage does. The pivot is forced, and
this goes into the write-up as supporting evidence for the negative result.

Files: `results/label_consistency_{verdict.json,clips.csv,drivers.csv}`. Code: `gen/label_consistency.py`.

# POST-HOC velocity ablation (2026-12-03): mechanism NOT established

**Post hoc. No gate is re-tested, Phase 2 generation stays ended, nothing was generated.** Definitions and reading
rule committed in `b495a48` (tracker row 2026-12-03) before anything was computed. The label-consistency check above was rerun
with only the detector's feature set changed, on the same 144 clips and 34 driving cuts (features as committed in
`label_consistency_{clips,drivers}.csv`). The no_mouth row reproduces the committed −24.4 exactly (asserted). Gap CIs come from 5000 bootstrap resamples of
driving clips.

- **level_only** (6 features): the PERCLOS family, mean openness, total closure per minute, microsleeps per minute.
- **velocity** (4 features): closing speed, reopening speed, blink duration, blink rate.
- **no_velocity** (11 features): no_mouth minus velocity. This set keeps the head and framing features and long closures.

**Prediction under test:** level_only shows a much smaller synthetic-minus-driving gap than no_mouth's −24.4. **Rule (HGB):** the mechanism is
SUPPORTED only if (1) the level_only gap is >= −10; (2) the 95% CI of (level_only gap − no_mouth gap) lies above 0; and (3) level_only real
3-class video accuracy is >= 45%.

| Feature set | Real 3-class video acc. (LOFO, HGB) [95% CI] | Synthetic agreement | Driving agreement (paired) | Gap [95% CI] | Gap − no_mouth gap [95% CI] |
|---|---|---|---|---|---|
| no_mouth (15) | 62.1 [56.0, 68.3] | 42.8 | 67.2 | **−24.4** [−39.6, −8.2] | — |
| **level_only (6)** | **63.4** [57.3, 69.3] | 41.4 | 46.9 | **−5.6** [−22.9, +13.0] | +18.9 [0.0, +39.0] |
| velocity (4) | 50.0 [44.8, 55.5] | 34.7 | 30.6 | +4.2 [−14.7, +21.9] | +28.6 [+4.3, +52.7] |
| no_velocity (11) | 61.0 [54.4, 66.9] | 41.5 | 61.5 | **−20.0** [−36.3, −1.6] | +4.4 [−6.2, +15.6] |
| *logreg, not deciding:* no_mouth / level_only / velocity / no_velocity | 56.6 / 56.6 / 40.1 / 56.6 | 52.1 / 48.6 / 27.1 / 51.4 | 54.2 / 51.4 / 45.1 / 51.4 | −2.1 / −2.8 / −18.1 / 0.0 | |

**Verdict under the declared rule: NOT SUPPORTED.** Criterion 1 passes (−5.6) and criterion 3 passes (63.4%). Criterion 2 fails: the
paired improvement is +18.9 points, but its CI lower bound is 0.0, so it does not lie above 0. Read literally, the result is
borderline. Read substantively, the case is weaker than that, for three reasons:

1. **The gap closes from the wrong side.** Synthetic agreement barely moves (42.8 → 41.4). Driving agreement falls (67.2 → 46.9). Level
   features do not make the synthetic clips carry their labels better. They make the detector worse on these 34 single 60 s driving cuts, even though
   its full-video majority-vote accuracy is unchanged (63.4%). By class, the level_only gap is still −21.7 on alert clips.
2. **Removing velocity does not remove the gap.** no_velocity, which drops exactly the features said to be at fault, still shows −20.0
   [−36.3, −1.6]; its improvement over no_mouth is +4.4 [−6.2, +15.6]. If velocity carried the failure, this row would close.
3. **The detector barely uses velocity** (permutation importance, Phase 1 `results/posthoc_permutation_importance.csv`): permuting the four
   velocity features together costs 2.5 ± 2.1 points of video accuracy. Permuting the six level features together costs 25.3 ± 2.8 points.

The velocity-only row is uninformative: its driving agreement is 30.6%, below chance, so a near-zero gap there is two near-chance numbers. Its HGB
seeds are identical because sklearn rounds max_features × 4 = 3.2 up to 4, which leaves nothing for the seed to randomise.

**What section "Why the two models disagree" can still say.** It can still say that blink kinematics transfer poorly at the feature level (closing speed ρ 0.24, reopening
ρ 0.11), as measured. It can no longer say that this is *why* the HGB detector rejects the synthetic labels. What differs between
no_velocity (−20.0) and level_only (−5.6) is the four head/framing features plus long closures. That makes them the next candidate, but
**it is a new post-hoc hypothesis, not tested here**, and it must not be written up as a finding. The negative result for Phase 2 stands
regardless. Under every other feature set, synthetic agreement is 41–43% (HGB) or 49–52% (logreg), against 33% chance. No set makes the clips usable as labelled training data.

Files: `results/velocity_ablation_{label_consistency.csv,verdict.json}`. Code: `gen/velocity_ablation.py`. Real-data runs: Phase 1
`results/detector_window_runs.csv`, batches `20261203T171858Z-2b3a53` (no_mouth), `…171943Z-ef8eff` (level_only),
`…172022Z-50dfe4` (velocity), `…172059Z-771f07` (no_velocity).

# EXPLORATORY failure-mode analyses (2026-12-03): descriptive, not pre-registered, not tests

Run after the velocity ablation, to see whether a simple mechanism was visible. Inputs are the committed label-consistency tables;
nothing was generated or retrained. Code: `gen/exploratory_failure_modes.py`. Outputs: `results/exploratory_failure_modes.json`,
`exploratory_feature_shift.csv`, `exploratory_overshoot_clips.csv`.

**Two opposite failure modes, separated by configuration.**
- Uncalibrated clips (Gate 4 pilot, retarget; 40) never close the eyes. On true-drowsy clips, PERCLOS sits 0.395 below the driver
  (0 of 15 above it), and 92.0% of predictions are alert against 33.3% for the drivers.
- Calibrated clips (104) overshoot, and predictions skew drowsy. The ordinal skew is +0.12, against −0.13 for the drivers. True
  low_vigilant clips are called drowsy 54.0% of the time against 28.0%.
- Pooled, these two modes looked like a paradox: clips measuring more closed yet classifying as less drowsy. Splitting by stage
  dissolves it.

**Mean openness opposite to PERCLOS: not supported.** Openness is above the driver on 0 of 36 QC re-pilot clips. Across all
144 clips, Spearman(Δopenness, ΔPERCLOS80) is −0.61, so the two shifts move together.

**Per-clip overshoot against per-clip prediction shift (calibrated only): not established.** Spearman +0.06 [−0.20, +0.31],
resampling 34 driving subjects. By true class: alert +0.46, low_vigilant +0.40, drowsy +0.24, and every CI includes 0. True-alert clips
shift most (+0.68 classes) while barely overshooting (+0.009). That is the open question carried into the final report.
