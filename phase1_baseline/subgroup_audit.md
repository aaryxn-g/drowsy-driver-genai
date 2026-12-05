# Phase 1.3 subgroup audit

Last updated 2026-12-05 (2026-11-28 for every number; the 2026-12-05 edit adds the external
reinterpretation below and changes no result).

> **READ THIS FIRST, it changes what the nulls below mean.** This audit's conclusion that no axis
> exceeds a chance baseline is a statement about what 60 subjects could resolve, not about what is
> there. As of 2026-12-05 that is demonstrated for one axis rather than inferred: an external paired
> measurement over 18 NTHU-DDD subjects, each recorded with and without glasses, finds a real glasses
> effect (EAR span -0.074 and drowsy PERCLOS -0.161, both p 0.0028, surviving Bonferroni over 6
> pre-registered tests) where this audit scored the glasses gap at 3.3 points against a null mean of
> 7.7, p 0.74. **Both instruments used here missed it.** Per-group macro F1 had 17% power at the
> glasses axis's 9-against-48 shape, as the power section below predicts. And face-detection rate is
> structurally blind to the failure mode: glasses leave the face findable (paired detection
> difference -0.019, p 0.325) while flattening the signal measured off the found face. So
> "99.7% detection on glasses wearers" below is true and is not evidence of fairness. Do not cite any
> null here as a fairness result. Gender presentation, the other 9-subject axis, carries the same risk
> and has had no external check. See `PROJECT_TRACKER.md` decision row 2026-12-05 and
> `phase7_writeup/report.md` Section 3.4; results in `results/nthu_glasses_paired.csv`.

Source for the Phase 1 deliverable report. Every number here points
at a results file; the rules behind each analysis were committed before it was run (decision
rows dated 2026-11-28 in `PROJECT_TRACKER.md`, commits `bc99de6` (pre-rewrite `843f080`) and `8dbe8fc` (pre-rewrite `e013f8c`)).

## Setup

- Predictions: 60 s windows, 3-class HGB, majority vote per video, leave-one-fold-out over the
  5 official UTA-RLDD folds, 5 seeds pooled (source batch `20261125T065741Z-04b301`). No
  retraining for the audit.
- Labels: annotator 1, `data/subgroup_annotations_prefilled.csv` (sha1:0254a281a1f5). The
  second annotator, Cohen's κ and the blind ITA spot-check are **still outstanding**.
- Collapse rules: skin tone Very light + Light → Light, Intermediate + Tan → Medium,
  Brown + Dark → Dark, no ITA value → `unknown`; age 18-25 vs 26+; gender presentation and
  glasses as annotated; `unsure` kept as its own row.
- 95% CIs: 2000 bootstrap resamples of subjects within each group. Groups under 3 subjects
  and `unknown`/`unsure` are listed but kept out of the max-min gap.

`python -m src.audit`, `python -m src.audit --skin-tone-reliable-only`,
`python -m src.audit --ita-covariates`.

## Results, all 60 subjects

Audit batch `20261128T133213Z-dc1b89` in `results/subgroup_audit.csv`.

| Axis | Group | Subjects | Videos | Macro F1 % [95% CI] | Detection % | Windows dropped |
|---|---|---|---|---|---|---|
| Skin tone | Light | 15 | 46 | 65.9 [52.6, 77.7] | 99.4 | 2 / 887 |
| | Medium | 17 | 52 | 54.9 [39.1, 68.7] | 98.7 | 28 / 1012 |
| | Dark | 26 | 78 | 62.7 [54.2, 69.8] | 99.7 | 0 / 1507 |
| | unknown* | 2 | 6 | 66.7 [33.3, 100] | 92.3 | 12 / 131 |
| Age | 18-25 | 15 | 46 | 68.7 [55.2, 80.0] | 97.9 | 35 / 895 |
| | 26+ | 43 | 130 | 59.1 [51.7, 65.8] | 99.5 | 7 / 2526 |
| | unsure* | 2 | 6 | 55.7 [33.3, 78.0] | 99.8 | 0 / 116 |
| Gender presentation | female | 9 | 27 | 64.8 [44.4, 83.8] | 98.7 | 8 / 520 |
| | male | 51 | 155 | 60.8 [53.9, 67.2] | 99.2 | 34 / 3017 |
| Glasses | glasses | 9 | 27 | 64.8 [46.7, 80.4] | 99.7 | 0 / 534 |
| | none | 48 | 146 | 63.1 [56.1, 69.6] | 98.9 | 42 / 2833 |
| | unsure* | 3 | 9 | 23.1 [4.2, 36.8] | 99.9 | 0 / 170 |

\* listed, not in the gap.

Max-min macro F1 gap: skin tone **11.1** [2.5, 30.5] (Light vs Medium), age 9.6 [0.5, 23.5],
gender presentation 3.9 [0.4, 24.3], glasses 1.7 [0.2, 21.7].

**No baseline gap is statistically established at n=60.** Every group CI overlaps every other
on its axis, and a bootstrapped max-min gap is biased upward, since sampling noise alone makes
the maximum larger and the minimum smaller. This is a property of the dataset (60 subjects,
9 women, 0 of African descent), not an analysis choice. It is why the Phase 4 endpoint is a
*paired* change in gap, where the subject-sampling noise is shared by both models and cancels.

### Tracking fairness

Detection rate is at least 97.9% in every gap-eligible group. Window drops for low coverage
are concentrated in individual subjects, not spread across groups. Subject 49 (Medium, 18-25)
lost 27 of 85 windows (32%), and subject 30 (18-25) lost 8 of 62. Medium's and 18-25's higher
drop rates are mostly those two people.

The two `unknown` skin-tone subjects, 26 and 30, are also the worst tracked (92.3% detection,
9.2% of windows dropped). ITA failed on them for `non_positive_b_star` and too few usable
reference frames, which means the same footage that defeats landmark tracking also defeats
skin measurement. Their skin tone is unmeasured exactly where tracking is weakest, so this
audit cannot rule out that tracking failure depends on skin tone.

## Sensitivity: skin tone on ITA-reliable subjects only

Audit batch `20261128T134204Z-be594a`. 32 of 60 subjects have `ita_reliable = True`.

| Group | Subjects | Videos | Macro F1 % [95% CI] | Detection % | Windows dropped |
|---|---|---|---|---|---|
| Light | 7 | 21 | 61.0 [41.2, 80.1] | 99.2 | 1 / 402 |
| Medium | 10 | 31 | 56.5 [37.8, 72.5] | 98.1 | 27 / 609 |
| Dark | 15 | 45 | 63.0 [51.6, 73.1] | 99.8 | 0 / 868 |

Gap 6.5 [2.6, 33.7], best Dark, worst Medium.

On reliable ITA, Medium is still the worst group. The 11.1-point headline, however, shrinks to
6.5 and the best group changes from Light to Dark, because Light loses about 5 points once its
8 unreliable-ITA subjects are removed. **So the size of the skin-tone gap, and which group comes
out on top, depend on ITA measurement quality.** Only "Medium is lowest" holds up in both
versions. Both versions are reported, and neither replaces the other.

## Is ITA measuring lighting?

`results/ita_covariates.csv`, batch `20261128T134206Z-20d012`, 58 subjects with an ITA value.
Covariates come from the subject's alert video, which is where the reference frames are taken.

| ITA against | Spearman ρ | p |
|---|---|---|
| L*, mean over reference frames | 0.93 | 2e-26 |
| bitrate_kbps | −0.05 | 0.71 |
| effective resolution, short side | 0.00 | 0.98 |
| detection_rate, alert video | −0.08 | 0.53 |
| detection_rate, all videos | −0.02 | 0.88 |
| container rotation flag | −0.01 | 0.92 |

ITA does not track video quality, tracking quality or rotation. It is effectively independent of
all of them, so the rotation bug still open in `subgroups.py` does not show up as an ITA bias.

The strong correlation with L* **cannot be used either way**. ITA is defined as
atan((L* − 50) / b*), so it rises with L* by construction. L* combines a subject's skin lightness
with the exposure of the shot, and nothing in this data separates the two. The underexposure
hypothesis is therefore **neither confirmed nor ruled out**. Twelve subjects below −30° in a
dataset with no subjects of African descent remains an unexplained result. Separating the two
would need an exposure reference that does not depend on skin, such as the L* of a fixed
background region in the same frames, or the blind human spot-check.

## What ITA measures

ITA here measures **apparent** skin tone: the colour of the skin as this camera recorded it
under this lighting. For a camera-based detector this is arguably the variable that matters,
because the model only ever sees apparent tone. It is not the same as a subject's actual skin
tone, and the report must not describe it as if it were. "Dark" in this audit means
"recorded dark", which may combine darker skin with a darker shot.

## POST-HOC (2026-12-03): gap metrics beyond max-min

Declared in `b495a48` before computing. `python -m src.posthoc gaps` → `results/posthoc_gap_metrics.csv`. These use the same votes (60 s, 3-class HGB, seeds 0-4
pooled) and the same within-group subject bootstrap (2000 draws, seed 0). The max-min values and CIs reproduce `subgroup_audit.csv`
exactly. **SD** is the SD of group macro F1 (ddof 0); for 2-group axes it is max-min / 2 and adds nothing. The **equalized-odds gap**
is the maximum, over the three classes treated one-vs-rest, of the larger of the TPR range and the FPR range across groups. The **null** column shuffles
group labels across subjects (2000 permutations) and gives the mean the statistic reaches by chance at these group sizes,
with p = P(null ≥ observed).

Restricted (no_mouth) detector, the Phase 4 baseline. Points [95% CI]; null mean; p:

| Axis (groups) | Max-min macro F1 | SD of group F1 | Equalized-odds gap |
|---|---|---|---|
| Skin tone (Dark 26 / Light 15 / Medium 17) | 14.3 [4.3, 32.6]; null 10.7; p 0.25 | 5.8 [1.9, 13.9]; null 4.6; p 0.28 | 19.1 [16.0, 52.3]; null 25.6; p 0.78 |
| Skin tone, ITA-reliable (15 / 7 / 10) | 16.3 [5.5, 43.1]; null 15.0; p 0.39 | 6.7 [2.4, 18.3]; null 6.4; p 0.42 | 32.1 [24.4, 72.7]; null 35.2; p 0.54 |
| Age (18-25 15 / 26+ 43) | 10.0 [0.8, 22.7]; null 6.5; p 0.22 | 5.0 | 33.7 [14.4, 56.3]; null 18.0; p 0.04 |
| Gender presentation (F 9 / M 51) | 2.5 [0.3, 21.2]; null 8.0; p 0.81 | 1.2 | 30.1 [14.2, 62.4]; null 21.6; p 0.18 |
| Glasses (9 / 48) | 3.3 [0.4, 30.3]; null 7.7; p 0.74 | 1.6 | 27.3 [13.4, 58.6]; null 21.7; p 0.27 |

The full-feature batch is in the CSV: skin tone 11.1 / 4.7 / 16.9, age 9.6 / 4.8 / 21.2, gender 3.9 / 2.0 / 12.3, glasses 1.7 / 0.8 / 16.4.

**How to read this.**
- **The glasses row is a known miss, not a small true effect.** See the note at the top of this file:
  an external paired design finds the effect this row scored below its own chance mean.
- **No macro-F1 gap on any axis exceeds what random group assignment produces.** The headline skin-tone gap of 14.3 sits against a
  null mean of 10.7 (p 0.25). On the ITA-reliable subset the gap is 16.3 against a null of 15.0. The upward bias of max-min is visible here: with
  groups of 7-26 subjects, about 11-15 points of "gap" is expected from noise alone.
- **The equalized-odds point estimate often sits at or below its own bootstrap CI.** For example, skin tone gives 19.1 [16.0, 52.3]. A range-of-rates statistic
  is pushed upward by resampling, so the CI is only a range, not a test. Use the permutation p instead.
- **Screening signals, not findings.** There are about 60 class-level components across axes and batches, so a few p < 0.05 are
  expected by chance. On the restricted model: age's EO gap is low_vigilant recall, 76% (18-25) vs 42% (26+), component
  p 0.018. Gender presentation's is alert recall, **64% for the 9 women vs 95% for men** (p 0.009): alert women are flagged as
  fatigued, i.e. false alarms. Glasses: **44% of non-alert videos from the 9 glasses wearers are called alert** vs 17% (alert
  FPR range p 0.024): missed fatigue. Both rest on 9 subjects. They are safety-relevant and belong in the Phase 6 false-alarm analysis
  (6.3) as hypotheses to check, not as established gaps. None of them appears in the full-feature model at p < 0.05, so the restriction may matter.

## POST-HOC (2026-12-03): statistical power

`python -m src.posthoc power` → `results/posthoc_power.csv`. Nothing parametric. Each simulated subject is one of the 60 real
subjects' pooled-seed confusion matrices from the restricted batch (3 videos × 5 seeds), drawn with replacement. Weights are tilted
exponentially on per-subject accuracy until the two populations' macro F1 differ by the target. Each simulated study is tested with a two-sided
subject-level permutation test (500 permutations, α 0.05), over 1000 studies per cell. Null check: type I error 0.049 (n 15) and 0.058 (n 60).

| Subjects per group | 10 | 15 | 20 | 26 | 30 | 40 | 50 | 60 | 80 | 100 | 130 | 160 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Power, 10-point gap | .11 | .16 | .20 | .25 | .28 | .37 | .46 | .52 | .62 | .76 | .87 | .92 | .97 |
| Power, 15-point gap | .25 | .32 | .38 | .51 | .57 | .69 | .81 | .89 | .95 | .98 | 1.0 | 1.0 | 1.0 |

- **A 10-point macro-F1 gap needs about 110 subjects per group for 80% power** (interpolated between 100 at 0.76 and 130 at 0.87). A
  15-point gap needs about 50. The SD of the observed gap is 9.7 points at 15 per group and 4.6 at 60.
- **At the audit's actual sizes the power is 16-25%.** A minority of 9 against 51 (gender, glasses) has 17% power. Growing the
  minority alone saturates: 200 against 51 still reaches only 68%.
- **This prediction has since been corroborated externally.** The 17% figure for a 9-against-48
  minority is exactly the glasses axis, and a paired 18-subject design on NTHU-DDD finds the effect
  this audit could not (top of this file). Pairing is why: it removes the between-subject variance
  that dominates at these sizes. The corroboration is directional, since this simulation covers an
  unpaired two-sample test and not a paired one, and no paired power estimate was made.
- **Practical consequence: pairing is cheaper than recruiting.** Where a condition can be applied
  within subject, as glasses, illumination and camera placement all can, prefer the paired design over
  recruiting toward 110 subjects per group.
- **Consequence:** the Phase 1.3 audit cannot distinguish a 10-point subgroup gap from zero, so its gaps are descriptive. The
  Phase 4 primary endpoint (paired change in the skin-tone gap) pairs the same subjects, which removes between-subject variance from the
  *change*. That design is better than this two-sample case, but it is not covered by this simulation and should get its own
  before Phase 4 claims a reduction.
- Caveats: resampling 60 subjects cannot represent heterogeneity beyond them. The tilt is one way to build an alternative.
  The test is two groups; a max-min over three groups would need more.

## POST-HOC (2026-12-03): which features carry the 62.1%

`python -m src.posthoc importance` → `results/posthoc_permutation_importance.csv`. Restricted HGB, the same leave-one-fold-out models
as the logged baseline (base video accuracy reproduces 62.1%). Each feature, or group of features permuted jointly, is shuffled within each held-out
fold's windows; 10 repeats × 5 seeds. Values are the drop in majority-vote video accuracy, mean ± SD over the 50 repeats.

| Permuted | Δ video acc. | Δ video macro F1 | Δ window macro F1 | Share of repeats with a drop |
|---|---|---|---|---|
| **Eye-level group** (6) | **25.3 ± 2.8** | 24.5 | 18.0 | 1.00 |
| mean_openness | 8.2 ± 2.4 | 6.9 | 7.0 | 1.00 |
| perclos80_mean | 6.0 ± 2.0 | 5.4 | 5.2 | 1.00 |
| mean_blink_duration_s | 2.7 ± 1.4 | 2.7 | 0.7 | 0.96 |
| Velocity group (4) | 2.5 ± 2.1 | 3.5 | 4.0 | 0.84 |
| every other single feature | −0.8 to 1.7 | | | 0.26-0.76 |
| Head/framing group (4) | −0.6 ± 2.1 | −0.2 | −0.3 | 0.34 |
| total_closure_s_per_min | **−2.9 ± 2.0** | −3.2 | −0.1 | 0.04 |

- **The 62.1% is carried by eye level, mostly mean openness and PERCLOS80.** Within the level group the features are correlated, so single-feature drops understate it. The group drop (25.3, close to taking the detector to chance) is the number to cite.
- The velocity group adds about 2.5 points. The head/framing group adds nothing measurable.
- Permuting `total_closure_s_per_min` *raises* accuracy in 96% of repeats. It appears to hurt held-out accuracy. That is a candidate for
  removal, but removing it now would be tuning on the test folds, so it stays.
- Consistent with this, the level_only set alone scores **63.4%** [57.3, 69.3] 3-class video accuracy (batch `20261203T171943Z-ef8eff`),
  velocity-only 50.0%, no_velocity 61.0%.

## Open items

- Annotator 2, κ on age, gender presentation and glasses, and the blind ITA spot-check.
- **A per-group signal AMPLITUDE measure to sit beside face-detection rate**, such as the per-subject
  EAR span used in the NTHU analysis. Detection rate alone cannot see a subgroup that tracks normally
  while the measured signal off the face is flattened, which is the glasses failure mode.
- **An external paired check on gender presentation**, the remaining 9-subject axis, by the design that
  worked for glasses. No dataset to hand records the same subjects across that axis, so this needs a
  different approach, not just different data.
- An exposure proxy that does not depend on skin (background L*), to separate lighting from
  tone.
- `subgroups.py` should read video through `video.OrientedVideo`. No ITA bias from rotation is
  visible, but the invariant still stands.
