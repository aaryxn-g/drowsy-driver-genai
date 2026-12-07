# CLAUDE.md — project memory for Claude Code sessions

Read automatically at the start of a session in this repo. Keep it current: it is how a
fresh session picks up context instantly.

Last updated 2026-12-07.

## What this project is

Use conditional face-video generation (GAN or diffusion reenactment) to synthesise
drowsiness cues (eye closure, yawn, head nod) on demographically diverse synthetic
identities, in order to close subgroup accuracy gaps in a real-time fatigue detector
trained on small, imbalanced real data.

The headline result is **not** higher accuracy. It is a smaller gap between the best and
worst demographic subgroup, with the overall figure held, reported honestly either way.

- Phase-by-phase plan: `docs/full_project_plan.md`
- Live status: `PROJECT_TRACKER.md` — check first, update after every finished item
- Prompts for this repo: `docs/CLAUDE_CODE_PROMPTS.md`
- Prompts for the GPU server: `docs/SERVER_PROMPTS.md`

## Where things run

A faculty GPU server on the campus network, over SSH and VS Code Remote-SSH. See
`phase0_scoping/compute_plan.md`. Everything heavy runs there, including the dataset
download and the CPU-bound feature extraction. The laptop is for writing and git.

Shared machine, no known scheduler: run `nvidia-smi` before any GPU job, pin with
`CUDA_VISIBLE_DEVICES`, use tmux for anything long.

## Repo layout

- `phase0_scoping/` — literature, dataset decisions, compute plan, data budget
- `phase1_baseline/` — baseline detector: feature pipeline, architecture benchmark, subgroup audit
- `phase2_generator/` — GAN/diffusion reenactment pipeline and pilot comparison
- `phase3_synthetic_dataset/` — generated dataset (raw and balanced) and QC
- `phase4_retraining_sweep/` — real+synthetic ratio sweep, the centrepiece result
- `phase5_stress_test/` — night/IR, occlusion, cross-dataset evaluation
- `phase6_responsible_ai/` — fairness, privacy, false alarms, datasheet
- `phase7_writeup/` — ablations, final report

## Phase 1.1 is built. Read it before touching it.

`phase1_baseline/src/` holds a working, tested two-pass feature pipeline. Full description
in `phase1_baseline/README.md`.

| Module | Role |
|---|---|
| `manifest.py` | scans UTA-RLDD, discovers subject/fold/class, refuses to guess |
| `video.py` | opens videos the right way up, verifies rotation, records quality covariates |
| `geometry.py` | per-frame EAR, MAR, head pose (solvePnP), yaw correction |
| `blinks.py` | openness normalisation, closure events, rolling PERCLOS |
| `landmarks.py` | MediaPipe wrapper, supports both solutions and tasks APIs |
| `extract.py` | pass 1, video to per-frame parquet, resumable |
| `aggregate.py` | pass 2, per-frame to per-video features; `--window-s` for per-window features |
| `selfcheck.py` | validates the landmarker on one real video |
| `subgroups.py` | reference frames, ITA and annotation sheets; never guesses human labels |
| `detector.py` | Phase 1.3 baseline detector, per video or per window, leave-one-fold-out |
| `audit.py` | Phase 1.3 subgroup audit on logged votes: fixed collapse rules, accuracy and tracking per group |
| `posthoc.py` | post-hoc: SD / equalized-odds gap metrics with permutation null, power simulation, permutation importance |
| `nthu_manifest.py` | NTHU-DDD scanner, separate from `manifest.py`; asserts annotation length == DECODED frames |
| `nthu_analysis.py` | NTHU glasses effect (paired over 18 subjects) and external PERCLOS validation |

`python -m pytest tests -q` from `phase1_baseline/` should pass clean. If it does not, fix
that before anything else.

## Invariants that must not be broken

These are load-bearing. Breaking one invalidates results silently rather than loudly.

**Subject-level splits, always.** Use the five official UTA-RLDD folds. A subject appears in
exactly one fold. Never a random frame or video split. Identity leakage is why the
literature reports 99% and honest evaluation reports 65%. Assert it in code, do not merely
intend it.

**The eye-openness baseline is per subject, from their alert video**, reused across all
three of their videos. A within-video percentile would rescale drowsiness away, because a
drowsy video may never contain a fully open eye. The pipeline would run clean and the
numbers would be worthless. See `aggregate.py:build_baselines`.

**Undetected frames are NaN.** Never dropped (compresses the timeline, corrupts durations),
never counted as closed (makes a tracking failure look like a drowsy driver). PERCLOS
excludes them from numerator and denominator and reports `coverage`.

**Never drop subjects to save time or space.** 60 subjects, 9 women, 0 of African descent.
Subsetting subjects destroys the ability to measure the gap. Cut clip length or clip count
instead. See `phase0_scoping/data_budget.md`.

**Test on real data only.** Synthetic samples never appear in a test set, at any mix ratio.

**Face-detection rate is a fairness metric**, logged per video. If tracking fails more for
one subgroup, that is a distinct finding from the detector being inaccurate, and it must
not hide inside an accuracy number. NECESSARY BUT NOT SUFFICIENT: it cannot
see a subgroup whose face tracks normally while the measured signal off it is flattened, which is
exactly what glasses do (detection unchanged p 0.325, EAR span down 28%). Pair it with a per-group
amplitude measure.

**NTHU-DDD is licensed and must not be redistributed.** Only per-video AGGREGATE features and
statistics are committed, the same standard as UTA-RLDD: no videos, no frames, no per-frame tables,
no annotation files. `.gitignore` covers `Training_Evaluation_Dataset/`, `Testing_Dataset/` and the
1,505 annotation `.txt` files; verify with `git check-ignore` on a real file before staging.
NTHU's annotation channels are one character per frame, and the mouth channel is `1` = Yawning,
`2` = Talking & Laughing, the opposite of what the other channels suggest by analogy.

**Nothing derived from real participants' faces is ever committed, and the repo stays private
regardless.** That means no participant images or contact sheets, no driving crops, no LivePortrait
`.pkl` motion templates, and no per-frame landmark tables. Annotation contact sheets live in
`~/aaryan_drowsy_private/`. Aggregate statistics and metrics are fine. Stage files by explicit path
and check the staged list before committing. `.gitignore` enforces the common cases but is not the only guard.

**Rotation metadata must be honoured, and never assumed to be.** UTA-RLDD files store sideways
pixels plus a container flag, and whether `cv2.VideoCapture` acts on it depends on the build.
A sideways face inverts EAR without raising anything, and if the file is an alert video it
corrupts that subject's baseline and so all three of their videos. Rotate before any downscale.
Read video through `video.OrientedVideo`, which checks the result per video. `subgroups.py`
does not do this yet; see the tracker. `rotation_deg` uses OpenCV's sign, the opposite of ffprobe's.

## Conventions

- Every trained run logs architecture, mix ratio, seed, subgroup metadata version, overall
  F1, per-subgroup F1 and latency to a CSV in that phase's `results/`. Append with a
  `run_id`; never overwrite.
- Seeds set and logged for numpy, torch and python random. Minimum 3 per Phase 4 cell.
- Real and synthetic samples always carry `is_synthetic` and `provenance_id`.
- Subgroup labels come from `phase1_baseline/data/subgroup_annotations.csv`. Never re-derive
  ad hoc.
- Any "we chose X because" claim in the report must point at a results file or chart.

## Datasets (verified 27 Sep 2026, see `phase0_scoping/dataset_decision.md`)

UTA-RLDD is primary: 60 subjects, 180 videos, roughly 30 hours, colour, real (not acted)
drowsiness, five official folds. The published baseline on those folds is **65.2% video
accuracy** (Ghoddoosian et al., CVPRW 2019); human observers scored 57.8%.

Also: YawDD (yawn cues, real in-car colour, not downloaded), NTHU-DDD (official licence; held on the
LAPTOP only, since the server's SSH ForceCommand blocks file transfer, so its analysis runs there.
Day `noglasses`/`glasses` analysed 2026-12-05; night scenarios, 15 fps, still unused), FFHQ
(identity pool, CC BY-NC-SA 4.0, which forces the synthetic release licence), FairFace
(demographic labelling).

CelebA and DMD are not used. Never use NTHU-DDD Kaggle mirrors: frames only, no subject
IDs, unknown licence, and they breach NTHU's no-redistribution term.

## Current status

UTA-RLDD is downloaded and all 182 videos are extracted (`phase1_baseline/data/video_features.csv`).
Gate 3 passed: mean PERCLOS80 rises 0.040 / 0.126 / 0.266 across alert / low vigilant / drowsy.

Phase 1.3 baseline detector (`src/detector.py`), leave-one-fold-out, subject-level bootstrap CIs:
- per video: HGB 53.5% 3-class video accuracy, 81.1% binary alert-vs-drowsy
  (published baseline 65.2%, human observers 57.8%)
- per window, majority vote to video: 60 s windows give 62.9% 3-class [95% CI 57.0, 68.3]
  and 86.6% binary. Shorter windows score lower; the Phase 2 clip length is 60 s (decision
  row 2026-11-25 in the tracker)

Results live in `phase1_baseline/results/*.csv`, tracked in git, appended never overwritten.
Subgroup audit done 2026-11-28 (`src/audit.py`, `results/subgroup_audit.csv`), collapse rules fixed
beforehand: max-min macro F1 gap 11.1 points on skin tone, 9.6 on age, all CIs wide and overlapping.
On ITA-reliable subjects only the skin-tone gap is 6.5. ITA is independent of video quality
and tracking, but its exposure confound cannot be tested yet. Writeup: `phase1_baseline/subgroup_audit.md`.
Phase 4 primary endpoint is fixed: the paired change in skin-tone gap (tracker, 2026-11-28).
Phase 4 feature set restricted 2026-12-01 (deviation row): mouth features dropped from baseline and augmented models. Restricted baseline: 62.1% 3-class video accuracy (vs 62.9), but skin-tone gap 14.3 (vs 11.1), best group Dark (was Light), worst Medium; ITA-reliable gap 16.3 (vs 6.5). Phase 4 pairs against the restricted baseline (`detector --feature-set no_mouth`).
Annotator 2 / κ and the ITA spot-check are still outstanding.
POST-HOC 2026-12-03 (rules `b495a48`): (1) velocity ablation does NOT establish the velocity mechanism: label-consistency gap
level_only −5.6 vs no_mouth −24.4, but the paired improvement CI touches 0, the gap closes because driving agreement falls, and
no_velocity still shows −20.0. Do not claim the detector rejects synthetic clips because of eyelid velocity. (2) A 10-point macro-F1
gap needs ~110 subjects/group for 80% power; the audit has 16-25%, so subgroup gaps are descriptive. (3) No axis's F1 gap exceeds
its permutation null (skin tone 14.3 vs null 10.7). (4) The 62.1% is carried by eye level (group permutation −25.3 points); velocity −2.5.

**The Phase 1 subgroup null is a POWER FAILURE, not evidence of fairness, and as of 2026-12-05 this is
demonstrated for the glasses axis, not merely suspected.** NTHU's paired 18-subject measurement finds a
real glasses effect (p 0.0028) where the audit scored 3.3 points against a chance mean of 7.7. Both audit
instruments missed it: per-group F1 had 17% power at 9-against-48, and face-detection rate is
STRUCTURALLY blind to a subgroup that tracks fine while the signal measured off the face is flattened.
Do not cite "no axis exceeds chance" as a fairness result. Any future audit needs a per-group signal
AMPLITUDE measure (e.g. EAR span) beside detection rate. Gender presentation is the other 9-subject axis
and carries the same risk, unchecked. Report Section 3.4 is the integrated argument.

**NTHU-DDD external validation DONE 2026-12-05 (pre-registered `54925a8`), report Section 4.** Ran on the
laptop, not the server. 72 videos, 18 subjects x noglasses/glasses x sleepy/nonsleepy, 213,158 frames;
all four annotation channels match the decoded frame count on all 72. IR tracking is the binding limit:
detection 75.4% vs >=97.9% on UTA-RLDD, 25/72 videos below the 0.70 flag, 32.7% of 10 s windows dropped.
PERCLOS validates externally: within-unit Spearman vs NTHU's human drowsiness label, median 0.653, 35/36
units and 18/18 subjects positive. It validates a DROWSINESS INDICATOR, not a closure measure: NTHU's
labels are state judgements and its drowsiness is acted. Glasses, paired within subject: EAR span -0.074
and drowsy PERCLOS -0.161 (both p 0.0028, Bonferroni-surviving) while detection rate is unchanged
(p 0.325), so the axis degrades through amplitude loss that a detection-rate metric misses. Exploratory:
the alert/drowsy detection gap is a scripted "looking aside" artefact (rho -0.81 within non-drowsy
videos), not a drowsiness effect. Phase 5 night-IR remains undone.

**Final report written 2026-12-03: `phase7_writeup/report.md`** (figures: `phase7_writeup/make_figures.py`). Exploratory, not tests: two opposite failure modes by configuration (uncalibrated undershoot, calibrated overshoot skewing drowsy); per-clip overshoot does not predict misclassification (+0.06 [−0.20, 0.31]); 8 of 60 subjects show no PERCLOS rise and get 0/40 drowsy votes right.
**Phase 2 generation has ENDED (2026-12-02).** Post-hoc label-consistency check (rule `75b3fc5`) FAILED: the restricted detector agrees with the true class on 42.8% of the 144 existing synthetic clips against 67.2% of their real drivers (HGB, −24.4 points). Eye level transfers, blink kinematics do not. The existing clips are not usable for Phase 4; the pivot is forced. The QC re-pilot (head-pose screen, detection floor 0.90, 12 drowsy-bin clips) STOPPED: drowsy-bin rejection 7/12 = 58% and mid bin 4/8, all for PERCLOS overshoot (31/32 clips over the target), detection 1.0 everywhere and no head breakage. Its pre-registration (`58fd932`) makes this final: no further generation or pilots; the project pivots. Real-data caveat: pose correction does not undo pitch; pitch_confounded 3.3/10.0/12.9% across classes.
Phase 3 QC pilot (2026-12-01, two-pass, 36 clips): **STOP** under Guard 1. Drowsy-bin rejection 3/8 = 37.5% (> 25%); other bins 0/24. All 3 rejects on one driver, drv_04_5_t270, whose sustained down-and-sideways head pose breaks all 4 identities (detection 0.07–0.63). The gate has no detection-coverage floor. Nothing further generated; next step is the user's call. See the pilot report.
Phase 2 Stage D (2026-12-01, two-pass): PASSED C1-C4, narrowly (drowsiest |err| 0.144 vs 0.15). Head unfrozen; but overshoot grows on drowsy clips (worst 0.189), faces ~30% blurrier, and mouth does not follow the driver (yawn cue unvalidated).
Phase 2 confirmation run (2026-12-01, criteria rewritten after Stage C, so a replication, not an independent success): PASSED for syn02 and syn03 on 8 new drivers (C1 1.000, median |PERCLOS err| <= 0.018, median D3 ~0.985). D3 still drops to ~0.81-0.95 on drowsy drivers and PERCLOS overshoots on 16/16 clips; head frozen. Stage D is next, unchanged.
Phase 2 final attempt (2026-11-28): Stage C FAILED on C2 (C1 1.000 passed, C2 −0.548 vs |ρ|<0.5); Stage D not run; generation stops pending the pivot decision. See the report. Earlier: Gate 4 FAILED. LivePortrait transfers eyelid movement but not sustained
closure, so drowsy drivers become alert-looking synthetic clips. Do not scale up generation. Never score
synthetic or real PERCLOS with a within-clip baseline: on real faces it scores −0.24 against ground truth.
See `phase2_generator/pilot_report.md`.

If data is not present under the configured dataset root, say so and stop rather than
producing placeholder numbers.

**2026-12-07 (tracker rows of that date): Experiment 0c's 2026-12-06 HGB results did not reproduce
(cause above) and are superseded by a pinned, twice-verified re-run: restricted 61.2% [55.2, 67.3] 3-class,
85.9% binary; full 61.6%; skin-tone gap 18.5 (p 0.089, restricted), full-feature control 20.2 (p 0.047,
not significant after multiplicity; at N = 60 seed alone moves that gap 12.6-23.9). Label-consistency loss
22.4 pooled, 18.7 calibrated. Blink-threshold check (0.38/0.40/0.42 s): no conclusion moved.
Experiments 1-5 of `docs/next_experiments.md` DONE: cross-dataset transfer passes both directions narrowly
(ranking transfers, threshold does not); AUC 0.938, no subgroup false-alarm gap above chance; few-shot
personalisation ineffective for the eight (0/40 at every k); learning curve (fig10); HMM smoothing +0.8
[-1.6, 3.0], no improvement, GRU not run. `phase1_baseline/subgroup_audit.md` is still the pre-correction
writeup; `phase7_writeup/report.md` carries the current numbers.**

## Environment

**Every model fit runs with `PYTHONNOUSERSITE=1` and `OMP_NUM_THREADS=1`, launched directly, never from a
tmux session** (the tmux server's environment lacks `PYTHONNOUSERSITE`, so Python loads pandas 2.3.2 /
numpy 2.3.3 from `~/.local`; that pandas parses CSV floats inexactly and HGB results then differ by up to
~3 points per seed). The experiment scripts refuse to run otherwise. Fits are run twice and must give
identical prediction fingerprints before anything is logged (`src/repro.py`). Tracker 2026-12-07.
The shadowing numpy 2.3.3 / pandas 2.3.2 were removed from `~/.local` on 2026-12-07; the pin stays,
because other `~/.local` packages (matplotlib 3.10.6 and others) still shadow the env without it.

Python 3.11, not 3.13 (missing wheels). Install from `phase1_baseline/requirements.txt`.
MediaPipe 1.2 needs `libEGL.so.1` and `libGLESv2.so.2`, which the tests do not catch because
they stub the landmarker. Install them with `sudo apt-get install -y libegl1 libgles2`, not
conda, since libgl1 also comes from apt. Run `src.selfcheck` to confirm a real load.

Check `torch.cuda.is_available()` before assuming GPU; a CPU-only torch on a GPU server is a
common and quiet mistake.

`torch.cuda.is_available()` returning True does not mean the build can run on this GPU. The
V100s are sm_70, and the cu128 wheels of torch 2.11 ship no sm_70 kernels: `is_available()` is True
and the first kernel fails. Check `torch.cuda.get_arch_list()` contains `sm_70` and run one real
kernel (`phase2_generator/gen/check_torch.py`). Phase 2 uses `phase2_generator/.venv` with
`torch 2.11.0+cu126`; the `drowsy` env (Phase 1, CPU-only) keeps its cu128 build untouched.
