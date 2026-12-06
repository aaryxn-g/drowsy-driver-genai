# Next experiments: specs and ready-to-run prompts

Compiled 2026-12-06. Ordered by value per hour of work.

Each entry states its pre-registered criterion. Commit this file before running anything, so the
criteria are in git history with a timestamp that precedes the results. That is the same
discipline the rest of the project used and it is cheap to keep.

Nothing here requires regenerating clips or retraining a generator. Experiments 0 to 4 run on
feature CSVs that already exist.

---

## Experiment 0: frame-rate audit. Do this first.

**Why.** arXiv 2511.19519 reports that 169 of UTA-RLDD's 182 videos have variable frame rates and
that prior work treats them as constant. PERCLOS80 is a fraction of time. If `extract.py` derived
the time axis from a constant container FPS rather than per-frame presentation timestamps, every
PERCLOS, every microsleep rate and every per-minute feature carries a per-video bias, and the
bias is not constant across videos.

**This is a correctness check on the existing headline number, not a new result.** It comes first
for that reason.

**What to do.**
1. Read how `phase1_baseline/src/extract.py` and `src/video.py` construct the time axis. Report
   verbatim whether they use `CAP_PROP_POS_MSEC` per frame, or `frame_index / CAP_PROP_FPS`.
2. For all 182 videos, measure actual inter-frame timing: nominal FPS from the header, mean and
   standard deviation of the per-frame delta from `CAP_PROP_POS_MSEC`, and the ratio of true
   duration to `frame_count / nominal_fps`.
3. Write `phase1_baseline/results/framerate_audit.csv`, one row per video.

**Pre-registered criterion.** If the median absolute discrepancy between the nominal and true
duration is under 2%, declare the constant-FPS assumption harmless, record the number, and move
on. If it exceeds 2% on more than 10 videos, PERCLOS must be recomputed on a timestamp-derived
time axis and Gate 3 and Section 2.4 re-run.

**Outcome either way is reportable.** If it is clean, that is a sentence in Methodology that most
papers on this dataset cannot write. If it is not, better to find it now.

---

## Experiment 1: cross-dataset generalisation

**Why.** Section 8 lists this as still forgone and it is the largest missing piece of Phase 5.
Both feature sets now exist. It costs minutes.

**Design.** Binary only, alert versus drowsy. NTHU has no low-vigilant equivalent.
- Direction A: train on all 60 UTA-RLDD subjects, test on all 18 NTHU subjects.
- Direction B: train on NTHU, test on UTA-RLDD.
- Reference points: the within-dataset subject-independent numbers for each, which for UTA-RLDD
  is 85.9% binary restricted.

**The feature-alignment problem, which has to be solved before anything is trained.** The two
datasets do not share a baseline convention. UTA-RLDD uses each subject's own alert video. NTHU
uses per subject and per scenario, each condition normalised against its own non-drowsy video, as
set in Section 4.2. Use only features that survive both conventions, and state the list in the
output. Head-pose features must be excluded entirely: Section 4.1 establishes that NTHU scripts
looking aside into one condition only, so any pose feature is a label proxy there.

**Pre-registered criterion.** Report accuracy, macro F1 and AUC in both directions. Declare
transfer successful only if cross-dataset accuracy exceeds the majority-class rate of the target
set by at least 10 points. Anything less is reported as failure to transfer.

**Interpretation is already written.** Section 4.1 establishes that UTA-RLDD drowsiness is
unscripted and NTHU's is acted, so this is not a clean domain-shift test and must not be reported
as one. Whatever comes out, cite 4.1 beside it.

---

## Experiment 2: ROC, AUC and per-subgroup false-alarm rate

**Why.** The binary 86.6% currently sits in one table cell with no curve behind it. And Phase 6.3
of the original plan asked for per-subgroup false-alarm rate specifically, on the grounds that
equal F1 across groups can still hide one group being over-flagged. That analysis is thin in the
current report.

**What to produce.**
1. ROC curve with AUC and a subject-level bootstrap CI on AUC, for the binary task, pooled over
   the five held-out folds.
2. Precision-recall curve with average precision, since the operating regime cares about false
   alarms.
3. A chosen operating point with its rule stated before you look: pick the threshold maximising
   Youden's J on the training folds only, never on the test fold.
4. At that threshold, a table of false-alarm rate per subgroup, for all three axes, with the same
   chance baseline from label shuffling that Section 3.1 uses.

**Pre-registered criterion.** Treat a subgroup false-alarm difference as a finding only if it
exceeds the 95th percentile of the shuffled-label null, the same bar Section 3 already applies.
Expect it not to, on the same power grounds, and report it as a null with the power number
attached.

**Output.** `fig8_roc.png`, `fig9_subgroup_far.png`, and
`phase1_baseline/results/roc_operating_point.csv`.

---

## Experiment 3: few-shot personalisation on the eight invisible subjects

**Why.** This is the one experiment that could turn the project's ceiling finding into a finding
with a remedy attached. Section 2.5 shows the detector gets 0 of 40 drowsy-video votes right for
eight subjects. The question is whether that is irreducible or just a calibration failure.

**Design.** For each held-out subject, give the model k labelled 60 s windows from that subject's
own videos, k in {0, 1, 2, 4, 8}, and retrain or fine-tune with those added. k = 0 is the current
result. Report accuracy separately for the eight and for the other 52, averaged over 5 seeds.

**Leakage control, which matters more than the result.** The k calibration windows must be drawn
only from that subject's alert and low-vigilant videos, never from the drowsy video being
predicted. Otherwise the experiment is circular. State this in the output file.

**Pre-registered criterion.** Declare personalisation effective for the eight only if their drowsy
recall at k = 8 exceeds 0.25, against the current 0.00, with the improvement holding across all 5
seeds. Declare it ineffective otherwise, which strengthens the ceiling claim in Section 2.5.

**Either outcome is good.** A positive says the ceiling is a calibration problem and names the
fix. A negative says these subjects genuinely do not show drowsiness in the eyelids, which is the
stronger version of the current claim.

---

## Experiment 4: learning curve over subject count

**Why.** Section 3.3 argues the study is underpowered. Right now that is a calculation. A curve
makes it visual and tells anyone repeating the work how many subjects they need.

**Design.** Subsample subjects at N in {10, 20, 30, 40, 50, 60}, 20 random draws per N, keeping
the subject-disjoint protocol inside each draw. For each draw record overall accuracy, macro F1,
and the max-to-min subgroup F1 gap on each of the three axes.

**What to plot.** Accuracy against N with a spread band, and separately the measured gap width
against N overlaid on the shuffled-label chance envelope at the same N. The second panel is the
one that matters: it should show the chance envelope narrowing more slowly than any real gap
would, which is the visual form of the power argument.

**Pre-registered criterion.** None needed, this is descriptive. Do not fit a trend line or
extrapolate a required N without stating the functional form assumed.

**Output.** `fig10_learning_curve.png`.

---

## Experiment 5: temporal smoothing, for a fair comparison against HM-LSTM

**Why.** The published 65.2% comes from a hierarchical multi-instance LSTM. Ours is a window-level
classifier with a majority vote, which throws away the ordering of the windows. The comparison is
currently generous to them. Adding a temporal layer makes it fair.

**Design.** Keep the existing window features and the existing folds. Add, in increasing order of
cost:
1. HMM smoothing over the per-window class posteriors, transition matrix estimated on training
   folds only.
2. If time allows, a small GRU over the window sequence, 1 layer, hidden size 32, heavily
   regularised. 60 subjects will not support more than that.

**Pre-registered criterion.** Report the change in 3-class video accuracy with its subject-level
bootstrap CI. Claim an improvement only if the paired CI on the difference excludes zero. If it
does not, report that majority voting is not the bottleneck, which is itself informative.

**Do this last.** It is the only entry here with a real chance of consuming an evening.

---

## Prompts for Claude Code

Run these in the project folder on the GPU server, one at a time, in this order. Each assumes the
`drowsy` conda environment is active and that `PROJECT_TRACKER.md` conventions apply.

### Prompt 0, frame-rate audit

> Read `docs/next_experiments.md`, Experiment 0, and run it exactly as specified, including the
> pre-registered criterion. First report verbatim how `phase1_baseline/src/extract.py` and
> `src/video.py` build the time axis, quoting the lines. Then audit all 182 UTA-RLDD videos for
> variable frame rate and write `phase1_baseline/results/framerate_audit.csv`. Do not change any
> extraction code in this run. Report the median discrepancy and how many videos exceed 2%, then
> stop and tell me whether the criterion was met before doing anything else. Log the decision in
> `PROJECT_TRACKER.md`.

### Prompt 1, cross-dataset

> Read `docs/next_experiments.md`, Experiment 1, and run it. Before training anything, print the
> list of features that survive both datasets' baseline conventions and confirm head-pose features
> are excluded for the reason given in the spec. Then run both directions, report accuracy, macro
> F1 and AUC against the stated criterion, and write
> `phase1_baseline/results/cross_dataset.csv`. Cite Section 4.1 of `phase7_writeup/report.md` in
> your summary. Log it in `PROJECT_TRACKER.md`.

### Prompt 2, ROC and subgroup false alarms

> Read `docs/next_experiments.md`, Experiment 2, and run it. Choose the operating point on
> training folds only, as the spec requires, and say so in the output. Produce `fig8_roc.png` and
> `fig9_subgroup_far.png` in `phase7_writeup/figures/`, matching the style of the existing seven
> figures, and write `phase1_baseline/results/roc_operating_point.csv`. Apply the same
> shuffled-label chance baseline as Section 3.1. Log it in `PROJECT_TRACKER.md`.

### Prompt 3, few-shot personalisation

> Read `docs/next_experiments.md`, Experiment 3, and run it. The leakage control is the most
> important part: the k calibration windows must come only from the held-out subject's alert and
> low-vigilant videos, never the drowsy video being predicted. Assert that in code, not just in a
> comment. Report results for the eight Section 2.5 subjects and the other 52 separately, 5 seeds,
> and evaluate against the pre-registered criterion. Write
> `phase1_baseline/results/fewshot_personalisation.csv`. Log it in `PROJECT_TRACKER.md`.

### Prompt 4, learning curve

> Read `docs/next_experiments.md`, Experiment 4, and run it. Produce `fig10_learning_curve.png`
> with the two panels described. Keep the subject-disjoint protocol inside every subsample. Write
> `phase1_baseline/results/learning_curve.csv`. Log it in `PROJECT_TRACKER.md`.

### Prompt 5, temporal smoothing

> Read `docs/next_experiments.md`, Experiment 5, and run step 1 only, the HMM smoothing. Estimate
> the transition matrix on training folds only. Report the paired difference against the current
> 62.1% with a subject-level bootstrap CI and evaluate against the pre-registered criterion. Stop
> before the GRU and tell me the result. Log it in `PROJECT_TRACKER.md`.

---

## Report integration, once results exist

- Experiment 0 outcome goes in Section 7, Methodology, either as a clean bill of health or as a
  recomputation note.
- Experiment 1 goes in a new subsection under Section 4, with the Section 4.1 caveat attached.
- Experiment 2 strengthens Section 3.5 and finally discharges Phase 6.3 of the original plan.
- Experiment 3 goes in Section 2.5 and, if positive, also Section 9.
- Experiment 4 replaces or illustrates the Section 3.3 power calculation.
- Experiment 5 goes in Section 2.4 beside the HM-LSTM row.
- The SOTA material in `phase7_writeup/sota_comparison.md` becomes a new subsection, suggested 2.7.
