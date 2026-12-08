# Build task: static Hugging Face Space

Gradio Spaces need a paid plan, so the demo is a **static** Space: everything runs in the
browser, no server. `index.html`, `app.js`, `features.js`, `model.js` and the Space `README.md`
are already in `deploy/space/` and define the contract. Three things are missing and they are
your job.

---

## 1. Decide the deployment feature set

`features.js` computes eleven features and deliberately omits the four head-pose ones
(`pitch_std`, `pitch_centered_std`, `nose_y_drift`, `face_scale_drift`), because reproducing
`solvePnP` in the browser cannot be made to match.

Add a `no_head` entry to `FEATURE_SETS` in `detector.py` (a deployment variant, it changes no
reported result) and evaluate it on the corrected table under the existing protocol. Report
its held-out binary AUC, FAR and recall against the `no_mouth` model's 0.938 / 8.3% / 79.0%.

- If AUC drops by less than 0.02, use `no_head` and say so in the Space README.
- If it drops more, stop and tell me before going further, with the numbers.

Log this as a pre-registered decision with the 0.02 rule written down before you look.

## 2. Export the model to JSON

Write `phase1_baseline/src/export_model_json.py`:

- Fit the chosen feature set on **all 60 subjects**. This is a deployment artefact, not an
  evaluation, so there is no held-out fold. Record that in the metadata.
- Walk the fitted `HistGradientBoostingClassifier`'s `_predictors` and emit
  `deploy/space/model.json` in exactly the shape `model.js` expects:
  `{feature_order, baseline_prediction, threshold, meta, trees:[{nodes:[{leaf, value,
  feature_idx, threshold, missing_go_to_left, left, right}]}]}`.
- `meta` carries: `auc`, `far`, `recall`, `n_subjects`, `feature_set`, `trained_at`,
  `commit`, `sklearn_version`, and `repo_url`.
- `threshold` is the operating point from `results/roc_operating_point.csv`.

**Parity test, mandatory.** Run the JSON through `model.js` with node over every row of the
training window table and assert the probabilities match sklearn's `predict_proba` to 1e-9.
A demo that silently disagrees with the paper is worse than no demo. Commit the test.

## 3. Parity test for the feature pipeline

`features.js` is a reimplementation, so it must be shown to agree with the Python one.

Take three example clips, run them through both the Python pipeline and `features.js` under
node (decode frames with the same landmarker so only the feature arithmetic differs), and
report the per-feature relative difference. State a tolerance and justify it; exact equality
is not expected because the landmark inputs differ slightly, but the eleven features should
agree closely. If any feature disagrees badly, fix `features.js`, not the test.

Pay particular attention to: percentile interpolation, the event duration convention
(the event's frame span plus the final frame's own interval), the `perclos80_max` sub-window
sweep, and whether the Python pipeline's `ear_corrected` applies a yaw correction that
`features.js` does not. If it does, either match it or state plainly in the Space README that
the browser uses uncorrected EAR, and quantify what that costs.

## 4. Assets

- `deploy/space/face_landmarker.task`: download the MediaPipe Face Landmarker bundle and commit
  it with `git add -f` (`*.task` is gitignored). Bundling it means the Space has no runtime
  dependency on Google's CDN.
- `deploy/space/assets/examples/`: two or three short generated clips, an alert and a drowsy
  pair for the upload tab, re-encoded small. **Synthetic identities only.** No UTA-RLDD or
  NTHU-DDD frame anywhere. Wire them into the `#examples` div in `index.html` as buttons that
  load the pair.

## 5. Test and report

- Serve `deploy/space/` with `python -m http.server` and confirm `index.html` loads, the model
  fetches, and the page reports no console errors. Headless Chromium via Playwright is fine.
- List every file in `deploy/space/` with its size and confirm nothing dataset-derived is there.
- Report the AUC comparison from step 1, both parity results, and anything in the contract you
  had to change, with the reason.

Do not upload anything to Hugging Face.
