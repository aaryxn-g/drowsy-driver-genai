# Build task: Hugging Face Space deployment

Create `deploy/space/` in the repo. `app.py`, `requirements.txt` and `README.md` for the Space
are already written and are being added to that folder. Your job is the three things they depend
on: the `pipeline.py` glue module, the exported model, and a headless test.

**Do not reimplement any feature logic.** Vendor the real modules so the demo is provably the
same pipeline as the paper. Anything reimplemented is a number the demo can get wrong.

---

## 1. Vendor the pipeline

Copy, unmodified, into `deploy/space/vendor/`: `config.py`, `geometry.py`, `landmarks.py`,
`blinks.py`, and whatever `aggregate.py` needs to build window features, from
`phase1_baseline/src/`. Add a test asserting the vendored copies are byte-identical to the
originals, so they cannot silently drift.

## 2. Write `deploy/space/pipeline.py`

`app.py` imports exactly this. Match the contract precisely.

```python
CALIB_SECONDS: float            # 60.0
FEATURE_ORDER: tuple[str, ...]  # FEATURE_SETS["no_mouth"], in training order
MODEL_META: dict                # keys: n_subjects, auc, far, recall, threshold, examples

class FrameEngine:
    fps: float                              # rolling estimate, for display
    def process(self, rgb_frame) -> dict | None
        # one frame through the landmarker and geometry.
        # returns the same per-frame row the extractor produces, or None if untracked.
        # holds ONE landmarker instance for its lifetime, VIDEO mode, strictly
        # increasing timestamps, exactly as extract.py does.

def video_to_frame_table(path: str) -> pd.DataFrame
    # a whole video to the per-frame table, reusing OrientedVideo and the same
    # rotation and downscale handling as extract.py. Use CAP_PROP_POS_MSEC for t_s,
    # which is the correction from Experiment 0c, not idx / fps.

def baseline_from_frame_table(df) -> dict | None
    # {"ear_open", "ear_closed", "span"} from EAR_OPEN_PERCENTILE / EAR_CLOSED_PERCENTILE.
    # None when span < MIN_BASELINE_SPAN, which the app surfaces as a failed calibration.

def window_features_from_frame_table(df, baseline) -> dict | None
    # the trailing 60 s window through the unchanged aggregate path.
    # None when coverage < MIN_WINDOW_COVERAGE. Keys are exactly FEATURE_ORDER.

def score_window(feats: dict) -> tuple[str, float, matplotlib.figure.Figure]
    # verdict string, drowsy probability, and a matplotlib Figure of eye openness
    # over the window with the PERCLOS80 threshold (0.20) drawn as a horizontal line.
    # Verdict wording: "Alert", "Borderline", "Drowsy", chosen against MODEL_META["threshold"].
```

Two engineering constraints:

- The webcam path calls `FrameEngine.process` about ten times a second on a free CPU Space.
  Downscale to the same max width the extractor uses, and keep per-frame work to the landmarker
  plus geometry. Nothing else.
- `score_window` is called per frame in the webcam path. Figures are expensive, so redraw at most
  once a second and return the cached figure otherwise.

## 3. Export the model

Write `phase1_baseline/src/export_model.py` and run it under `PYTHONNOUSERSITE=1
OMP_NUM_THREADS=1`:

- Fit the `no_mouth` HGB on **all 60 subjects** of the corrected window-feature table. This is a
  deployment artefact, not an evaluation, so there is no held-out fold. Say so in the metadata.
- Save `deploy/space/model.joblib` with the fitted estimator and any scaler, plus
  `deploy/space/model_meta.json` carrying: `feature_order`, `n_subjects`, the held-out `auc`,
  `far` and `recall` from `results/roc_operating_point.csv`, the operating `threshold`, the
  training commit hash, and the library versions it was fitted with.
- `pipeline.py` must refuse to load a model whose `feature_order` disagrees with
  `FEATURE_SETS["no_mouth"]`, with a clear error rather than a silent mismatch.
- Check the file is under 50 MB. If it is not, say so before committing.

## 4. Example clips

Pick two or three short generated clips from the Phase 2 pilot that show the eye-closure sweep
clearly, plus one alert and one drowsy pair for the upload tab. Put them in
`deploy/space/assets/examples/` and list the pairs in `MODEL_META["examples"]`.

**Only synthetic identities.** No UTA-RLDD or NTHU-DDD footage, no frame of any dataset
participant, and nothing derived from them beyond the eyelid timing already in the generated
clips. Re-encode to a small web-friendly mp4 so the Space stays light.

## 5. Test it headlessly

- A unit test for each `pipeline.py` function on a short synthetic clip.
- An end-to-end test calling `run_video`'s logic on a calibration clip plus a target clip and
  asserting it returns a verdict and a 15-row feature table.
- Launch the app with `GRADIO_SERVER_NAME=127.0.0.1`, confirm it serves, and stop it.
- Confirm `deploy/space/` has no dataset-derived file in it, by listing every file with its size.

## 6. Report back

The contents of `deploy/space/` with sizes, the model metadata, the test results, and anything
in the contract you had to change, with the reason. Do not push the Space anywhere; it gets
uploaded to Hugging Face by hand.
