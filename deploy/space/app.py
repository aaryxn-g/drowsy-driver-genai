"""
Drowsiness detector, live demo.

Runs the Phase 1 pipeline unchanged: MediaPipe landmarks -> EAR/MAR/head pose ->
per-subject eye openness -> closure events -> 60 s window features -> the trained
classifier.

The one thing that cannot be skipped is calibration. Eye openness is EAR rescaled
against percentiles of *this person's* eye, measured while they are alert. Without
that step the detector is near chance, which is the single most important design
fact about the system, so the app makes it a visible first step rather than hiding it.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from pipeline import (
    CALIB_SECONDS,
    FEATURE_ORDER,
    MODEL_META,
    FrameEngine,
    score_window,
    video_to_frame_table,
    baseline_from_frame_table,
    window_features_from_frame_table,
)

ASSETS = Path(__file__).parent / "assets"


# --------------------------------------------------------------------- webcam
def webcam_step(frame, state):
    """One webcam frame. `state` carries the calibration buffer and the rolling window."""
    if frame is None:
        return state, "Waiting for camera.", None, None

    if state is None:
        state = {"engine": FrameEngine(), "phase": "calibrate", "t0": time.time(),
                 "calib": [], "rows": [], "baseline": None}

    eng = state["engine"]
    row = eng.process(frame)
    elapsed = time.time() - state["t0"]

    if state["phase"] == "calibrate":
        if row is not None:
            state["calib"].append(row)
        left = max(0.0, CALIB_SECONDS - elapsed)
        tracked = len(state["calib"])
        if left > 0:
            msg = (f"### Calibrating\n"
                   f"Sit normally and look at the camera with your eyes open.\n\n"
                   f"**{left:4.0f} s remaining**  ·  {tracked} frames tracked")
            return state, msg, None, None

        tbl = pd.DataFrame(state["calib"])
        base = baseline_from_frame_table(tbl)
        if base is None:
            state.update(phase="calibrate", t0=time.time(), calib=[])
            return state, ("### Calibration failed\n"
                           "Your open and closed eye measurements were too close to tell "
                           "apart, which usually means the face was not tracked well. "
                           "Check your lighting and try again."), None, None
        state["baseline"] = base
        state["phase"] = "run"
        state["t0"] = time.time()
        return state, "### Calibrated. Watching now.", None, None

    # running
    if row is not None:
        state["rows"].append(row)
    # keep a rolling 60 s of frames
    if state["rows"]:
        tcut = state["rows"][-1]["t_s"] - 60.0
        state["rows"] = [r for r in state["rows"] if r["t_s"] >= tcut]

    if len(state["rows"]) < 30:
        return state, "### Watching\nBuilding the first window.", None, None

    tbl = pd.DataFrame(state["rows"])
    feats = window_features_from_frame_table(tbl, state["baseline"])
    if feats is None:
        return state, "### Watching\nNot enough tracked frames in this window.", None, None

    verdict, prob, detail = score_window(feats)
    filled = int(round(prob * 20))
    bar = "█" * filled + "·" * (20 - filled)
    msg = (f"### {verdict}\n"
           f"`{bar}` **{prob*100:4.1f}%** drowsy\n\n"
           f"PERCLOS80 {feats['perclos80_mean']:.3f} · "
           f"openness {feats['mean_openness']:.2f} · "
           f"blinks/min {feats['blink_rate_per_min']:.1f} · "
           f"{eng.fps:.1f} fps")
    return state, msg, detail, feats_to_df(feats)


def webcam_reset():
    return None, "Press **Record** to begin. The first 60 seconds calibrate the detector.", None, None


# ---------------------------------------------------------------------- video
def run_video(alert_file, target_file, progress=gr.Progress()):
    if alert_file is None or target_file is None:
        return ("Upload both an alert calibration clip and a clip to score.", None, None)

    progress(0.05, desc="Reading the calibration clip")
    alert_tbl = video_to_frame_table(alert_file)
    base = baseline_from_frame_table(alert_tbl)
    if base is None:
        return ("Could not build a baseline from the calibration clip. The face needs to "
                "be tracked for most of it, with at least a few blinks.", None, None)

    progress(0.45, desc="Reading the clip to score")
    tgt_tbl = video_to_frame_table(target_file)

    progress(0.85, desc="Scoring")
    feats = window_features_from_frame_table(tgt_tbl, base)
    if feats is None:
        return ("The clip to score was not tracked well enough to form a window.", None, None)

    verdict, prob, detail = score_window(feats)
    summary = (f"## {verdict}\n\n"
               f"**{prob*100:.1f}%** drowsy\n\n"
               f"Baseline from the calibration clip: open EAR {base['ear_open']:.3f}, "
               f"closed EAR {base['ear_closed']:.3f}, span {base['span']:.3f}.  \n"
               f"Tracked {100*tgt_tbl['detected'].mean():.1f}% of frames in the scored clip.")
    return summary, detail, feats_to_df(feats)


def feats_to_df(feats: dict) -> pd.DataFrame:
    return pd.DataFrame({"feature": list(FEATURE_ORDER),
                         "value": [round(float(feats[f]), 4) for f in FEATURE_ORDER]})


# ----------------------------------------------------------------------- page
ABOUT = f"""
## How this works

**1. Landmarks.** MediaPipe Face Landmarker, 478 points, one instance per stream.

**2. Geometry.** Eye aspect ratio from six points per eye, mouth aspect ratio averaged over
three lip pairs, head pose from `solvePnP` against a canonical face model.

**3. Calibration, the step that matters.** EAR is not comparable between people. A
narrow-eyed driver's wide-open eye can measure lower than a wide-eyed driver's half-shut
one. So EAR is rescaled to a 0 to 1 openness scale against percentiles of *this person's*
eye, measured while they are alert. Published work on the source dataset measures this
single choice at roughly forty accuracy points: without it the same pipeline sits near
chance.

That is why this demo spends its first 60 seconds calibrating, and why the upload tab asks
for two clips rather than one.

**4. Closure events.** An event opens when openness drops below 0.45 and closes when it
rises back above 0.60. The gap between those two thresholds stops a noisy signal that
hovers at one value from registering dozens of events. An event must also reach 70% shut
to count. Events are banded into blinks, long closures and microsleeps.

**5. Window features.** PERCLOS80 and PERCLOS70, mean and maximum openness, blink rate and
duration, eyelid closing and reopening speed, long closures and microsleeps per minute,
and head-pose variability, over a 60-second window.

**6. Classification.** Histogram gradient boosting, trained on {MODEL_META.get('n_subjects', 60)}
subjects of UTA-RLDD with subject-level folds. Held-out performance: **AUC
{MODEL_META.get('auc', 0.938):.3f}**, with a false-alarm rate of
{MODEL_META.get('far', 0.083)*100:.1f}% at {MODEL_META.get('recall', 0.790)*100:.1f}% recall
at the operating point used here.

## What this demo is not

It is a research prototype, not a driver-monitoring product. Three limits are measured
rather than guessed:

- **Infrared and night.** Face tracking falls from 98% to 75% on infrared footage, and
  night driving is when fatigue matters most.
- **Thresholds do not transfer.** Across datasets the *ranking* of drivers by drowsiness
  holds, but the decision threshold does not. A new camera or population needs recalibration.
- **Roughly one person in seven shows no eyelid signal at all.** For eight of 60 subjects in
  the source dataset there is no measurable eye-closure rise when they become drowsy, and
  personalisation did not fix it.

## Privacy

Video is processed in memory and discarded. Nothing is stored, logged or sent anywhere.

## Data

Trained on **UTA-RLDD**, validated on **NTHU-DDD**. Both are licensed for research use only
and neither is redistributed here. No dataset participant appears in this Space.
"""

with gr.Blocks(title="Drowsiness detector", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Driver drowsiness detector\n"
                "Runs the research pipeline unchanged, calibration step included.")

    with gr.Tab("Live webcam"):
        gr.Markdown("The first **60 seconds** calibrate the detector to your eyes. "
                    "Sit normally and look at the camera. Scoring starts automatically "
                    "after that.")
        with gr.Row():
            with gr.Column(scale=1):
                cam = gr.Image(sources=["webcam"], streaming=True, type="numpy",
                               label="Camera", height=360)
                reset = gr.Button("Restart calibration")
            with gr.Column(scale=1):
                live_msg = gr.Markdown("Press **Record** to begin.")
                live_plot = gr.Plot(label="Eye openness, last 60 s")
                live_tbl = gr.Dataframe(label="Window features", wrap=True)
        st = gr.State(None)
        cam.stream(webcam_step, inputs=[cam, st], outputs=[st, live_msg, live_plot, live_tbl],
                   stream_every=0.1, concurrency_limit=1, show_progress="hidden")
        reset.click(webcam_reset, outputs=[st, live_msg, live_plot, live_tbl])

    with gr.Tab("Upload video"):
        gr.Markdown("Two clips are needed, because the detector calibrates per person.\n\n"
                    "1. **Calibration clip**: the same person, alert, at least 30 seconds.\n"
                    "2. **Clip to score**: the same person, any state.\n\n"
                    "This mirrors the method exactly: the baseline comes from the subject's "
                    "own alert recording and is reused for their other recordings.")
        with gr.Row():
            alert_in = gr.Video(label="1. Calibration clip (alert)")
            target_in = gr.Video(label="2. Clip to score")
        go = gr.Button("Score", variant="primary")
        with gr.Row():
            with gr.Column(scale=1):
                vid_msg = gr.Markdown()
                vid_tbl = gr.Dataframe(label="Window features", wrap=True)
            with gr.Column(scale=1):
                vid_plot = gr.Plot(label="Eye openness over the scored clip")
        go.click(run_video, inputs=[alert_in, target_in],
                 outputs=[vid_msg, vid_plot, vid_tbl])
        if (ASSETS / "examples").is_dir():
            gr.Examples(
                examples=[[str(p) for p in pair] for pair in MODEL_META.get("examples", [])],
                inputs=[alert_in, target_in], label="Example clips",
            )

    with gr.Tab("How it works"):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
