"""The time-aware summary must equal blinks.summarise on a uniform axis (tracker, 77e47ab)."""
import numpy as np
import pytest

from src import blinks
from src.vfr_compare import detect_closures_t, summarise_t

BASE = blinks.EyeBaseline(ear_open=0.30, ear_closed=0.10, source="test", n_frames=100)


def _series(seed, n=1800):
    rng = np.random.default_rng(seed)
    o = 0.9 + 0.05 * rng.standard_normal(n)
    for s in rng.choice(n - 40, size=25, replace=False):
        L = int(rng.integers(3, 40))
        o[s:s + L] = np.minimum(o[s:s + L], np.abs(np.linspace(-1, 1, L)) * 0.9)
    o[rng.choice(n, size=30, replace=False)] = np.nan
    return o


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("fps", [29.97, 30.0, 15.0, 30.0016])
def test_uniform_axis_reproduces_summarise(seed, fps):
    o = _series(seed)
    n = len(o)
    mar = np.full(n, 0.1)
    pitch = np.zeros(n)
    t = np.arange(n) / fps
    a = blinks.summarise(o, mar, pitch, fps, BASE)
    b = summarise_t(o, mar, pitch, t, fps, BASE)
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], float):
            assert np.isclose(a[k], b[k], rtol=1e-9, equal_nan=True), k
        else:
            assert a[k] == b[k], k


def test_events_match_on_uniform_axis():
    o, fps = _series(7), 30.0
    t = np.arange(len(o)) / fps
    ea, eb = blinks.detect_closures(o, fps), detect_closures_t(o, t)
    assert len(ea) == len(eb) > 0
    for x, y in zip(ea, eb):
        assert (x.start_frame, x.end_frame, x.kind, x.truncated) == (y.start_frame, y.end_frame, y.kind, y.truncated)
        assert np.allclose([x.duration_s, x.closing_speed, x.reopening_speed],
                           [y.duration_s, y.closing_speed, y.reopening_speed], equal_nan=True)


def test_slower_clock_slows_reopening():
    o = _series(3)
    fps = 30.0
    t = np.arange(len(o)) / fps
    t2 = t * 1.10  # frames 10% further apart in true time
    a = summarise_t(o, np.zeros(len(o)), np.zeros(len(o)), t, fps, BASE)
    b = summarise_t(o, np.zeros(len(o)), np.zeros(len(o)), t2, fps, BASE)
    # Blink classification may shift at the 0.4 s boundary, so compare loosely.
    assert b["mean_reopening_speed"] < a["mean_reopening_speed"]
    assert np.isclose(b["duration_s"], a["duration_s"] * 1.10)


@pytest.mark.parametrize("fps", [15.0, 30.0])
def test_window_path_uniform_axis_duration(fps):
    """Window path passes one borrowed next-frame timestamp; it must not lengthen the window."""
    import pandas as pd
    from src.vfr_compare import window_features_t
    o = np.concatenate([_series(s) for s in range(4)])  # 7200 frames
    n = len(o)
    ear = BASE.ear_closed + o * (BASE.ear_open - BASE.ear_closed)
    df = pd.DataFrame({"t_s": np.arange(n) / fps, "ear_corrected": ear, "ear": ear,
                       "mar": np.full(n, 0.1), "pitch": np.zeros(n), "yaw": np.zeros(n),
                       "roll": np.zeros(n), "detected": np.isfinite(ear), "pitch_centered": np.zeros(n),
                       "nose_y_norm": np.zeros(n), "nose_x_norm": np.zeros(n), "face_scale": np.ones(n)})
    rows, _ = window_features_t(df, BASE, 60.0, 30.0)
    assert rows
    for r in rows:
        assert np.isclose(r["duration_s"], r["n_frames"] / fps, rtol=1e-9), r["window_start_s"]
