import numpy as np
import pandas as pd

from src import blinks
from src.vfr_compare import window_features_t
from src.vfr_rerun import rel_change, segment_features_t


def _frames(n=1800, fps=30.0, seed=0):
    rng = np.random.default_rng(seed)
    ear = 0.3 + 0.01 * rng.standard_normal(n)
    for s in range(50, n, 120):
        ear[s:s + 6] = 0.05
    return pd.DataFrame({"frame": np.arange(n), "t_s": np.arange(n) / fps, "detected": True,
                         "ear": ear, "ear_corrected": ear, "mar": 0.2, "pitch": 0.0,
                         "pitch_centered": 0.0, "nose_y_norm": 0.5, "nose_x_norm": 0.5,
                         "face_scale": 1.0})


def test_rel_change_zero_for_identical_and_scaled():
    A = pd.DataFrame({"f": [1.0, 2.0, np.nan]}, index=[0.0, 30.0, 60.0])
    assert rel_change(A, A, ["f"])["f"] == 0
    assert np.isclose(rel_change(A, A * 1.1, ["f"])["f"], 0.1)
    assert rel_change(A, A.iloc[:2], ["f"])["n_only_a"] == 1


def test_segment_features_equal_the_window_path():
    df = _frames(3600)
    b = blinks.EyeBaseline(ear_open=0.3, ear_closed=0.05, source="t", n_frames=3600)
    rows, _ = window_features_t(df, b, 60.0, 30.0)
    seg = segment_features_t(df, 900, 1800, b)  # the window starting at 30 s
    w = next(r for r in rows if r["window_start_s"] == 30.0)
    for k in ("duration_s", "blink_rate_per_min", "mean_reopening_speed", "perclos80_mean", "fps"):
        assert np.isclose(seg[k], w[k], equal_nan=True), k
