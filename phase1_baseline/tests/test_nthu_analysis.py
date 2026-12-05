"""NTHU analysis: the joins and the paired statistics.

The failure this suite is really about is a silent misjoin. A window's PERCLOS and a
window's label fraction are computed by different code over the same frames, and if the
two ever disagree about WHICH frames, every correlation still computes and every number
looks plausible. So the window-to-frame join is tested against a hand-built case, and
the alignment assertions are tested by breaking them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import aggregate, nthu_analysis as na, nthu_manifest as nm


def frame_table(n: int, fps: float = 30.0) -> pd.DataFrame:
    return pd.DataFrame({"frame": np.arange(n),
                         "t_s": np.arange(n) / fps,
                         "detected": True})


class TestWindowFrameJoin:
    def test_indices_match_aggregates_own_window_mask(self):
        """The join must select exactly the frames aggregate put in the window."""
        frames = frame_table(300)
        for start, width in ((0.0, 2.0), (2.0, 2.0), (1.5, 3.0), (8.0, 2.0)):
            got = na.window_frame_indices(frames, start, width)
            t = frames["t_s"].to_numpy()
            expected = frames["frame"].to_numpy()[(t >= start) & (t < start + width)]
            assert np.array_equal(got, expected)

    def test_windows_are_half_open_so_a_frame_is_never_double_counted(self):
        frames = frame_table(300)
        a = na.window_frame_indices(frames, 0.0, 2.0)
        b = na.window_frame_indices(frames, 2.0, 2.0)
        assert set(a).isdisjoint(set(b))
        assert len(a) == 60 and b[0] == 60

    def test_a_window_past_the_end_is_empty_not_wrapped(self):
        frames = frame_table(60)
        assert na.window_frame_indices(frames, 10.0, 2.0).size == 0


class TestLabelFraction:
    def test_fraction_counts_every_frame_in_the_window_not_only_tracked_ones(self):
        labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        assert na.label_fraction(labels, np.arange(10)) == pytest.approx(0.2)
        assert na.label_fraction(labels, np.arange(4)) == pytest.approx(0.5)

    def test_empty_window_is_nan_not_zero(self):
        """A window with no frames has no label share; zero would read as 'not drowsy'."""
        assert np.isnan(na.label_fraction(np.array([1, 0]), np.array([], dtype=int)))

    def test_a_ternary_channel_can_be_asked_for_a_specific_value(self):
        labels = np.array([0, 1, 2, 2])
        assert na.label_fraction(labels, np.arange(4), value=2) == pytest.approx(0.5)


class TestAlignmentAssertions:
    def _setup(self, tmp_path, n=120, label_len=None):
        train = tmp_path / "Training Dataset" / "001" / "noglasses"
        train.mkdir(parents=True)
        label_len = n if label_len is None else label_len
        for channel in ("drowsiness", "eye", "head", "mouth"):
            (train / f"001_sleepyCombination_{channel}.txt").write_text("0" * label_len)
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        frame_table(n).to_parquet(frames_dir / "nthu_001_noglasses_sleepy.parquet",
                                 index=False)
        manifest = pd.DataFrame([{
            "video_id": "nthu_001_noglasses_sleepy", "subject_id": "001_noglasses",
            "person_id": "001", "scenario": "noglasses",
            "video_name": "sleepyCombination", "class": "drowsy",
            "relpath": "001/noglasses/sleepyCombination.avi", "n_frames_decoded": n,
        }])
        windows = pd.DataFrame([{
            "video_id": "nthu_001_noglasses_sleepy", "subject_id": "001_noglasses",
            "window_start_s": 0.0, "window_s": 2.0, "stride_s": 1.0,
            "perclos80_mean": 0.1,
        }])
        return manifest, windows, frames_dir, tmp_path / "Training Dataset"

    def test_matching_lengths_join_cleanly(self, tmp_path):
        manifest, windows, frames_dir, root = self._setup(tmp_path)
        out = na.attach_window_labels(windows, manifest, frames_dir, root)
        assert len(out) == 1
        assert out["n_label_frames"].iloc[0] == 60
        assert out["drowsiness_frac"].iloc[0] == pytest.approx(0.0)
        assert out["person_id"].iloc[0] == "001"

    def test_annotation_longer_than_the_frame_table_raises(self, tmp_path):
        """Never silently truncated: the labels would slide against the video."""
        manifest, windows, frames_dir, root = self._setup(tmp_path, n=120, label_len=123)
        with pytest.raises(AssertionError, match="annotation has 123 characters"):
            na.attach_window_labels(windows, manifest, frames_dir, root)

    def test_frame_table_disagreeing_with_the_manifest_raises(self, tmp_path):
        manifest, windows, frames_dir, root = self._setup(tmp_path, n=120)
        manifest.loc[0, "n_frames_decoded"] = 119
        with pytest.raises(AssertionError, match="re-extract before analysing"):
            na.attach_window_labels(windows, manifest, frames_dir, root)

    def test_missing_frame_table_raises(self, tmp_path):
        manifest, windows, frames_dir, root = self._setup(tmp_path)
        (frames_dir / "nthu_001_noglasses_sleepy.parquet").unlink()
        with pytest.raises(FileNotFoundError):
            na.attach_window_labels(windows, manifest, frames_dir, root)


class TestSpearman:
    def test_perfect_monotone_relation(self):
        rho, p, n = na.spearman(np.arange(10.0), np.arange(10.0) ** 2)
        assert rho == pytest.approx(1.0) and n == 10

    def test_flat_input_is_nan_not_zero(self):
        """A constant series has no rank order; zero would read as 'no relation found'."""
        rho, _, n = na.spearman(np.ones(10), np.arange(10.0))
        assert np.isnan(rho) and n == 10

    def test_nans_are_dropped_pairwise_and_counted(self):
        x = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        y = np.array([1.0, 2.0, 3.0, np.nan, 5.0])
        rho, _, n = na.spearman(x, y)
        assert n == 3 and rho == pytest.approx(1.0)


class TestPairedTest:
    def _units(self, noglasses, glasses, column="perclos80_drowsy"):
        rows = []
        for i, (a, b) in enumerate(zip(noglasses, glasses)):
            person = f"{i:03d}"
            rows.append({"person_id": person, "scenario": "noglasses", column: a})
            rows.append({"person_id": person, "scenario": "glasses", column: b})
        return pd.DataFrame(rows)

    def test_difference_is_glasses_minus_noglasses(self):
        units = self._units([0.1] * 6, [0.3] * 6)
        row = na.paired_test(units, "perclos80_drowsy")
        assert row["mean_diff"] == pytest.approx(0.2)
        assert row["n_positive"] == 6 and row["n_pairs"] == 6

    def test_an_incomplete_person_is_dropped_and_named(self):
        units = self._units([0.1, 0.2, 0.3], [0.2, 0.3, 0.4])
        units.loc[(units.person_id == "001") & (units.scenario == "glasses"),
                  "perclos80_drowsy"] = np.nan
        row = na.paired_test(units, "perclos80_drowsy")
        assert row["n_pairs"] == 2
        assert row["dropped_persons"] == "001"

    def test_the_family_size_travels_with_every_row(self):
        row = na.paired_test(self._units([0.1] * 4, [0.2] * 4), "perclos80_drowsy")
        assert row["n_tests_in_family"] == na.N_PAIRED_TESTS == 6

    def test_all_zero_differences_give_nan_p_not_a_false_significance(self):
        row = na.paired_test(self._units([0.2] * 5, [0.2] * 5), "perclos80_drowsy")
        assert row["n_zero"] == 5 and np.isnan(row["p_value"])

    def test_bootstrap_ci_brackets_the_mean_and_is_reproducible(self):
        rng = np.random.default_rng(1)
        values = rng.normal(0.2, 0.05, 18)
        lo, hi = na.bootstrap_mean_ci(values)
        assert lo < values.mean() < hi
        assert (lo, hi) == na.bootstrap_mean_ci(values)

    def test_bootstrap_resamples_units_so_a_single_value_has_no_ci(self):
        assert all(np.isnan(v) for v in na.bootstrap_mean_ci(np.array([0.3])))


class TestUnitTable:
    def _videos(self):
        rows = []
        for scenario, det in (("noglasses", 0.9), ("glasses", 0.5)):
            for klass, perclos, n in (("alert", 0.05, 1000), ("drowsy", 0.30, 3000)):
                rows.append({"person_id": "001", "scenario": scenario, "class": klass,
                             "video_id": f"nthu_001_{scenario}_{klass}",
                             "n_frames": n, "detection_rate": det,
                             "perclos80_mean": perclos, "ear_span": 0.1})
        return pd.DataFrame(rows)

    def test_detection_rate_is_frame_weighted(self):
        videos = self._videos()
        videos.loc[videos.index[0], "detection_rate"] = 0.0   # the 1000-frame alert clip
        units = na.build_unit_table(videos, pd.DataFrame(
            columns=["person_id", "scenario", "perclos80_mean",
                     "drowsiness_frac", "eye_frac"]), {})
        noglasses = units.set_index("unit_id").loc["001_noglasses"]
        # 0 * 1000 + 0.9 * 3000 over 4000 frames, not the unweighted 0.45
        assert noglasses["detection_rate"] == pytest.approx(0.675)

    def test_contrast_is_drowsy_minus_alert(self):
        units = na.build_unit_table(self._videos(), pd.DataFrame(
            columns=["person_id", "scenario", "perclos80_mean",
                     "drowsiness_frac", "eye_frac"]), {})
        row = units.set_index("unit_id").loc["001_glasses"]
        assert row["perclos80_contrast"] == pytest.approx(0.25)

    def test_a_unit_with_no_window_is_kept_and_flagged(self):
        units = na.build_unit_table(self._videos(), pd.DataFrame(
            columns=["person_id", "scenario", "perclos80_mean",
                     "drowsiness_frac", "eye_frac"]), {})
        assert len(units) == 2
        assert all("no surviving window" in n for n in units["notes"])
        assert units["n_windows"].sum() == 0


class TestDroppedWindows:
    def test_dropped_counts_are_mapped_from_subject_to_unit(self, tmp_path):
        meta = tmp_path / "w.meta.json"
        meta.write_text('{"dropped_by_subject": {"001_glasses": {"dropped": 7, '
                        '"kept": 3}}}')
        manifest = pd.DataFrame([
            {"subject_id": "001_glasses", "person_id": "001", "scenario": "glasses"},
            {"subject_id": "001_glasses", "person_id": "001", "scenario": "glasses"},
        ])
        assert na.dropped_windows_by_unit(meta, manifest) == {"001_glasses": 7}

    def test_missing_meta_is_an_empty_map_not_a_crash(self, tmp_path):
        assert na.dropped_windows_by_unit(tmp_path / "nope.json", pd.DataFrame()) == {}


class TestInterpretationGuard:
    def test_every_validation_row_carries_the_state_not_closure_caveat(self):
        units = pd.DataFrame([{"unit_id": f"{i:03d}_noglasses", "person_id": f"{i:03d}",
                               "scenario": "noglasses", "rho_drowsiness": 0.5,
                               "rho_eye": 0.4, "n_windows": 10}
                              for i in range(6)])
        labelled = pd.DataFrame({"perclos80_mean": np.arange(10.0),
                                 "drowsiness_frac": np.arange(10.0),
                                 "eye_frac": np.arange(10.0)})
        rows = na.analysis_2(units, labelled, 10.0, 5.0, True, 0.9)
        assert rows
        for row in rows:
            assert "not" in row["interpretation"] and "closure" in row["interpretation"]

    def test_tracking_reliability_is_carried_on_every_row(self):
        units = pd.DataFrame([{"unit_id": "001_noglasses", "person_id": "001",
                               "scenario": "noglasses", "rho_drowsiness": 0.5,
                               "rho_eye": 0.4, "n_windows": 10}])
        labelled = pd.DataFrame({"perclos80_mean": [1.0, 2.0, 3.0],
                                 "drowsiness_frac": [1.0, 2.0, 3.0],
                                 "eye_frac": [1.0, 2.0, 3.0]})
        rows = na.analysis_2(units, labelled, 10.0, 5.0, False, 0.42)
        assert all(r["tracking_reliable"] is False for r in rows)
        assert all(r["median_detection_rate"] == 0.42 for r in rows)


class TestAnalysis1Shape:
    def test_the_six_pre_registered_outcomes_are_all_present(self):
        rows = []
        for i in range(8):
            for scenario in nm.SCENARIOS:
                rows.append({
                    "person_id": f"{i:03d}", "scenario": scenario,
                    "detection_rate": 0.9, "ear_span": 0.1,
                    "perclos80_alert": 0.05, "perclos80_drowsy": 0.3,
                    "perclos80_contrast": 0.25, "rho_drowsiness": 0.4,
                })
        out = na.analysis_1(pd.DataFrame(rows), 10.0)
        assert [r["outcome"] for r in out] == [
            "detection_rate", "ear_span", "perclos80_alert", "perclos80_drowsy",
            "perclos80_contrast", "rho_drowsiness"]
        assert len(out) == na.N_PAIRED_TESTS


class TestMouthChannelEncoding:
    """NTHU's README: mouth 1 is Yawning, 2 is Talking & Laughing.

    That order is the opposite of what the eye and head channels suggest by analogy,
    and an earlier version of this module had the two swapped. It labelled the
    nonsleepyCombination videos 61% 'yawning' when the behaviour NTHU scripted there
    is talking and laughing. Nothing crashed and no correlation changed, because
    neither pre-registered analysis reads the mouth channel; only a committed column
    would have been wrong. Hence this test.
    """

    def _video(self, tmp_path, mouth_text):
        train = tmp_path / "Training Dataset" / "001" / "noglasses"
        train.mkdir(parents=True)
        n = len(mouth_text)
        for channel in ("drowsiness", "eye", "head"):
            (train / f"001_nonsleepyCombination_{channel}.txt").write_text("0" * n)
        (train / "001_nonsleepyCombination_mouth.txt").write_text(mouth_text)
        features = pd.DataFrame([{
            "video_id": "nthu_001_noglasses_nonsleepy", "subject_id": "001_noglasses",
            "class": "alert", "ear_open_baseline": 0.3, "ear_closed_baseline": 0.1,
        }])
        manifest = pd.DataFrame([{
            "video_id": "nthu_001_noglasses_nonsleepy", "person_id": "001",
            "scenario": "noglasses", "video_name": "nonsleepyCombination",
            "relpath": "001/noglasses/nonsleepyCombination.avi", "n_frames_decoded": n,
        }])
        return na.build_video_table(features, manifest, tmp_path / "Training Dataset")

    def test_one_is_yawning(self, tmp_path):
        out = self._video(tmp_path, "1" * 10)
        assert out["mouth_yawn_frac"].iloc[0] == pytest.approx(1.0)
        assert out["mouth_talk_frac"].iloc[0] == pytest.approx(0.0)

    def test_two_is_talking_and_laughing(self, tmp_path):
        out = self._video(tmp_path, "2" * 10)
        assert out["mouth_talk_frac"].iloc[0] == pytest.approx(1.0)
        assert out["mouth_yawn_frac"].iloc[0] == pytest.approx(0.0)

    def test_head_two_is_looking_aside_not_nodding(self, tmp_path):
        """The head channel is NOT swapped; 1 is nodding, 2 is looking aside."""
        train = tmp_path / "Training Dataset" / "001" / "noglasses"
        train.mkdir(parents=True)
        for channel, text in (("drowsiness", "0" * 10), ("eye", "0" * 10),
                              ("head", "2" * 10), ("mouth", "0" * 10)):
            (train / f"001_nonsleepyCombination_{channel}.txt").write_text(text)
        features = pd.DataFrame([{
            "video_id": "nthu_001_noglasses_nonsleepy", "subject_id": "001_noglasses",
            "class": "alert", "ear_open_baseline": 0.3, "ear_closed_baseline": 0.1}])
        manifest = pd.DataFrame([{
            "video_id": "nthu_001_noglasses_nonsleepy", "person_id": "001",
            "scenario": "noglasses", "video_name": "nonsleepyCombination",
            "relpath": "001/noglasses/nonsleepyCombination.avi",
            "n_frames_decoded": 10}])
        out = na.build_video_table(features, manifest, tmp_path / "Training Dataset")
        assert out["head_aside_frac"].iloc[0] == pytest.approx(1.0)
        assert out["head_nod_frac"].iloc[0] == pytest.approx(0.0)
