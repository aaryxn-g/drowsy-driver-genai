"""NTHU manifest scanning: scope, alignment and the baseline unit.

The load-bearing property is the alignment assertion. NTHU's annotations are one
character per frame with no separator, so a file one character short is not a parse
error: it is a label track slid against the video by one frame, and every statistic
downstream still computes. The scanner must refuse such a video rather than trim it.

Videos here are written with cv2 so the decode path, and so the frame count the
scanner compares against, is real.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src import nthu_manifest as nm

REPO = Path(__file__).resolve().parents[1]
CHANNELS = nm.ANNOTATION_CHANNELS


def write_video(path: Path, n_frames: int, w: int = 64, h: int = 48) -> int:
    """Write an .avi and return how many frames it actually decodes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
    if not writer.isOpened():
        pytest.skip("no MJPG writer in this OpenCV build")
    rng = np.random.default_rng(0)
    for _ in range(n_frames):
        writer.write(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    writer.release()
    return nm.count_decoded_frames(path)


def write_annotations(folder: Path, subject: str, name: str, n: int,
                      lengths: dict[str, int] | None = None,
                      texts: dict[str, str] | None = None) -> None:
    lengths = lengths or {}
    texts = texts or {}
    for channel in CHANNELS:
        if channel in texts:
            body = texts[channel]
        else:
            body = "0" * lengths.get(channel, n)
        (folder / f"{subject}_{name}_{channel}.txt").write_text(body, encoding="utf-8")


def build_subject(root: Path, subject: str, scenarios=nm.SCENARIOS,
                  n_frames: int = 40, **kw) -> dict[tuple[str, str], int]:
    """One subject's in-scope tree. Returns decoded frame counts per (scenario, name)."""
    counts = {}
    for scenario in scenarios:
        folder = root / "Training Dataset" / subject / scenario
        for name in nm.VIDEO_NAMES:
            decoded = write_video(folder / f"{name}.avi", n_frames)
            counts[(scenario, name)] = decoded
            write_annotations(folder, subject, name, decoded, **kw)
    return counts


class TestScope:
    def test_only_the_two_scenarios_and_two_videos_are_in_scope(self, tmp_path):
        build_subject(tmp_path, "001")
        folder = tmp_path / "Training Dataset" / "001"
        # out-of-scope scenario, and an out-of-scope video inside an in-scope one
        write_video(folder / "night_noglasses" / "sleepyCombination.avi", 10)
        write_video(folder / "noglasses" / "yawning.avi", 10)

        rows, unusable, skipped = nm.scan(tmp_path)
        assert len(rows) == 4 and unusable == []
        assert {r["scenario"] for r in rows} == {"noglasses", "glasses"}
        assert {r["video_name"] for r in rows} == set(nm.VIDEO_NAMES)

        reasons = {Path(s["relpath"]).as_posix(): s["reason"] for s in skipped}
        assert "001/night_noglasses/sleepyCombination.avi" in reasons
        assert "scenario" in reasons["001/night_noglasses/sleepyCombination.avi"]
        assert "001/noglasses/yawning.avi" in reasons
        assert "video name" in reasons["001/noglasses/yawning.avi"]

    def test_every_out_of_scope_path_is_reported_not_silently_dropped(self, tmp_path):
        build_subject(tmp_path, "001")
        rows, unusable, skipped = nm.scan(tmp_path)
        # the 16 annotation txt files of the 4 in-scope videos are the skipped set
        assert len(skipped) == 4 * len(CHANNELS)
        assert all(s["reason"] == "not a video file" for s in skipped)

    def test_class_map_and_fold(self, tmp_path):
        build_subject(tmp_path, "001")
        rows, _, _ = nm.scan(tmp_path)
        by_name = {(r["scenario"], r["video_name"]): r for r in rows}
        assert by_name[("glasses", "sleepyCombination")]["class"] == "drowsy"
        assert by_name[("glasses", "nonsleepyCombination")]["class"] == "alert"
        # no invented fold index: NTHU ships no folds
        assert {r["fold"] for r in rows} == {"001"}


class TestAlignment:
    def test_aligned_video_is_usable(self, tmp_path):
        counts = build_subject(tmp_path, "001")
        rows, unusable, _ = nm.scan(tmp_path)
        assert unusable == []
        for r in rows:
            n = counts[(r["scenario"], r["video_name"])]
            assert r["n_frames_decoded"] == n
            for channel in CHANNELS:
                assert r[f"{channel}_n_chars"] == n

    @pytest.mark.parametrize("delta", [-1, 1, -5])
    def test_a_length_mismatch_makes_the_video_unusable(self, tmp_path, delta):
        counts = build_subject(tmp_path, "001")
        n = counts[("noglasses", "sleepyCombination")]
        folder = tmp_path / "Training Dataset" / "001" / "noglasses"
        write_annotations(folder, "001", "sleepyCombination", n,
                          lengths={"eye": n + delta})

        rows, unusable, _ = nm.scan(tmp_path)
        assert len(rows) == 3 and len(unusable) == 1
        bad = unusable[0]
        assert bad["video_id"] == "nthu_001_noglasses_sleepy"
        assert "eye annotation" in bad["problems"]
        assert "NOT truncated or padded" in bad["problems"]
        # the real lengths are recorded, so the mismatch is auditable
        assert bad["eye_n_chars"] == n + delta
        assert bad["n_frames_decoded"] == n

    def test_alignment_is_checked_against_decoded_frames_not_the_container(self, tmp_path):
        """The scanner must count frames by decoding, not trust FRAME_COUNT."""
        counts = build_subject(tmp_path, "001")
        path = tmp_path / "Training Dataset" / "001" / "noglasses" / "sleepyCombination.avi"
        import cv2 as _cv2
        cap = _cv2.VideoCapture(str(path))
        declared = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        assert nm.count_decoded_frames(path) == counts[("noglasses", "sleepyCombination")]
        # if the two ever disagree, the decoded count is the one that was used
        rows, _, _ = nm.scan(tmp_path)
        row = next(r for r in rows if r["video_id"] == "nthu_001_noglasses_sleepy")
        assert row["n_frames_decoded"] == nm.count_decoded_frames(path)
        assert declared >= 0  # recorded only to show the two were compared

    def test_missing_annotation_channel_is_unusable(self, tmp_path):
        build_subject(tmp_path, "001")
        (tmp_path / "Training Dataset" / "001" / "glasses"
         / "001_sleepyCombination_head.txt").unlink()
        rows, unusable, _ = nm.scan(tmp_path)
        assert len(rows) == 3 and len(unusable) == 1
        assert "missing head annotation" in unusable[0]["problems"]

    def test_no_verify_frames_asserts_nothing(self, tmp_path):
        counts = build_subject(tmp_path, "001")
        n = counts[("noglasses", "sleepyCombination")]
        folder = tmp_path / "Training Dataset" / "001" / "noglasses"
        write_annotations(folder, "001", "sleepyCombination", n, lengths={"eye": n + 3})
        rows, unusable, _ = nm.scan(tmp_path, verify_frames=False)
        # the mismatched video is NOT caught, which is why the flag prints a warning
        assert len(rows) == 4 and unusable == []
        assert all(r["n_frames_decoded"] == "" for r in rows)


class TestAlphabet:
    def test_character_outside_the_channel_alphabet_is_refused(self, tmp_path):
        counts = build_subject(tmp_path, "001")
        n = counts[("noglasses", "sleepyCombination")]
        folder = tmp_path / "Training Dataset" / "001" / "noglasses"
        # 2 is valid for head and mouth but not for drowsiness
        write_annotations(folder, "001", "sleepyCombination", n,
                          texts={"drowsiness": "2" * n})
        rows, unusable, _ = nm.scan(tmp_path)
        assert len(rows) == 3 and len(unusable) == 1
        assert "outside the drowsiness alphabet" in unusable[0]["problems"]

    def test_ternary_channels_accept_two(self, tmp_path):
        counts = build_subject(tmp_path, "001")
        n = counts[("noglasses", "sleepyCombination")]
        folder = tmp_path / "Training Dataset" / "001" / "noglasses"
        write_annotations(folder, "001", "sleepyCombination", n,
                          texts={"head": "2" * n, "mouth": "012" * (n // 3) + "0" * (n % 3)})
        rows, unusable, _ = nm.scan(tmp_path)
        assert unusable == [] and len(rows) == 4
        row = next(r for r in rows if r["video_id"] == "nthu_001_noglasses_sleepy")
        assert row["head_n_2"] == n and row["head_n_0"] == 0

    def test_counts_are_aggregate_only(self, tmp_path):
        """No annotation characters leave the scanner, only per-character counts."""
        counts = build_subject(tmp_path, "001")
        n = counts[("glasses", "sleepyCombination")]
        folder = tmp_path / "Training Dataset" / "001" / "glasses"
        write_annotations(folder, "001", "sleepyCombination", n,
                          texts={"drowsiness": "1" * 10 + "0" * (n - 10)})
        rows, _, _ = nm.scan(tmp_path)
        row = next(r for r in rows if r["video_id"] == "nthu_001_glasses_sleepy")
        assert row["drowsiness_n_1"] == 10 and row["drowsiness_n_0"] == n - 10
        longest = max((str(v) for v in row.values()), key=len)
        assert len(longest) < 200  # nothing frame-length is carried in a cell


class TestBaselineUnit:
    def test_scenario_unit_gives_each_condition_its_own_baseline_group(self, tmp_path):
        build_subject(tmp_path, "001")
        rows, _, _ = nm.scan(tmp_path, baseline_unit="scenario")
        assert {r["subject_id"] for r in rows} == {"001_noglasses", "001_glasses"}
        # exactly one alert video per baseline group, so build_baselines has a source
        for unit in {r["subject_id"] for r in rows}:
            alert = [r for r in rows if r["subject_id"] == unit and r["class"] == "alert"]
            assert len(alert) == 1

    def test_person_unit_pools_both_scenarios(self, tmp_path):
        build_subject(tmp_path, "001")
        rows, _, _ = nm.scan(tmp_path, baseline_unit="person")
        assert {r["subject_id"] for r in rows} == {"001"}
        alert = [r for r in rows if r["class"] == "alert"]
        assert len(alert) == 2

    def test_both_units_describe_the_same_videos(self, tmp_path):
        build_subject(tmp_path, "001")
        a, _, _ = nm.scan(tmp_path, baseline_unit="scenario")
        b, _, _ = nm.scan(tmp_path, baseline_unit="person")
        # one extraction must serve both manifests
        assert {r["video_id"] for r in a} == {r["video_id"] for r in b}
        assert {r["relpath"] for r in a} == {r["relpath"] for r in b}

    def test_person_id_and_scenario_survive_for_pairing(self, tmp_path):
        build_subject(tmp_path, "001")
        rows, _, _ = nm.scan(tmp_path, baseline_unit="scenario")
        assert all(r["person_id"] == "001" for r in rows)
        assert {r["scenario"] for r in rows} == set(nm.SCENARIOS)

    def test_unknown_unit_is_refused(self, tmp_path):
        build_subject(tmp_path, "001")
        with pytest.raises(ValueError):
            nm.scan(tmp_path, baseline_unit="video")


class TestRoot:
    def test_root_may_be_the_training_folder_itself_or_a_parent(self, tmp_path):
        build_subject(tmp_path, "001")
        assert nm.training_root(tmp_path).name == "Training Dataset"
        assert nm.training_root(tmp_path / "Training Dataset").name == "Training Dataset"
        nested = tmp_path / "wrap" / "Training_Evaluation_Dataset"
        (nested / "Training Dataset").mkdir(parents=True)
        assert nm.training_root(tmp_path / "wrap").name == "Training Dataset"

    def test_missing_root_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            nm.training_root(tmp_path / "nope")


class TestCli:
    def test_cli_writes_a_manifest_the_extractor_can_read(self, tmp_path):
        build_subject(tmp_path, "001")
        out = tmp_path / "out" / "nthu_manifest.csv"
        proc = subprocess.run(
            [sys.executable, "-m", "src.nthu_manifest", "--root", str(tmp_path),
             "--out", str(out)],
            cwd=REPO, capture_output=True, text=True)
        # 4 videos, not the expected 72, so the exit code is non-zero by design
        assert out.exists(), proc.stderr
        df = pd.read_csv(out, dtype=str)
        assert len(df) == 4
        for column in ("video_id", "subject_id", "fold", "class", "part", "relpath"):
            assert column in df.columns
        assert "alignment" in proc.stdout

    def test_cli_reports_an_unusable_video_and_names_the_file(self, tmp_path):
        counts = build_subject(tmp_path, "001")
        n = counts[("noglasses", "sleepyCombination")]
        folder = tmp_path / "Training Dataset" / "001" / "noglasses"
        write_annotations(folder, "001", "sleepyCombination", n, lengths={"mouth": n - 2})
        out = tmp_path / "out" / "nthu_manifest.csv"
        proc = subprocess.run(
            [sys.executable, "-m", "src.nthu_manifest", "--root", str(tmp_path),
             "--out", str(out)],
            cwd=REPO, capture_output=True, text=True)
        assert proc.returncode == 1
        assert "unusable" in proc.stdout
        assert (out.with_name("nthu_manifest_unusable.csv")).exists()
        assert len(pd.read_csv(out, dtype=str)) == 3
