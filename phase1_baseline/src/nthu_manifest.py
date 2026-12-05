"""Scan NTHU-DDD's Training Dataset and build a manifest the Phase 1 extractor can read.

Separate from `manifest.py` on purpose. UTA-RLDD's scanner infers the label from the
file stem and the fold from the path, and neither rule holds here. Changing it to
cover both datasets would put two label vocabularies behind one function, which is
exactly the kind of edit that silently relabels 182 already-extracted videos.

LICENCE. NTHU-DDD may not be redistributed. Nothing this module reads is written back
into the repository: it emits a manifest of RELATIVE PATHS and per-video aggregate
counts only. No frames, no annotation characters, no per-frame tables. The manifest
itself names subjects and files, so it is written under `data/`, which is gitignored.

SCOPE, fixed before anything ran:

    Training_Evaluation_Dataset/Training Dataset/<subject>/<scenario>/<name>.avi

with scenario in {noglasses, glasses} and name in {sleepyCombination,
nonsleepyCombination}: 18 subjects x 2 scenarios x 2 videos = 72 videos. The night,
nightglasses and sunglasses scenarios, the other two video names, the Evaluation
Dataset and the Testing_Dataset are all out of scope and are reported as skipped
rather than quietly passed over.

ANNOTATIONS live beside the video as `<subject>_<name>_<channel>.txt`, one CHARACTER
per frame with no separator, for channels drowsiness, eye, head and mouth. The file is
asserted to hold exactly as many characters as the video decodes frames. A mismatch is
reported and the video is moved to the unusable list; it is never truncated or padded,
because either would slide the label track against the video by an unknown offset and
every correlation below would still compute, just wrongly.

BASELINE UNIT, the one real decision here. Phase 1's invariant is that eye openness is
normalised against the subject's own ALERT recording. NTHU gives each subject two
recording conditions, and glasses change the measurement itself: a lens edge or a
reflection moves the eyelid landmarks whether or not the eye moved. So

  --baseline-unit scenario (default): subject_id is "<subject>_<scenario>", and each
    condition is normalised against its own nonsleepyCombination video. A glasses
    PERCLOS is then on a glasses ruler, which is what makes a paired noglasses-vs-
    glasses PERCLOS comparison a comparison of eye behaviour rather than of lenses.

  --baseline-unit person: subject_id is the subject, so one baseline pooled over both
    nonsleepy videos serves all four. This is the sensitivity analysis. If glasses
    depress measured EAR, this inflates glasses PERCLOS by construction.

Both manifests describe the same 72 files with the same video_ids, so pass 1 runs once
and pass 2 runs twice over the same parquet.

CLASS. nonsleepyCombination -> alert, sleepyCombination -> drowsy. NTHU's combination
videos are scripted sequences that mix cues, so "drowsy" here means the sleepy-condition
recording, not a Karolinska rating; `low_vigilant` has no counterpart and is absent.

FOLD. Set to the subject, not to a fold number. NTHU ships no official folds and this
analysis trains nothing; writing a fold index would invent a split that does not exist.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from . import manifest, video

SCENARIOS = ("noglasses", "glasses")
VIDEO_NAMES = ("nonsleepyCombination", "sleepyCombination")
CLASS_FROM_NAME = {"nonsleepyCombination": "alert", "sleepyCombination": "drowsy"}
ANNOTATION_CHANNELS = ("drowsiness", "eye", "head", "mouth")

# Channel alphabets, from NTHU's own README. Asserted, not assumed: a character
# outside the set means the file is not what this module thinks it is.
#   drowsiness  0 non-drowsy, 1 drowsy
#   eye         0 stillness,  1 sleepy-eyes
#   head        0 stillness,  1 nodding, 2 looking aside
#   mouth       0 stillness,  1 YAWNING, 2 TALKING or laughing
# The mouth order is the one NTHU's README gives, and it is the opposite of the
# order the eye/head channels would suggest by analogy. Checked against the README
# after an earlier version had 1 and 2 swapped, which labelled the nonsleepy videos
# 61% "yawning" when that was the scripted talking and laughing.
CHANNEL_ALPHABET = {
    "drowsiness": set("01"),
    "eye": set("01"),
    "head": set("012"),
    "mouth": set("012"),
}
BASELINE_UNITS = ("scenario", "person")


def training_root(root: Path) -> Path:
    """The "Training Dataset" folder, whether `root` is it or its parent."""
    root = Path(root)
    if root.name == "Training Dataset":
        return root
    nested = root / "Training Dataset"
    if nested.is_dir():
        return nested
    nested = root / "Training_Evaluation_Dataset" / "Training Dataset"
    if nested.is_dir():
        return nested
    raise FileNotFoundError(
        f"could not find a 'Training Dataset' folder at or under {root}")


def video_id(subject: str, scenario: str, name: str) -> str:
    short = "sleepy" if name == "sleepyCombination" else "nonsleepy"
    return f"nthu_{subject}_{scenario}_{short}"


def annotation_path(video_path: Path, subject: str, name: str, channel: str) -> Path:
    return video_path.parent / f"{subject}_{name}_{channel}.txt"


def read_annotation(path: Path, channel: str) -> str:
    """One character per frame. Surrounding whitespace is stripped, nothing inside.

    The files carry no trailing newline in this copy, but stripping the ends is safe
    either way and a newline in the middle would be caught by the alphabet check.
    """
    text = path.read_text(encoding="utf-8").strip()
    allowed = CHANNEL_ALPHABET[channel]
    bad = sorted(set(text) - allowed)
    if bad:
        raise ValueError(
            f"{path.name}: characters {bad} outside the {channel} alphabet "
            f"{sorted(allowed)}")
    return text


def count_decoded_frames(path: Path) -> int:
    """Decode the whole video and count frames.

    The container's frame count is not used. CAP_PROP_FRAME_COUNT is a declared
    value, and the alignment this module asserts is between the annotation length
    and the frames the extractor will actually see, which is what read() returns.
    """
    n = 0
    with video.OrientedVideo(path) as source:
        while source.read() is not None:
            n += 1
    return n


def channel_counts(text: str, channel: str) -> dict[str, int]:
    """Per-character counts, as aggregate columns. Not the label track itself."""
    return {f"{channel}_n_{c}": text.count(c)
            for c in sorted(CHANNEL_ALPHABET[channel])}


def scan(root: Path, baseline_unit: str = "scenario", verify_frames: bool = True
         ) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (usable rows, unusable rows, skipped paths) for the in-scope videos.

    A row is usable only when the video decodes and all four annotation channels
    have exactly as many characters as it has frames.
    """
    if baseline_unit not in BASELINE_UNITS:
        raise ValueError(f"baseline_unit must be one of {BASELINE_UNITS}")
    train = training_root(root)

    rows: list[dict] = []
    unusable: list[dict] = []
    skipped: list[dict] = []

    subjects = sorted(p.name for p in train.iterdir() if p.is_dir())
    for subject in subjects:
        for scenario_dir in sorted(p for p in (train / subject).iterdir() if p.is_dir()):
            scenario = scenario_dir.name
            in_scope_scenario = scenario in SCENARIOS
            for path in sorted(scenario_dir.iterdir()):
                if not path.is_file():
                    continue
                rel = str(path.relative_to(train)).replace("\\", "/")
                if not manifest.is_video(path):
                    skipped.append({"relpath": rel, "reason": "not a video file"})
                    continue
                if not in_scope_scenario:
                    skipped.append({"relpath": rel,
                                    "reason": f"scenario {scenario!r} out of scope"})
                    continue
                if path.stem not in VIDEO_NAMES:
                    skipped.append({"relpath": rel,
                                    "reason": f"video name {path.stem!r} out of scope"})
                    continue

                name = path.stem
                record = {
                    "video_id": video_id(subject, scenario, name),
                    "subject_id": f"{subject}_{scenario}" if baseline_unit == "scenario"
                                  else subject,
                    "person_id": subject,
                    "scenario": scenario,
                    "video_name": name,
                    "fold": subject,
                    "class": CLASS_FROM_NAME[name],
                    "part": "",
                    "relpath": rel,
                    "size_bytes": path.stat().st_size,
                    **manifest.probe_columns(path),
                }

                problems: list[str] = []
                lengths: dict[str, int] = {}
                for channel in ANNOTATION_CHANNELS:
                    ann = annotation_path(path, subject, name, channel)
                    if not ann.exists():
                        problems.append(f"missing {channel} annotation {ann.name}")
                        continue
                    try:
                        text = read_annotation(ann, channel)
                    except ValueError as exc:
                        problems.append(str(exc))
                        continue
                    lengths[channel] = len(text)
                    record.update(channel_counts(text, channel))

                n_frames = None
                if verify_frames:
                    try:
                        n_frames = count_decoded_frames(path)
                    except Exception as exc:
                        problems.append(f"decode failed: {type(exc).__name__}: {exc}")
                record["n_frames_decoded"] = "" if n_frames is None else n_frames
                record["n_frames_declared"] = record.get("n_frames_declared", "")
                for channel in ANNOTATION_CHANNELS:
                    record[f"{channel}_n_chars"] = lengths.get(channel, "")

                if n_frames is not None:
                    for channel, length in lengths.items():
                        if length != n_frames:
                            problems.append(
                                f"{channel} annotation has {length} characters but the "
                                f"video decodes {n_frames} frames (difference "
                                f"{length - n_frames:+d}); NOT truncated or padded")

                record["problems"] = "; ".join(problems)
                (unusable if problems else rows).append(record)

    return rows, unusable, skipped


def summarise(rows: list[dict], unusable: list[dict], skipped: list[dict],
              baseline_unit: str) -> str:
    persons = sorted({r["person_id"] for r in rows})
    lines = [
        f"baseline unit     {baseline_unit}  (subject_id = "
        + ("<subject>_<scenario>" if baseline_unit == "scenario" else "<subject>") + ")",
        f"usable videos     {len(rows)} of an expected 72",
        f"persons           {len(persons)}",
        f"baseline units    {len({r['subject_id'] for r in rows})}",
    ]
    for scenario in SCENARIOS:
        n = sum(1 for r in rows if r["scenario"] == scenario)
        lines.append(f"  {scenario:<16} {n} videos")
    for name in VIDEO_NAMES:
        n = sum(1 for r in rows if r["video_name"] == name)
        lines.append(f"  {name:<16} {n} videos -> class {CLASS_FROM_NAME[name]}")

    frames = [int(r["n_frames_decoded"]) for r in rows if r["n_frames_decoded"] != ""]
    if frames:
        lines.append(f"frames decoded    {sum(frames)} total, "
                     f"{min(frames)}-{max(frames)} per video")
        lines.append("alignment         all four annotation channels match the decoded "
                     "frame count on every usable video")

    incomplete = [p for p in persons
                  if len([r for r in rows if r["person_id"] == p]) < 4]
    if incomplete:
        lines.append(f"persons without all 4 in-scope videos: {incomplete}")
    lines.append(f"unusable videos   {len(unusable)}")
    lines.append(f"skipped paths     {len(skipped)} (out of scope or not a video)")
    return "\n".join(lines)


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build an NTHU-DDD manifest for the unchanged Phase 1 extractor.")
    ap.add_argument("--root", required=True, type=Path,
                    help="the 'Training Dataset' folder, or any parent of it")
    ap.add_argument("--out", type=Path, default=Path("data/nthu_manifest.csv"))
    ap.add_argument("--baseline-unit", choices=BASELINE_UNITS, default="scenario",
                    help="what subject_id means, and so what the eye baseline is "
                         "pooled over; see the module docstring")
    ap.add_argument("--no-verify-frames", action="store_true",
                    help="skip decoding; the annotation alignment then CANNOT be "
                         "checked and no row is asserted aligned")
    args = ap.parse_args()

    rows, unusable, skipped = scan(args.root, args.baseline_unit,
                                   verify_frames=not args.no_verify_frames)
    write_csv(rows, args.out)
    print(summarise(rows, unusable, skipped, args.baseline_unit))
    print(f"\nwrote {len(rows)} rows to {args.out}")
    print(f"dataset root for src.extract --root: {training_root(args.root)}")

    bad_path = args.out.with_name(args.out.stem + "_unusable.csv")
    if unusable:
        write_csv(unusable, bad_path)
        print(f"\nWARNING {len(unusable)} videos are unusable -> {bad_path}")
        for r in unusable:
            print(f"  {r['video_id']}: {r['problems']}")
        print("Nothing was truncated or padded. Inspect before continuing.")
    elif bad_path.exists():
        bad_path.unlink()

    skip_path = args.out.with_name(args.out.stem + "_skipped.csv")
    if skipped:
        write_csv(skipped, skip_path)
        print(f"skipped paths -> {skip_path}")
    elif skip_path.exists():
        skip_path.unlink()

    if args.no_verify_frames:
        print("\nNOTE --no-verify-frames was given: frame/annotation alignment is "
              "UNVERIFIED in this manifest.")
    return 0 if (len(rows) == 72 and not unusable) else 1


if __name__ == "__main__":
    raise SystemExit(main())
