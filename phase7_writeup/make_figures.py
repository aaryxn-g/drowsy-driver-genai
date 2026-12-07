"""Figures for phase7_writeup/report.md, built only from committed results files.

    python phase7_writeup/make_figures.py      # from the repo root, `drowsy` env

Every figure reads a CSV or JSON already in the repo; nothing is recomputed from video.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P1, P2 = ROOT / "phase1_baseline", ROOT / "phase2_generator" / "pilot"
OUT = ROOT / "phase7_writeup" / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(P1))
from src import detector as det  # noqa: E402

# validated reference palette, categorical slots 1-3 in fixed order, plus neutrals
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
CLASSES = ["alert", "low_vigilant", "drowsy"]
CLASS_NAME = {"alert": "Alert", "low_vigilant": "Low vigilant", "drowsy": "Drowsy"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def fig_gate3():
    v = pd.read_csv(P1 / "data" / "video_features.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    rng = np.random.default_rng(0)
    for i, c in enumerate(CLASSES):
        y = v.loc[v["class"] == c, "perclos80_mean"].dropna()
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=14, color=BLUE, alpha=0.45, lw=0)
        ax.plot([i - 0.3, i + 0.3], [y.mean()] * 2, color=INK, lw=2)
        ax.annotate(f"mean {y.mean():.3f}\n(n = {len(y)})", (i + 0.33, y.mean()), va="center",
                    fontsize=9, color=INK)
    ax.set_xticks(range(3), [CLASS_NAME[c] for c in CLASSES])
    ax.set_xlim(-0.5, 2.9)
    ax.set_ylabel("PERCLOS80, per video")
    ax.set_title("Gate 3: PERCLOS80 rises with labelled drowsiness")
    ax.grid(axis="x", visible=False)
    save(fig, "fig1_gate3_perclos.png")


def fig_window_sweep():
    r = pd.read_csv(P1 / "results" / "detector_window_runs.csv")
    r = r[r.batch_id.eq("20261125T065741Z-04b301") & r.task.eq("3class") & r.model.eq("hgb")]
    g = r.groupby("window_s")[["video_accuracy", "window_macro_f1"]].agg(["mean", "std"])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    pos = np.arange(len(g))
    for ax, col, title in ((axes[0], "video_accuracy", "Video accuracy (majority vote)"),
                           (axes[1], "window_macro_f1", "Window macro F1")):
        m, s = 100 * g[(col, "mean")].to_numpy(), 100 * g[(col, "std")].to_numpy()
        ax.errorbar(pos, m, yerr=s, color=BLUE, lw=2, marker="o", ms=6, capsize=3)
        for xi, mi, si in zip(pos, m, s):
            ax.annotate(f"{mi:.1f}", (xi, mi + si), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=9, color=INK)
        ax.set_title(title)
        ax.set_xticks(pos, [f"{int(i)} s" for i in g.index])
        ax.set_xlabel("Window length")
        ax.set_xlim(-0.4, len(g) - 0.6)
    axes[0].axhline(65.2, color=INK2, ls="--", lw=1)
    axes[0].text(-0.3, 64.7, "published baseline 65.2", fontsize=8, color=INK2, va="top")
    axes[0].axhline(57.8, color=INK2, ls=":", lw=1)
    axes[0].text(2.9, 57.3, "human observers 57.8", fontsize=8, color=INK2, va="top", ha="right")
    axes[0].set_ylim(55, 66.5)
    axes[0].set_ylabel("%  (mean ± SD over 5 seeds)")
    fig.suptitle("Window-length sweep, 3-class HGB, full feature set", x=0.01, y=1.04, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig2_window_sweep.png")


def fig_gaps():
    t = pd.read_csv(P1 / "results" / "posthoc_gap_metrics.csv")
    # Experiment 0c corrected table (gaps batch); pre-correction was 20261203T171830Z-3f2f9d
    t = t[t.batch_id.eq("20261207T075838Z-eab208") & t.statistic.eq("maxmin_f1")]
    order = [("skin_tone", "Skin tone"), ("skin_tone_ita_reliable", "Skin tone,\nITA-reliable"),
             ("age", "Age"), ("gender_presentation", "Gender\npresentation"), ("glasses", "Glasses")]
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    for k, (fs, color, lab) in enumerate((("no_mouth", BLUE, "Restricted (no mouth)"),
                                          ("full", ORANGE, "Full feature set"))):
        for i, (axis, _) in enumerate(order):
            r = t[(t.feature_set == fs) & (t.axis == axis)].iloc[0]
            x = i + (k - 0.5) * 0.3
            ax.plot([x, x], [100 * r.ci_lo, 100 * r.ci_hi], color=color, lw=2, alpha=0.6)
            ax.scatter(x, 100 * r.value, s=40, color=color, zorder=3, label=lab if i == 0 else None,
                       edgecolor="white", lw=1.5)
            ax.scatter(x, 100 * r.null_mean, s=46, marker="_", color=INK, lw=2, zorder=4,
                       label="chance mean (labels shuffled)" if (i == 0 and k == 0) else None)
            ax.annotate((f"p {r.null_p:.3f}" if r.null_p < 0.1 else f"p {r.null_p:.2f}"), (x, 100 * r.ci_hi), textcoords="offset points",
                        xytext=(0, 4), ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(order)), [o[1] for o in order])
    ax.set_ylabel("Max-min macro F1 gap, points")
    ax.set_title("Subgroup gaps with 95% bootstrap CIs, against the chance baseline")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    save(fig, "fig3_subgroup_gaps.png")


def fig_power():
    t = pd.read_csv(P1 / "results" / "posthoc_power.csv")
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for gap, color in ((0.10, BLUE), (0.15, ORANGE)):
        s = t[(t.design == "equal n") & np.isclose(t.target_gap, gap)].sort_values("n_high")
        ax.plot(s.n_high, s.power, color=color, lw=2, marker="o", ms=4)
        at = s[s.n_high == (60 if gap == 0.10 else 80)].iloc[0]
        ax.annotate(f"{int(gap * 100)}-point gap", (at.n_high, at.power), textcoords="offset points",
                    xytext=(8, -4) if gap == 0.10 else (6, -14), fontsize=9, color=INK, ha="left")
    s = t[t.design == "minority vs 51"].sort_values("n_high")
    ax.plot(s.n_high, s.power, color=AQUA, lw=2, marker="s", ms=4)
    ax.annotate("10 points, minority vs 51", (s.n_high.iloc[-1], s.power.iloc[-1]),
                textcoords="offset points", xytext=(4, -14), fontsize=9, color=INK, ha="right")
    ax.axhline(0.8, color=INK2, ls="--", lw=1)
    ax.text(252, 0.81, "80%", fontsize=8, color=INK2, ha="right", va="bottom")
    ax.axvspan(9, 26, color=GRID, alpha=0.6, lw=0)
    ax.text(17.5, 0.95, "audit's\ngroup sizes", fontsize=8, color=INK2, ha="center", va="top")
    ax.set_xlabel("Subjects per group (equal n), or minority group size")
    ax.set_ylabel("Power (permutation test, α 0.05)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Power to detect a macro-F1 gap between two groups")
    save(fig, "fig4_power.png")


def fig_stage_a():
    t = pd.read_csv(P2 / "calibration" / "transfer_curves.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    colors = [BLUE, ORANGE, AQUA, "#f2a600"]
    for (ident, g), c in zip(t.groupby("identity_id"), colors):
        ax.plot(g.commanded, g.ear_smoothed, color=c, lw=2, label=ident)
    ax.invert_xaxis()
    ax.set_xlabel("Commanded eye ratio (ramped open to closed)")
    ax.set_ylabel("Measured EAR (Phase 1, smoothed)")
    ax.set_title("Stage A: every identity closes fully on command")
    ax.legend(loc="upper right", fontsize=8.5)
    save(fig, "fig5_stage_a_transfer.png")


def fig_stage_c():
    t = pd.read_csv(P2 / "results" / "stage_c_clips.csv")
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    lim = [0, 0.85]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    ax.text(0.80, 0.83, "y = x", fontsize=8, color=INK2, ha="right")
    for col, color, lab in (("pilot_perclos80_P", ORANGE, "Pilot (Gate 4)"),
                            ("ret_perclos80_P", AQUA, "Eye retargeting"),
                            ("perclos80_P", BLUE, "Calibrated (Stage C)")):
        ax.scatter(t.perclos80_cut, t[col], s=44, color=color, label=lab, edgecolor="white",
                   lw=1.5, zorder=3)
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel("Driver PERCLOS80 (ground truth, exact cut)")
    ax.set_ylabel("Synthetic PERCLOS80 (production baseline)")
    ax.set_title("Stage C: syn01 × 8 drivers")
    ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "fig6_stage_c_scatter.png")


def fig_failure_modes():
    j = json.loads((P2 / "results" / "exploratory_failure_modes.json").read_text())["failure_modes"]
    syn = pd.read_csv(P2 / "results" / "label_consistency_clips.csv")
    drv = pd.read_csv(P2 / "results" / "label_consistency_drivers.csv").set_index("driving_clip_id")
    cal = syn.stage.isin(["stage_c", "confirm", "stage_d", "qc", "qc2"])
    dp = syn.perclos80_mean - drv.loc[syn.driving_clip_id, "perclos80_mean"].to_numpy()
    do = syn.mean_openness - drv.loc[syn.driving_clip_id, "mean_openness"].to_numpy()
    fig = plt.figure(figsize=(10, 4.2))
    ax = fig.add_subplot(1, 2, 1)
    ax.axhline(0, color=INK2, lw=0.8), ax.axvline(0, color=INK2, lw=0.8)
    ax.scatter(dp[~cal], do[~cal], s=22, color=ORANGE, label=f"Uncalibrated (n {int((~cal).sum())})",
               edgecolor="white", lw=1)
    ax.scatter(dp[cal], do[cal], s=22, color=BLUE, label=f"Calibrated (n {int(cal.sum())})",
               edgecolor="white", lw=1)
    ax.set_xlabel("PERCLOS80, synthetic − driver")
    ax.set_ylabel("Mean openness, synthetic − driver")
    ax.set_title("(a) Feature shift against own driver")
    ax.legend(loc="upper right", fontsize=8.5)
    # (b) predicted-class shares, true-class rows, synthetic vs driver, per configuration
    ax = fig.add_subplot(1, 2, 2)
    rows, labels = [], []
    for cfg in ("uncalibrated", "calibrated"):
        for who, key in (("synthetic", "confusion_synthetic_row_pct"), ("driver", "confusion_driver_row_pct")):
            for c in CLASSES:
                rows.append([j[cfg][key][c][p] for p in CLASSES])
                labels.append(f"{cfg[:5]}. {who}: true {CLASS_NAME[c].lower()}")
    rows = np.array(rows)
    y = np.arange(len(rows))[::-1] + np.repeat([0, 0.6, 1.2, 1.8], 3)[::-1]
    left = np.zeros(len(rows))
    for k, (c, color) in enumerate(zip(CLASSES, (AQUA, "#f2a600", ORANGE))):
        ax.barh(y, rows[:, k], left=left, color=color, height=0.8, edgecolor="white", lw=2,
                label=f"predicted {CLASS_NAME[c].lower()}")
        left += rows[:, k]
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of predictions (5 seeds pooled)")
    ax.set_title("(b) Predicted class by true class")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.suptitle("Two opposite failure modes, separated by configuration (exploratory)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig7_failure_modes.png")


if __name__ == "__main__":
    for f in (fig_gate3, fig_window_sweep, fig_gaps, fig_power, fig_stage_a, fig_stage_c,
              fig_failure_modes):
        f()
