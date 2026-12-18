#!/usr/bin/env python3
"""Plot four training logs against elapsed hours and optimizer steps."""
import argparse
from datetime import datetime
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np

RUNS = [
    ("Our-Muon.log.log", "Our-MS-Muon", "#007F75"),
    ("compare_optim_new_2026-12-03-11-58-33(5).log", "HP Muon", "#A52B68"),
    ("SciLLM-base-8B-stage1-muon_nn1rank0tp4pp1cp1mbs2gbs128_2026-11-30-19-47-52(2).log",
     "MS Muon", "#406AA3"),
    ("SciLLM-base-8B-stage1-adamw_nn1rank0tp4pp1cp1mbs2gbs128_2026-12-01-09-19-48(2).log",
     "MS AdamW", "#BC5735"),
]
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
STAMP = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"
MS_STEP = re.compile(
    rf"\[({STAMP})\]\s+iteration\s+(\d+)\s*/\s*\d+"
    rf"[^\n]*?\|\s*lm loss:\s*({NUMBER})"
)
HP_STEP = re.compile(
    rf"^Training:[^\n]*?\|\s*(\d+)/\d+\s*\[((?:\d+:)?\d{{2}}:\d{{2}})<"
    rf"[^\n]*?,\s*loss=({NUMBER})(?=,)[^\n]*?\|\s*step=\1\b", re.MULTILINE
)


def read_training(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    records = MS_STEP.findall(text)
    if records:
        starts = re.findall(
            rf"\[before the start of training step\] datetime:\s*({STAMP})", text
        )
        if len(starts) != 1:
            raise ValueError(f"{path}: expected one training start")
        origin = datetime.fromisoformat(starts[0])
        steps = np.array([int(step) for _, step, _ in records])
        hours = np.array([
            (datetime.fromisoformat(stamp) - origin).total_seconds() / 3600
            for stamp, _, _ in records
        ])
        losses = np.array([float(loss) for _, _, loss in records])
    else:
        records = HP_STEP.findall(text)
        if not records:
            raise ValueError(f"{path}: no training records found")
        steps = np.array([int(step) for step, _, _ in records])
        hours = np.array([
            sum(int(part) * 60 ** place
                for place, part in enumerate(reversed(elapsed.split(":")))) / 3600
            for _, elapsed, _ in records
        ])
        losses = np.array([float(loss) for _, _, loss in records])
    if (np.any(np.diff(steps) <= 0) or np.any(np.diff(hours) < 0)
            or hours[0] < 0 or np.any(~np.isfinite(losses))):
        raise ValueError(f"{path}: invalid steps, times or losses")
    return steps, hours, losses


def trailing_mean(loss, window):
    ends = np.arange(1, len(loss) + 1)
    starts = np.maximum(0, ends - window)
    cumulative = np.r_[0.0, np.cumsum(loss)]
    return (cumulative[ends] - cumulative[starts]) / (ends - starts)


def plot(runs, axis, output, window):
    fig, ax = plt.subplots(figsize=(11.6, 6.5))
    fig.subplots_adjust(left=.085, right=.975, bottom=.18, top=.87)
    title = "Training loss vs. elapsed time" if axis == "hours" else "Training loss vs. optimizer step"
    fig.text(.085, .94, title, fontsize=23, weight="bold")
    xmax = 0
    for label, color, steps, hours, loss in runs:
        x = hours if axis == "hours" else steps
        y = trailing_mean(loss, window)
        ax.plot(x, y, color=color, linewidth=2.3, label=label)
        ax.scatter(x[-1], y[-1], color=color, s=28, edgecolor="white", linewidth=.7, zorder=4)
        xmax = max(xmax, x[-1])
    ax.set_xlim(0, xmax * 1.015)
    ax.set_ylim(1.8, 14)
    ax.set_yticks(np.arange(2, 15, 2))
    ax.set_xlabel("Elapsed training time (hours)" if axis == "hours" else "Optimizer step", labelpad=9)
    ax.set_ylabel("Training loss", labelpad=8)
    if axis == "steps":
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(color="#E1E7EE", linestyle="--", linewidth=.8, alpha=.8)
    ax.tick_params(length=0, pad=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#CAD4DF")
    ax.legend(loc="upper right", framealpha=1, facecolor="white",
              edgecolor="#E1E7EE", handlelength=3, borderpad=.85)
    fig.text(.085, .082, f"Lines show trailing means over up to {window} steps. "
             "Dots mark the end of each supplied log.", fontsize=9.5, color="#48596D")
    if axis == "hours":
        fig.text(.085, .043, "MS time uses training-start timestamps, including intervening overhead. "
                 "HP time uses progress-bar elapsed time.", fontsize=9, color="#48596D")
    fig.savefig(output, dpi=240, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=Path("upload"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": "#172638", "axes.labelcolor": "#344458",
        "xtick.color": "#344458", "ytick.color": "#344458",
    })
    runs = []
    for filename, label, color in RUNS:
        steps, hours, losses = read_training(args.log_dir / filename)
        runs.append((label, color, steps, hours, losses))
        print(f"{label}: {len(steps):,} points, final step {steps[-1]:,}, "
              f"{hours[-1]:.2f} h, final raw loss {losses[-1]:.4f}")
    plot(runs, "hours", args.output_dir / "four_runs_loss_vs_hours.png", args.window)
    plot(runs, "steps", args.output_dir / "four_runs_loss_vs_steps.png", args.window)


if __name__ == "__main__":
    main()
