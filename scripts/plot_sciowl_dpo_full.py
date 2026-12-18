#!/usr/bin/env python3
"""Plot MindSpeed DPO metrics against consumed training pairs."""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, PercentFormatter

TRAIN = re.compile(r"iteration\s+(\d+)/\s*\d+\s*\| consumed samples:\s*(\d+)")
VALID = re.compile(r"validation loss at iteration (\d+)(?: on validation set)?\s*\|")
NUMBER = r"([+-]?[\d.]+(?:[Ee][+-]?\d+)?)"


def metric(line, name):
    match = re.search(re.escape(name) + r":\s*" + NUMBER, line)
    return float(match[1]) if match else np.nan


def read_log(path):
    training, validation = {}, {}
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            match = TRAIN.search(line)
            if match:
                training[int(match[1])] = (
                    int(match[2]), metric(line, "rewards/accuracies"), metric(line, "lm loss")
                )
            match = VALID.search(line)
            if match:
                validation[int(match[1])] = (
                    metric(line, "rewards/accuracies value"), metric(line, "lm loss value")
                )
    if not training:
        raise ValueError("No training records with consumed sample counts found.")
    missing = validation.keys() - training.keys()
    if missing:
        raise ValueError(f"No training sample count for validation iterations {sorted(missing)}")
    train = np.array([training[i] for i in sorted(training)])
    valid = np.array([(training[i][0], *validation[i]) for i in sorted(validation)]).reshape(-1, 3)
    return train, valid


def plot(train, valid, window, output):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.8), sharex=True)
    fig.subplots_adjust(left=.11, right=.97, top=.82, bottom=.11, hspace=.32)
    fig.text(.11, .945, "SciOWL DPO training and validation", fontsize=20, weight="bold")
    for j, (ax, title) in enumerate(zip(axes, ["Reward accuracy", "DPO loss (lm loss)"]), 1):
        x, y = train[:, 0], train[:, j]
        ax.plot(x, y, color="#a6cbdc", lw=.8, label="Training · per update")
        observed = np.isfinite(y)
        if observed.sum() >= window:
            mean = np.convolve(y[observed], np.ones(window) / window, "valid")
            ax.plot(x[observed][window-1:], mean, color="#126588", lw=2,
                    label=f"Training · {window}-update mean")
        if len(valid):
            ax.plot(valid[:, 0], valid[:, j], color="#ae481a", lw=1.6,
                    marker="o", ms=4, label="Validation")
        ax.set_title(title, loc="left", fontsize=13, weight="bold")
        ax.grid(axis="y", ls="--", alpha=.32)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].legend(loc="lower left", bbox_to_anchor=(-.01, 1.15), ncol=3,
                   frameon=False, fontsize=10)
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    # Round the final sample count up to two significant digits for a clean endpoint.
    last = max(1, train[:, 0].max())
    unit = 10 ** max(0, int(np.floor(np.log10(last))) - 1)
    axes[-1].set_xlim(0, np.ceil(last / unit) * unit)
    axes[-1].set_xlabel("Training samples consumed (preference pairs)")
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("sciowl_dpo_training_validation.png"))
    parser.add_argument("--window", type=int, default=40, help="Number of logged training values per trailing mean")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    train, valid = read_log(args.log)
    plot(train, valid, args.window, args.output)
    print(f"{len(train)} training updates, {len(valid)} validation evaluations. Saved {args.output}")


if __name__ == "__main__":
    main()
