"""Render prediction vs reference plots from the rank-zero LAMBench outputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def plot(directory, title, groups, filename):
    fig = Figure(figsize=(8, 6), constrained_layout=True)
    ax = fig.subplots()
    styles = {"AIMD_chig": ("#007F79", "o"), "MD22": ("#CF591D", "^"), "ANI": ("#4856AD", "s")}
    count = 0
    for task, data in groups.items():
        color, marker = styles[task]
        xy = np.asarray(data, dtype=float).reshape(-1, 2)
        x, y = xy.T
        count += len(x)
        r = "N/A"
        if len(x) > 1 and x.min() != x.max() and y.min() != y.max():
            r = f"{np.corrcoef(x, y)[0, 1]:+.4f}"
        ax.scatter(x, y, marker=marker, color=color, alpha=.6, s=18,
                   label=f"{task}   n={len(x)}   PCC={r}")
    if not count:
        ax.text(.5, .5, "No valid predictions", transform=ax.transAxes, ha="center")
    ax.set(xlabel="Reference energy (eV)", ylabel="Predicted energy (eV)", title=title)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=.24)
    ax.legend(frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"{filename}.{ext}", dpi=250)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    groups = {}
    with (directory / "metrics.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            task = row["Task"]
            if task not in ("AIMD_chig", "MD22", "ANI"):
                raise ValueError(f"Unexpected task {task}")
            with (directory / f"{task}_predictions.jsonl").open(encoding="utf-8") as predictions:
                pairs = [(r["reference_eV"], r["prediction_eV"]) for r in map(json.loads, predictions)
                         if r["prediction_eV"] is not None]
            if len(pairs) != int(row["Valid"]):
                raise ValueError(f"{task} counts differ between predictions and metrics")
            groups[task] = pairs
            plot(directory, task, {task: pairs}, f"{task}_PCC")
    plot(directory, "All samples", groups, "all_samples")


if __name__ == "__main__":
    main()
