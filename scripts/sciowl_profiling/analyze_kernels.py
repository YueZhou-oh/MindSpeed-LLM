"""Summarize Ascend text-export kernel_details.csv independently for each worker."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import sys


def operators(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Name", "Duration(us)"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected {sorted(required)}, found {reader.fieldnames}")
        totals = defaultdict(float)
        counts = defaultdict(int)
        for line, row in enumerate(reader, start=2):
            try:
                duration = float(row["Duration(us)"])
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError
            except (ValueError, TypeError):
                raise ValueError(f"{path}:{line}: invalid kernel duration") from None
            key = (row["Name"], row.get("Type", ""), row.get("Accelerator Core", ""))
            totals[key] += duration
            counts[key] += 1
    total = sum(totals.values())
    if not total:
        raise ValueError(f"{path}: empty or zero-duration capture")
    for key in sorted(totals, key=totals.get, reverse=True):
        yield (*key, counts[key], round(totals[key], 3), round(100 * totals[key] / total, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    paths = sorted(args.run.rglob("kernel_details.csv"))
    if not paths:
        parser.error("no kernel_details.csv; export text data for the requested ranks")
    writer = csv.writer(sys.stdout)
    writer.writerow(["export", "name", "type", "core", "calls", "sum_us", "pct_kernel_time"])
    for path in paths:
        for row in operators(path):
            writer.writerow([str(path.relative_to(args.run)), *row])


if __name__ == "__main__":
    main()
