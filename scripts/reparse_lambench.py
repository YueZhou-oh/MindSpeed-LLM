"""Re-score saved LAMBench responses on CPU. Requires only Python and NumPy."""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

# Import the pure helper without initializing MindSpeed, Megatron or torch.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       "mindspeed_llm/tasks/evaluation/eval_utils"))
from lambench_energy import parse_prediction, summarize


def extract(text, finish, recover=False):
    if finish == "length":
        # An unfinished scalar can be the prefix of a very different value.
        value, method = parse_prediction(text, True)
        if recover and method == "strict":
            return value, "recovered_length_json"
        return None, "finish_length"
    if finish != "stop":
        return None, "unknown_finish"
    value, method = parse_prediction(text, True)
    if value is not None:
        return value, method
    # Accept a repeated answer only when every nonblank line is a complete,
    # identical numeric JSON answer. Never pick the last number from prose.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1:
        parsed = [parse_prediction(line, True) for line in lines]
        if all(kind == "strict" for _, kind in parsed):
            if len(set(parsed)) == 1:
                return parsed[0][0], "repeated_json"
            return None, "ambiguous"
    # Allow emphasis around the key and the number in Markdown answers.
    if "**" in text:
        clean = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)
        value, kind = parse_prediction(clean, True)
        if value is not None:
            return value, "markdown_" + kind
    return None, method


def score(path, out, recover):
    task = path.name.removesuffix("_raw.jsonl")
    records, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            row = json.loads(line)
            if (row["dataset"] != task or row["id"] in seen
                    or not math.isfinite(row["reference_eV"])):
                raise ValueError(f"{path}:{n} invalid task, duplicate ID or invalid reference")
            seen.add(row["id"])
            value, status = extract(row["content"], row["finish_reason"], recover)
            record = {key: row[key] for key in ("id", "frame", "dataset", "prompt", "natoms",
                                                "reference_eV", "finish_reason")}
            records.append(dict(record, prediction_eV=value, status=status, raw_line=n))
    if not records:
        raise ValueError(f"Empty archive: {path}")
    with (out / f"{task}_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    print(task, dict(Counter(r["status"] for r in records)))
    metrics = summarize(task, records)
    metrics["Recovered length"] = sum(r["status"] == "recovered_length_json" for r in records)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--recover-complete-json", action="store_true",
                        help="Accept a complete single numeric energy_eV JSON object without EOS")
    args = parser.parse_args()
    files = sorted(args.directory.glob("*_raw.jsonl"))
    if not files:
        parser.error("No *_raw.jsonl files. Old prediction files lack generated text.")
    out = args.directory / ("reparsed_recovered" if args.recover_complete_json else "reparsed")
    out.mkdir(exist_ok=True)
    metrics = [score(path, out, args.recover_complete_json) for path in files]
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    print(out / "metrics.csv")


if __name__ == "__main__":
    main()
