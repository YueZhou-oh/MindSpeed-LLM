"""Offline correctness checks for the bundled SciOWL one-shot experiment."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import incar_pcl as client


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    tasks, refs = client.dataset()
    task = "incar_generation"
    questions = tasks[task]
    example = (client.ROOT / "example.txt").read_text(encoding="utf-8").strip()
    demo = example.split("Example answer\n\n")[1]
    require(len(questions) == len(refs) == 192, "Expected 192 generation questions")
    require(all(ref["formula"] != "MgO" for ref in refs.values()), "Example overlaps a target")
    require(all(q["messages"][0]["content"].count(example) == 1 for q in questions),
            "Expected one demonstration per system message")
    args = SimpleNamespace(tokens=1024, thinking_mode="auto", timeout=1, retries=0)
    config = client.settings(args, "offline")
    with patch.object(client, "post", return_value={}) as post:
        for row in questions:
            client.fetch(row, task, config, "dummy", args)
            require(post.call_args.args[0] == dict(config, messages=row["messages"]),
                    "Unexpected API request fields")
    with (client.ROOT / "baselines.csv").open(encoding="utf-8", newline="") as src:
        baseline = next(row for row in csv.DictReader(src)
                        if row["workflow"] == "ALL" and row["model"] == "constant_mgo_copy_control")
    with TemporaryDirectory() as tmp:
        for mode in ("reference", "demo"):
            answers = {uid: dict(content=r["reference_incar"] if mode == "reference" else demo,
                                 finish_reason="stop") for uid, r in refs.items()}
            scores = client.score(Path(tmp), mode, task, questions, refs, answers)
            require(scores["graded"] == 192 and scores["missing"] == 0, "Incomplete replay")
            if mode == "reference":
                require(scores["must_match"] == scores["minimum_task_runnable_pct"] == 100,
                        "Reference replay failed")
                require(scores["demo_copy_pct"] == 0, "Unexpected demonstration copy")
            else:
                for key in ("demo_copy_pct", "must_match", "minimum_task_runnable_pct"):
                    require(scores[key] == float(baseline[key]), f"Unexpected {key} for constant control")
            print(f"{mode} replay: {scores['graded']} cases, must_match={scores['must_match']}, "
                  f"demo_copy_pct={scores['demo_copy_pct']}")


if __name__ == "__main__":
    verify()
