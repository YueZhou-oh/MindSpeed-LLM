"""Prepare blind prompts and replay SciOWL responses using the official INCARBench code."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

TASKS = {"incar_generation": 192, "incar_repair": 576}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(upstream, data):
    """Resume the official builders. Only fetching missing generation inputs needs an MP key."""
    import build_incar_generation_benchmark as gen
    import build_incar_repair_benchmark as repair
    import incar_repair_utils as utils

    csv_path = upstream / "problems/problem_set_v1.0.csv"
    rows = gen.load_problem_csv(csv_path)
    keep = gen.mentioned_scoring_keys_union(rows)
    generation = data / "incar_generation_benchmark"
    repairs = data / "incar_repair_benchmark"
    generation.mkdir(parents=True, exist_ok=True)
    repairs.mkdir(parents=True, exist_ok=True)
    index = []
    for i, row in enumerate(rows, 1):
        uid = row["case_id"]
        folder = generation / "cases" / uid
        if not gen.case_is_complete(folder):
            key = os.environ.get("MP_API_KEY")
            if not key:
                raise SystemExit(f"Missing {uid}. Set MP_API_KEY for the Materials Project build.")
            print(f"Building {i}/{len(rows)} {uid}", flush=True)
            gen.build_case(row=row, csv_path=csv_path, api_key=key, output_root=generation,
                           global_keep_keys=keep)
        source = utils.load_source_case(folder)
        for variant, params, manifest in utils.build_repair_variants(
                metadata=source["metadata"], reference_params=source["reference_params"]):
            _, metadata = repair.write_repair_case(
                source_case_id=uid, source_case=source, variant_type=variant,
                bad_params=params, error_manifest=manifest, output_root=repairs)
            index.append(metadata)
    dump(generation / "metadata_index.json", gen.build_index(rows))
    dump(repairs / "metadata_index.json", utils.build_repair_index(index))


def requests_for(upstream, data, task):
    """Use the published IDs and prompt builders. Never feed grading metadata to the model."""
    import incar_generation_utils as gen
    import incar_repair_utils as repair

    name = task + "_benchmark"
    entries = load(upstream / name / "metadata_index.json")["cases"]
    if len(entries) != TASKS[task] or len({r["case_id"] for r in entries}) != len(entries):
        raise ValueError(f"Unexpected index for {task}. Check the upstream revision.")
    is_repair = task == "incar_repair"
    prompt = repair.repair_prompt_messages_for_case if is_repair else gen.prompt_messages_for_case
    for entry in entries:
        uid = entry["case_id"]
        case = data / name / "cases" / uid
        if not (case / "metadata.json").is_file():
            raise FileNotFoundError(f"Missing released case {case}. Check build and upstream revision.")
        metadata = load(case / "metadata.json")
        if metadata["case_id"] != uid or metadata["task_type"] != entry["task_type"]:
            raise ValueError(f"Metadata mismatch for {uid}")
        messages = prompt(case)
        # Bind archived outputs to both the prompt and the precise grading inputs.
        digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode())
        prompt_sha256 = digest.hexdigest()
        files = ["metadata.json", "scoring.json", "inputs/INCAR_reference"]
        if is_repair:
            files.append("inputs/error_manifest.json")
        if (case / "inputs/INCAR_mp_raw.json").exists():
            files.append("inputs/INCAR_mp_raw.json")
        for file in files:
            if file.endswith(".json"):
                obj = load(case / file)
                obj.pop("generated_at_utc", None)
                digest.update(json.dumps(obj, sort_keys=True).encode())
            else:
                digest.update((case / file).read_bytes())
        yield dict(id=uid, fingerprint=digest.hexdigest(), prompt_sha256=prompt_sha256, messages=messages)


def prepare(upstream, data):
    for task in TASKS:
        requests = list(requests_for(upstream, data, task))
        out = data / f"{task}.jsonl"
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests),
                       encoding="utf-8")
        print(f"{len(requests)} prompts in {out}")


def score_task(upstream, data, out, task, model, limit):
    import incar_generation_utils as gen
    import incar_repair_utils as rep

    root = data / (task + "_benchmark")
    repair = task == "incar_repair"
    score = rep.score_repaired_incar if repair else gen.score_generated_incar
    missing = rep.missing_repair_grade if repair else gen.missing_generation_grade
    summarize = rep.summarize_repair_grades if repair else gen.summarize_generation_grades
    expected = list(requests_for(upstream, data, task))[:limit]
    by_id = {item["id"]: item["fingerprint"] for item in expected}
    answers = {}
    with (out / f"{task}_raw.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            uid = row["id"]
            if (row["task"] != task or uid in answers or uid not in by_id
                    or by_id[uid] != row["fingerprint"]):
                raise ValueError(f"Unexpected, changed or duplicate response {uid}")
            answers[uid] = row

    grades = []
    # The official batch scorers use directory order for generation and index order for repair.
    order = [p.name for p in rep.repair_case_dirs(root, list(by_id))] if repair else sorted(by_id)
    if sorted(order) != sorted(by_id):
        raise ValueError(f"Case index mismatch in {root}")
    for uid in order:
        folder = out / task / uid
        folder.mkdir(parents=True, exist_ok=True)
        candidate = folder / ("INCAR_fixed" if repair else "INCAR_final")
        row = answers.get(uid)
        kwargs = dict(case_dir=root / "cases" / uid, model_name=model, candidate_path=candidate)
        if row is None:
            candidate.unlink(missing_ok=True)
            grade = missing(**kwargs)
        else:
            # Match the upstream runner, including grading empty and length-limited returns.
            candidate.write_text(gen.extract_incar_from_response(row["content"]), encoding="utf-8")
            grade = score(**kwargs)
        dump(folder / "grade.json", grade)
        grades.append(grade)
    summary = summarize(benchmark_root=root, model_name=model, grades=grades)
    dump(out / f"{task}_summary.json", summary)
    return dict(task=task, model=model, expected=len(expected), answered=len(answers),
                graded=summary["graded_cases"], missing=summary["missing_cases"],
                empty=sum(not a["content"].strip() for a in answers.values()),
                length=sum(a["finish_reason"] == "length" for a in answers.values()),
                minimum_task_runnable_pct=round(100 * sum(g.get("minimum_task_runnable") is True
                                                         for g in grades) / len(answers), 4)
                if answers else None, **summary["average_scores"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "prepare", "score"])
    parser.add_argument("--upstream", type=Path, required=True, help="Trusted INCARBench checkout")
    parser.add_argument("--data", type=Path, default=Path("evaluate_data/INCARBench"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS))
    parser.add_argument("--model", default="SciOWL")
    parser.add_argument("--limit", type=int, help="First N cases per task for a pilot run")
    args = parser.parse_args()
    upstream, data = args.upstream.resolve(), args.data.resolve()
    if not (upstream / "scripts/incar_generation_utils.py").is_file():
        parser.error("Provide a trusted INCARBench checkout with --upstream")
    sys.path.insert(0, str(upstream / "scripts"))
    if args.action == "build":
        build(upstream, data)
    if args.action in ("build", "prepare"):
        prepare(upstream, data)
        return
    if not args.out or (args.limit is not None and args.limit <= 0):
        parser.error("score requires --out and a positive --limit if provided")
    tasks = args.tasks or [t for t in TASKS if (args.out / f"{t}_raw.jsonl").is_file()]
    if not tasks:
        parser.error("No INCARBench response archives under --out")
    rows = [score_task(upstream, data, args.out, t, args.model, args.limit) for t in tasks]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (args.out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
