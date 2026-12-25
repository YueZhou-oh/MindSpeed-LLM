#!/usr/bin/env python3
"""Run PCL Chat Completions and score INCARBench locally, using Python 3.10+."""
import argparse
import csv
import getpass
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from urllib import error, request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scorer"))
import incar_generation_utils as gen
import incar_repair_utils as rep

BASE = "https://llmapi.pcl.ac.cn/v1"
PCL_API_KEY = ""  # Optional private local override. Never commit a real key.
MODELS = ("Qwen4-35B-A3B", "GLM-5.3", "DeepSeek-V4.1-Flash-1017",
          "DeepSeek-V4-Pro", "Kimi-K3.1-Pro")
TASKS = {"incar_generation": 192}
MODES = {
    "default": {},
    "template-false": {"chat_template_kwargs": {"enable_thinking": False}},
    "thinking-false": {"thinking": False},
    "disabled": {"thinking": {"type": "disabled"}},
    "enable-false": {"enable_thinking": False},
}


def js(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def write(path, contents):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(contents, encoding="utf-8")
    tmp.replace(path)


def csvfile(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    write(path, stream.getvalue())


def readrows(path):
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON in {path} line {i}") from exc


def dataset():
    d = ROOT / "data"
    refs = {}
    for ref in readrows(d / "references.jsonl"):
        uid = ref["id"]
        if uid in refs or ref["metadata"]["case_id"] != uid:
            raise ValueError(f"Invalid or duplicate reference {uid}")
        refs[uid] = ref
    tasks = {}
    for t, n in TASKS.items():
        rows = list(readrows(d / (t + ".jsonl")))
        if len(rows) != n or len({q["id"] for q in rows}) != n:
            raise ValueError(f"Expected {n} unique {t} requests")
        for q in rows:
            r = refs[q["id"]]
            digest = hashlib.sha256(json.dumps(q["messages"], sort_keys=True).encode())
            if (digest.hexdigest() != q["prompt_sha256"] or r["task"] != t
                    or [m["role"] for m in q["messages"]] != ["system", "user"]):
                raise ValueError("Mismatched prompt " + q["id"])
            for obj in [r["metadata"], r["scoring"], r["reference_incar"],
                        r["error_manifest"] if t == "incar_repair" else r["raw_seed"]]:
                if isinstance(obj, dict):
                    obj = dict(obj)
                    obj.pop("generated_at_utc", None)
                    obj = json.dumps(obj, sort_keys=True)
                digest.update(obj.encode())
            if not digest.hexdigest() == r["fingerprint"] == q["fingerprint"]:
                raise ValueError("Mismatched reference " + q["id"])
            if t == "incar_repair" and r["draft_incar"].strip() not in q["messages"][1]["content"]:
                raise ValueError("Mismatched draft " + q["id"])
        tasks[t] = rows
    if len(refs) != sum(TASKS.values()):
        raise ValueError("Unexpected references")
    prompt = (ROOT/"system_prompt.txt").read_text(encoding="utf-8").rstrip()
    if any(row["messages"][0]["content"]!=prompt for row in tasks["incar_generation"]):
        raise ValueError("One-shot prompt and actual requests do not match.")
    return tasks, refs


class CaseFile:
    """Expose the bundled records to the unmodified upstream file readers in memory."""
    def __init__(self, files, name=""):
        self.files, self.name = files, name

    def __truediv__(self, part):
        return CaseFile(self.files, (self.name + "/" + part).lstrip("/"))

    def __str__(self):
        return self.name

    def exists(self):
        return self.name in self.files

    def read_text(self, encoding="utf-8"):
        return self.files[self.name]

    def open(self, mode="r", encoding="utf-8"):
        return io.StringIO(self.read_text())


def grade(ref, answer, model):
    repair = ref["task"] == "incar_repair"
    files = {"metadata.json": js(ref["metadata"]), "scoring.json": js(ref["scoring"]),
             "inputs/INCAR_reference": ref["reference_incar"]}
    if repair:
        files["inputs/error_manifest.json"] = js(ref["error_manifest"])
        files["inputs/INCAR_bad"] = ref["draft_incar"]
    else:
        files["inputs/INCAR_mp_raw.json"] = js(ref["raw_seed"])
    case = CaseFile(files)
    candidate = case / (ref["id"] + ("/INCAR_fixed" if repair else "/INCAR_final"))
    if answer is None:
        fn = rep.missing_repair_grade if repair else gen.missing_generation_grade
    else:
        fn = rep.score_repaired_incar if repair else gen.score_generated_incar
        files[str(candidate)] = gen.extract_incar_from_response(answer["content"])
    return fn(case_dir=case, candidate_path=candidate, model_name=model)


def score(folder, model, t, rows, refs, answers):
    ordered = [r["id"] for r in rows]
    if t == "incar_generation":
        ordered.sort()
    grades = [grade(refs[uid], answers.get(uid), model) for uid in ordered]
    summarize = rep.summarize_repair_grades if t == "incar_repair" else gen.summarize_generation_grades
    summary = summarize(benchmark_root=Path("data"), model_name=model, grades=grades)
    write(folder / f"{t}_summary.json", js(summary) + "\n")
    write(folder / f"{t}_grades.jsonl", "".join(js(g) + "\n" for g in grades))
    got = [answers[k] for k in ordered if k in answers]
    rate = lambda n: round(100 * n / len(got), 4) if got else None
    demo = (ROOT/"system_prompt.txt").read_text(encoding="utf-8").split("Example answer\n\n")[1].split("\n\nEnd of example")[0]
    demo_params = gen.parse_incar_text(demo)
    per_case = []
    normalize = lambda text: " " + " ".join(re.sub(r"(?m)^[ \t]*#[ \t]*", "", text).split()) + " "
    for q in rows:
        uid = q["id"]
        if uid not in answers:
            continue
        text = answers[uid]["content"]
        params = gen.parse_incar_text(gen.extract_incar_from_response(text))
        rules = refs[uid]["scoring"]
        required = set(rules["semantic_must_match_keys"] + rules["policy_match_keys"])
        poscar = q["messages"][1]["content"].split("POSCAR:\n\n",1)[1].split("\n\nWrite the INCAR now.")[0]
        lattice = "\n".join(poscar.splitlines()[2:5])
        per_case.append(dict(id=uid, workflow=refs[uid]["task_type"], finish=answers[uid]["finish_reason"],
                             demo_copy=int(params==demo_params),
                             lattice_copy=int(normalize(lattice) in normalize(text)),
                             poscar_copy=int(normalize(poscar) in normalize(text)),
                             required_tag_present=int(bool(required.intersection(params))),
                             observed_tags=" ".join(sorted(required.intersection(params)))))
    if per_case:
        csvfile(folder/"copy_audit.csv",per_case)
    diagnostics = {key+"_pct":rate(sum(r[key] for r in per_case))
                   for key in ("demo_copy","lattice_copy","poscar_copy","required_tag_present")}
    return dict(model=model, task=t, experiment="one_shot_mgo", expected=len(rows), answered=len(got),
                **diagnostics,
                graded=summary["graded_cases"], missing=summary["missing_cases"],
                empty=sum(not x["content"].strip() for x in got),
                length=sum(x["finish_reason"] == "length" for x in got),
                minimum_task_runnable_pct=rate(sum(g.get("minimum_task_runnable") is True for g in grades)),
                **summary["average_scores"])


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def api_key():
    key = (PCL_API_KEY or os.environ.get("PCL_API_KEY", "")).strip()
    if not key and sys.stdin.isatty():
        key = getpass.getpass("PCL API key (hidden)> ").strip()
    if not key:
        raise SystemExit("Set PCL_API_KEY locally or use the interactive prompt.")
    return key


def post(payload, key, timeout, retries):
    req = request.Request(BASE.rstrip("/") + "/chat/completions", data=js(payload).encode(),
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    for i in range(retries + 1):
        delay = 0
        try:
            with request.build_opener(NoRedirect).open(req, timeout=timeout) as response:
                obj = json.load(response)
            choice = obj["choices"][0]
            msg = choice["message"]
            content = msg.get("content")
            if isinstance(content, list):
                content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
            if content is not None and not isinstance(content, str):
                raise TypeError()
            return dict(raw_output=content, content=content or "", finish_reason=choice.get("finish_reason"),
                        usage=obj.get("usage"), response_model=obj.get("model"), response_id=obj.get("id"),
                        thinking_field_present=bool(msg.get("reasoning_content") or msg.get("reasoning")),
                        attempts=i+1)
        except error.HTTPError as exc:
            reason = f"HTTP {exc.code}"
            retry = exc.code in {408,429,500,502,503,504}
            after = exc.headers.get("Retry-After", "")
            if after.isdigit():
                delay = int(after)
            exc.close()
        except (OSError, http.client.HTTPException) as exc:
            reason, retry = type(exc).__name__, True
        except (KeyError, TypeError, ValueError, IndexError):
            reason, retry = "Unexpected Chat Completions response", False
        if not retry or i == retries:
            return dict(error=reason, attempts=i+1)
        time.sleep(max(delay, min(60, 2**i + random.random())))


def settings(a, model):
    mode = a.thinking_mode
    if mode == "auto":
        if model.startswith(("Qwen", "GLM")):
            mode = "template-false"
        elif model.startswith(("DeepSeek", "Kimi")):
            mode = "thinking-false"
        else:
            mode = "default"
    return dict(model=model, temperature=0, max_tokens=a.tokens, stream=False, **MODES[mode])


def fetch(q, task, config, key, a):
    start = time.monotonic()
    # Only messages and generation options go on the wire. Never include the case ID.
    result = post(dict(config, messages=q["messages"]), key, a.timeout, a.retries)
    return dict(id=q["id"], task=task, model=config["model"], fingerprint=q["fingerprint"],
                elapsed_s=round(time.monotonic()-start, 3), **result)


def usable(ans):
    return bool(ans and ans.get("finish_reason") == "stop" and ans["content"].strip())


def cached(path, model, t, rows):
    data = {}
    lookup = {r["id"]: r["fingerprint"] for r in rows}
    if path.exists():
        for ans in readrows(path):
            uid = ans["id"]
            if (ans["model"] != model or ans["task"] != t or uid in data
                    or lookup.get(uid) != ans["fingerprint"]):
                raise ValueError(f"Wrong or duplicate cached response {uid}")
            data[uid] = ans
    return data


def run_task(a, folder, t, rows, answers, config, key):
    path = folder / (t + "_raw.jsonl")
    pending = [q for q in rows if q["id"] not in answers or
               (a.retry_invalid and not usable(answers[q["id"]]))]
    if not pending:
        return True
    print(f"{t}  {len(pending)} pending of {len(rows)}", flush=True)
    done = 0
    def save(ans):
        nonlocal done
        done += 1
        uid = ans["id"]
        old = answers.get(uid)
        with (folder / (t + "_attempts.jsonl")).open("a", encoding="utf-8") as stream:
            stream.write(js(ans) + "\n")
        if "error" in ans:
            status = ans["error"]
        else:
            status = f"{ans['finish_reason']} chars={len(ans['content'])}"
            if old is None or usable(ans) or not old["content"].strip():
                answers[uid] = ans
                if old is None:
                    with path.open("a", encoding="utf-8") as stream:
                        stream.write(js(ans) + "\n")
                else:
                    write(path, "".join(js(x)+"\n" for x in answers.values()))
        print(f"{done}/{len(pending)} {uid} {status}", flush=True)
        return usable(ans)
    iterator = iter(pending)
    if not a.no_preflight:
        if not save(fetch(next(iterator), t, config, key, a)):
            print("Preflight stopped this task. Check the key, model, thinking mode and token budget.")
            return False
    failures = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs = set()
        while True:
            while len(jobs) < a.workers and failures < 4:
                q = next(iterator, None)
                if q is None:
                    break
                jobs.add(pool.submit(fetch, q, t, config, key, a))
            if not jobs:
                break
            finished, jobs = wait(jobs, return_when=FIRST_COMPLETED)
            for job in finished:
                ans = job.result()
                save(ans)
                if failures < 4:
                    failures = failures + 1 if "error" in ans else 0
    return failures < 4 and all(q["id"] in answers for q in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run","score","check"])
    models = p.add_mutually_exclusive_group()
    models.add_argument("--model", nargs="+", help="Exact PCL model IDs")
    models.add_argument("--all-models", action="store_true")
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    p.add_argument("--out", type=Path, default=ROOT/"runs_pcl")
    p.add_argument("--limit", type=int, default=0, help="First N per task, 0 means all")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--thinking-mode", choices=["auto",*MODES], default="auto")
    p.add_argument("--no-preflight", action="store_true")
    p.add_argument("--retry-invalid", action="store_true")
    a=p.parse_args()
    if min(a.tokens,a.workers,a.timeout)<=0 or min(a.limit,a.retries)<0:
        p.error("Invalid limits, workers, timeout, retries or token budget")
    tasks,refs=dataset()
    print("Verified all 192 one-shot generation cases.", flush=True)
    if a.action=="check":
        return
    names = MODELS if a.all_models else a.model
    if not names:
        p.error("Use --model MODEL or --all-models")
    key = api_key() if a.action=="run" else None
    reports=[]
    ok=True
    for model in dict.fromkeys(names):
        folder=a.out / re.sub(r"[^a-zA-Z0-9_.-]", "_", model)
        if folder.name in ("", ".", "..") or model in ("", ".", ".."):
            p.error("Invalid model name")
        config=settings(a,model)
        meta=folder/"request_settings.json"
        if a.action=="run":
            folder.mkdir(parents=True,exist_ok=True)
            want={"base": BASE, "payload":config}
            if meta.exists() and json.loads(meta.read_text())!=want:
                p.error(f"Settings changed for {model}. Choose a fresh --out directory.")
            write(meta,js(want)+"\n")
            print(BASE+"/chat/completions",js(config),flush=True)
        elif not meta.exists():
            p.error(f"Missing run {folder}")
        results=[]
        stopped=False
        for t in dict.fromkeys(a.tasks):
            raw = folder / (t+"_raw.jsonl")
            answers=cached(raw,model,t,tasks[t])
            rows=tasks[t][:a.limit or None]
            if a.action=="run" and not stopped:
                stopped=not run_task(a,folder,t,rows,answers,config,key)
            row=score(folder,model,t,rows,refs,answers)
            results.append(row)
            print(js(row),flush=True)
            if row["missing"] or stopped:
                ok=False
        csvfile(folder/"metrics.csv",results)
        reports.extend(results)
        csvfile(a.out/"comparison.csv",reports)
    print("Summary",a.out/"comparison.csv")
    if not ok:
        sys.exit("Incomplete run. Check missing, empty and length counts before comparing models.")


if __name__=="__main__":
    main()
