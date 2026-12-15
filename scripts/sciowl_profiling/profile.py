#!/usr/bin/env python3
"""SciOWL MCore profiling runner. Run once per node with a common run ID."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RECIPES = json.loads((HERE / "recipes.json").read_text())
STEP = re.compile(r"\biteration\s+(\d+)\s*/.*?elapsed time per iteration\s*\(ms\)\s*:\s*([\d.]+)", re.I)


def summarize(folder, warmup):
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["mode"] != "baseline":
        raise ValueError("use an unprofiled baseline on the node emitting iteration logs")
    if json.loads((folder / "status.json").read_text())["returncode"] != 0:
        raise ValueError("failed job")
    times = {}
    with (folder / "train.log").open(errors="replace") as stream:
        for line in stream:
            m = STEP.search(line)
            if m and int(m[1]) > warmup:
                i, ms = int(m[1]), float(m[2])
                if i in times or not math.isfinite(ms) or ms <= 0:
                    raise ValueError(f"duplicate or invalid timing at iteration {i}")
                times[i] = ms
    if warmup < 0 or not times or set(times) != set(range(warmup + 1, meta["steps"] + 1)):
        raise ValueError("incomplete timing window; check log interval, warmup and train.log")
    values = sorted(times.values())
    rate = meta["gbs"] * meta["seq"] * 1000 / statistics.mean(values)
    return dict(steps=len(values), p50_ms=statistics.median(values),
                p95_ms=values[math.ceil(.95 * len(values)) - 1],
                nominal_tokens_s=rate, nominal_tokens_s_npu=rate / meta["world"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    report = sub.add_parser("analyze")
    report.add_argument("folder", type=Path)
    report.add_argument("--warmup", type=int, default=20)
    run = sub.add_parser("run")
    run.add_argument("model", choices=RECIPES)
    run.add_argument("mode", choices=["baseline", "quick", "comm", "memory"])
    run.add_argument("--repo", required=True, type=Path)
    run.add_argument("--tokenizer", required=True, type=Path)
    run.add_argument("--data", required=True, nargs="+", help="prefix or weight prefix pairs")
    run.add_argument("--checkpoint", type=Path, help="weights-only replay, native checkpoint")
    run.add_argument("--out", type=Path, default=Path("sciowl-runs"))
    run.add_argument("--id", required=True)
    run.add_argument("--seq", type=int, default=4096)
    run.add_argument("--batch-preset", choices=["controlled", "stage1"], default="controlled")
    run.add_argument("--gbs", type=int)
    run.add_argument("--mbs", type=int)
    run.add_argument("--tp", type=int)
    run.add_argument("--ep", type=int)
    run.add_argument("--steps", type=int)
    run.add_argument("--start", type=int, default=5)
    run.add_argument("--end", type=int, default=6)
    run.add_argument("--ranks", type=int, nargs="+")
    run.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.action == "analyze":
        print(json.dumps(summarize(a.folder, a.warmup), indent=2))
        return
    nodes, npu, rank = (int(os.getenv(k, v)) for k, v in
                        [("NNODES", "1"), ("NPUS_PER_NODE", "8"), ("NODE_RANK", "0")])
    world = nodes * npu
    master = os.getenv("MASTER_ADDR", "127.0.0.1" if nodes == 1 else "")
    if not master or not 0 <= rank < nodes or min(nodes, npu) < 1:
        p.error("invalid topology or missing MASTER_ADDR for multi-node run")
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", a.id):
        p.error("invalid run ID")
    dense = a.model == "dense"
    if a.gbs is None:
        a.gbs = (2048 if dense else 1792) if a.batch_preset == "stage1" else 128
    if a.mbs is None:
        a.mbs = 4 if dense and a.batch_preset == "stage1" else 1
    tp = (8 if dense else 1) if a.tp is None else a.tp
    ep = (1 if dense else 16) if a.ep is None else a.ep
    steps = (120 if a.mode == "baseline" else a.end + 2) if a.steps is None else a.steps
    groups = 8 if dense else 4
    if min(tp, ep, a.gbs, a.mbs, a.seq, steps) < 1 or world % tp or groups % tp:
        p.error("invalid dimensions or unsupported TP for this preset")
    if a.gbs % ((world // tp) * a.mbs) or world % ep or 128 % ep or (dense and ep != 1):
        p.error("incompatible global batch or expert layout (PP=CP=ETP=1)")
    ranks = a.ranks if a.ranks is not None else ([-1] if a.mode == "comm" else [0])
    if ranks != [-1] and (len(set(ranks)) != len(ranks) or min(ranks) < 0 or max(ranks) >= world):
        p.error("ranks must be unique global IDs or -1 alone")
    if a.mode != "baseline" and not 1 <= a.start < a.end <= steps:
        p.error("require 1 <= start < end <= steps")
    repo, tok = a.repo.resolve(), a.tokenizer.resolve()
    folder = a.out.resolve() / a.id / f"node-{rank}"
    data = list(a.data)
    if len(data) != 1 and (len(data) % 2 or any(not math.isfinite(float(w)) or float(w) <= 0 for w in data[::2])):
        p.error("supply one prefix or positive weight/prefix pairs")
    indices = [0] if len(data) == 1 else range(1, len(data), 2)
    for i in indices:
        data[i] = str(Path(data[i]).resolve())
    variables = dict(TOKENIZER_PATH=tok, SEQ_LENGTH=a.seq, GBS=a.gbs, MBS=a.mbs,
                     TP=tp, EP=ep, PP=1, CP=1, CP_TYPE="ulysses_cp_algo",
                     MOE_TOKEN_DISPATCHER_TYPE="alltoall", ROUTER_BALANCING_TYPE="aux_loss",
                     TRAIN_ITERS=steps)
    recipe = RECIPES[a.model]
    flags = [str(variables[f[2:-1]]) if f.startswith('${') else f for f in recipe["flags"]]
    cmd = ["torchrun", "--nnodes", str(nodes), "--nproc_per_node", str(npu),
           "--node_rank", str(rank), "--master_addr", master, "--master_port",
           os.getenv("MASTER_PORT", "6008"), "pretrain_gpt.py", *flags,
           "--handler-name", "GeneralPretrainHandler", "--workers", "4", "--data-path", *data,
           "--split", "98,1,1", "--log-interval", "1", "--log-throughput",
           "--eval-iters", "0", "--eval-interval", str(steps+1),
           "--distributed-backend", "nccl", "--transformer-impl", "local"]
    if a.checkpoint:
        cmd += ["--load", str(a.checkpoint.resolve()), "--finetune", "--no-load-optim", "--no-load-rng"]
    if a.mode != "baseline":
        cmd += ["--profile", "--profile-step-start", str(a.start), "--profile-step-end", str(a.end),
                "--profile-ranks", *map(str, ranks), "--profile-level", "level1", "--profile-with-cpu",
                "--profile-export-type", "text", "--profile-save-path", str(folder / "trace")]
        if a.mode == "memory":
            cmd += ["--profile-with-stack", "--profile-with-memory", "--profile-record-shapes"]
    if a.dry_run:
        print(shlex.join(cmd), flush=True)
        return
    # torch imports cProfile, which needs the standard library's profile module.
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != HERE]
    if not (repo / "pretrain_gpt.py").is_file() or not tok.is_dir():
        p.error("missing MCore entry point or tokenizer directory")
    for i in indices:
        if not all(Path(data[i] + ext).is_file() for ext in [".bin", ".idx"]):
            p.error(f"missing indexed dataset {data[i]}")
    if a.checkpoint and not a.checkpoint.is_dir():
        p.error("checkpoint directory missing")
    import torch
    import torch_npu
    if not shutil.which("torchrun") or torch.npu.device_count() < npu:
        p.error("torchrun or requested local NPUs unavailable")
    folder.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git","-C",str(repo),"rev-parse","HEAD"],capture_output=True,text=True)
    meta = dict(model=a.model, mode=a.mode, rank=rank, world=world, tp=tp, ep=ep,
                gbs=a.gbs, mbs=a.mbs, seq=a.seq, steps=steps, host=socket.gethostname(),
                torch=torch.__version__, torch_npu=importlib.metadata.version("torch-npu"),
                git=revision.stdout.strip(), recipe_blob=recipe["blob"], argv=cmd)
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"Launching {a.model} {a.mode} on node {rank}. Log: {folder / 'train.log'}", flush=True)
    print(shlex.join(cmd), flush=True)
    with (folder / "train.log").open("w") as log:
        result = subprocess.run(cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT)
    code = result.returncode
    status = {"torchrun_returncode": code}
    if code:
        print(f"torchrun exited with {code}. See {folder / 'train.log'}", file=sys.stderr)
    elif a.mode != "baseline":
        local_ranks = range(rank * npu, (rank + 1) * npu)
        selected = [r for r in local_ranks if ranks == [-1] or r in ranks]
        trace = folder / "trace"
        exports = sorted({path.parent for path in trace.rglob("*")
                          if path.name in {"trace_view.json", "kernel_details.csv"}
                          and path.is_file() and path.stat().st_size})
        status.update(requested_local_ranks=selected, export_dirs=list(map(str, exports)))
        if not selected:
            print(f"No selected rank on node {rank}. Requested global ranks: {ranks}")
        for directory in exports:
            print(f"Profiler output: {directory}")
        if len(exports) < len(selected):
            print(f"Found {len(exports)} worker exports for {len(selected)} selected ranks. "
                  f"Inspect {folder / 'train.log'} and raw data under {trace}.", file=sys.stderr)
            code = 3
    status["returncode"] = code
    (folder / "status.json").write_text(json.dumps(status, indent=2))
    raise SystemExit(code)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError) as error:
        sys.exit(str(error))
