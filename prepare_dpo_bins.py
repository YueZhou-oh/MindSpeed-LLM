#!/usr/bin/env python3
"""Build separate MindSpeed-LLM/Qwen3 pairwise datasets from six local downloads."""
import argparse
import gzip
import json
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCES = {
    "dolci": "Dolci-Instruct-DPO/data/train-*-of-*.parquet",
    "helpsteer3": "HelpSteer3/preference/train.jsonl.gz",
    "tulu": "llama-3.1-tulu-3-8b-preference-mixture/data/train-*-of-*.parquet",
    "openr1": "OpenR1-Math-220k-paired/train.parquet",
    "orca": "Intel-orca_dpo_pairs/*.jsonl",
    "ultrafeedback": "ultrafeedback_binarized/train_prefs-*-of-*.parquet",
}

EVAL = {
    "helpsteer3": ("validation", "HelpSteer3/preference/validation.jsonl.gz"),
    "ultrafeedback": ("test", "ultrafeedback_binarized/test_prefs-*-of-*.parquet"),
}


class SkipPair(ValueError):
    """Recognized record with no usable final-turn preference."""


def records(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            yield from batch.to_pylist()
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError as exc:
                        raise ValueError(f"{path}:{number}: invalid JSON") from exc


def message(role, content):
    if content is None or (isinstance(content, str) and not content.strip()):
        raise SkipPair("empty message")
    if not isinstance(content, str):
        raise TypeError("Expected text message content")
    return {"from": role, "value": content}


def chat(messages):
    roles = {"user": "human", "assistant": "gpt", "system": "system"}
    converted = []
    for msg in messages:
        role = msg["role"]
        if role not in roles or msg.get("tool_calls") or msg.get("function_call"):
            raise SkipPair("unsupported role or tool call")
        converted.append(message(roles[role], msg["content"]))
    return converted


def normalize(name, row):
    if name == "helpsteer3":
        score = row["overall_preference"]
        if type(score) is not int or not -3 <= score <= 3:
            raise ValueError(f"Unexpected overall_preference {score!r}")
        if score == 0:
            raise SkipPair("tie")
        a, b = row["response1"], row["response2"]
        if score > 0:
            a, b = b, a
        context = chat(row["context"])
    elif name in ("orca", "openr1"):
        key = "question" if name == "orca" else "prompt"
        context = []
        if row.get("system"):
            context.append(message("system", row["system"]))
        context.append(message("human", row[key]))
        a, b = row["chosen"], row["rejected"]
    else:
        left, right = chat(row["chosen"]), chat(row["rejected"])
        if not left or not right or left[-1]["from"] != "gpt" or right[-1]["from"] != "gpt":
            raise SkipPair("missing final assistant")
        if left[:-1] != right[:-1]:
            raise SkipPair("different conversation prefixes")
        context = left[:-1]
        a, b = left[-1]["value"], right[-1]["value"]

    turns = context[1:] if context and context[0]["from"] == "system" else context
    if len(turns) % 2 != 1 or any(
        m["from"] != ("human", "gpt")[i % 2] for i, m in enumerate(turns)
    ):
        raise SkipPair("invalid prompt turn order")
    chosen, rejected = message("gpt", a), message("gpt", b)
    if a.strip() == b.strip():
        raise SkipPair("identical answers")
    return {"conversations": context, "chosen": chosen, "rejected": rejected}


def source_files(root, pattern):
    files = sorted(root.glob(pattern))
    if not files:
        raise FileNotFoundError(root / pattern)
    if "-of-" in pattern:
        total = int(files[0].stem.split("-of-")[-1])
        base = files[0].name.rsplit("-", 3)[0]
        expected = [f"{base}-{i:05d}-of-{total:05d}.parquet" for i in range(total)]
        if [p.name for p in files] != expected:
            raise ValueError(f"Incomplete or mixed shard set for {pattern}")
    return files


def write_pairs(name, files, output):
    counts = Counter()
    with output.open("w", encoding="utf-8") as out:
        for path in files:
            for i, row in enumerate(records(path), 1):
                try:
                    pair = normalize(name, row)
                except SkipPair as exc:
                    counts[str(exc)] += 1
                    continue
                except (TypeError, KeyError, ValueError) as exc:
                    raise ValueError(f"{path} row {i}: {exc}") from exc
                out.write(json.dumps(pair, ensure_ascii=False) + "\n")
                counts["accepted"] += 1
    print(f"{name}: {dict(counts)}", flush=True)
    if not counts["accepted"]:
        raise ValueError("No usable pairs")
    return counts["accepted"]


def verify(prefix):
    counts = []
    for side in ("chosen", "rejected"):
        sizes = []
        for field in ("input_ids", "labels"):
            stem = prefix.parent / f"{prefix.name}_packed_{side}_{field}_document"
            sizes.append(stem.with_suffix(".bin").stat().st_size)
            with stem.with_suffix(".idx").open("rb") as idx:
                if idx.read(9) != b"MMIDIDX\x00\x00" or struct.unpack("<Q", idx.read(8))[0] != 1:
                    raise ValueError(f"Unexpected index format: {stem}")
                idx.read(1)  # dtype code
                counts.append(struct.unpack("<Q", idx.read(8))[0])
        if sizes[0] == 0 or sizes[0] != sizes[1]:
            raise ValueError(f"{side}: empty or mismatched token/label streams")
    if not counts[0] or len(set(counts)) != 1:
        raise ValueError(f"Empty or inconsistent pair counts: {counts}")
    return counts[0]


def build(args, name, split, pattern):
    target = args.output_root / name / split
    if target.exists():
        raise FileExistsError(f"{target} exists. Select a new output root or another dataset.")
    files = source_files(args.data_root, pattern)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        result = work / "bins"
        result.mkdir()
        prefix = result / name
        # This fork gates its pretraining-only meta.language filter on 'cc_' in args.input.
        # Pairwise alignment removes meta, so run the existing exemption for these rows.
        pairs = work / "cc_dpo_pairs.jsonl"
        accepted = write_pairs(name, files, pairs)
        cmd = [sys.executable, "preprocess_data.py", "--input", str(pairs),
               "--tokenizer-name-or-path", str(args.tokenizer), "--output-prefix", str(prefix),
               "--handler-name", "SharegptStylePairwiseHandler", "--tokenizer-type",
               "PretrainedFromHF", "--prompt-type", "qwen3", "--workers", str(args.workers),
               "--log-interval", "1000", "--cache-dir", "/ai4s-a800/cache"]
        if args.seq_length is not None:
            cmd.extend(["--seq-length", str(args.seq_length)])
        subprocess.run(cmd, cwd=args.repo, check=True)
        kept = verify(prefix)
        if kept > accepted or (args.seq_length is None and kept != accepted):
            raise ValueError(f"Unexpected number of indexed pairs: {kept} of {accepted}")
        result.rename(target)
    print(f"{name}/{split}: {kept}/{accepted} normalized pairs indexed in {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="MindSpeed-LLM checkout")
    parser.add_argument("--data-root", type=Path, default=Path('/ai4s-a800/zhouy/dpo-data/'))
    parser.add_argument("--output-root", type=Path, default=Path('/ai4s-a800/zhouy/dpo-data/bin_4K'))
    parser.add_argument("--tokenizer", type=Path, default=Path('/ai4s-a800/zhouy/ckpts/Qwen3-30B-A3B'), help="Local Qwen3 tokenizer directory")
    parser.add_argument("--datasets", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seq-length", type=int, default=4096, help="Drop pair if either formatted side reaches this length")
    parser.add_argument("--include-eval", action="store_true", help="Also write the two official held-out splits")
    args = parser.parse_args()
    for key in ("repo", "data_root", "output_root", "tokenizer"):
        setattr(args, key, getattr(args, key).resolve())
    if not (args.repo / "preprocess_data.py").is_file() or not args.tokenizer.is_dir():
        parser.error("Check --repo and --tokenizer paths")
    if args.workers < 1 or (args.seq_length is not None and args.seq_length < 2):
        parser.error("workers must be positive and seq-length must be at least 2")
    for name in args.datasets:
        build(args, name, "train", SOURCES[name])
        if args.include_eval and name in EVAL:
            build(args, name, *EVAL[name])


if __name__ == "__main__":
    main()
