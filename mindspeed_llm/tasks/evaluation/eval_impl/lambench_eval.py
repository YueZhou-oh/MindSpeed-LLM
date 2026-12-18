"""Greedy single-point energy evaluation for paired LAMBench energy_v1 JSONL files."""
import csv
import json
import logging
import math
from contextlib import nullcontext
from pathlib import Path
import os

from mindspeed_llm.tasks.evaluation.eval_utils.lambench_energy import parse_prediction, summarize

logger = logging.getLogger(__name__)
TASKS = {"aimd_chig": "AIMD_chig", "md22": "MD22", "ani": "ANI"}
# Same additional system instruction as lambench_llm_json.py request_body().
OUTPUT_INSTRUCTION = (
    'Answer directly with exactly one JSON object containing only '
    'the numeric key "energy_eV". No explanation, steps, analysis, '
    'thinking tags, or code fences.'
)


def task_paths(tasks, paths):
    """Accept a split data root, a build directory, or one directory per task."""
    selected = [TASKS.get(name.lower()) for name in tasks]
    if not any(selected):
        return []
    if None in selected or len(set(selected)) != len(selected):
        raise ValueError("Select distinct LAMBench tasks in a separate evaluation run")
    if len(paths) not in (1, len(tasks)):
        raise ValueError("Supply one LAMBench directory or one directory per task")
    if len(paths) == 1:
        paths = paths * len(tasks)
    pairs = []
    for task, path in zip(selected, paths):
        root = Path(path)
        directory = root / task if (root / task).is_dir() else root
        pairs.append((task, directory))
    return pairs


def _rows(path, task):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                dataset = row["dataset"]
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{path}:{number}: invalid JSONL row") from error
            if dataset == task:
                yield row


def load_task(directory, task, limit=None):
    """Join by frame, allowing multiple distinct prompt IDs for one reference."""
    if limit is not None and limit <= 0:
        raise ValueError("--max-eval-samples must be positive")
    references = {}
    for row in _rows(directory / "references.jsonl", task):
        key, energy = row["frame"], row["energy_eV"]
        if key in references:
            raise ValueError(f"Duplicate reference for {key}")
        if type(energy) not in (float, int) or not math.isfinite(energy):
            raise ValueError(f"Invalid energy for {key}")
        references[key] = float(energy)

    ids = set()
    examples = []
    for request in _rows(directory / "requests.jsonl", task):
        key, uid = request["frame"], request["id"]
        if request.get("task") != "energy_v1" or uid in ids:
            raise ValueError(f"Invalid or duplicate energy_v1 request {uid}")
        ids.add(uid)
        if key not in references:
            raise ValueError(f"Missing reference for {key}")
        messages = request["messages"]
        if ([m["role"] for m in messages] != ["system", "user"]
                or any(not isinstance(m["content"], str) or not m["content"] for m in messages)):
            raise ValueError(f"Expected system and user messages for {uid}")
        examples.append((request, references[key]))
        if limit is not None and len(examples) == limit:
            break
    if not examples:
        raise ValueError(f"No {task} requests in {directory}")
    return examples


def encode_request(request, tokenizer, args):
    """Encode only the original messages and answer instructions. No gold energy."""
    messages = [dict(m) for m in request["messages"]]

    precision = int(os.getenv("XYZ_PRECISION", "3"))

    if precision < 8:
        content = messages[1]["content"]
        header, xyz = content.split("\nXYZ\n", 1)
        lines = xyz.splitlines()

        natoms = int(lines[0])

        for i in range(2, 2 + natoms):
            atom, x, y, z = lines[i].split()

            lines[i] = (
                f"{atom} "
                f"{float(x):.{precision}f} "
                f"{float(y):.{precision}f} "
                f"{float(z):.{precision}f}"
            )

        messages[1]["content"] = (
            header + "\nXYZ\n" + "\n".join(lines)
        )

    messages[0]["content"] += "\n" + OUTPUT_INSTRUCTION
    if not args.no_chat_template and getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    else:
        text = "\n\n".join(m["content"] for m in messages) + "\n\nAnswer:\n"
    ids = tokenizer.encode(text, add_special_tokens=False)
    required = len(ids) + args.max_new_tokens
    capacity = min(args.seq_length, args.max_position_embeddings)
    if required > capacity:
        raise ValueError(
            f"{request['id']} needs {required} tokens including generation, limit {capacity}. "
            "Increase --seq-length and check --max-position-embeddings. Coordinates cannot be truncated."
        )
    return ids


def decode_batch(output, size, tokenizer, budget):
    """MindSpeed returns a single 1-D tensor or a list of tensors for a batch."""
    sequences = [output] if size == 1 else output
    if len(sequences) != size:
        raise ValueError(f"Expected {size} generated sequences, got {len(sequences)}")
    for sequence in sequences:
        ids = sequence.tolist() if hasattr(sequence, "tolist") else list(sequence)
        eos = tokenizer.eos_token_id
        finished = eos in ids[:budget]
        answer = ids[:ids.index(eos)] if finished else ids[:budget]
        yield dict(raw_output=tokenizer.decode(ids, skip_special_tokens=False),
                   token_ids=ids, content=tokenizer.decode(answer, skip_special_tokens=True),
                   finish_reason="stop" if finished else "length", max_new_tokens=budget)


def evaluate_task(task, examples, args, model, tokenizer, rank, directory):
    """All ranks generate identical batches. Only rank zero decodes and records them."""
    batch_size = args.evaluation_batch_size
    records = []
    output_path = directory / f"{task}_predictions.jsonl"
    output = output_path.open("w", encoding="utf-8") if rank == 0 else nullcontext()
    raw_path = directory / f"{task}_raw.jsonl"
    raw = raw_path.open("w", encoding="utf-8") if rank == 0 else nullcontext()
    with output as stream, raw as archive:
        for offset in range(0, len(examples), batch_size):
            batch = examples[offset:offset + batch_size]
            prompts = [encode_request(request, tokenizer, args) for request, _ in batch]
            lengths = list(map(len, prompts))
            # MindSpeed pads the supplied lists in place. Use pretokenized IDs once.
            generated = model.generate(
                prompts, do_sample=False, max_new_tokens=args.max_new_tokens,
                include_input=False, detokenize=False, stream=False,
                return_output_log_probs=False, broadcast=args.broadcast,
            )
            if rank != 0:
                continue
            decoded = decode_batch(generated, len(batch), tokenizer, args.max_new_tokens)
            for (request, gold), response, length in zip(batch, decoded, lengths):
                record = dict(id=request["id"], frame=request["frame"], dataset=task,
                              prompt=request["prompt"], natoms=request["natoms"],
                              reference_eV=gold)
                archive.write(json.dumps(dict(record, prompt_tokens=length, **response),
                                         ensure_ascii=False, allow_nan=False) + "\n")
                archive.flush()
                value, status = parse_prediction(response["content"], response["finish_reason"] == "stop")
                record.update(prediction_eV=value, status=status)
                records.append(record)
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            logger.info("[%s] %d/%d requests evaluated", task, len(records), len(examples))
    return summarize(task, records) if rank == 0 else None


def run_lambench(args, model, tokenizer, rank):
    """Return False to preserve the original dispatch path for other benchmarks."""
    selected = task_paths(args.task or [], args.task_data_path or [])
    if not selected:
        return False
    if args.evaluation_batch_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError("Use positive --evaluation-batch-size and --max-new-tokens")
    if args.prompt_type or args.hf_chat_template:
        raise ValueError("LAMBench applies its own template. Omit --prompt-type and --hf-chat-template.")
    if tokenizer.eos_token_id is None:
        raise ValueError("An EOS token is required to detect truncated energy predictions")
    directory = Path(args.lambench_output_dir)
    if rank == 0:
        directory.mkdir(parents=True, exist_ok=True)
    # The inference wrapper defaults to 4096 total tokens. Use the configured
    # sequence budget for these longer XYZ prompts, including the batch dimension.
    args.max_tokens_to_oom = min(args.seq_length, args.max_position_embeddings) * args.evaluation_batch_size
    model.eval()
    summaries = []
    for task, path in selected:
        examples = load_task(path, task, args.max_eval_samples)
        if rank == 0:
            logger.info("Evaluating %s from %s (%d requests)", task, path, len(examples))
        summary = evaluate_task(task, examples, args, model, tokenizer, rank, directory)
        if rank == 0:
            summaries.append(summary)
            logger.info("LAMBench %s", json.dumps(summary, allow_nan=False))
    if rank == 0:
        with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        logger.info("Saved LAMBench results to %s", directory)
    return True