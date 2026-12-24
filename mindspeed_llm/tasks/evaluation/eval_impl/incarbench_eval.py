"""Run blind INCARBench prompts on a local MindSpeed checkpoint."""
import hashlib
import json
import logging
from contextlib import nullcontext
from pathlib import Path

from mindspeed_llm.tasks.evaluation.eval_impl.lambench_eval import decode_batch

LOG = logging.getLogger(__name__)
TASKS = ("incar_generation", "incar_repair")


def load_requests(path, tokenizer, args):
    """Preflight the selected cases, including chat-template overhead, on every rank."""
    requests = []
    seen = set()
    capacity = min(args.seq_length, args.max_position_embeddings)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            uid, messages = row["id"], row["messages"]
            if uid in seen or [m["role"] for m in messages] != ["system", "user"]:
                raise ValueError(f"Duplicate ID or invalid messages for {uid}")
            if row["prompt_sha256"] != hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest():
                raise ValueError(f"Changed prompt for {uid}. Prepare the dataset again.")
            seen.add(uid)
            if args.no_chat_template:
                text = "\n\n".join(m["content"] for m in messages) + "\n\n"
            else:
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            ids = tokenizer.encode(text, add_special_tokens=False)
            required = len(ids) + args.max_new_tokens
            if required > capacity:
                raise ValueError(f"{uid} requires {required} tokens, capacity {capacity}. "
                                 "Increase --seq-length or reduce --max-new-tokens.")
            requests.append((uid, row["fingerprint"], ids))
            if len(requests) == args.max_eval_samples:
                break
    if not requests:
        raise ValueError(f"No INCARBench prompts in {path}")
    return requests


def run_incarbench(args, model, tokenizer, rank):
    tasks = args.task or []
    if not set(tasks).intersection(TASKS):
        return False
    if len(set(tasks)) != len(tasks) or set(tasks).difference(TASKS):
        raise ValueError("Run distinct INCARBench tasks separately from other benchmarks")
    if len(args.task_data_path or []) != 1:
        raise ValueError("Pass a single prepared INCARBench root via --task-data-path")
    if args.prompt_type or args.hf_chat_template:
        raise ValueError("Omit --prompt-type and --hf-chat-template to avoid duplicate templating")
    if not args.no_chat_template and not getattr(tokenizer, "chat_template", None):
        raise ValueError("A tokenizer chat template is required unless using --no-chat-template")
    batch_size = args.evaluation_batch_size
    if tokenizer.eos_token_id is None or min(batch_size, args.max_new_tokens) < 1:
        raise ValueError("Require EOS, positive --evaluation-batch-size and --max-new-tokens")
    if args.max_eval_samples is not None and args.max_eval_samples <= 0:
        raise ValueError("--max-eval-samples must be positive")
    root = Path(args.task_data_path[0])
    output = Path(args.incarbench_output_dir)
    datasets = {t: load_requests(root / f"{t}.jsonl", tokenizer, args) for t in tasks}
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if any((output / f"{t}_raw.jsonl").exists() for t in TASKS):
            raise FileExistsError(f"Use a fresh --incarbench-output-dir instead of {output}")
    args.max_tokens_to_oom = min(args.seq_length, args.max_position_embeddings) * batch_size
    model.eval()
    for task, cases in datasets.items():
        path = output / f"{task}_raw.jsonl"
        with (path.open("x", encoding="utf-8") if rank == 0 else nullcontext()) as stream:
            for offset in range(0, len(cases), batch_size):
                batch = cases[offset:offset + batch_size]
                prompts = [ids for _, _, ids in batch]
                lengths = list(map(len, prompts))  # generate pads lists in place
                result = model.generate(
                    prompts, do_sample=False, max_new_tokens=args.max_new_tokens,
                    include_input=False, detokenize=False, stream=False,
                    return_output_log_probs=False, broadcast=args.broadcast,
                )
                if rank != 0:
                    continue
                responses = decode_batch(result, len(batch), tokenizer, args.max_new_tokens)
                for (uid, fingerprint, _), n, reply in zip(batch, lengths, responses):
                    record = dict(id=uid, task=task, fingerprint=fingerprint,
                                  checkpoint=str(args.load), prompt_tokens=n, **reply)
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                LOG.info("%s %d/%d saved to %s", task, offset + len(batch), len(cases), path)
    return True
