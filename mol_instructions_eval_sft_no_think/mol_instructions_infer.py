"""Distributed MindSpeed-LLM inference on the six Mol-Instructions tasks.

Run with torchrun from the MindSpeed-LLM repository root, using the model
arguments of evaluate_common_sense.sh. All TP/PP/CP/EP ranks must perform
EVERY generation call in the same order. In particular, MoE expert-parallel
ranks are NOT independent workers: splitting data among EP ranks would hang
all-to-all collectives. Only global rank 0 writes predictions.
"""
import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

from mol_instructions_common import TASKS, read_test, create_prompt

LOGGER = logging.getLogger('mol_instructions')


def parse_runner_args():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--mol-data-path', required=True)
    p.add_argument('--mol-output-dir', required=True)
    p.add_argument('--mol-max-samples', type=int, default=0,
                   help='Maximum samples PER TASK; 0 = all')
    p.add_argument('--mol-context-limit', type=int, default=4096)
    p.add_argument('--mol-min-new-tokens', type=int, default=8)
    p.add_argument('--mol-log-every', type=int, default=25)
    p.add_argument('--mol-max-tokens-mg', type=int, default=256)
    p.add_argument('--mol-max-tokens-mc', type=int, default=256)
    p.add_argument('--mol-max-tokens-fs', type=int, default=256)
    p.add_argument('--mol-max-tokens-rp', type=int, default=256)
    p.add_argument('--mol-max-tokens-rs', type=int, default=256)
    p.add_argument('--mol-max-tokens-pp', type=int, default=32)
    p.add_argument('--mol-do-sample', action='store_true')
    p.add_argument('--mol-temperature', type=float, default=1.0)
    p.add_argument('--mol-top-p', type=float, default=1.0)
    p.add_argument('--mol-overwrite', action='store_true',
                   help='Start over; requires all ranks to see the same filesystem')
    mol, megatron = p.parse_known_args()
    sys.argv = [sys.argv[0]] + megatron
    return mol


def json_atomic(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def get_manifest(mol, args, records):
    input_path = Path(mol.mol_data_path)
    digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
    iteration_file = Path(args.load) / 'latest_checkpointed_iteration.txt'
    checkpoint_iteration = (iteration_file.read_text(encoding='utf-8').strip()
                            if iteration_file.exists() else None)
    return {
        'dataset_sha256': digest,
        'checkpoint_iteration': checkpoint_iteration,
        'dataset_path': str(input_path.resolve()),
        'checkpoint_path': str(Path(args.load).resolve()),
        'tokenizer_path': str(Path(args.tokenizer_name_or_path).resolve()),
        'selected_samples': len(records),
        'model_architecture': {
            'layers': args.num_layers, 'hidden': args.hidden_size,
            'tp': args.tensor_model_parallel_size,
            'pp': args.pipeline_model_parallel_size,
            'cp': getattr(args, 'context_parallel_size', 1),
            'ep': getattr(args, 'expert_model_parallel_size', 1),
            'expert_tensor_parallel_size': getattr(args, 'expert_tensor_parallel_size', 1),
        },
        'prompt_protocol': 'original_sft_instruction_newline_input_qwen3_no_think_v2',
        'prompt_style': 'qwen3_chat_template_once',
        'question_mode': 'instruction+input',
        'enable_thinking': False,
        'sampling': {'do_sample': mol.mol_do_sample,
                     'temperature': mol.mol_temperature,
                     'top_p': mol.mol_top_p},
        'limits': {'context': mol.mol_context_limit,
                   'minimum_generation': mol.mol_min_new_tokens,
                   **{t: getattr(mol, 'mol_max_tokens_' + t.lower()) for t in TASKS}},
    }


def get_existing(path):
    ids = set()
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    x = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f'Incomplete prediction JSONL at line {lineno}; repair/truncate before resuming') from exc
                if x['id'] in ids:
                    raise RuntimeError(f'Duplicate prediction id {x["id"]}')
                ids.add(x['id'])
    return ids



def validate_parallelism(args, world_size):
    """Validate exactly one complete expert-parallel replica.

    In Megatron, EP partitions the data-parallel dimension (when ETP=1).
    E.g. TP=PP=CP=1, EP=16, WORLD=16 gives dense DP=16, expert DP=1.
    It does NOT imply 16 independent inference replicas. This evaluator
    intentionally runs identical samples on all 16 EP ranks.
    """
    tp = int(args.tensor_model_parallel_size)
    pp = int(args.pipeline_model_parallel_size)
    cp = int(getattr(args, 'context_parallel_size', 1))
    ep = int(getattr(args, 'expert_model_parallel_size', 1))
    etp = int(getattr(args, 'expert_tensor_parallel_size', 1))
    if min(tp, pp, cp, ep, etp) <= 0:
        raise ValueError('Parallelism sizes must all be positive')
    base = tp * pp * cp
    if world_size % base:
        raise ValueError(
            f'WORLD_SIZE={world_size} must be divisible by TP*PP*CP={base}')
    dense_dp = world_size // base
    if dense_dp % ep:
        raise ValueError(
            f'EP={ep} must divide dense DP={dense_dp} '
            f'(WORLD_SIZE / (TP*PP*CP))')
    if etp != 1:
        raise ValueError(
            f'This inference recipe has only been checked for expert tensor '
            f'parallel size 1, got ETP={etp}')
    expert_dp = dense_dp // ep
    if expert_dp != 1:
        raise ValueError(
            f'This evaluator requires one complete expert-parallel replica; '
            f'WORLD_SIZE={world_size}, TP={tp}, PP={pp}, CP={cp}, EP={ep} '
            f'give expert replicas={expert_dp}. Sharding between expert replicas '
            f'is not implemented.')
    return dense_dp, expert_dp


def sync_resume_plan(dist, rank, path, outdir, manifest, overwrite, selected_ids):
    """Rank zero reads/writes resume state and broadcasts selected IDs to EP peers.

    The broadcast prevents one node from proceeding with a different sample
    list if local output paths are not mounted identically on every host.
    """
    from torch import device as torch_device
    import torch

    payload = [None]
    if rank == 0:
        try:
            outdir.mkdir(parents=True, exist_ok=True)
            manifest_path = outdir / 'manifest.json'
            if overwrite:
                path.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)
            if manifest_path.exists():
                old_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                if old_manifest != manifest:
                    raise RuntimeError(
                        'Existing output manifest mismatches config/checkpoint/data. '
                        'Use a new output directory or --mol-overwrite.')
            elif path.exists():
                raise RuntimeError('Predictions exist without a manifest; cannot safely resume')
            completed = get_existing(path)
            unknown_ids = completed - selected_ids
            if unknown_ids:
                raise RuntimeError(f'Output has {len(unknown_ids)} IDs not selected by this run')
            json_atomic(manifest_path, manifest)
            payload[0] = {'completed': sorted(completed), 'error': None}
        except Exception as exc:
            payload[0] = {'completed': [], 'error': f'{type(exc).__name__}: {exc}'}
    # Use NPU device explicitly for HCCL; works with Gloo/CPU test environments
    # too when the latter has no NPU available.
    is_npu = hasattr(torch, 'npu') and torch.npu.is_available()
    communication_device = torch_device('npu', torch.npu.current_device()) if is_npu else torch_device('cpu')
    dist.broadcast_object_list(payload, src=0, device=communication_device)
    if payload[0]['error'] is not None:
        raise RuntimeError('Cannot initialize/resume Mol-Instructions: ' + payload[0]['error'])
    return set(payload[0]['completed'])


def main():
    mol = parse_runner_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    from mindspeed_llm import megatron_adaptor  # noqa: F401; before Megatron imports
    from megatron.training.initialize import initialize_megatron
    from megatron.training import get_args
    from mindspeed_llm.tasks.inference.module import MegatronModuleForCausalLM
    import torch
    from torch import distributed as dist
    from transformers import AutoTokenizer
    # torchrun of a script outside the repo does not automatically put cwd on sys.path.
    sys.path.insert(0, os.getcwd())
    from evaluation import model_provider  # reuses user's exact model factory

    initialize_megatron(args_defaults={'no_load_rng': True, 'no_load_optim': True})
    args = get_args()
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    dense_dp, expert_dp = validate_parallelism(args, world_size)
    if rank == 0:
        LOGGER.info('MoE distributed inference: world=%d TP=%d PP=%d CP=%d EP=%d '
                    'dense_DP=%d expert_DP=%d. All ranks evaluate identical prompts; '
                    'only rank 0 saves results.',
                    world_size, args.tensor_model_parallel_size,
                    args.pipeline_model_parallel_size,
                    getattr(args, 'context_parallel_size', 1),
                    getattr(args, 'expert_model_parallel_size', 1),
                    dense_dp, expert_dp)

    records = read_test(mol.mol_data_path, mol.mol_max_samples)
    if not records:
        raise ValueError('No evaluation examples selected')
    if mol.mol_context_limit <= mol.mol_min_new_tokens:
        raise ValueError('Context limit must exceed minimum new tokens')
    outdir = Path(mol.mol_output_dir)
    path = outdir / 'predictions.jsonl'
    manifest = get_manifest(mol, args, records)
    manifest['model_architecture']['world_size'] = world_size
    manifest['model_architecture']['dense_data_parallel_size'] = dense_dp
    manifest['model_architecture']['expert_data_parallel_size'] = expert_dp
    completed = sync_resume_plan(dist, rank, path, outdir, manifest,
                                 mol.mol_overwrite, {x['id'] for x in records})
    remaining = [x for x in records if x['id'] not in completed]
    if rank == 0:
        LOGGER.info('Selected %s samples, previously completed %s, remaining %s',
                    len(records), len(completed), len(remaining))
    if not remaining:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path,
                                               trust_remote_code=True,
                                               local_files_only=True)
    model = MegatronModuleForCausalLM.from_pretrained(
        model_provider=model_provider, pretrained_model_name_or_path=args.load)
    model.eval()
    outfile = path.open('a', encoding='utf-8') if rank == 0 else None
    start = time.monotonic()
    try:
        for n, x in enumerate(remaining, 1):
            # All ranks (including remote expert ranks) form the *same* prompt.
            # Each of them must enter the same generate() call, with the same
            # token cap, or EP all-to-all could hang.
            prompt = create_prompt(x, tokenizer)
            prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
            cap = getattr(mol, 'mol_max_tokens_' + x['task'].lower())
            max_new_tokens = min(cap, mol.mol_context_limit - prompt_tokens)
            status = 'ok'
            result = ''
            if max_new_tokens < mol.mol_min_new_tokens:
                status = 'skipped_prompt_too_long'
            else:
                with torch.inference_mode():
                    result = model.generate([prompt], do_sample=mol.mol_do_sample,
                                            top_p=mol.mol_top_p,
                                            temperature=mol.mol_temperature,
                                            max_new_tokens=max_new_tokens,
                                            stream=False, broadcast=False)
                if isinstance(result, list):
                    if len(result) != 1:
                        raise RuntimeError(f'Expected one output, got {len(result)}')
                    result = result[0]
                if rank == 0 and not isinstance(result, str):
                    raise TypeError(f'Expected decoded string from generate, got {type(result)}')
            if rank == 0:
                row = dict(x)
                row.update({'prediction': result, 'status': status,
                            'prompt_tokens': prompt_tokens,
                            'max_new_tokens': max_new_tokens,
                            'prompt': prompt})
                outfile.write(json.dumps(row, ensure_ascii=False) + '\n')
                outfile.flush()
                if n == 1 or n % mol.mol_log_every == 0 or n == len(remaining):
                    LOGGER.info('%s/%s new samples | id=%s task=%s status=%s | %.1fs elapsed',
                                n, len(remaining), x['id'], x['task'], status,
                                time.monotonic()-start)
    finally:
        if outfile is not None:
            outfile.close()
    dist.barrier()
    if rank == 0:
        LOGGER.info('Finished. Raw predictions saved: %s', path)


if __name__ == '__main__':
    main()
