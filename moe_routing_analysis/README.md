# Expert routing analysis for SciOWL / MindSpeed-LLM

This package observes actual router outputs during fixed-input, evaluation-only
forward passes. It does not estimate routing from weight histograms. It does not
change repository source files, train the model, or load optimizer state.

## Verification and scope

Reviewed repository: https://github.com/YueZhou-oh/MindSpeed-LLM

Reviewed commit: `f2d5e348862885885a909bb5a50995b88c90d5a5` (2026-10-21).
The repository installation guide specifies Megatron Core `core_v0.12.1`.

Verified locally with CPU PyTorch:

- Numerical load and gate-mass metrics against known analytical cases.
- Real PyTorch forward hooks, including padding exclusion and zero-weight selections.
- Detection of duplicated/missing router calls, dropped assignments, bad scores,
  duplicate sample IDs, corrupt shards, and mismatched checkpoint inputs.
- A two-process CPU collection and offline merge using a toy model (file exchange).
- Model-provider and router-return API contracts against the reviewed sources.
- Python compilation and Bash syntax.

**Not verified here:** loading your checkpoint, Ascend kernels, or HCCL collectives.
No Ascend hardware or checkpoint bytes are available in this environment. The
optional Gloo test could not run in this environment because network interface
operations are restricted. Do not interpret the CPU tests as NPU end-to-end validation.
See VERIFICATION.md for exact local results.

Supported native run: 48 layers, 128 experts, top-8; TP=PP=CP=ETP=1; EP=16;
**two nodes x eight NPUs, WORLD_SIZE=EP=16, microbatch size 1**. The two-node
launcher can read the EP=16 shards saved by your 14-node training run, because
model/expert sharding stays identical and optimizer state is not restored. That
specific checkpoint load must still be confirmed on your cluster. The runner
rejects other parallel layouts, capacity dropping/padding, virtual PP, MTP and
MoE forward/backward overlap. Do not append training optimization flags blindly.

## Files

- `prepare_inputs.py`: freeze a held-out JSONL dataset into exact token IDs.
- `analyze_routing.py`: native model construction/loading and router hooks.
- `run_routing.sh`: foreground, two-node Ascend launcher for your architecture.
- `routing_core.py`: reusable collector and numerical metrics.
- `summarize_routing.py`: merge rank outputs, calculate metrics and plot.
- `test_routing.py`: numerical/integrity/API tests.
- `cpu_smoke.py`: toy-model multiprocess smoke test; optional Gloo mode.
- `examples.jsonl`: four SHORT demonstration inputs; not a scientific benchmark.

## 1. Install and test

Unzip this directory onto a shared path accessible by both nodes. Use your
existing working training environment; activate it and source the same CANN,
NNAL/ATB environment scripts that you use for training. Keep the installed
PyTorch, torch_npu, MindSpeed and Megatron versions. Optional analysis packages
are listed in `requirements_analysis.txt`; no network is needed if present.

From this package directory:

```bash
python test_routing.py --repo /dpc-zhouy/zhouy/MindSpeed-LLM
python cpu_smoke.py --out /tmp/sciowl_routing_smoke_new
```

The first command checks source contracts from your actual checkout when
`--repo` is supplied. The second starts two CPU subprocesses and merges their
results; it needs numpy, pandas, matplotlib and a usable CPU PyTorch installation.
It does not initialize Megatron, use HCCL or test the real checkpoint.

Optional, on a host that allows network-interface operations:

```bash
GLOO_SOCKET_IFNAME=lo torchrun --nnodes 1 --nproc_per_node 2 \
  --master_addr 127.0.0.1 --master_port 29731 \
  cpu_smoke.py --gloo --out /tmp/sciowl_routing_gloo_new
```

Use new/empty output paths for each test or native run.

## 2. Prepare evaluation inputs ONCE

Provide UTF-8 JSONL with `id`, `domain`, and exactly one of `text`, `messages`, or
`input_ids`. A domain is a label you choose; it is not fed to the model.

```json
{"id":"mat_001","domain":"materials","text":"A held-out passage about vacancy-mediated lithium diffusion..."}
{"id":"bio_001","domain":"biology","text":"A held-out passage about protein binding..."}
```

For instruction-tuned models, `messages` uses the tokenizer's stored chat
format, with `add_generation_prompt=False`. A fixed user/assistant exchange is
suitable. For base checkpoints, use plain `text`. Alternatively put a question
and a verified reference answer together in `text`. No free generation occurs.

```bash
python prepare_inputs.py \
  --input /dpc-zhouy/zhouy/routing_data/heldout.jsonl \
  --tokenizer /dpc-zhouy/zhouy/ckpts/Qwen3-30B-A3B \
  --output /dpc-zhouy/zhouy/routing_data/routing_100.jsonl \
  --max-length 1024 --limit 100 --seed 42
```

For exactly 10 inputs per domain, provide at least 10 examples in every domain
and use `--per-domain 10` in place of `--limit 100`. With 10 domains this yields
100 inputs. Equal example counts imply equal token budgets only if their lengths
are also matched. Nothing repeats or expands short questions to reach 1024 tokens.
Long inputs are right-truncated, and short inputs are right-padded ONLY at runtime.
No independent documents are packed into the same sequence.

Use real held-out samples for conclusions. The supplied four-record
`examples.jsonl` is only a quick model-loading/collection smoke test:

```bash
python prepare_inputs.py --input examples.jsonl \
  --tokenizer /dpc-zhouy/zhouy/ckpts/Qwen3-30B-A3B \
  --output /dpc-zhouy/zhouy/routing_data/routing_demo.jsonl --max-length 128
```

All nodes must see the same prepared file and checkpoint root. Reuse the exact
prepared file across checkpoints. Its canonical token-ID hash is checked across
ranks and again when comparing two runs. Prepared input files are not overwritten.

## 3. Run the native evaluation on BOTH nodes

On both nodes, set the same environment below after activating your training
Python/CANN environment. Replace paths and MASTER_ADDR for your two selected nodes.
The package path is wherever you unzip this package, not necessarily the repo.

```bash
export MINDSPEED_REPO=/dpc-zhouy/zhouy/MindSpeed-LLM
export CHECKPOINT_ROOT=/dpc-zhouy/zhouy/ckpts/SciLLM-base-30B-A3B
export TOKENIZER_PATH=/dpc-zhouy/zhouy/ckpts/Qwen3-30B-A3B
export ROUTE_INPUT=/dpc-zhouy/zhouy/routing_data/routing_100.jsonl
export ROUTE_OUTPUT=/dpc-zhouy/zhouy/routing_results/step_2000
export STEP=2000
export MASTER_ADDR=10.1.0.239
export MASTER_PORT=6017
export NNODES=2
export NPUS_PER_NODE=8
export ROUTE_LENGTH=1024
```

On the first node, from the package directory:

```bash
NODE_RANK=0 STEP=96000 bash run_routing.sh
```

At the same time, on the second node:

```bash
NODE_RANK=1 STEP=96000 bash run_routing.sh
```

`CHECKPOINT_ROOT` contains `iter_0002000`, `iter_0062000`, etc.; it is NOT the
iteration directory itself. `--ckpt-step` selects an explicit iteration and does
not edit `latest_checkpointed_iteration.txt`. Missing/mismatched shards or a wrong
loaded iteration cause a failure. There are no optimizers, backwards or saves.
The vocabulary projection is skipped only after all decoder routers have run;
there is no language-model loss or generated text in these reports.

The program runs in the foreground so startup errors remain visible. Do not run
another job on the same NPUs. Each process reads its model shard into CPU memory
before transferring weights to the NPU; loading large shards from shared storage
can still take time. `distrib_optim.pt` is not needed.

To evaluate step 62000, finish the first run, set `STEP=62000` and a NEW
`ROUTE_OUTPUT=.../step_62000` on both nodes, and repeat both launch commands.
For the 128-token demo set, set `ROUTE_LENGTH=128` consistently on both nodes.

## 4. Summarize and compare on one machine

No NPU/Megatron is needed for these commands:

```bash
python summarize_routing.py --run /dpc-zhouy/zhouy/routing_results/step_2000
python summarize_routing.py \
  --run /dpc-zhouy/zhouy/routing_results/step_62000 \
  --baseline /dpc-zhouy/zhouy/routing_results/step_2000
```

Outputs appear under each run's `summary/` (or choose `--out`).

| Output | Meaning |
|---|---|
| expert_loads.csv | Overall/per-domain expert counts, token fractions, assignment shares, relative loads, gate-mass shares |
| layer_metrics.csv | Per-layer load CV, extrema, entropy, effective experts, unused/underused counts, gate-mass metrics |
| sequence_metrics.csv | Per-sequence metrics, useful for heterogeneous inputs |
| batch_metrics.csv | EP-round metrics after summing all ranks in that round; content and executed variants |
| device_loads.csv | Overall/per-domain load on each logical EP rank (eight experts per rank) |
| load_heatmaps.png | Overall expert/device relative-load heatmaps |
| layer_balance.png | Layer-wise CV/entropy and optional baseline curves |
| checkpoint_comparison.csv | Matched-checkpoint CV/entropy and aggregate-load Jensen-Shannon divergence |
| expert_load_changes.csv | Per-expert relative-load changes between matched runs |
| summary.json | Dataset size, token count, checkpoint step, and interpretation notes |

A `manifest.json` exists only after every rank has saved successfully. The merger
rejects missing rank files, duplicated samples, wrong totals or incomplete runs.

## Metric definitions and interpretation

For E experts, top-k selections, and T valid tokens in a layer:

- `n_e` counts the expert's selections using the boolean router map, including
  selected experts whose gate weight rounded to zero.
- `token_fraction = n_e / T`; uniform baseline is k/E = 8/128 = 6.25%.
- `assignment_share = n_e / (k*T)`; uniform baseline is 1/E = 0.78125%.
- `relative_load = n_e / (k*T/E)`; uniform baseline is 1.
- `load_cv` is population standard deviation / mean, computed after aggregation.
- `normalized_load_entropy = -sum(p_e*ln(p_e))/ln(E)`, where p is assignment share.
- `effective_experts = exp(-sum(p_e*ln(p_e)))` is an aggregate-load diversity measure.
- `underused_below_0_1x` uses a descriptive 0.1x-average threshold, not a universal
  model-quality criterion. `unused_experts` applies only to the evaluation set.
- `gate_mass` sums the returned selected routing weights; its normalized share and
  CV measure weighted traffic, not activation norms or actual prediction utility.
- `mean_normalized_token_gate_entropy` normalizes selected gate weights PER TOKEN
  to sum to 1, then divides their entropy by ln(k). It is NOT full-router-logit
  entropy, and it differs from aggregate assignment entropy.
- Jensen-Shannon divergence is between aggregate expert assignment distributions,
  in nats (0..ln(2)); it is NOT tokenwise top-k agreement.

`content` metrics exclude input padding and the filler samples required to keep
all ranks in the same number of forward rounds. `executed_including_padding`
counts all routed rows, including those overhead tokens; it does not measure
kernel time, actual communication bytes, or padding inserted inside a GEMM kernel.

A 100-input run on 16 ranks takes seven collective forward rounds. Each of the
100 real inputs is evaluated exactly once; 12 filler slots keep all ranks active
in the last round. Each layer is verified to produce exactly k assignments per
valid token. Domain summaries are pooled token counts, not means of per-rank CVs.

Some domains can have concentrated routing while the representative overall
mixture is balanced. Examine both and check held-out loss/task accuracy separately.
For your earlier weight study, join expert_loads.csv with expert_metrics.csv on
zero-based `layer,expert` to test whether layer-1 small-weight experts are underused.
Do not interpret weight magnitude alone as evidence of low routing frequency.
