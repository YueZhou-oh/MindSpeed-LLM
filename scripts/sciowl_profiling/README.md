# SciOWL profiling and analysis on Ascend

**Paper question.** How many scientific training tokens and how much scientific capability does each Ascend NPU-hour deliver, and which runtime costs explain the difference across scales? Use SciOWL-8B dense and SciOWL-30B-A3B MoE as two production workloads. All figures below are proposed measurements.

## Collect the first traces from the repository root

Use the PR checkout. Run one command per node, with the same master address, port and fresh run ID on every node. NODE_RANK must be the unique zero-based node index. These examples assume two nodes with eight NPUs each, the Stage 1 filesystem layout, and the existing environment setup in each launcher. Replace the example host with the reachable host of node zero. Check GLOO_SOCKET_IFNAME on each machine. Set it explicitly if the default from the model's training script differs from your interface.

```bash
export NNODES=2 NPUS_PER_NODE=8
export MASTER_ADDR=master-host MASTER_PORT=6008
export NODE_RANK=0  # set to 1 on the second node
export PROFILE_ROOT="$PWD/sciowl-runs"

bash scillm_8b_pretrain_stage1.sh --profile quick dense-first --batch-preset controlled
# After the dense job finishes on both nodes, run the MoE job on both.
bash scillm_30b_a3b_pretrain_stage1.sh --profile quick moe-first --batch-preset controlled
```

The `--profile` path runs foreground training with fresh weights for eight updates by default. Both commands pass `--profile --profile-step-start 5 --profile-step-end 6 --profile-ranks 0 --profile-level level1 --profile-with-cpu --profile-export-type text` and a per-node `--profile-save-path` to pretrain_gpt.py. The [MCore guide](../../docs/en/pytorch/tools/profiling.md) describes these training arguments. The short runs skip checkpoint saving. The controlled batch is GBS128/MBS1. Omitting `--batch-preset controlled` from these two root launchers selects the original model's Stage 1 batch size.

* For an already activated training environment, set `SCIOWL_ENV_READY=1` to skip site-specific conda and CANN activation. Override DATA_ROOT and TOKENIZER_PATH if needed. Switch tokenizer directories between models if you set TOKENIZER_PATH.
* On a single eight-NPU node, use NNODES=1, NODE_RANK=0 and MASTER_ADDR=127.0.0.1. Append `--ep 8` to the MoE example. Check available HBM.
* `quick` and `memory` select global rank 0 by default. Only node 0 will have trace files. Use `comm` with a new run ID for all ranks or append `--ranks 0 8` for one rank per node on two eight-NPU nodes. The `memory` mode also enables stack, memory and shape recording.
* A dry run prints a command only. The unprofiled baseline measures throughput. The Python analysis commands below read existing output.

### Verify the capture before analysis

Each participating node prints its log path and the actual command. Follow the corresponding train.log during execution. After successful training the launcher prints each worker export directory. On node 0 or the shared filesystem, inspect both runs.

```bash
for job in dense-first moe-first; do
    folder="$PROFILE_ROOT/$job/node-0"
    cat "$folder/status.json"
    find "$folder/trace" -type f \( -name trace_view.json -o -name kernel_details.csv \) -size +0c
done
```

Status records the torchrun exit code, requested local ranks and directories with nonempty timeline or kernel files. Exit 3 means fewer worker exports than requested after successful training. Inspect the raw trace directories, profiler logs and train.log for export errors. Check the trace content and rank metadata before analysis. A failed preflight, interrupted job or dry run can leave no status file. Use a new ID when retrying.

## Run the lower-level wrapper from scripts/sciowl_profiling

Use a MindSpeed-LLM checkout compatible with the linked MCore profiler and the environment that already runs SciOWL. Activate your training Python environment and source the same CANN, ATB and network settings as your working launcher. Each node needs the checkout, package, tokenizer, indexed data and an output path. The runner executes torchrun in the foreground and keeps one log per node. The scheduler starts one copy of the shell command per node, irrespective of the number of NPUs per node.

Example for a **two-node MoE smoke test**. Set the same master address, port and run ID on both nodes. Set NODE_RANK separately to 0 or 1. Reserve the port for this job. Replace paths for your allocation.

```bash
export MS_REPO=/dpc-zhouy/zhouy/MindSpeed-LLM
export DATA_ROOT=/dpc-zhouy/zhouy/pretraining
export TOKENIZER_PATH=/dpc-zhouy/zhouy/ckpts/Qwen3-30B-A3B
export PROFILE_ROOT=/path/to/shared/sciowl-runs
export NNODES=2 NPUS_PER_NODE=8 MASTER_ADDR=master-host MASTER_PORT=6008
export NODE_RANK=0  # use 1 on the second node
bash run_sciowl.sh moe quick moe-16npu-smoke --dry-run
bash run_sciowl.sh moe quick moe-16npu-smoke
```

Replace the master-host placeholder before executing. For a single eight-NPU node use NNODES=1, NODE_RANK=0, MASTER_ADDR=127.0.0.1 and append `--ep 8` for MoE. Fit depends on available HBM. For dense, switch the tokenizer to Qwen3-8B and the model argument to `dense`. Use a fresh ID for every trial. To substitute a different mixture, call `python3 profile.py run --help` and pass dataset prefixes or explicit weight/prefix pairs via `--data`. The wrapper uses the blend in the checked SciOWL shell scripts. Verify the blend against the production run being reported.

```bash
bash run_sciowl.sh moe baseline moe-2n-base-r1 --gbs 128 --steps 120
# Choose the node with the canonical iteration timing lines.
timing_log=$(rg -l 'elapsed time per iteration' "$PROFILE_ROOT/moe-2n-base-r1" -g train.log | head -1)
python3 profile.py analyze "$(dirname "$timing_log")" --warmup 20
bash run_sciowl.sh moe comm moe-2n-comm --start 21 --end 24
bash run_sciowl.sh moe memory moe-2n-mem --start 21 --end 22 --ranks 0
bash run_sciowl.sh moe quick moe-2n-late --checkpoint /path/to/native/checkpoint
```

The checkpoint option loads weights with --finetune, resets the training iteration and starts the dataset stream and optimizer afresh. Use a checkpoint compatible with the selected parallel layout and native torch format. This replay measures runtime with trained weights. Use original production logs and checkpoints for learning curves. The short-run learning-rate schedule is compressed to the requested step count.

## Campaign and decision criteria

| Order | Runs and controls | Analysis and output |
|---|---|---|
| 0. Smoke | One quick run per model on the smallest common allocation. The demo captures rank 0, level1 with CPU, steps [5,6). | Confirm successful exits on all nodes. Open the exported trace, locate the requested training iteration, inspect the executing device and verify shapes/topology from the training log. If a worker fails, inspect its node log first. |
| 1. Strong scaling | Both models on 2, 4, 8 nodes of 8 identical NPUs. Fix 4K, GBS 128, MBS 1, seed, batch stream, optimizer within model, TP and EP. Dense TP8, MoE TP1/EP16, PP=CP=1. Three independent windows per point, 20 warmup + 100 measured updates initially. Extend warmup if timing still drifts. | Report aggregate tokens/s, tokens/s/NPU, median and p95 step time. For world size W, efficiency = throughput(W)/throughput(16) × 16/W. Plot trial medians and range. Report OOM/failure and configuration changes explicitly. |
| 2. Explain scaling | At 2 and 8 nodes run short comm traces at a representative stable window; default all ranks, or pass group-member rank IDs for a smaller capture. Record global-rank-to-node, device, TP/EP/DP group and expert ownership from the running job. | Align ranks on the same collective/step. Attribute attention, MLP, router/permutation, EP dispatch/combine, TP collectives, DP reduction, optimizer and input gaps. Report message sizes, rank arrival skew and elapsed critical-path wait. Trace only a few steps. |
| 3. Intervention | If EP exchange dominates, compare EP8 and EP16 on the same 2 nodes with --ep, holding all other arguments fixed. For a placement-only experiment, use the site's supported rank mapping with EP8 in both trials and verify group membership. If memory dominates, capture one step on rank 0 and the measured peak rank. | Repeat unprofiled baselines after the change. Record latency, peak allocated/reserved memory and time spent in recomputation. Attribute an EP-degree change to the combined change in exchange, expert ownership and memory. |
| 4. Scientific context | At fixed allocation and checkpoint, run 4K/GBS128 and 8K/GBS64 on the same underlying scientific spans; MBS 1. Supply paired indexed data/manifests where exact span matching is required. The default Stage 1 mixture does not construct these pairs. | Report throughput, memory and attention/recompute cost. In a separate evaluation use an 8K-capable checkpoint, the same target positions, and available histories up to 4K versus 8K. Bootstrap the paired loss difference over documents. |
| 5. Production efficiency and science | Recover existing per-stage scheduler allocations, restarts, checkpoint times, committed training tokens and evaluation checkpoints. Evaluate fixed scientific validation data, CSB-Bench subset, SciQ/ARC-Challenge and general validation at matched checkpoints. Freeze evaluator, prompts and decoding. | Plot loss and scientific scores vs tokens and NPU-hours. Compute NPU-hours/billion committed tokens; count failed and replayed compute as cost. For time to target, choose a common crossed threshold, state interpolation and mark unreached runs. |
| 6. Expert routing diagnostic | If traces show expert stragglers, replay early/late MoE weights on identical batches, independently for scientific and general text. Use router instrumentation or existing routing analysis to log assignments by layer, microbatch and owner rank. | Plot max/mean assignments vs slowest expert-MLP time. Check whether skew delays a dependent collective or the next layer. Count top-8 assignments individually. Inference routing on prompt probes is a separate data series. |

**Execution budget.** The primary scaling matrix is 18 unprofiled jobs (2 models × 3 scales × 3 repeats) plus 4 short communication traces and 2 quick smoke tests. Pilot on two nodes first. Estimate NPU-hours as world size × measured wall seconds / 3600. After the pilot, shorten all-rank traces or choose complete representative process groups if data volume becomes limiting.

## Measurement definitions and extraction

* **Automated outputs.** Each run creates node-N/manifest.json (full argv, recipe SHA, checkout revision, Python package versions and topology summary), train.log, and status.json. Instrumented ranks write under node-N/trace. The baseline analyzer reads the chosen logging node, rejects incomplete timing windows and uses total token slots divided by total measured time. The p95 uses nearest rank. Select the node whose train.log contains the iteration timing lines (often the last node in Megatron).
* **Useful tokens.** The built-in analyzer reports nominal slots = GBS × sequence length per optimizer step. Claim non-padding throughput only after verifying occupancy, or count valid input tokens from each distinct data-parallel batch once. For loss-bearing tokens, sum the loss mask separately. Do not multiply counts across TP/CP replicas or use routed assignments as training tokens.
* **Timelines.** Import each selected node's ascend_pt export into MindStudio Insight and verify the expected ranks and steps. In Timeline, identify the first and last dependent operations and inspect overlap. In Operator, group by semantic operator and collective/process group. Record count, message bytes where available, median latency and slowest-rank latency. Use Memory for allocation peaks and lifetimes. Keep a worksheet keyed by run, step, layer, process group and rank. An op duration sum across streams can exceed elapsed step time. Preserve unattributed time.
* **Cost ledger.** For each allocation segment retain start/end timestamps, active NPU count and checkpoint lineage. Sum NPU-hours over segments. Count final committed token progress once. Report throughput inside training windows separately from allocation-wide efficiency. If measuring power, integrate time-aligned board watts over all participating boards, report sampling coverage, and label the sensor boundary. No power telemetry is collected by this runner.
* **Reproducibility.** Alongside the manifest save NPU SKU/HBM, CANN/driver/HCCL and MindSpeed versions, rank topology, dataset version and sample IDs, packing/mask statistics, checkpoint step, scheduler job ID, filesystem, and restart history. Keep hardware generation fixed within curves. If reporting MFU, document precision, hardware peak and the architecture-specific active FLOP estimate including attention; the runner does not assume the repository's example peak.
* **Optimizer control.** The dense recipe explicitly sets Muon. The MoE Stage 1 script leaves optimizer selection to the installed framework. Record its resolved value from the runtime arguments. These are workload comparisons. To attribute cost to architecture alone, run a matched-optimizer control and account for model size, active FLOPs, recomputation and data. The 128-sequence benchmark batch differs from the repository production batches of 2048 (dense) and 1792 (MoE). Report production and controlled measurements independently.
* **What requires additional instrumentation.** Per-rank router counts, process-group placement changes, energy, paired-context evaluation and scientific benchmark scoring are campaign steps using existing site/evaluation tooling. The included runner handles training, trace collection and timing-log analysis.

## Source recipes and local verification

MCore profiler flags and the half-open window follow the [profiling guide](https://github.com/YueZhou-oh/MindSpeed-LLM/blob/main/docs/en/pytorch/tools/profiling.md). Model, training, and kernel options in recipes.json were extracted from the [dense Stage 1 launcher](https://github.com/YueZhou-oh/MindSpeed-LLM/blob/main/scillm_8b_pretrain_stage1.sh) and [MoE Stage 1 launcher](https://github.com/YueZhou-oh/MindSpeed-LLM/blob/main/scillm_30b_a3b_pretrain_stage1.sh). The runner retains the source launchers' distributed-backend argument. Use the checkout's Ascend adaptation and verify HCCL in the trace. The new launcher omits production checkpoint saves and monitoring services. Reference studies: [Dash et al., SC26](https://sc26.supercomputing.org/proceedings/workshops/workshop_pages/ws_aihpc127.html), [Yin et al., IPDPS 2024](https://arxiv.org/abs/2402.00691).

Run `bash -n run_sciowl.sh && python3 -m unittest discover -v` to reproduce the CPU checks. They exercise launch arguments and file handling using a subprocess fixture. Hardware validation requires a real Ascend allocation, compatible dependencies, tokenizer and indexed data.

## Paired dense and MoE collection

From the repository root, enter `scripts/sciowl_profiling`. In the activated Ascend environment, export MS_REPO, DATA_ROOT, PROFILE_ROOT, NNODES, NODE_RANK, MASTER_ADDR and MASTER_PORT as above. Set DENSE_TOKENIZER and MOE_TOKENIZER to their matching checkpoint tokenizer directories. Run this block on each node of a two-node allocation. The distinct job IDs allow the two models to share the output root. The comm and memory passes have independent collection windows; inspect available storage before collecting all ranks.

```bash
(
  set -eu
  for model in dense moe; do
    if [ "$model" = dense ]; then export TOKENIZER_PATH="${DENSE_TOKENIZER:?}"; else export TOKENIZER_PATH="${MOE_TOKENIZER:?}"; fi
    bash run_sciowl.sh "$model" quick    "$model-smoke"
    bash run_sciowl.sh "$model" baseline "$model-base-r1"
    bash run_sciowl.sh "$model" comm     "$model-comm" --start 21 --end 24
    bash run_sciowl.sh "$model" memory   "$model-memory" --start 21 --end 22
  done
)
```

For a short capture at the **original Stage 1 batch size**, use `--batch-preset stage1` on the corresponding allocation (dense: 8 nodes, TP8, MBS4, GBS2048; MoE: 14 nodes, TP1/EP16, MBS1, GBS1792). Explicit --mbs and --gbs override the preset. Scheduler launch count, master host, network interface, CANN environment and node ranks come from your allocation. Start small with the controlled batch for the cross-model comparison.

| Workload | What to inspect in the trace | Follow-up comparison |
|---|---|---|
| Dense 8B | Attention and FFN kernels, TP collectives around the projections, gradient communication overlap and Muon update time | Compare TP4 and TP8 on the same allocation, with fixed batch and verified DP accumulation. Track critical-path time and peak HBM per rank. |
| MoE 30B-A3B | Router/permutation, dispatch, grouped expert GEMMs and combine. Inspect slowest EP rank and collective arrival order | Compare EP8 and EP16 on the same allocation. Pair early/late checkpoint routing counts with measured per-rank layer latency. |
| Both | Host launch gaps, data stalls, peak allocated/reserved memory and recomputation | Repeat the chosen intervention with profiling off for the speedup estimate. |

To produce a CSV of kernel totals, counts and duration shares for each worker export:

```bash
python3 analyze_kernels.py "$PROFILE_ROOT/dense-comm" > dense-kernels.csv
python3 analyze_kernels.py "$PROFILE_ROOT/moe-comm" > moe-kernels.csv
```

The CSV denominator is the sum of kernel durations in each export, including overlapping work. Use the multi-rank timeline for elapsed step time, collective dependencies and exposed communication. The parser expects CANN text export columns Name and Duration(us); inspect an unfamiliar schema before interpreting results.
