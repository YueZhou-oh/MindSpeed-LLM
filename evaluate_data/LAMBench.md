# Molecular energy evaluation

The three tasks estimate total potential energy in eV at the supplied XYZ geometry. Each request uses the original system and user messages from an `energy_v1` build of `lambench_llm_json.py`. The evaluator appends the same JSON output instruction used for API inference. It never sends reference energies to the model.

| Task and directory | Requests | Unique frames | Atoms per frame |
| --- | ---: | ---: | ---: |
| AIMD_chig | 942 | 942 | 166 |
| MD22 | 1,000 | 1,000 | 42–118 |
| ANI | 997 | 997 | 3–50 |

Each directory contains `requests.jsonl` and `references.jsonl`. The split preserves the input rows byte for byte. Concatenating like-named files in the table order recovers the original build. The two original SHA-256 digests are

```text
f8849386142b0ddacf8f41df40517280afd8b67cdd6503c48c57d24c22619a1c  requests.jsonl
a1a662a303497488ea4bc8a13ac9f0fa2c0f4dbaf7c7e10f6451041592f3dedb  references.jsonl
```

This is a supplied subset of [LAMBench molecular test data](https://aissquare.com/datasets/detail?pageType=datasets&name=LAMBench-TestData-v3&id=364). The metrics below evaluate LLM predictions in this subset. They do not reproduce the normalized LAMBench leaderboard. Keep both the prompts and released labels out of training data for models evaluated on these frames.

## Launch

Use the repository's MindSpeed and Megatron environment and a **Megatron checkpoint** for the 48-layer Qwen3-style 30B-A3B MoE. The launcher follows `scripts/evaluate_common_sense_moe_1.sh` with 2 nodes × 8 NPUs, TP=1, PP=1, CP=1 and EP=16. Run from the repository root. Set the same paths and master address on both nodes. Use the network interface appropriate to the cluster. If the environment is already active, set `SETUP_ASCEND=0`.

```bash
export CHECKPOINT=/path/to/megatron/checkpoint
export TOKENIZER_PATH=/path/to/Qwen3-30B-A3B
export MODEL_NAME=SciLLM-base-30B-A3B
export MASTER_ADDR=10.1.0.230
export OUTPUT_DIR=logs/lambench/smoke
```

Run the following commands concurrently, one on each node. The limit applies independently to each task.

```bash
# First node
NODE_RANK=0 MAX_EVAL_SAMPLES=2 bash scripts/evaluate_lambench_moe_1.sh
# Second node
NODE_RANK=1 MAX_EVAL_SAMPLES=2 bash scripts/evaluate_lambench_moe_1.sh
```

Repeat on both nodes without `MAX_EVAL_SAMPLES` and with a fresh `OUTPUT_DIR` for all 2,939 requests. The launcher runs in the foreground. It writes a log per node and rank zero writes the scores. Pass task names as positional arguments to evaluate a subset, for example `bash scripts/evaluate_lambench_moe_1.sh MD22 ANI`. The task list and generation settings must match on every node.

The default data root is `evaluate_data`. To use another build, set `DATA_ROOT=/path/to/llm_runs/demo` on each node. No conversion is needed. For direct `evaluation.py` usage, include these options alongside the model arguments.

```bash
--task AIMD_chig MD22 ANI \
--task-data-path evaluate_data \
--lambench-output-dir logs/lambench/run1 \
--evaluation-batch-size 1 --seq-length 16384 --max-new-tokens 128 --use-kv-cache
```

- Names are case-insensitive. Supply one shared root or one directory per task in the same order. Use a separate launch for unrelated tasks.
- The evaluator matches references by dataset and frame, with one prediction per unique request ID. Multiple prompt versions for one frame reuse its label. A duplicate ID, duplicate reference, missing label or nonfinite label fails the run.
- The default uses the tokenizer chat template with thinking disabled where supported. For plain completion models set `NO_CHAT_TEMPLATE=1`. Avoid `--hf-chat-template` and `--prompt-type` because the evaluator supplies token IDs directly.
- Override `SEQ_LENGTH`, `MAX_NEW_TOKENS`, `BATCH_SIZE`, or `USE_KV_CACHE` when needed. The prompt and generation budget must fit the configured sequence length and the 32,768-position limit. Long prompts fail with their request ID instead of losing coordinates. Larger batches increase the memory footprint.
- The launch script assumes the same parallel layout as the checkpoint. Set `NODE_RANK`, `NNODES`, `NPUS_PER_NODE`, `TP`, `PP`, `EP` and `MASTER_PORT` as required by the deployment.

## Outputs

The default results directory is `logs/lambench/<MODEL_NAME>_iter_<iteration>/`. Choose a different `OUTPUT_DIR` for each experiment. Reusing a directory replaces its metrics and selected task predictions.

- `metrics.csv` has one row per task. RMSE and MAE use total eV. Output validity is the percentage of attempted requests with an accepted energy. Only valid predictions enter the errors and Pearson correlation (PCC). Undefined values are blank, including PCC for fewer than two valid pairs or a constant vector.
- `<task>_predictions.jsonl` contains IDs, frame, prompt index, atom count, reference, prediction and status. The parser accepts numeric JSON and unambiguous eV variants. An answer without EOS within the budget, multiple alternatives or incompatible units yields a null prediction. Only the generated completion is parsed.
- To plot every valid pair, run `python scripts/plot_lambench.py "$OUTPUT_DIR"` with NumPy and Matplotlib. This creates `all_samples.png`, `all_samples.pdf` and a PNG/PDF scatterplot for each task. Correlations are computed within each task.

## CPU tests

```bash
TRAINING_BACKEND=cpu python -m unittest discover -s tests/ut/evaluation -p test_lambench.py -v
```

These tests use a fake model and exercise the actual dataset files. They require NumPy and do not load model weights.

## Replay generated responses on CPU

Use a fresh OUTPUT_DIR for every inference run. Reusing a directory replaces task files.
Rank zero flushes each response to TASK_raw.jsonl before scoring. The archive includes
all returned token_ids and raw_output (including special tokens), content for scoring
(before EOS and within the generation budget), finish_reason, token budget, prompt
length, request identifiers and reference energy. The original messages remain in
requests.jsonl, indexed by id. Old prediction-only files cannot recover discarded text.

Run from the repository root with Python 3.9+ and NumPy after generation finishes.

```bash
python scripts/reparse_lambench.py "$OUTPUT_DIR"
python scripts/reparse_lambench.py "$OUTPUT_DIR" --recover-complete-json
```

The first command writes reparsed/metrics.csv and per-task predictions. The second
writes reparsed_recovered/ and additionally accepts a complete single numeric
energy_eV JSON object when EOS was missing. It reports the recovery count separately.
Both keep conflicting values invalid, accept identical repeated numeric JSON lines
and preserve the original files. Use raw_line (one-based) to audit any prediction.
Metrics cover recorded responses only. Check counts against the table for full runs.
