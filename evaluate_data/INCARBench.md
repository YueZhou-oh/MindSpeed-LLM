# INCARBench for SciOWL

## One-shot generation with prepared data

For the [fixed MgO demonstration](../INCARBench_OneShot/README.md), run the following commands from the repository root. The 192 generation cases, reference data and CPU scorer are included. This experiment requires no Materials Project key or additional checkout.

```bash
python3 INCARBench_OneShot/incar_pcl.py check
MAX_EVAL_SAMPLES=8 bash INCARBench_OneShot/run_sciowl.sh
```

The system message contains one example. The target user questions and grading rules are unchanged. Use the one-shot launcher and scorer together because the prompt fingerprints differ. The two-task zero-shot workflow follows below.

## Zero-shot generation and repair

[INCARBench](https://github.com/liuzhiyangnku/incarbench) evaluates VASP configuration writing. The two task names work directly with `evaluation.py --task`. Run them separately from LAMBench and commonsense tasks.

| Task | Cases | Model input and expected output |
| --- | ---: | --- |
| `incar_generation` | 192 | Given a calculation goal, material information and POSCAR, write a complete INCAR. |
| `incar_repair` | 576 | Given the goal, POSCAR and a draft INCAR, return the full corrected file. Each generation case has a task-driven variant, a material-driven variant and a clean control. |

The calculation types cover static SCF, geometry relaxation, line-mode bands and DOS NSCF. The official prompt functions supply the system and user messages. The model receives no grading metadata or separate reference answer. Clean controls deliberately present a correct draft.

## Prepare the data once

Run from the MindSpeed-LLM root. Use a trusted copy of the upstream code for preparation and scoring. The tested revision supplies case definitions and indexes. Its public checkout alone lacks the complete structures and reference files.

```bash
git clone https://github.com/liuzhiyangnku/incarbench.git third_party/incarbench
git -C third_party/incarbench checkout --detach 950f255206a425c20d9ca52f800af625995357ef
```

**Option A — build from Materials Project.** Use a connected CPU machine with Python 3.11. This isolates Materials Project dependencies from the Ascend environment. Run the following in Bash.

```bash
python3.11 -m venv .venv-incar
.venv-incar/bin/python -m pip install mp-api pymatgen
(
    read -rsp 'Materials Project API key> ' MP_API_KEY
    echo
    export MP_API_KEY
    .venv-incar/bin/python scripts/incarbench_sciowl.py build --upstream third_party/incarbench
)
```

The builder skips complete generation cases, derives the repair variants and exports both JSONL files. Rerun after a network interruption. Keep the resulting case trees for reproducible scores. A live database snapshot can change. If a lookup fails or a released case ID differs, check the upstream revision and data source or use a prebuilt snapshot. The adapter does not substitute another material.

**Option B — use existing complete cases.** Place the two official directories `incar_generation_benchmark/cases/` and `incar_repair_benchmark/cases/` under `evaluate_data/INCARBench/`, retaining the metadata, scoring files, manifests and inputs. Then export the prompts without a key.

```bash
python3 scripts/incarbench_sciowl.py prepare --upstream third_party/incarbench
```

Both options write `incar_generation.jsonl` and `incar_repair.jsonl` under `evaluate_data/INCARBench/`. For a different location use `--data PATH` during preparation and scoring and `DATA_ROOT=PATH` during inference. Keep generated data local. For an offline cluster copy the prepared directory and pinned upstream checkout. Inference alone needs just the two JSONL files and the MindSpeed environment.

## Run on Ascend

Activate your normal MindSpeed and CANN environment. The launcher targets the SciOWL Qwen3 30B-A3B MoE configuration with eight NPUs, EP 8, TP 1, PP 1, BF16, KV cache and batch size 1. Override the paths if needed. The checkpoint must use MindSpeed format with `latest_checkpointed_iteration.txt`.

```bash
export CHECKPOINT=/ai4s-a800/zhouy/ckpts/SciOWL-Instruct-DPO-30B-A3B-ep8
export TOKENIZER_PATH=/ai4s-a800/zhouy/ckpts/Qwen3-30B-A3B
MAX_EVAL_SAMPLES=3 OUTPUT_DIR=logs/incarbench/pilot bash scripts/evaluate_incarbench_moe.sh
```

Check the six raw completions, token counts and scores before a full run. Use a fresh output directory each time. The launcher also accepts a single task.

```bash
bash scripts/evaluate_incarbench_moe.sh
# Alternatively, run repair alone
bash scripts/evaluate_incarbench_moe.sh incar_repair
```

The evaluator applies the tokenizer chat template once with thinking disabled and generates greedily. Use `NO_CHAT_TEMPLATE=1` for plain input. The default `SEQ_LENGTH=8192` includes the `MAX_NEW_TOKENS=1024` output budget. Every selected prompt is tokenized before decoding starts. Oversized prompts fail with the case ID and required length. Increase the sequence length within the checkpoint limit, or reduce the output budget. No POSCAR lines are cropped.

## Inspect and rescore

Rank zero saves `<task>_raw.jsonl` with the raw decoding, token IDs, cleaned content, finish reason, prompt length, checkpoint and case fingerprint. The launcher normally scores both tasks after inference. Set `SCORE=0` to defer scoring, `INCARBENCH_ROOT` for a different checkout or `CPU_PYTHON` for a separate scoring interpreter.

```bash
python3 scripts/incarbench_sciowl.py score --upstream third_party/incarbench \
    --out logs/incarbench/pilot --model SciOWL-Instruct-DPO-30B-A3B-ep8 --limit 3
```

Omit `--limit` for full runs. Use the same limit as the pilot for comparisons. Without a limit, absent rows count as missing. Duplicate, unexpected and mismatched case fingerprints fail validation. Rescoring replaces derived files and preserves the raw archives.

- `metrics.csv` includes coverage, empty responses, length stops and the official mean scores. Generation reports required semantic and policy matches, optional matches and extra keys. Repair reports target fixes, preservation, format cleanliness and the total repair score.
- `<task>_summary.json` contains the upstream summary and subgroup breakdowns. Missing candidates are excluded from graded averages. Empty and length-limited responses go through the official extractor and scorer. Check these counts alongside each mean.
- `<task>/<case_id>/` contains the extracted `INCAR_final` or `INCAR_fixed` and `grade.json` for answered cases. The runnable percentage is a rule-based check of answered cases. No VASP simulation runs.

## Verify on CPU

```bash
INCARBENCH_ROOT=third_party/incarbench TRAINING_BACKEND=cpu \
    python3 -m unittest discover -s tests/ut/evaluation -p test_incarbench.py -v
```

The integration test uses the released definitions with synthetic material inputs and replayed responses. It compares the two summaries against separate invocations of both official batch scorers, ignoring timestamps. The launcher test captures arguments with a stub torchrun. These checks need no MP key or accelerator. Run the pilot above to verify a real checkpoint.

Reference: [Shao et al., INCARBench](https://arxiv.org/abs/2606.23571).
