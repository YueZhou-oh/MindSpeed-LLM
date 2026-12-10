# Mol-Instructions: Original SFT prompts + Qwen3 no-thinking evaluation

This is a MindSpeed-LLM / Ascend NPU evaluation bundle for **your original 6,987-sample Mol-Instructions test.jsonl**. It loads a Qwen3-based instruction-finetuned checkpoint, generates predictions over all six tasks, and saves individual predictions and metric summaries.

**This version removes all OpenCompass-generated prompts.** It uses the original SFT inputs and the Qwen3 chat template with thinking explicitly disabled.

## Exactly which input is sent to the model?

For a dataset record with `instruction`, `input`, and `output`, the evaluation constructs:

```python
user_content = '\n'.join(
    part for part in (instruction.strip(), input.strip()) if part
)
messages = [{'role': 'user', 'content': user_content}]
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
```

No system message, OpenCompass hint, `Question:`, `Answer:`, `<SELFIES>` request, or `\\boxed{}` request is added. `output` is **never shown to the model**; it is the reference used by the scorer.

Qwen3 reasoning is disabled using `enable_thinking=False` on the tokenizer, and generation defaults to greedy (`do_sample=False`). The program refuses a prompt containing an unclosed `<think>` tag, rather than silently accepting a potentially thinking-enabled prompt. A model trained to generate reasoning can still emit it despite these settings; raw predictions and extracted final responses are saved for inspection.

The launcher passes `--no-chat-template` because the HF Qwen3 template has **already been rendered**, preventing a second template from being applied. Inference uses `model.generate([prompt], ...)` directly and does not use the `LLMChat` Yes/No next-token accuracy wrapper from the common-sense evaluation script.

## Installation on your NPU environment

Transfer the ZIP to the NPU host. Use the same conda environment and Ascend toolkit as your existing `evaluate_common_sense.sh`.

Additional dependencies for **scoring** (can run on CPU on a separate machine):

```bash
pip install 'selfies>=2.1,<3' 'rdkit>=2023.9' 'nltk>=3.8,<4'
python -m nltk.downloader wordnet
```

For offline aarch64 servers, install from locally transferred wheels or use a separate CPU machine to score the saved `predictions.jsonl`.

## Run a six-task smoke test (8 NPUs, Qwen3-8B)

```bash
unzip mol_instructions_eval_sft_no_think.zip
cd mol_instructions_eval_sft_no_think

export MINDSPEED_REPO=/dpc-zhouy/zhouy/MindSpeed-LLM
export MODEL_NAME=SciLLM-Instruct-8B
export CHECKPOINT=/dpc-zhouy/zhouy/ckpts/$MODEL_NAME
export TOKENIZER_PATH=/dpc-zhouy/zhouy/ckpts/Qwen3-8B
export DATA_PATH="$PWD/test.jsonl"
export MAX_SAMPLES_PER_TASK=5
export OUTPUT_DIR="$PWD/results_smoke"

bash evaluate_mol_instructions.sh
```

To evaluate all samples, unset the limit and use **a new output directory**:

```bash
unset MAX_SAMPLES_PER_TASK
export OUTPUT_DIR="$PWD/results_full"
bash evaluate_mol_instructions.sh
```

The source shell script assumes `NNODES=1`, `NPUS_PER_NODE=8`, `TP=8`, `PP=1`, BF16, and Qwen3-8B dimensions. If you use **Qwen3-30B-A3B MoE**, replace the 8B architecture and parallelism flags with the correct values from your own training recipe. It requires `world_size == TP * PP` for this data-parallel-free inference implementation.

## Scoring: SFT-native and OpenCompass-strict

Because the original SFT prompts **do not request special wrappers**, a correctly finetuned model can return bare SELFIES such as `[C][C][O]` and plain numeric values such as `0.2756`. The original OpenCompass evaluator expects tagged molecular outputs and boxed numeric outputs. Applying its exact output-extraction rules unchanged to an SFT-native response can produce incorrect or zero scores.

Therefore, **both scores are saved**:

- **`score` (primary, SFT-native):** For FS/MG/RP/RS, untagged predictions are interpreted as SELFIES and decoded using `selfies.decoder`, then compared to the decoded SELFIES reference with Morgan fingerprint (radius=2, fpSize=2048) Tanimoto × 100. Explicit `<SELFIES>` and `<SMILES>` tags remain supported. For PP, tagged or *bare numeric* results are accepted and MAE is computed. MC uses the exact same `nltk` METEOR as OpenCompass.
- **`opencompass_strict_score` (diagnostic):** Runs the original OpenCompass-style prediction extraction on the original output, without rewriting the user's prompts or adding output tags. It can assign misleading scores to untagged SELFIES because it may interpret raw SELFIES as SMILES, or miss plain PP numbers entirely.

The underlying scientific metrics are unchanged; **the native output-extraction protocol is intentionally different** from OpenCompass. Since the prompts and response parsing differ, neither score should be described as a reproduced Intern-S2 result. The overall published Mol-Instructions composite normalization has not been verified, so **no overall score is computed**.

### Results written under `OUTPUT_DIR`

- `predictions.jsonl` — one row per test sample with input, original output reference, rendered Qwen3 prompt, generation, and status.
- `scored_predictions.jsonl` — primary native metric and a separate `opencompass_strict` object for each example.
- `summary.csv` — per-task sample count, primary score, strict diagnostic score, validity and number extraction rates.
- `summary.json` — same metrics plus metadata and failure diagnostics; `overall=null`.
- `manifest.json` — dataset SHA256, checkpoint path/iteration, architecture, explicit no-thinking prompt protocol, and sampling settings.
- `inference_node_0.log`, `scoring.log` — run logs.

All 6,987 records are in the included `test.jsonl`: MG=1,000; MC=1,000; FS=1,000; RP=1,000; RS=1,000; PP=1,987. `MAX_SAMPLES_PER_TASK=5` selects 5 per task for a 30-sample smoke run.

**Resume:** Rerun with the same `OUTPUT_DIR` and exactly the same dataset, checkpoint, tokenizer, and prompt settings. Predictions already written are skipped. Switching from an older OpenCompass-prompt run to this version requires a **new output directory**; the manifest intentionally prevents unsafe mixing of the two protocols.

## Score predictions separately on a CPU machine

```bash
python score_mol_instructions.py \
    --data-path test.jsonl \
    --predictions results_full/predictions.jsonl \
    --output-dir results_full
```

If your inference machine does not have SELFIES, RDKit, or NLTK/WordNet installed, run `score_mol_instructions.py` on another system after transferring the predictions file.

## Tests

```bash
python -m unittest discover -s tests -v
bash -n evaluate_mol_instructions.sh
```

## References

- MindSpeed source evaluation script: https://github.com/YueZhou-oh/MindSpeed-LLM/blob/main/evaluate_common_sense.sh
- OpenCompass Mol-Instructions metric implementation: https://github.com/open-compass/opencompass/blob/main/opencompass/datasets/mol_instructions_chem.py
- Intern-S1-Pro evaluation example: https://github.com/open-compass/opencompass/blob/main/examples/eval_intern_s1_pro.py
