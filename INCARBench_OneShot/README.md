# INCAR generation with one fixed MgO example

This separate experiment covers all 192 five-decimal generation cases. The only prompt change is the appended worked example in the system message. Each target user message, ID, position in the dataset, reference and grading rule is the same as in the zero-shot run. The demonstration is a synthetic static calculation for a material absent from the test set. The settings illustrate the format and have not been convergence-tested. Use independent output directories for each experiment.

The exact system message is in system_prompt.txt. The two-message structure is compatible with the SciOWL evaluator and PCL. The example is already embedded in every request. No manual prompt editing or further data preparation is needed. The reference file is used only for scoring. The dataset contains no repair cases.

## Ascend with MindSpeed-LLM

Run from the MindSpeed-LLM repository root. All required experiment files are in this directory. Use the same Ascend environment, checkpoint iteration, tokenizer, batch size and generation budget. The runner defaults to the DPO checkpoint path used previously, a 1,024-token budget, batch size 1, eight NPUs and EP 8. It reads the latest iteration in CHECKPOINT. For a paired comparison, confirm it is still iteration 1. Override CHECKPOINT and TOKENIZER_PATH as needed. The launcher uses the repository evaluation entry point and its own data and scoring code. It needs no separate upstream installation.

```bash
python3 INCARBench_OneShot/incar_pcl.py check
MAX_EVAL_SAMPLES=8 bash INCARBench_OneShot/run_sciowl.sh
bash INCARBench_OneShot/run_sciowl.sh
```

The first eight cases include all four workflows. The full invocation starts a new run. Results appear under logs_incarbench/one_shot_mgo by default. With an external package location set MINDSPEED_ROOT to the repository root. If using SCORE=0 or rescoring later, use the bundled scorer with the actual run directory. For a pilot, append --limit 8.

```bash
python3 INCARBench_OneShot/score_sciowl.py --out PATH_TO_ONE_SHOT_RUN
```

## PCL alternative

Python 3.10+ with the standard library is sufficient for the client. Supply PCL_API_KEY locally or enter the key at the hidden prompt. These commands contact the PCL service and may consume quota. Pilot calls can be reused when continuing with the same settings.

```bash
python3 -u INCARBench_OneShot/incar_pcl.py run --model Qwen4-35B-A3B --limit 8
python3 -u INCARBench_OneShot/incar_pcl.py run --model Qwen4-35B-A3B
```

Outputs are under INCARBench_OneShot/runs_pcl. Use --all-models in place of --model for the five prior aliases. Thinking controls depend on gateway support. The client sends only the system and user messages and generation options. Use a fresh --out if request settings change. The score subcommand works offline with the same model, limit and output directory.

## Reading the results

Start with metrics.csv, copy_audit.csv and incar_generation_summary.json. The summary includes workflow breakdowns. The grading functions match the zero-shot benchmark. Report this run as one-shot. The following additional diagnostics do not modify official scores.

- demo_copy_pct measures the percentage of answered cases whose extracted tag-value dictionary matches the MgO example after the upstream parser normalizes it. A high value signals copying. Partial copies can still pass undetected.
- lattice_copy_pct and poscar_copy_pct check for the input lattice or full POSCAR in the reply after removing leading comment markers and normalizing whitespace.
- required_tag_present_pct counts replies with at least one parsed required key for the target. The value need not be correct.
- minimum_task_runnable_pct is a rule check. No VASP calculation runs.

baselines.csv contains the previous SciOWL DPO iteration 1 zero-shot metrics from the uploaded responses and an intentionally trivial control that submits the MgO answer for every target. The constant answer earned 59.76% must-match but passed only 26/192 runnable checks, all static. Compare the per-workflow metrics and sample answers, especially relaxation, band and DOS cases. A single static example may favor static tasks. The two baselines are separate from any new model evaluation. A must-match score near 60% can result from repeating the example verbatim. Check demo_copy_pct and the runnable rate together.

## Verification

```bash
(cd INCARBench_OneShot && sha256sum -c SHA256SUMS)
python3 -B INCARBench_OneShot/verify.py
```

The verification script checks each prompt and reference, then compares reference-answer replay and the constant demonstration control in a temporary directory. It also verifies that the PCL payloads contain only the target messages and generation options. It needs no API key, accelerator or network access.

The package was checked against all 192 prior IDs, reference records and user messages. A CPU replay using the SciOWL evaluation loop, a test tokenizer and saved reference answers verified the pilot and full paths. A local mock chat server verified the PCL request payloads and scoring. The one-shot prompt has not been run against a live model here. No live one-shot metrics are included.
## Provenance and validation

This experiment uses the generation portion of the reconstructed 192 + 576 release. The original repository supplies the definitions, index files, normalizer, repair generator, prompt templates and scoring code. A separate public dataset preserves the original 192 inputs under standard__ case IDs. Only that matching subset was used. The separate 500-case study's revised scoring rules and sanitized references were excluded.

- [Shao et al., INCARBench](https://arxiv.org/abs/2606.23571), [source 950f255](https://github.com/liuzhiyangnku/incarbench/tree/950f255206a425c20d9ca52f800af625995357ef). See provenance/INCARBench_LICENSE.txt for the MIT license. The scorer directory contains the original utilities required for scoring. The reconstruction provided the missing load_json import to the upstream synchronization function at build time.
- [VASPINCAR-Gen dataset](https://github.com/zxy-boop/VASPINCAR-Gen/tree/8ed887513f4ecdce75942290c3232a357f33feff), [Fine-Tuning Small Language Models for Reliable VASP INCAR Generation](https://arxiv.org/abs/2608.05387). The structures, MP input records and source metadata come from the standard subset. Data attribution and license are in provenance/Data_LICENSE.txt and provenance/NOTICE.md. The adapted data is provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Materials Project](https://materialsproject.org/about/citing), Jain et al., APL Materials 1, 011002 (2013), [doi:10.1063/1.4812323](https://doi.org/10.1063/1.4812323). See provenance/cases.csv for material IDs, task IDs, source paths and the original file hashes.
- [SciOWL evaluation adapter](https://github.com/YueZhou-oh/MindSpeed-LLM/commit/c616c17015917e293e48a92286c2a934a7ebf3d0). incar_pcl.py adapts its offline scoring interface to use this directory.

For each case the source metadata, POSCAR, raw MP INCAR and original reference file matched the source manifest. We removed the standard__ ID prefix, reapplied the original 192-case definitions to the raw MP parameters and generated the reference INCARs. Before the formatting changes, all 192 matched the published INCAR_reference_original files byte for byte. No repair data is included in this experiment.
