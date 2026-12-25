"""CPU-only tests. Set INCARBENCH_ROOT to run the official builder/scorer integration."""
import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mindspeed_llm.tasks.evaluation.eval_impl.incarbench_eval import run_incarbench, TASKS


class Tokenizer:
    chat_template = "test"
    eos_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, enable_thinking, add_generation_prompt):
        if tokenize or enable_thinking or not add_generation_prompt:
            raise AssertionError("Wrong template options")
        return "\n".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens):
        return list(text.encode())

    def decode(self, tokens, skip_special_tokens):
        return bytes(tokens).decode()


class Replay:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.prompts = []

    def eval(self):
        pass

    def generate(self, prompts, **options):
        if options["do_sample"] or options["include_input"] or options["detokenize"]:
            raise AssertionError("Expected greedy completion IDs")
        self.prompts.extend(bytes(p).decode() for p in prompts)
        ids = [(list(next(self.replies).encode()) + [0])[:options["max_new_tokens"]] for _ in prompts]
        return ids[0] if len(ids) == 1 else ids


class IncarTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.out = self.data / "run"
        self.args = SimpleNamespace(
            task=list(TASKS), task_data_path=[self.data], incarbench_output_dir=self.out,
            evaluation_batch_size=2, max_eval_samples=None, broadcast=False,
            max_new_tokens=1024, seq_length=16384, max_position_embeddings=32768,
            no_chat_template=False, prompt_type=None, hf_chat_template=False, load="cpu-test")
        for task in TASKS:
            messages = [dict(role="system", content="VASP"), dict(role="user", content=task)]
            digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
            (self.data / f"{task}.jsonl").write_text("".join(
                json.dumps(dict(id=str(i), fingerprint="test", prompt_sha256=digest, messages=messages)) + "\n"
                for i in range(3)))

    def test_batch_eos_and_rank(self):
        self.args.max_new_tokens = 8
        for rank in [1, 0]:
            model = Replay(["NSW=0", "", "ENCUT=520"] * 2)
            self.assertTrue(run_incarbench(self.args, model, Tokenizer(), rank))
            self.assertEqual(len(model.prompts), 6)
            if rank:
                self.assertFalse(self.out.exists())
        for task in TASKS:
            rows = list(map(json.loads, (self.out / f"{task}_raw.jsonl").read_text().splitlines()))
            self.assertEqual([x["content"] for x in rows], ["NSW=0", "", "ENCUT=52"])
            self.assertEqual(rows[-1]["finish_reason"], "length")
        with self.assertRaises(FileExistsError):
            run_incarbench(self.args, Replay([]), Tokenizer(), 0)

    def test_dispatch_limit_and_preflight(self):
        self.args.task = ["ANI"]
        self.assertFalse(run_incarbench(self.args, None, None, 0))
        self.args.task.append(TASKS[0])
        with self.assertRaises(ValueError):
            run_incarbench(self.args, None, None, 0)
        self.args.task = [TASKS[0]]
        self.args.max_eval_samples = 1
        self.args.seq_length = 1025
        with self.assertRaisesRegex(ValueError, "capacity"):
            run_incarbench(self.args, Replay([]), Tokenizer(), 0)
        self.args.seq_length = 2048
        self.args.no_chat_template = True
        model = Replay(["NSW=0"])
        run_incarbench(self.args, model, Tokenizer(), 0)
        self.assertEqual(len(model.prompts), 1)

    def test_launcher(self):
        # Capture the real launcher's argv without starting torch.distributed.
        runner = self.data / "torchrun"
        runner.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$OUTPUT_DIR/argv"\n')
        runner.chmod(0o755)
        (self.data / "latest_checkpointed_iteration.txt").write_text("42\n")
        env = dict(os.environ, PATH=str(self.data) + os.pathsep + os.environ["PATH"],
                   CHECKPOINT=str(self.data), OUTPUT_DIR=str(self.out), DATA_ROOT=str(self.data),
                   SCORE="0", MAX_EVAL_SAMPLES="3", USE_KV_CACHE="1", NNODES="1", NPUS_PER_NODE="8",
                   TP="1", PP="1", EP="8")
        command = ["bash", "scripts/evaluate_incarbench_moe.sh"]
        subprocess.run(command, env=env, check=True)
        argv = (self.out / "argv").read_text().splitlines()
        start = argv.index("--task") + 1
        self.assertEqual(argv[start:start + 2], list(TASKS))
        self.assertEqual(argv[argv.index("--max-eval-samples") + 1], "3")
        self.assertIn("--use-kv-cache", argv)
        self.assertNotEqual(subprocess.run(command + ["bad_task"], env=env).returncode, 0)

    @unittest.skipUnless(os.getenv("INCARBENCH_ROOT"), "requires official INCARBench scripts")
    def test_official_pipeline(self):
        # Use released case definitions with synthetic MP inputs. No external calls.
        upstream = Path(os.environ["INCARBENCH_ROOT"]).resolve()
        with patch.object(sys, "path", [str(upstream / "scripts"), *sys.path]):
            import build_incar_generation_benchmark as builder
            from scripts.incarbench_sciowl import build, prepare, score_task, TASKS as counts

            def seed(row, **kwargs):
                relax = row["task_type"] == "geometry_relax"
                params = dict(ENCUT=520, EDIFF=1e-5, ISMEAR=1, SIGMA=0.2, ISYM=0,
                              ISPIN=2, MAGMOM=1, NSW=50 if relax else 0,
                              IBRION=2 if relax else -1, ICHARG=11, LSORBIT=True)
                return dict(source_kind="mp", raw_incar_params=params, reference_source={},
                            selected_task_id="fixture", selected_calc_type="fixture",
                            formula_pretty=row["formula"], structure="SYNTHETIC POSCAR")

            with contextlib.redirect_stdout(io.StringIO()), patch.dict(os.environ, MP_API_KEY="fixture"), \
                    patch.object(builder, "fetch_seed_data", seed), \
                    patch.object(builder, "to_poscar_string", str):
                build(upstream, self.data)
            prepare(upstream, self.data)
            replies = []
            for task, count in counts.items():
                rows = list(map(json.loads, (self.data / f"{task}.jsonl").read_text().splitlines()))
                self.assertEqual(len(rows), count)
                for row in rows:
                    case = self.data / f"{task}_benchmark/cases" / row["id"]
                    prompt = row["messages"][1]["content"]
                    self.assertIn("SYNTHETIC POSCAR", prompt)
                    if task == "incar_repair":
                        self.assertNotIn("__repair__", prompt)
                        self.assertIn((case / "inputs/INCAR_bad").read_text().strip(), prompt)
                    else:
                        self.assertNotIn("ENCUT", prompt.split("POSCAR:")[-1])
                    replies.append((case / "inputs/INCAR_reference").read_text())
            run_incarbench(self.args, Replay(replies), Tokenizer(), 0)
            for task, count in counts.items():
                scores = score_task(upstream, self.data, self.out, task, "fixture", None)
                self.assertEqual(scores["graded"], count)
                self.assertEqual(scores["missing"], 0)
                root = self.data / f"{task}_benchmark"
                candidate = "INCAR_fixed" if task == "incar_repair" else "INCAR_final"
                for folder in (self.out / task).iterdir():
                    target = root / "cases" / folder.name / "model_outputs/fixture"
                    target.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(folder / candidate, target / candidate)
                subprocess.run([sys.executable, str(upstream / f"scripts/score_{task}_batch.py"),
                                "--benchmark-root", str(root), "--model-name", "fixture"], check=True)
                actual = json.loads((self.out / f"{task}_summary.json").read_text())
                expected = json.loads((root / "leaderboards/fixture_summary.json").read_text())
                for summary in [actual, expected]:
                    summary.pop("generated_at_utc", None)
                self.assertEqual(actual, expected)
            subprocess.run([sys.executable, "scripts/incarbench_sciowl.py", "score",
                            "--upstream", str(upstream), "--data", str(self.data),
                            "--out", str(self.out), "--model", "fixture"], check=True)
            with (self.out / "metrics.csv").open() as stream:
                metrics = list(csv.DictReader(stream))
            self.assertEqual([int(r["graded"]) for r in metrics], [192, 576])
            path = self.out / "incar_repair_raw.jsonl"
            first = json.loads(path.read_text().splitlines()[0])
            case = self.data / "incar_repair_benchmark/cases" / first["id"]
            first["content"] = (case / "inputs/INCAR_bad").read_text()
            path.write_text(json.dumps(first) + "\n")
            result = score_task(upstream, self.data, self.out, "incar_repair", "fixture", 3)
            self.assertEqual(result["missing"], 2)
            self.assertLess(result["target_fix_rate"], 100)
            path.write_text(json.dumps(dict(first, fingerprint="wrong")) + "\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                score_task(upstream, self.data, self.out, "incar_repair", "fixture", 3)
            path.write_text((json.dumps(first) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                score_task(upstream, self.data, self.out, "incar_repair", "fixture", 3)


if __name__ == "__main__":
    unittest.main()
