"""CPU tests with a deterministic stand-in for the MindSpeed generation interface."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mindspeed_llm.tasks.evaluation.eval_impl.lambench_eval import (
    encode_request, load_task, run_lambench, task_paths,
)
from mindspeed_llm.tasks.evaluation.eval_utils.lambench_energy import parse_prediction, summarize


class Tokenizer:
    eos_token_id = 0
    chat_template = "test"

    def __init__(self):
        self.turns = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_options = kwargs
        self.turns.append([m["role"] for m in messages])
        text = "".join(f"<{m['role']}>{m['content']}\n" for m in messages)
        return text + ("<assistant>" if kwargs["add_generation_prompt"] else "")

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, tokens, skip_special_tokens=True):
        return bytes(tokens).decode()


class Model:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.seen = []

    def eval(self):
        pass

    def generate(self, prompts, **kwargs):
        self.seen.extend(bytes(p).decode() for p in prompts)
        self.generation_options = kwargs
        replies = [list(next(self.replies).encode()) + [0] for _ in prompts]
        return replies[0] if len(replies) == 1 else replies


class TestLamBench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(
            task=["ani"], task_data_path=[self.root], max_eval_samples=None,
            evaluation_batch_size=2, max_new_tokens=64, broadcast=False,
            seq_length=16384, max_position_embeddings=32768,
            prompt_type=None, hf_chat_template=False, no_chat_template=False,
            lambench_output_dir=self.root / "outputs",
        )
        self.requests = [
            dict(id=f"ANI/{frame}/p{i}", frame=frame, task="energy_v1", dataset="ANI",
                 natoms=1, prompt=i, messages=[dict(role="system", content="energy"),
                                             dict(role="user", content="XYZ H 0 0 0")])
            for i, frame in enumerate(["a", "b", "a"])
        ]
        self.gold = [dict(frame="b", dataset="ANI", energy_eV=-321.123),
                     dict(frame="a", dataset="ANI", energy_eV=-789.456)]
        self.write("requests", self.requests)
        self.write("references", self.gold)

    def write(self, name, rows):
        (self.root / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def test_join_batch_parse_and_metrics(self):
        model = Model(['{"energy_eV":-789.456}', 'Energy: -319.123 eV', 'invalid'])
        tokenizer = Tokenizer()
        self.assertTrue(run_lambench(self.args, model, tokenizer, 0))
        self.assertFalse(model.generation_options["return_output_log_probs"])
        self.assertFalse(tokenizer.template_options["enable_thinking"])
        self.assertEqual(len(model.seen), 3)
        for text in model.seen:
            self.assertIn("XYZ H 0 0 0", text)
            self.assertNotIn("-321.123", text)
            self.assertNotIn("-789.456", text)
        out = self.args.lambench_output_dir
        with (out / "metrics.csv").open() as stream:
            result, = csv.DictReader(stream)
        self.assertAlmostEqual(float(result["MAE (eV)"]), 1)
        self.assertAlmostEqual(float(result["RMSE (eV)"]), math.sqrt(2))
        self.assertAlmostEqual(float(result["PCC"]), 1)
        self.assertAlmostEqual(float(result["Output Validity (%)"]), 200 / 3)
        records = [json.loads(line) for line in (out / "ANI_predictions.jsonl").read_text().splitlines()]
        self.assertEqual([r["reference_eV"] for r in records], [-789.456, -321.123, -789.456])
        self.assertIsNone(records[2]["prediction_eV"])

    def test_worker_generates_without_writing(self):
        model = Model(["1"])
        self.args.max_eval_samples = 1
        self.args.no_chat_template = True
        run_lambench(self.args, model, Tokenizer(), 1)
        self.assertEqual(len(model.seen), 1)
        self.assertFalse(self.args.lambench_output_dir.exists())

    def test_chat_mode_independent_prompts(self):
        self.args.task = ["chat"]
        self.args.lambench_tasks = ["ANI"]
        tokenizer = Tokenizer()
        model = Model(["-4", "-5", "-6"])
        self.assertTrue(run_lambench(self.args, model, tokenizer, 0))
        self.assertEqual(tokenizer.turns, [["system", "user"]] * 3)
        self.assertFalse(tokenizer.template_options["enable_thinking"])
        for prompt in model.seen:
            self.assertTrue(prompt.startswith("<system>"))
            self.assertIn("<user>XYZ H 0 0 0", prompt)
            self.assertTrue(prompt.endswith("<assistant>"))
            self.assertEqual(prompt.count("<assistant>"), 1)
            self.assertNotIn("-789.456", prompt)
        self.assertTrue((self.args.lambench_output_dir / "ANI_predictions.jsonl").is_file())

    def test_chat_rejects_missing_template_and_conflicting_flags(self):
        self.args.task = ["chat"]
        tokenizer = Tokenizer()
        with self.assertRaisesRegex(ValueError, "--lambench-tasks"):
            run_lambench(self.args, Model([]), tokenizer, 0)
        self.args.lambench_tasks = ["ANI"]
        self.args.hf_chat_template = True
        with self.assertRaisesRegex(ValueError, "second template"):
            run_lambench(self.args, Model([]), tokenizer, 0)
        self.args.hf_chat_template = False
        self.args.no_chat_template = True
        with self.assertRaisesRegex(ValueError, "conflicts"):
            run_lambench(self.args, Model([]), tokenizer, 0)
        self.args.no_chat_template = False
        tokenizer.chat_template = None
        with self.assertRaisesRegex(ValueError, "requires a chat template"):
            run_lambench(self.args, Model([]), tokenizer, 0)
        self.assertFalse(self.args.lambench_output_dir.exists())

    def test_data_errors_and_legacy_dispatch(self):
        self.assertEqual(task_paths(["piqa", "boolq"], ["a", "b"]), [])
        with self.assertRaises(ValueError):
            task_paths(["ANI", "md22"], [])
        self.write("references", self.gold[:1])
        with self.assertRaisesRegex(ValueError, "Missing reference"):
            load_task(self.root, "ANI")
        self.write("references", self.gold * 2)
        with self.assertRaisesRegex(ValueError, "Duplicate reference"):
            load_task(self.root, "ANI")
        self.write("references", self.gold)
        self.write("requests", self.requests * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_task(self.root, "ANI")

    def test_prompt_limit_and_truncation(self):
        self.args.seq_length = 64
        with self.assertRaisesRegex(ValueError, "cannot be truncated"):
            encode_request(self.requests[0], Tokenizer(), self.args)
        self.assertEqual(parse_prediction("-3", False), (None, "finish_length"))
        for value in ("-1 eV/atom", "-2 or -3", "NaN", '{"energy_eV":true}', "-1 Hartree"):
            self.assertIsNone(parse_prediction(value, True)[0])
        self.assertEqual(parse_prediction('{"energy_eV": "-1.3e2 eV"}', True)[0], -130)

    def test_undefined_scores(self):
        record = dict(reference_eV=-3, prediction_eV=None)
        result = summarize("MD22", [record])
        self.assertEqual(result["Output Validity (%)"], 0)
        self.assertIsNone(result["MAE (eV)"])
        record["prediction_eV"] = -2
        for n in (1, 3):
            self.assertIsNone(summarize("MD22", [record] * n)["PCC"])

    def test_repository_data(self):
        root = Path(__file__).resolve().parents[3] / "evaluate_data"
        counts = {"AIMD_chig": 942, "MD22": 1000, "ANI": 997}
        for task, path in task_paths(["aimd_chig", "md22", "ani"], [root]):
            examples = load_task(path, task)
            self.assertEqual(len(examples), counts[task])
            for request, _ in examples:
                xyz = request["messages"][1]["content"].split("\nXYZ\n")[1].splitlines()
                self.assertEqual(len(xyz) - 2, request["natoms"])
                self.assertEqual(int(xyz[0]), request["natoms"])


if __name__ == "__main__":
    unittest.main()
