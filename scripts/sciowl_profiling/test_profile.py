"""CPU contract tests. Simulated training outputs are temporary fixtures."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent


class ProfileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.env = dict(os.environ, NNODES="2", NODE_RANK="0", NPUS_PER_NODE="8",
                        MASTER_ADDR="host0", DATA_ROOT=tmp.name, MS_REPO=tmp.name,
                        TOKENIZER_PATH=tmp.name, PROFILE_ROOT=tmp.name)

    def launch(self, model, mode, *args, ok=True):
        result = subprocess.run(["bash", str(ROOT/"run_sciowl.sh"), model, mode, "sample",
                                 *args, "--dry-run"], env=self.env, text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return shlex.split(result.stdout)

    def test_modes(self):
        for model in ["dense", "moe"]:
            for mode in ["baseline", "quick", "comm", "memory"]:
                cmd = self.launch(model, mode)
                self.assertIn("pretrain_gpt.py", cmd)
                self.assertFalse(any("${" in v for v in cmd))
                self.assertEqual("--profile" in cmd, mode != "baseline")
                self.assertEqual("--profile-with-stack" in cmd, mode == "memory")
                self.assertEqual("--num-experts" in cmd, model == "moe")
                self.assertNotIn("--save", cmd)
                if mode != "baseline":
                    self.assertEqual(cmd[cmd.index("--profile-ranks")+1], "-1" if mode == "comm" else "0")

    def test_stage1_batches(self):
        for model, nodes, mbs, gbs in [("dense", "8", "4", "2048"), ("moe", "14", "1", "1792")]:
            self.env["NNODES"] = nodes
            cmd = self.launch(model, "quick", "--batch-preset", "stage1")
            self.assertEqual(cmd[cmd.index("--micro-batch-size") + 1], mbs)
            self.assertEqual(cmd[cmd.index("--global-batch-size") + 1], gbs)

    def test_matrix(self):
        for nodes in ["2", "4", "8"]:
            self.env["NNODES"] = nodes
            for model in ["dense", "moe"]:
                for seq, gbs in [("4096","128"), ("8192","64")]:
                    self.launch(model, "baseline", "--seq", seq, "--gbs", gbs)

    def test_invalid(self):
        for flags in [("--ep","3"),("--end","5"),("--ranks","16"),("--gbs","1")]:
            self.launch("moe", "quick", *flags, ok=False)

    def test_replay(self):
        cmd = self.launch("moe","quick","--checkpoint",str(self.dir))
        self.assertIn("--finetune",cmd)
        self.assertIn("--no-load-optim",cmd)

    def test_subprocess_and_analysis(self):
        # Stand-ins cover the actual non-dry-run execution path on CPU.
        (self.dir/"pretrain_gpt.py").touch()
        (self.dir/"torch.py").write_text("__version__='fixture'\nclass npu:\n    device_count = staticmethod(lambda: 8)\n")
        (self.dir/"torch_npu.py").touch()
        dist = self.dir/"torch_npu-0.dist-info"
        dist.mkdir()
        (dist/"METADATA").write_text("Metadata-Version: 2.1\nName: torch-npu\nVersion: 0\n")
        prefix = self.dir/"data"
        for ext in [".bin",".idx"]:
            prefix.with_suffix(ext).touch()
        launcher = self.dir/"torchrun"
        launcher.write_text("#!/bin/sh\nprintf 'iteration 1/3 | elapsed time per iteration (ms): 8000\\niteration 2/3 | elapsed time per iteration (ms): 1000\\niteration 3/3 | elapsed time per iteration (ms): 3000\\n'\nexit ${FAKE_RC:-0}\n")
        launcher.chmod(0o755)
        self.env.update(PATH=str(self.dir)+os.pathsep+os.environ["PATH"], PYTHONPATH=str(self.dir))
        def invoke(mode, label):
            return subprocess.run([sys.executable,str(ROOT/"profile.py"),"run","dense",mode,
                "--id",label,"--repo",str(self.dir),"--tokenizer",str(self.dir),"--data",str(prefix),
                "--steps","3","--start","1","--end","2","--out",str(self.dir)],env=self.env,capture_output=True)
        self.assertEqual(invoke("baseline","base").returncode,0)
        folder = self.dir/"base"/"node-0"
        analyze = [sys.executable,str(ROOT/"profile.py"),"analyze",str(folder),"--warmup","1"]
        output = json.loads(subprocess.check_output(analyze))
        self.assertEqual(output["nominal_tokens_s_npu"],16384)
        self.assertEqual(output["p95_ms"],3000)
        self.assertNotEqual(invoke("baseline","base").returncode,0)
        (folder/"train.log").write_text("")
        self.assertNotEqual(subprocess.run(analyze,capture_output=True).returncode,0)
        self.assertEqual(invoke("quick","missing-trace").returncode,3)
        self.env["FAKE_RC"]="7"
        self.assertEqual(invoke("baseline","failed").returncode,7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
