import tempfile
import unittest
from pathlib import Path

from analyze_kernels import operators


class OperatorTests(unittest.TestCase):
    def test_worker_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "kernel_details.csv"
            path.write_text("Name,Type,Duration(us)\nMatMul,compute,12\nMatMul,compute,18\nHCCL,comm,10\n")
            self.assertEqual(list(operators(path)), [
                ("MatMul", "compute", "", 2, 30, 75),
                ("HCCL", "comm", "", 1, 10, 25)])
            for bad in ["Name\nx\n", "Name,Duration(us)\nx,nan\n", "Name,Duration(us)\n"]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    list(operators(path))
