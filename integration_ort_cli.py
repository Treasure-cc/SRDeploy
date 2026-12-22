"""CPU integration tests for verify_ort.py using a synthetic ONNX Resize graph.

Python 3.12: python -m pip install numpy onnx==1.17.0 onnxruntime==1.20.1
Run: python -m unittest -v test_verify_ort integration_ort_cli
No checkpoint is used. These tests do not measure ESRGAN quality.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper


def write_resize(path, scale):
    # Symbolic spatial dimensions let one graph handle landscape and portrait.
    x = helper.make_tensor_value_info("pixels", TensorProto.FLOAT, [1, 3, "h", "w"])
    y = helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 3, "oh", "ow"])
    scales = helper.make_tensor("scales", TensorProto.FLOAT, [4], [1, 1, scale, scale])
    resize = helper.make_node(
        "Resize", ["pixels", "", "scales"], ["result"], mode="nearest",
        coordinate_transformation_mode="asymmetric", nearest_mode="floor",
    )
    graph = helper.make_graph([resize], "nearest", [x], [y], initializer=[scales])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


class OrtCliTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "fixture.onnx"

    def run_case(self, height, width, expected_code):
        lr = np.arange(3 * height * width, dtype=np.float32).reshape(1, 3, height, width)
        reference = lr.repeat(4, axis=2).repeat(4, axis=3)
        if expected_code == 1:
            reference[0, 2, -1, -1] += 1
        np.save(self.root / "lr.npy", lr)
        np.save(self.root / "ref.npy", reference)
        script = Path(__file__).resolve().with_name("verify_ort.py")
        result = subprocess.run(
            [sys.executable, str(script), self.model.name, "lr.npy", "ref.npy",
             "--atol", "0", "--rtol", "0"],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, expected_code, result.stderr or result.stdout)
        return result

    def test_dynamic_x4(self):
        write_resize(self.model, 4)
        for h, w in [(1, 1), (3, 7), (9, 2)]:
            with self.subTest(h=h, w=w):
                report = json.loads(self.run_case(h, w, 0).stdout)
                self.assertEqual(report["shape"], [1, 3, h * 4, w * 4])
                self.assertTrue(report["passed"])
                for metric in ("max_abs", "mae", "rmse", "mismatches"):
                    self.assertEqual(report[metric], 0)

    def test_single_value_mismatch(self):
        write_resize(self.model, 4)
        report = json.loads(self.run_case(3, 7, 1).stdout)
        self.assertFalse(report["passed"])
        self.assertEqual(report["mismatches"], 1)
        self.assertEqual(report["max_abs"], 1)

    def test_wrong_model_scale(self):
        write_resize(self.model, 2)
        result = self.run_case(3, 7, 2)
        self.assertIn("output: expected (1, 3, 12, 28), got (1, 3, 6, 14)", result.stderr)
