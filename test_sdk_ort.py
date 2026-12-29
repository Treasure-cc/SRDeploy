"""Run with python -m unittest -v test_sdk_ort (synthetic Resize only)."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from integration_ort_cli import write_resize
from verify_sdk_ort import references


class ReferenceTest(unittest.TestCase):
    def test_packed_bgr_and_inverse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resize.onnx"
            write_resize(path, 4)
            raw = references(path)
        frames = np.frombuffer(raw, np.uint8).reshape(2, 96, 128, 3)
        y, x = np.indices((96, 128)) // 4
        expected = np.stack((7*x, 10*y, 4*(x+y)), axis=-1)
        np.testing.assert_array_equal(frames[0], expected)
        np.testing.assert_array_equal(frames[1], 255 - expected)

    def test_reject_x2(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.onnx"
            write_resize(path, 2)
            with self.assertRaisesRegex(ValueError, "x4"):
                references(path)
