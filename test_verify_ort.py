"""Run with python -m unittest -v test_verify_ort (NumPy only)."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from verify_ort import verify


class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.lr = np.zeros((1, 3, 3, 5), dtype=np.float32)
        self.ref = np.ones((1, 3, 12, 20), dtype=np.float32)
        self.output = self.ref.copy()
        self.session = Mock()
        self.session.get_inputs.return_value = [SimpleNamespace(name="lr")]
        self.session.get_outputs.return_value = [SimpleNamespace(name="sr")]
        self.session.run.return_value = [self.output]

    def check(self, **kwargs):
        return verify(self.session, self.lr, self.ref, **kwargs)

    def test_non_square(self):
        self.assertTrue(self.check()["passed"])
        self.session.run.assert_called_once_with(["sr"], {"lr": self.lr})

    def test_one_bad_pixel(self):
        self.output.flat[0] += 2
        report = self.check()
        self.assertFalse(report["passed"])
        self.assertEqual(report["mismatches"], 1)
        self.assertEqual(report["max_abs"], 2)
        self.assertAlmostEqual(report["mae"], 2 / self.ref.size)
        self.assertAlmostEqual(report["rmse"], 2 / np.sqrt(self.ref.size))

    def test_threshold_inclusive(self):
        self.output.flat[0] = 1.5
        self.assertTrue(self.check(atol=0.25, rtol=0.25)["passed"])

    def test_invalid_tolerance(self):
        for value in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                self.check(rtol=value)

    def test_no_broadcast(self):
        self.ref = self.ref[:, :, :, :1]
        with self.assertRaisesRegex(ValueError, "reference"):
            self.check()
        self.session.run.assert_not_called()

    def test_bad_output(self):
        for bad in (self.lr, self.output.astype(np.float16), self.output * np.inf):
            self.session.run.return_value = [bad]
            with self.assertRaisesRegex(ValueError, "output"):
                self.check()

    def test_bad_input(self):
        for bad in (self.lr[:, :, :0], self.lr.transpose(0, 3, 2, 1),
                    self.lr.astype(np.uint8), self.lr + np.nan):
            with self.assertRaisesRegex(ValueError, "input"):
                verify(self.session, bad, self.ref)
        self.session.run.assert_not_called()

    def test_ambiguous_graph(self):
        self.session.get_outputs.return_value *= 2
        with self.assertRaisesRegex(ValueError, "one output"):
            self.check()
