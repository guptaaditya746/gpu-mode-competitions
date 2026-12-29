import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpu_mode_competitions.baseline import speedup


class BaselineTests(unittest.TestCase):
    def test_known_result(self):
        self.assertAlmostEqual(speedup([1], [1], [4], [2]), 2)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            speedup([1], [2], [4], [2])
