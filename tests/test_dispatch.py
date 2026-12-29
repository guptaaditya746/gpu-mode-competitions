import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dispatch_table import summarize


class Replication(unittest.TestCase):
    def setUp(self):
        config = dict(hardware="test", torch="test")
        shapes = [[i, 2, 3] for i in range(48)]
        self.pilot = {"rows": [dict(shape=shapes[0])]}
        self.times = dict(config=config, rows=[
            dict(shape=s, ratios=[1.1]*5, middle=1.1, wins=5, worst=.01)
            for s in shapes])
        self.profile = dict(**config, rows=[
            dict(shape=s, separate=[0, 1], bias=[0]) for s in reversed(shapes)])

    def test_unseen_subset(self):
        self.assertIn("47 new shapes", summarize(self.times, self.profile, self.pilot))

    def test_missing_or_duplicate_shape(self):
        self.profile["rows"][0] = self.profile["rows"][1]
        with self.assertRaises(ValueError):
            summarize(self.times, self.profile, self.pilot)


if __name__ == "__main__":
    unittest.main()
