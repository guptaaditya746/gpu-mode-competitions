"""The official-harness runner: pure helpers only (no GPU, no clone needed)."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_official as ro


class Helpers(unittest.TestCase):
    def test_spec_line_matches_kernelbot_format(self):
        self.assertEqual(ro.spec_line({"size": 128, "seed": 5236}), "size: 128; seed: 5236")
        self.assertEqual(ro.spec_line({"size": 4097, "seed": 1, "distribution": "sparse"}),
                         "size: 4097; seed: 1; distribution: sparse")

    def test_parse_popcorn_and_benchmark_rows(self):
        log = ro.parse_popcorn(
            "benchmark-count: 2\nbenchmark.0.spec: size: 8; seed: 1\nbenchmark.0.runs: 3\n"
            "benchmark.0.mean: 10.0\nbenchmark.0.std: 1.0\nbenchmark.0.err: 0.5\n"
            "benchmark.0.best: 9.0\nbenchmark.0.worst: 11.0\nbenchmark.1.spec: size: 9; seed: 2\n"
            "benchmark.1.status: fail\nbenchmark.1.error: mismatch\ncheck: fail\n")
        self.assertEqual(log["benchmark.0.spec"], "size: 8; seed: 1")
        rows = ro.benchmark_results(log)
        self.assertEqual(rows[0]["status"], "pass")
        self.assertEqual(rows[0]["mean"], 10.0)
        self.assertEqual(rows[1], {"spec": "size: 9; seed: 2", "status": "fail", "error": "mismatch"})

    def test_short_error_hides_paths(self):
        self.assertIn("out of memory", ro.short_error("torch.OutOfMemoryError: CUDA out of memory"))
        msg = ro.short_error('Traceback\n  File "/some/where/x.py"\nValueError: bad /tmp/a/b')
        self.assertNotIn("/tmp", msg)

    def test_assemble_copies_files_listed_in_task_yml(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML not installed (CI has only the standard library)")
        root = Path(tempfile.mkdtemp())
        try:
            pdir = root / "problems" / "pmpp_v3" / "toy_py"
            pdir.mkdir(parents=True)
            (pdir / "task.yml").write_text(
                'files:\n  - {"name": "submission.py", "source": "@SUBMISSION@"}\n'
                '  - {"name": "eval.py", "source": "../eval.py"}\n'
                'tests:\n  - {"size": 1, "seed": 2}\nbenchmarks:\n  - {"size": 3, "seed": 4}\n')
            (pdir.parent / "eval.py").write_text("# eval\n")
            sub = root / "mine.py"
            sub.write_text("# mine\n")
            scratch = root / "scratch"
            scratch.mkdir()
            task = ro.assemble(root, "toy", sub, scratch)
            self.assertEqual((scratch / "submission.py").read_text(), "# mine\n")
            self.assertEqual((scratch / "eval.py").read_text(), "# eval\n")
            self.assertEqual(task["benchmarks"][-1], {"size": 3, "seed": 4})
        finally:
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
