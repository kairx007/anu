import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


class DummyJobTest(unittest.TestCase):
    def run_job(self, work, *args):
        return subprocess.run(
            [sys.executable, ROOT / "ml/scripts/00_dummy_job.py", "--seconds", "0", *args],
            env={**os.environ, "ANU_WORK": work}, capture_output=True, text=True, check=True).stdout

    def test_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as work:
            last = pathlib.Path(work, "last.json")
            self.run_job(work, "--limit", "2")
            self.assertEqual(json.loads(last.read_text()), {"epoch": 2})
            out = self.run_job(work, "--resume", str(last))
            self.assertNotIn("epoch 2 saved", out)
            self.assertIn("epoch 3 saved", out)
            self.assertEqual(json.loads(last.read_text()), {"epoch": 5})
            self.assertTrue(pathlib.Path(work, "RUN_COMMIT").read_text().strip())
            self.assertEqual(list(pathlib.Path(work).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
