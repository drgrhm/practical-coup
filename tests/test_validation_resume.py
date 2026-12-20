"""Check validation restarts across calls to the public validate function."""

import math
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from solver import FailedRun
from utils import safe_save, u_satcomp
from validate import validate


SOLVED = (.5, True)     # utility .75
AT_CAP = (1, True)     # utility .5
TIMEOUT = (1, False)   # utility 0


def failures(n):
    return [FailedRun("no verdict", .2) for _ in range(n)]


@patch("builtins.print")
class ValidationResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "validation_data.p"
        self.partial = self.path.with_suffix(".p.partial")
        self.skipped = self.path.with_suffix(".p.skipped")
        self.instances = ["a", "b", "c", "d", "e"]
        self.state = {
            "method": "coup", "i_stars": [3, 3, 7], "eligible_reports": 2,
            "configs": {3: {"config": {"x": 1}}, 7: {"config": {"x": 2}}},
        }

    def validate(self, responses, *, seed=42, cap=1, path=None, overwrite=False):
        # A fresh solver on every invocation rules out any in-memory progress.
        solver = Mock(spec=["name", "run_capped"])
        solver.name = "test"
        solver.run_capped.side_effect = responses
        self.calls = solver.run_capped.call_args_list
        return validate(self.state, self.instances, cap, path or self.path, solver=solver,
                        utility=(u_satcomp, {"T": 1, "c": 2}), seed=seed, overwrite=overwrite)

    def test_resume_skips_finished_pairs_and_keeps_retry_count_and_seeds(self, _):
        self.validate([SOLVED] * 5, path=self.path.with_name("reference.p"))
        a, b, c, d, e = self.calls
        with self.assertRaises(KeyboardInterrupt):
            self.validate([SOLVED, TIMEOUT, *failures(4), KeyboardInterrupt])
        self.assertEqual(self.calls, [a, b, c, c, c, d, d])
        saved = pickle.loads(self.partial.read_bytes())
        self.assertEqual(saved["outcomes"], [.75, 0., None])
        self.assertEqual(saved["failures"], 1)

        with self.assertRaises(KeyboardInterrupt):
            self.validate([*failures(1), KeyboardInterrupt])
        self.assertEqual(self.calls, [d, d])
        self.assertEqual(pickle.loads(self.partial.read_bytes())["failures"], 2)

        # The next failure exhausts d. Only a, b and e enter the mean.
        scores = self.validate([*failures(1), AT_CAP])
        self.assertEqual(self.calls, [d, e])
        self.assertEqual(scores, {3: (.75 + 0 + .5) / 3})
        self.assertEqual(pickle.loads(self.skipped.read_bytes()), {3: [c.args[1:3], d.args[1:3]]})
        self.assertFalse(self.partial.exists())

    def test_partial_alone_protects_settings_and_configuration_until_overwrite(self, _):
        with self.assertRaises(KeyboardInterrupt):
            self.validate([TIMEOUT, *failures(1), KeyboardInterrupt])
        partial = self.partial.read_bytes()
        for changes in ({"seed": 43}, {"cap": 2}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "overwrite"):
                self.validate([], **changes)
            self.assertEqual(self.calls, [])
        self.state["configs"][3]["config"]["x"] = 9
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.validate([])
        self.assertEqual(self.calls, [])
        self.assertEqual(self.partial.read_bytes(), partial)

        self.assertEqual(self.validate([SOLVED] * 5, seed=43, overwrite=True), {3: .75})
        self.assertEqual([c.args[1] for c in self.calls], self.instances)
        self.assertFalse(self.partial.exists())

    def test_overwrite_then_interruption_does_not_reuse_old_skips_or_nan(self, _):
        with self.assertRaises(KeyboardInterrupt):
            self.validate([*failures(6), KeyboardInterrupt])
        self.assertEqual(pickle.loads(self.partial.read_bytes())["outcomes"], [None, None])
        self.assertTrue(math.isnan(self.validate(failures(9))[3]))
        self.assertEqual(len(pickle.loads(self.skipped.read_bytes())[3]), 5)
        self.assertTrue(math.isnan(self.validate([])[3]))
        self.assertEqual(self.calls, [])
        with self.assertRaises(KeyboardInterrupt):
            self.validate([TIMEOUT, KeyboardInterrupt], overwrite=True)
        self.assertEqual(self.validate([SOLVED] * 4), {3: .6})
        self.assertEqual([c.args[1] for c in self.calls], self.instances[1:])
        self.assertEqual(pickle.loads(self.skipped.read_bytes()), {3: []})
        self.assertFalse(self.partial.exists())

    def test_extending_history_keeps_completed_incumbent_and_its_coverage(self, _):
        self.assertEqual(self.validate(failures(3) + [SOLVED] * 4), {3: .75})
        pairs = [c.args[1:3] for c in self.calls[2:]]
        self.state["eligible_reports"] = 3
        with self.assertRaises(KeyboardInterrupt):
            self.validate([TIMEOUT, AT_CAP, KeyboardInterrupt])
        self.assertEqual(pickle.loads(self.path.read_bytes()), {3: .75})
        self.assertEqual([c.args[1:3] for c in self.calls], pairs[:3])
        self.assertEqual(pickle.loads(self.partial.read_bytes())["outcomes"], [0., .5])

        scores = self.validate([AT_CAP] * 3)
        self.assertEqual([c.args[1:3] for c in self.calls], pairs[2:])
        self.assertEqual(scores, {3: .75, 7: .4})
        self.assertEqual(pickle.loads(self.skipped.read_bytes()), {3: pairs[:1], 7: []})
        self.assertFalse(self.partial.exists())
        self.assertEqual(self.validate([]), scores)
        self.assertEqual(self.calls, [])

    def test_other_methods_still_restart_the_whole_unfinished_incumbent(self, _):
        del self.state["method"], self.state["eligible_reports"]
        with self.assertRaises(KeyboardInterrupt):
            self.validate([SOLVED] * 5 + [TIMEOUT, KeyboardInterrupt])
        interrupted = self.calls
        self.assertEqual(pickle.loads(self.path.read_bytes()), {3: .75})
        self.assertFalse(self.partial.exists())
        self.assertFalse(self.skipped.exists())
        with self.assertRaises(FailedRun):
            self.validate(failures(1))
        self.assertEqual(self.calls, interrupted[5:6])
        self.assertEqual(self.validate([AT_CAP] * 5), {3: .75, 7: .5})
        self.assertEqual(self.calls[:2], interrupted[5:])
        self.assertFalse(self.partial.exists())
        self.assertFalse(self.skipped.exists())

    def test_interrupt_after_last_attempt_before_skip_is_committed(self, _):
        def interrupt(record, path):
            safe_save(record, path)
            if Path(path) == self.partial and record["failures"] == 3:
                raise KeyboardInterrupt

        with patch("validate.safe_save", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.validate(failures(3))
        skipped_pair = self.calls[-1].args[1:3]
        self.assertEqual(self.validate([SOLVED] * 4), {3: .75})
        self.assertEqual([c.args[1] for c in self.calls], self.instances[1:])
        self.assertEqual(pickle.loads(self.skipped.read_bytes()), {3: [skipped_pair]})

    def test_interrupt_during_publication_never_repeats_a_completed_pair(self, _):
        # Stop just after each atomic rename, including the last pair and
        # either side of the final score publication.
        for target in (self.partial, self.skipped, self.path):
            def interrupt(record, path):
                safe_save(record, path)
                if Path(path) == target and (target != self.partial or len(record["outcomes"]) == 5):
                    raise KeyboardInterrupt

            with self.subTest(target=target.name):
                self.path.unlink(missing_ok=True)
                with patch("validate.safe_save", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
                    self.validate([SOLVED, TIMEOUT, *failures(3), AT_CAP, SOLVED])
                missing = self.calls[2].args[1:3]
                self.assertTrue(self.partial.exists())
                self.assertEqual(self.validate([]), {3: .5})
                self.assertEqual(self.calls, [])
                self.assertEqual(pickle.loads(self.skipped.read_bytes()), {3: [missing]})
                self.assertFalse(self.partial.exists())

    def test_resume_rejects_reordered_instances_and_missing_metadata(self, _):
        with self.assertRaises(KeyboardInterrupt):
            self.validate([SOLVED, KeyboardInterrupt])
        self.instances.reverse()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.validate([])
        self.assertEqual(self.calls, [])
        self.instances.reverse()
        self.path.with_suffix(".p.settings").unlink()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.validate([])
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
