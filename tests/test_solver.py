import math
import pickle
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import ANY, Mock, call, patch

import numpy as np

import check_solver
from solver import Solver, for_coup, run_with_retries
from satcomp_experiment import solve_cdf, solve_times, u_parc, u_exp
from utils import config_key, u_satcomp, u_step
from validate import sample_instances, validate


class CappedRunTests(unittest.TestCase):
    def test_solver_specific_proposal_keys_follow_option_parsing(self):
        solver = Solver('lingeling', 'unused', coup=True)
        settings = dict(solver.configspace.get_default_configuration(), plain=1)
        changed = dict(settings, locs=123, elim=0, cce=0)
        self.assertEqual(config_key(settings, solver.name), config_key(changed, solver.name))
        self.assertNotEqual(config_key(settings, solver.name),
                            config_key(dict(changed, probe=0), solver.name))
        self.assertNotEqual(config_key(dict(settings, plain=0), solver.name),
                            config_key(dict(changed, plain=0), solver.name))
        self.assertEqual(solver.config_string(settings),
                         solver.config_string(dict(reversed(list(settings.items())))))
        glucose = {'-good-cl-thresh': 15.85, '-lower-block-restart': 201.3,
                   '-freq-inc-var-decay': 5000.9}
        parsed = {k: int(v) for k, v in glucose.items()}
        self.assertEqual(config_key(glucose, 'glucose_static'), config_key(parsed, 'glucose_static'))
        self.assertNotEqual(config_key(glucose), config_key(parsed))

    def test_glucose_zero_seed_is_valid_and_stable_on_retry(self):
        solver = Solver('glucose_static', 'unused', coup=True)
        config = solver.configspace.get_default_configuration()
        for seed, arg in [(0, '-rnd-seed=0.5'), (1, '-rnd-seed=1')]:
            for cap in (1, 2):
                self.assertIn(arg, solver._command(config, 'a.cnf', seed, cap, 'cpu'))
        self.assertIn('--seed=0', self.solver._command(self.args[0], 'a.cnf', 0, 1, 'cpu'))

    def setUp(self):
        self.solver = Solver("my solvers/lingeling", "runsolver", coup=True)
        self.args = (self.solver.configspace.get_default_configuration(), "an instance.cnf", 7, 1)

    @patch("solver.subprocess.run")
    def test_coup_opt_in_leaves_shared_solver_unchanged(self, run):
        original = Solver("lingeling", "runsolver")
        opted_in = for_coup(original)
        self.assertIsNot(original, opted_in)
        self.assertIs(for_coup(opted_in), opted_in)
        settings = {"probe": 0, "plain": 1, "cce": 0}
        self.assertEqual(original.config_string(settings), "--probe=0 --plain=1 --cce=0")
        self.assertEqual(opted_in.config_string(settings), "--cce=0 --plain=1 --probe=0")
        run.return_value.stdout = b"Child status: 1\nCPU time (s): 0.5\n"
        with self.assertRaisesRegex(RuntimeError, "No SAT solver result"):
            original.run_capped(*self.args)
        run.assert_called_once()
        self.assertEqual(original.failures, 0)
        run.return_value.stdout = b"Maximum CPU time exceeded: sending SIGTERM then SIGKILL\n"
        self.assertEqual(original.dorun(*self.args), 1)
        glucose = Solver("glucose_static", "runsolver")
        glucose.run_capped(glucose.configspace.get_default_configuration(), "a.cnf", 0, 1)
        self.assertIn("-rnd-seed=0", run.call_args.args[0])

    @patch("solver.subprocess.run")
    def test_same_capped_time_distinct_status(self, run):
        for output, expected in [
            (b"s SATISFIABLE\nReal time (s): 5\nCPU time (s): 1\n", (1, True)),
            (b"s UNSATISFIABLE\nCPU time (s): 1.00001\n", (1, False)),
            (b"Maximum CPU time exceeded: sending SIGTERM then SIGKILL\n"
             b"Child ended because it received signal 9 (SIGKILL)\nCPU time (s): 1.11\n", (1, False)),
            (b"UNSATISFIABLE\nCPU time (s): 0.99\n", (0.99, True)),
        ]:
            with self.subTest(output=output):
                run.return_value.stdout = output
                run.reset_mock()
                self.assertEqual(run_with_retries(self.solver, *self.args), expected)
                run.assert_called_once()
                self.assertEqual(self.solver.dorun(*self.args), expected[0])
        command = run.call_args.args[0]
        self.assertIn("my solvers/lingeling", command)
        self.assertEqual(command[-2:], ["--seed=7", "an instance.cnf"])

    @patch("solver.subprocess.run")
    def test_fractional_cap_not_truncated_to_an_earlier_timeout(self, run):
        run.return_value.stdout = b"s SATISFIABLE\nCPU time (s): 1.25\n"
        self.assertEqual(self.solver.run_capped(*self.args[:-1], 1.5), (1.25, True))
        self.assertIn("--cpu-limit=2", run.call_args.args[0])

    @patch("solver.subprocess.run")
    def test_errors_are_not_timeout_observations(self, run):
        for output in [
            b"UNKNOWN\n", b"SATISFIABLE\n", b"SATISFIABLE\nCPU time (s): bad\n",
            b"SATISFIABLE\nCPU time (s): -1\n", b"SATISFIABLE\nCPU time (s): nan\n",
        ]:
            run.reset_mock()
            run.return_value.stdout = output
            with self.subTest(output=output), self.assertRaises(RuntimeError):
                run_with_retries(self.solver, *self.args)
            run.assert_called_once()
        run.reset_mock()
        run.side_effect = subprocess.CalledProcessError(1, "runsolver")
        with self.assertRaises(subprocess.CalledProcessError):
            run_with_retries(self.solver, *self.args)
        run.assert_called_once()
        self.assertEqual(self.solver.failures, 0)

    @patch("solver.subprocess.run")
    def test_no_retry_on_ambiguous_outcome_or_setup_error(self, run):
        for output in (
            b"Maximum CPU time exceeded: sending SIGTERM then SIGKILL\n",
            b"CPU time (s): 0.5\n",
            b"s SATISFIABLE\ns UNSATISFIABLE\nCPU time (s): 0.5\n",
            b"Child ended because it received signal 9 (SIGKILL)\nCPU time (s): 0.5\n",
            b"Child ended because it received signal 10 (SIGUSR1)\nCPU time (s): 0.5\n",
            b"Child status: 127\nCPU time (s): 0.01\n",
        ):
            run.reset_mock()
            run.return_value.stdout = output
            with self.subTest(output=output), self.assertRaises(RuntimeError):
                run_with_retries(self.solver, *self.args)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(self.solver.failures, 0)

    @patch("builtins.print")
    @patch("solver.subprocess.run")
    def test_retry_repeats_the_same_draw_and_reports_failed_time_separately(self, run, _):
        crash = b"Child ended because it received signal 11 (SIGSEGV)\nCPU time (s): 0.5\n"
        gave_up = b"s UNKNOWN\nChild status: 0\nCPU time (s): 0.3\n"
        solved = b"s UNSATISFIABLE\nChild status: 20\nCPU time (s): 0.2\n"
        config = dict(self.args[0], probe=0)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        log = Path(temp.name) / "failures.txt"
        self.solver.failure_log = log
        on_failure = Mock()
        run.side_effect = [Mock(stdout=output) for output in (crash, gave_up, solved)]
        with patch("solver.time.monotonic", side_effect=[10, 11.5, 12, 12.75, 13]):
            result = run_with_retries(self.solver, config, "an instance.cnf", 7, 4,
                                      on_failure=on_failure)
        self.assertEqual(result, (.2, True))
        self.assertEqual(on_failure.call_args_list, [call(.5, 1.5), call(.3, .75)])
        self.assertEqual(self.solver.last_cpu_time, .2)
        self.assertEqual(self.solver.failures, 2)
        command = run.call_args.args[0]
        self.assertIn("--probe=0", command)
        self.assertIn("--cpu-limit=4", command)
        self.assertEqual(command[-2:], ["--seed=7", "an instance.cnf"])
        self.assertEqual(run.call_args_list, [run.call_args] * 3)
        lines = log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("SIGSEGV", lines[0])
        self.assertIn("Child status: 0", lines[-1])
        self.assertIn("--seed=7 'an instance.cnf'", lines[0])

    @patch("builtins.print")
    @patch("solver.subprocess.run")
    def test_default_configuration_also_gets_just_two_retries_then_is_skipped(self, run, _):
        run.return_value.stdout = b"Child status: 1\nCPU time (s): 0.5\n"
        on_failure = Mock()
        self.assertIsNone(run_with_retries(self.solver, *self.args, on_failure=on_failure))
        self.assertEqual(run.call_args_list, [run.call_args] * 3)
        self.assertEqual(self.solver.failures, 3)
        self.assertEqual(on_failure.call_args_list, [call(.5, ANY)] * 3)

    @patch("builtins.print")
    @patch("solver.subprocess.run")
    def test_timeout_after_one_failure_ends_retries(self, run, _):
        run.side_effect = [
            Mock(stdout=b"Child status: 1\nCPU time (s): 0.5\n"),
            Mock(stdout=b"Maximum CPU time exceeded: sending SIGTERM then SIGKILL\nCPU time (s): 1.2\n"),
        ]
        on_failure = Mock()
        self.assertEqual(run_with_retries(self.solver, *self.args, on_failure=on_failure),
                         (1, False))
        on_failure.assert_called_once_with(.5, ANY)
        self.assertEqual(self.solver.last_cpu_time, 1.2)
        self.assertEqual(run.call_args_list, [run.call_args] * 2)

    @patch("builtins.print")
    @patch("solver.subprocess.run")
    def test_smoke_check_reports_each_run_and_counts_failures(self, run, output):
        run.side_effect = [
            Mock(stdout=b"s SATISFIABLE\nCPU time (s): 0.25\n"),
            Mock(stdout=b"c no verdict\nChild status: 1\nCPU time (s): 0.01\n"),
            Mock(stdout=b"Maximum CPU time exceeded: sending SIGTERM then SIGKILL\nCPU time (s): 2.1\n"),
            Mock(stdout=b"s UNSATISFIABLE\nCPU time (s): 2.5\n"),
        ]
        argv = ["bin/lingeling", "a.cnf", "b.cnf", "--captime=2", "--random=1", "--runsolver=timer"]
        self.assertEqual(check_solver.main(argv), 1)
        self.assertEqual([call.args[0][:3] for call in run.call_args_list],
                         [["timer", "--cpu-limit=2", "--delay=0"]] * 4)
        self.assertEqual([call.args[0][-1] for call in run.call_args_list], ["a.cnf"] * 2 + ["b.cnf"] * 2)
        lines = [call.args[0] for call in output.call_args_list]
        self.assertEqual(lines[0], "solved (SATISFIABLE) after 0.25 s: default on a.cnf")
        self.assertEqual(lines[1], "failed (Child status: 1) after 0.01 s: random 0 on a.cnf")
        self.assertTrue(lines[2].startswith("    --"))
        self.assertEqual(lines[3], "timeout (cap 2 s): default on b.cnf")
        self.assertEqual(lines[4], "solved (UNSATISFIABLE) after 2.5 s, over the cap, so it counts "
                                   "as unsolved: random 0 on b.cnf")
        self.assertEqual(lines[5], "1 of 4 runs failed")

    @patch("solver.subprocess.run")
    def test_interrupted_run_is_never_an_observation(self, run):
        # A scheduler's signal can reach the solver without reaching Python.
        for number, name in ((15, "SIGTERM"), (2, "SIGINT")):
            run.return_value.stdout = (f"Child ended because it received signal {number} ({name})\n"
                                       "CPU time (s): 0.5\n").encode()
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "Interrupted"):
                run_with_retries(self.solver, *self.args)
        # The runner defers its own signals. A solver that exits in response
        # leaves no trace of the signal in runsolver's report.
        run.return_value.stdout = b"Child status: 1\nCPU time (s): 0.5\n"
        self.solver.interrupted = lambda: True
        with self.assertRaisesRegex(RuntimeError, "Interrupted"):
            run_with_retries(self.solver, *self.args)
        self.assertEqual(run.call_count, 3)
        self.assertEqual(self.solver.failures, 0)
        # A verdict or a timeout reached in the meantime is still valid.
        run.return_value.stdout = b"s SATISFIABLE\nCPU time (s): 0.5\n"
        self.assertEqual(self.solver.run_capped(*self.args), (.5, True))
        run.return_value.stdout = b"Maximum CPU time exceeded: sending SIGTERM then SIGKILL\nCPU time (s): 1.2\n"
        self.assertEqual(self.solver.run_capped(*self.args), (1, False))

    @patch("builtins.print")
    @patch("solver.subprocess.run")
    def test_interrupted_retry_is_not_an_observation(self, run, _):
        stopping = []
        self.solver.interrupted = lambda: bool(stopping)

        def interrupt_on_retry(command, **kwargs):
            if run.call_count == 2:
                stopping.append(True)
            return Mock(stdout=b"Child status: 1\nCPU time (s): 0.5\n")

        run.side_effect = interrupt_on_retry
        on_failure = Mock()
        with self.assertRaisesRegex(RuntimeError, "Interrupted"):
            run_with_retries(self.solver, *self.args, on_failure=on_failure)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(self.solver.failures, 1)
        on_failure.assert_called_once_with(.5, ANY)

    def test_inclusive_deadlines(self):
        late = math.nextafter(1, math.inf)
        self.assertEqual(u_step(1, 1), 1)
        self.assertEqual(u_step(late, 1), 0)
        self.assertEqual(u_satcomp(1, 1, 2), 0.5)
        self.assertEqual(u_satcomp(late, 1, 2), 0)

    def test_sat_competition_timeout_is_not_a_solve_at_the_deadline(self):
        times = solve_times([10, 10, 5000, 10000])
        self.assertEqual([u_step(t, 5000) for t in times], [1, 1, 1, 0])
        self.assertEqual([u_parc(t, 5000, 2) for t in times], [.999, .999, .5, 0])
        self.assertEqual(u_exp(times[-1], 1e-4), math.exp(-.5))
        xs, ys = solve_cdf(times)
        np.testing.assert_array_equal(xs, [0, 10, 5000])
        np.testing.assert_array_equal(ys, [0, .5, .75])


class NeighbourTests(unittest.TestCase):
    def test_valid_reproducible_batches_for_every_solver(self):
        for name in ("lingeling", "Spear-32_1.2.1", "cryptominisat", "glucose_static"):
            with self.subTest(name=name):
                solver = Solver(name, "runsolver", seed=73)
                for config in (solver.configspace.get_default_configuration(),
                               solver.configspace.sample_configuration()):
                    original = config.get_array().copy()
                    model = Mock()
                    model.predict.side_effect = lambda candidates: np.arange(len(candidates))
                    best = solver.sample_best_neighbour(config, model, rng=np.random.default_rng(8))
                    model.predict.assert_called_once()
                    batch = model.predict.call_args.args[0]
                    self.assertEqual(best, batch[-1])
                    for candidate in batch:
                        candidate.check_valid_configuration()
                        self.assertNotEqual(candidate, config)
                    np.testing.assert_array_equal(config.get_array(), original)
                    solver.sample_best_neighbour(config, model, rng=np.random.default_rng(8))
                    self.assertEqual(model.predict.call_args.args[0], batch)

    def test_excluded_neighbours_do_not_compete(self):
        for name in ("lingeling", "cryptominisat"):
            with self.subTest(name=name):
                solver = Solver(name, "runsolver", seed=73)
                config = solver.configspace.sample_configuration()
                model = Mock()
                model.predict.side_effect = lambda candidates: np.arange(len(candidates))

                def search(exclude):
                    return solver.sample_best_neighbour(config, model, rng=np.random.default_rng(8),
                                                        exclude=exclude)

                search(set())
                batch = model.predict.call_args.args[0]
                taken = {config_key(batch[-1], name), config_key(batch[0], name)}
                best = search(taken)
                remaining = [c for c in batch if config_key(c, name) not in taken]
                self.assertEqual(model.predict.call_args.args[0], remaining)
                self.assertEqual(best, remaining[-1])
                model.predict.reset_mock()
                self.assertIsNone(search({config_key(c, name) for c in batch}))
                model.predict.assert_not_called()


@patch("builtins.print")
class ValidationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "validation_data.p"
        self.solver = Mock(spec=['name', 'run_capped'])
        self.solver.name = "test"
        self.solver.run_capped.return_value = (1, True)
        self.instances = ["a", "b"]
        self.state = {"i_stars": [2, 2, 3], "configs": {
            2: {"config": {"index": 4}}, 3: {"config": {"index": 7}},
        }}
        self.settings = dict(solver=self.solver, utility=(u_step, {"k0": 1}), seed=12)

    def test_instances_without_replacement(self, _):
        pool = list(range(300))
        sample = sample_instances(pool, 200, 12)
        self.assertEqual(len(set(sample)), 200)
        self.assertEqual(sample_instances(reversed(pool), 200, 12), sample)
        self.assertNotEqual(sample_instances(pool, 200, 13), sample)
        self.assertCountEqual(sample_instances(pool, 500, 12), pool)

    def test_cutoff_utility_and_one_score_per_incumbent(self, _):
        self.solver.run_capped.side_effect = [(1, True), (1, False), (1, False), (1, False)]
        scores = validate(self.state, self.instances, 1, self.path, **self.settings)
        self.assertEqual(scores, {2: 0.5, 3: 0.0})
        with self.path.open("rb") as file:
            self.assertEqual(pickle.load(file), scores)

    def test_restart_repeats_exactly_the_unfinished_incumbent(self, _):
        validate(self.state, self.instances, 1, self.path, **self.settings)
        uninterrupted = self.solver.run_capped.call_args_list.copy()
        self.solver.reset_mock()
        self.solver.run_capped.side_effect = [(1, True), (1, True), (1, True), KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            validate(self.state, self.instances, 1, self.path, overwrite=True, **self.settings)
        self.solver.run_capped.side_effect = None
        self.solver.reset_mock()
        scores = validate(self.state, self.instances, 1, self.path, **self.settings)
        self.assertEqual(self.solver.run_capped.call_args_list, uninterrupted[2:])
        self.assertEqual(scores, {2: 1, 3: 1})

    def test_reject_stale_scores(self, _):
        validate(self.state, self.instances, 1, self.path, **self.settings)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            validate(self.state, self.instances, 2, self.path, **self.settings)
        self.state["configs"][2]["config"]["index"] = 9
        with self.assertRaisesRegex(ValueError, "overwrite"):
            validate(self.state, self.instances, 1, self.path, **self.settings)
        self.assertEqual(self.solver.run_capped.call_count, 4)


if __name__ == "__main__":
    unittest.main()
