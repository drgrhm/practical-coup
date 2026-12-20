"""Exercise CLI argument handling, durable training state, and validation together."""

import itertools
import json
import math
import os
import pickle
import runpy
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import coup_runner
from solver import Solver


@patch('builtins.print')
class RunnerTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(root.name)
        pool = Path('sample')
        pool.mkdir()
        for i in range(4):
            (pool / f'{i}.cnf').touch()
        self.run_dir = Path('data/trial')
        Path('bin').mkdir()
        Path('bin/lingeling').write_bytes(b'solver-v1')
        Path('bin/runsolver').write_bytes(b'timer-v1')
        self.args = ['bin/lingeling', 'sample', '--runsolver=bin/runsolver',
                     '--runid=trial', '--no-model', '--n0=2',
                     '--seed=98', '--u=u_step k0=1', '--max_cpu_time=2']

    def load(self, name='training_data.p'):
        with (self.run_dir / name).open('rb') as file:
            return pickle.load(file)

    def test_training_resume_and_validation_share_only_the_instance_pool(self, _):
        with patch.object(Solver, '_invoke') as command:
            command.return_value.stdout = b"s SATISFIABLE\nCPU time (s): 1\n"
            report = coup_runner.main(self.args)
            state = self.load()
            self.assertEqual(state['is_from_random_sample'], [False, True, True])
            self.assertEqual(state['random_counts'], [2, 2])
            self.assertEqual(report['i_star'], state['i_stars'][-1])
            self.assertEqual(state['F_hat'][0], 1)
            self.assertEqual(state['U_hat'][0], 1)
            self.assertEqual(command.call_count, 2)
            coup_runner.main(self.args)
            self.assertEqual(command.call_count, 2)
            coup_runner.main([*self.args[:-1], '--max_cpu_time=4'])
            self.assertEqual(self.load()['total_cpu_time'], 4)
            training = (self.run_dir / 'training_data.p').read_bytes()
            training_seeds = {c.args[0][-2] for c in command.call_args_list}
            command.reset_mock()
            with patch('sys.argv', ['validate.py', 'trial', '--seed=98', '--captime=1']):
                runpy.run_module('validate', run_name='__main__')
            scores = self.load('validation_data.p')
            self.assertEqual(set(scores), set(self.load()['i_stars']))
            self.assertEqual(set(scores.values()), {1.0})
            self.assertEqual(command.call_count, len(scores) * 4)
            validation_seeds = {c.args[0][-2] for c in command.call_args_list}
            self.assertTrue(training_seeds.isdisjoint(validation_seeds))
            self.assertEqual((self.run_dir / 'training_data.p').read_bytes(), training)

    def test_random_only_start_and_incompatible_resume(self, _):
        args = [*self.args[:-1], '--dont_use_default_config', '--max_cpu_time=0']
        coup_runner.main(args)
        self.assertEqual(self.load()['is_from_random_sample'], [True, True])
        self.assertEqual(self.load()['r'], 0)
        for changed in (['--u=u_step k0=2'], ['--seed=99'], ['--n0=4']):
            with self.assertRaisesRegex(ValueError, 'settings'):
                coup_runner.main(args + changed)
        self.assertEqual(self.load('args.p').seed, 98)
        self.assertEqual(self.load()['r'], 0)

    def test_loaded_start_is_extra_and_does_not_shift_random_draws(self, _):
        config = Solver('lingeling', 'unused', seed=3).configspace.sample_configuration()
        with open("start.p", "wb") as file:
            pickle.dump({('lingeling', 'sample'): config}, file)
        args = [*self.args[:-1], '--max_cpu_time=0']
        coup_runner.main(args + ['--load_start_config_from_file=start.p'])
        records = self.load()['configs']
        self.assertEqual(records[0]['config'], config)
        self.assertEqual(records[0]['source'], 'prescribed')
        coup_runner.main(args + ['--dont_use_default_config', '--overwrite'])
        random = self.load()['configs']
        self.assertEqual([records[i+1]['config'] for i in range(2)],
                         [random[i]['config'] for i in range(2)])

    def test_resume_and_validation_reject_changed_files_with_identical_names(self, _):
        args = [*self.args[:-1], '--max_cpu_time=0']
        coup_runner.main(args)
        with patch('sys.argv', ['validate.py', 'trial', '--max_num_instances=1']), \
                patch.object(Solver, 'run_capped', return_value=(.25, True)) as run:
            runpy.run_module('validate', run_name='__main__')
            self.assertEqual(run.call_count, 1)
            selected = self.load('validation_data.p.settings')[0]['instances']
            unselected = next(p for p in Path('sample').glob('*.cnf') if str(p) not in selected)
            originals = {file: file.read_bytes() for file in self.run_dir.iterdir()}
            for path in [Path('bin/lingeling'), Path('bin/runsolver'), unselected]:
                with self.subTest(path=path):
                    contents = path.read_bytes()
                    path.write_bytes(b'changed')
                    with self.assertRaisesRegex(ValueError, 'settings'):
                        coup_runner.main(args)
                    with self.assertRaisesRegex(ValueError, 'training settings'):
                        runpy.run_module('validate', run_name='__main__')
                    path.write_bytes(contents)
            Path('sample/extra.cnf').touch()
            with self.assertRaisesRegex(ValueError, 'training settings'):
                runpy.run_module('validate', run_name='__main__')
            self.assertEqual(run.call_count, 1)
            self.assertEqual(originals, {p: p.read_bytes() for p in self.run_dir.iterdir()})

    def test_resume_compares_executable_contents_across_paths(self, _):
        args = [*self.args[:-1], '--max_cpu_time=0']
        coup_runner.main(args)
        Path('other').mkdir()
        other = Path('other/lingeling')
        other.write_bytes(b'solver-v2')
        with self.assertRaisesRegex(ValueError, 'settings'):
            coup_runner.main([str(other), *args[1:]])
        other.write_bytes(Path('bin/lingeling').read_bytes())
        coup_runner.main([str(other), *args[1:]])

    def test_ctrl_c_while_waiting_for_solver(self, _):
        # The signal can stop runsolver, or only the solver. In the second
        # case runsolver still reports, but the run is not an observation.
        # A scheduler asks with SIGTERM and gets the same answer as Ctrl+C.
        before = {request: signal.getsignal(request) for request in (signal.SIGINT, signal.SIGTERM)}
        reports = (None, b"Child status: 1\nCPU time (s): 0.3\n")
        for request, report in itertools.product(before, reports):
            def stop(*args, **kwargs):
                signal.getsignal(request)(request, None)
                if report is None:
                    raise subprocess.CalledProcessError(1, "runsolver")
                return Mock(stdout=report)
            with self.subTest(request=request, report=report):
                with patch.object(Solver, '_invoke', side_effect=stop) as command:
                    result = coup_runner.main([*self.args, '--overwrite'])
                self.assertEqual(command.call_count, 1)
                self.assertEqual(result, {'i_star': 0, 'epsilon': 1, 'gamma': 1})
                self.assertEqual(self.load()['pending'][0]['observations'], [])
                self.assertEqual(self.load()['r'], 0)
                self.assertFalse((self.run_dir / 'solver_failures.txt').exists())
                with patch.object(Solver, 'run_capped', return_value=(1, False)):
                    coup_runner.main(self.args)
                self.assertEqual(self.load()['r'], 1)
                self.assertEqual({r: signal.getsignal(r) for r in before}, before)

    def test_batch_sigterm_stops_only_the_active_wrapper_and_leaves_call_pending(self, _):
        # In a direct batch job Slurm can signal only the Python parent.
        for hangs in (False, True):
            with self.subTest(hangs=hangs), patch('solver.subprocess.Popen') as launch:
                child = launch.return_value.__enter__.return_value
                child.returncode = 0

                def wait(timeout):
                    if timeout == 0.25:
                        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                        raise subprocess.TimeoutExpired('runsolver', timeout)
                    self.assertEqual(timeout, 5)
                    if hangs:
                        raise subprocess.TimeoutExpired('runsolver', timeout)
                    # Even plausible output after our termination request must
                    # not become an observation or a failed configuration.
                    return b"s SATISFIABLE\nCPU time (s): 1\n", b""

                child.communicate.side_effect = wait
                coup_runner.main([*self.args, '--overwrite'])
                launch.assert_called_once()
                child.terminate.assert_called_once_with()
                self.assertEqual(child.kill.call_count, int(hangs))
                self.assertEqual(self.load()['pending'][0]['observations'], [])
                self.assertEqual(self.load()['total_cpu_time'], 0)
                self.assertFalse((self.run_dir / 'solver_failures.txt').exists())
                with patch.object(Solver, '_invoke') as retry:
                    retry.return_value.stdout = b"s SATISFIABLE\nCPU time (s): 1\n"
                    coup_runner.main(self.args)
                    self.assertEqual(retry.call_args_list[0].args[0], launch.call_args.args[0])
                    self.assertEqual(self.load()['r'], 1)

    def test_deferred_stop_keeps_a_completed_call_and_skips_the_next_one(self, _):
        # Exercise the scheduler warning on POSIX and the equivalent soft
        # stop on systems without SIGUSR1.
        request = getattr(signal, 'SIGUSR1', signal.SIGINT)
        previous = signal.getsignal(request)
        with patch('solver.subprocess.Popen') as launch:
            child = launch.return_value.__enter__.return_value
            child.returncode = 0

            def wait(timeout):
                if child.communicate.call_count == 1:
                    signal.getsignal(request)(request, None)
                    raise subprocess.TimeoutExpired('runsolver', timeout)
                return b"s SATISFIABLE\nCPU time (s): 1\n", b""

            child.communicate.side_effect = wait
            coup_runner.main(self.args)
            launch.assert_called_once()
            child.terminate.assert_not_called()
            child.kill.assert_not_called()
        self.assertEqual(signal.getsignal(request), previous)
        self.assertEqual(self.load()['total_cpu_time'], 1)
        self.assertEqual(self.load()['r'], 0)
        with patch.object(Solver, 'run_capped', return_value=(1, True)) as retry:
            coup_runner.main(self.args)
            retry.assert_called_once()
        self.assertEqual(self.load()['r'], 1)

    def test_history_of_invocations_reports_a_changed_environment(self, output):
        def history():
            lines = (self.run_dir / 'invocations.jsonl').read_text(encoding='utf-8').splitlines()
            return [json.loads(line) for line in lines]

        def warnings():
            return [call for call in output.call_args_list if 'changed since' in str(call)]

        with patch.object(Solver, 'run_capped', return_value=(1, True)):
            coup_runner.main(self.args)
            coup_runner.main([*self.args[:-1], '--max_cpu_time=4'])
            first, second = history()
            self.assertEqual((first['round'], first['total_cpu_time']), (0, 0))
            self.assertEqual((second['round'], second['total_cpu_time']), (1, 2))
            self.assertEqual(second['command'][-1], '--max_cpu_time=4')
            self.assertRegex(first['code'], '^[0-9a-f]{16}$')
            self.assertRegex(first['numpy'], r'^numpy==\d')
            self.assertRegex(first['xgboost'], r'^xgboost(-cpu)?==\d')
            self.assertRegex(first['python'], r'^3\.')
            self.assertEqual(*({key: entry[key] for key in coup_runner.environment()}
                               for entry in (first, second)))
            self.assertEqual(warnings(), [])
            # An edit to any of these files or another package version changes the run.
            changed = dict(coup_runner.environment(), code='0' * 16, xgboost='0.1')
            with patch.object(coup_runner, 'environment', return_value=changed):
                coup_runner.main([*self.args[:-1], '--max_cpu_time=6'])
            self.assertEqual(len(warnings()), 1)
            self.assertIn('code, xgboost changed since', str(warnings()[0]))
            self.assertEqual([entry['code'] for entry in history()][2], '0' * 16)
            # A new run starts a new history.
            coup_runner.main([*self.args, '--overwrite'])
            self.assertEqual(len(history()), 1)
            self.assertEqual(len(warnings()), 1)

    def test_code_digest_covers_every_source_file_but_not_line_endings(self, _):
        def digest(read):
            with patch.object(Path, 'read_bytes', read):
                return coup_runner.environment()['code']

        text = b"x = 1\ny = 2\n"
        plain = digest(lambda path: text)
        self.assertEqual(digest(lambda path: text.replace(b"\n", b"\r\n")), plain)
        for name in coup_runner.SOURCES:
            self.assertNotEqual(digest(lambda path: text + b"#" * (path.name == name)), plain)
        self.assertEqual(digest(lambda path: text + b"#" * (path.name == 'smac_runner.py')), plain)

    def test_retry_excludes_failed_time_and_uses_the_same_draw_in_both_phases(self, _):
        failed = Mock(stdout=b"Child status: 1\nCPU time (s): 0.75\n")
        solved = Mock(stdout=b"s SATISFIABLE\nCPU time (s): 1\n")
        now = 100.0

        def invoke(command):
            nonlocal now
            result = next(responses)
            now += 7 if result is failed else 1
            return result

        responses = iter([solved, failed, solved])
        with patch.object(Solver, '_invoke', side_effect=invoke) as command, \
                patch('time.monotonic', side_effect=lambda: now):
            coup_runner.main([*self.args, '--max_wallclock_time=2'])
        self.assertEqual(command.call_args_list[1], command.call_args_list[2])
        state = self.load()
        self.assertEqual((state['r'], state['eligible_reports']), (1, 2))
        self.assertEqual(state['observation_times_wallclock'], [0, 2])
        self.assertEqual(state['observation_times_cpu'], [0, 2])
        self.assertEqual((state['failed_wallclock_time'], state['failed_cpu_time']), (7, .75))
        self.assertEqual([state['configs'][i]['failures'] for i in (0, 1)], [0, 1])
        self.assertEqual(state['configs'][1]['completed'], {0: 1})
        self.assertEqual(list(state['F_hat'][:2]), [1, 1])
        self.assertIn('Child status: 1', (self.run_dir / 'solver_failures.txt').read_text())

        with patch.object(Solver, '_invoke', side_effect=[failed] + [solved] * 4) as command, \
                patch('sys.argv', ['validate.py', 'trial', '--captime=1']):
            runpy.run_module('validate', run_name='__main__')
        self.assertEqual(command.call_args_list[0], command.call_args_list[1])
        self.assertEqual(self.load('validation_data.p'), {0: 1.0})
        self.assertEqual(self.load('validation_data.p.skipped'), {0: []})
        self.assertEqual(len((self.run_dir / 'validation_failures.txt').read_text().splitlines()), 1)

    @staticmethod
    def solver_pair(invocation):
        seed, instance = invocation.args[0][-2:]
        return instance, int(seed.removeprefix('--seed='))

    def test_persistent_failure_skips_draw_and_restart_uses_next_pair(self, _):
        failed = Mock(stdout=b"Child status: 1\nCPU time (s): 0.25\n")
        solved = Mock(stdout=b"s SATISFIABLE\nCPU time (s): 1\n")
        # The default fails. Its challenger still runs and finishes the round.
        with patch.object(Solver, '_invoke', side_effect=[failed] * 3 + [solved]) as command:
            coup_runner.main([*self.args[:-1], '--max_cpu_time=1'])
        state = self.load()
        attempt = command.call_args_list[0]
        self.assertEqual(command.call_args_list[:3], [attempt] * 3)
        self.assertEqual(command.call_count, 4)
        self.assertEqual((state['r'], state['pending'], state['m'][1]), (1, [], 1))
        self.assertEqual((state['total_cpu_time'], state['failed_cpu_time']), (1, .75))
        self.assertEqual(state['total_capped_time'], 1)
        record = state['configs'][0]
        self.assertEqual((state['m'][0], record['failures'], record['next_draw']), (0, 3, 1))
        self.assertEqual((record['pairs'], record['runtimes'], record['completed']), ([], {}, {}))
        instance, seed = self.solver_pair(attempt)
        pair = (state['settings']['instances'].index(instance), seed)
        self.assertEqual(len(record['skipped']), 1)
        skipped = record['skipped'][0]
        self.assertEqual((skipped['pair'], skipped['cap'], skipped['rerun']), (pair, 1, False))

        with patch.object(Solver, '_invoke', return_value=solved) as resumed:
            coup_runner.main([*self.args[:-1], '--max_cpu_time=3'])
        state = self.load()
        resumed_record = state['configs'][0]
        self.assertEqual((state['total_cpu_time'], state['failed_cpu_time']), (3, .75))
        self.assertEqual((state['m'][0], resumed_record['next_draw']), (1, 2))
        self.assertEqual(resumed_record['skipped'], record['skipped'])
        self.assertNotIn(pair, resumed_record['pairs'])
        index, seed = resumed_record['pairs'][0]
        self.assertIn((state['settings']['instances'][index], seed),
                      [self.solver_pair(c) for c in resumed.call_args_list])

    def test_validation_omits_persistent_failure_only_for_affected_incumbent(self, _):
        failed = Mock(stdout=b"Child status: 1\nCPU time (s): 0.25\n")
        timeout = Mock(stdout=b"Maximum CPU time exceeded\nCPU time (s): 1.75\n")
        solved = Mock(stdout=b"s SATISFIABLE\nCPU time (s): 0.25\n")
        with patch.object(Solver, '_invoke', side_effect=[timeout, solved]):
            coup_runner.main([*self.args, '--u=u_step k0=0.5'])
        self.assertEqual(self.load()['i_stars'], [0, 1])
        responses = [failed] * 3 + [solved, timeout, solved] + [solved] * 4
        with patch('sys.argv', ['validate.py', 'trial', '--captime=1']), \
                patch.object(Solver, '_invoke', side_effect=responses) as commands:
            runpy.run_module('validate', run_name='__main__')
        attempts = commands.call_args_list
        self.assertEqual(attempts[:3], [attempts[0]] * 3)
        pairs = [self.solver_pair(c) for c in attempts]
        self.assertEqual(pairs[2:6], pairs[6:])
        self.assertEqual(self.load('validation_data.p.skipped'), {0: [pairs[0]], 1: []})
        self.assertEqual(self.load('validation_data.p'), {0: 2 / 3, 1: 1.0})

    def test_validation_all_skipped_is_missing_and_cached_until_overwrite(self, _):
        coup_runner.main([*self.args[:-1], '--max_cpu_time=0'])
        failed = Mock(stdout=b"Child status: 1\nCPU time (s): 0.25\n")
        argv = ['validate.py', 'trial', '--captime=1']
        with patch('sys.argv', argv):
            with patch.object(Solver, '_invoke', return_value=failed) as commands:
                runpy.run_module('validate', run_name='__main__')
            self.assertEqual(commands.call_count, 12)
            skipped = [self.solver_pair(c) for c in commands.call_args_list[::3]]
            self.assertEqual(len(set(skipped)), 4)
            self.assertTrue(math.isnan(self.load('validation_data.p')[0]))
            self.assertEqual(self.load('validation_data.p.skipped'), {0: skipped})
            with patch.object(Solver, '_invoke') as resumed:
                runpy.run_module('validate', run_name='__main__')
                resumed.assert_not_called()
            self.assertTrue(math.isnan(self.load('validation_data.p')[0]))
            self.assertEqual(self.load('validation_data.p.skipped'), {0: skipped})
            # A cached score without a matching coverage record is unusable.
            with (self.run_dir / 'validation_data.p.skipped').open('wb') as file:
                pickle.dump({}, file)
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                runpy.run_module('validate', run_name='__main__')
        with patch('sys.argv', [*argv, '--overwrite']), patch.object(Solver, '_invoke') as fresh:
            fresh.return_value.stdout = b"s SATISFIABLE\nCPU time (s): 0.5\n"
            runpy.run_module('validate', run_name='__main__')
        self.assertEqual([self.solver_pair(c) for c in fresh.call_args_list], skipped)
        self.assertEqual(self.load('validation_data.p'), {0: 1.0})
        self.assertEqual(self.load('validation_data.p.skipped'), {0: []})

    def test_cutoff_and_measured_cpu_are_separate_from_utility_cap(self, _):
        # First incumbent times out. Its challenger wins after the budget expires.
        timeout = Mock(stdout=b"Maximum CPU time exceeded\nCPU time (s): 1.25\n")
        solved = Mock(stdout=b"s SATISFIABLE\nCPU time (s): 0.25\n")
        now = 100.0

        def invoke(command):
            nonlocal now
            now += 2
            return timeout if now == 102 else solved

        self.assertEqual(coup_runner.parse_args(self.args).max_wallclock_time, 86400)
        with patch.object(Solver, '_invoke', side_effect=invoke) as command, \
                patch('time.monotonic', side_effect=lambda: now):
            result = coup_runner.main([*self.args[:-1], '--u=u_step k0=0.5',
                                       '--max_wallclock_time=3'])
        state = self.load()
        self.assertEqual(command.call_count, 2)
        self.assertEqual(state['total_cpu_time'], 1.5)
        self.assertEqual(state['total_capped_time'], 1.25)
        self.assertEqual(state['configs'][0]['completed'], {})
        self.assertEqual(state['eligible_reports'], 1)
        self.assertEqual(state['i_stars'], [0, 1])
        self.assertEqual(result['i_star'], 0)
        self.assertEqual(state['limits'][1], 3)
        self.assertEqual(state['observation_times_wallclock'], [0, 4])

    def test_validation_pairs_incumbents_and_ignores_late_reports(self, _):
        with patch.object(Solver, '_invoke') as command:
            command.return_value.stdout = b"s SATISFIABLE\nCPU time (s): 1\n"
            coup_runner.main(self.args)
            state = self.load()
            state.update(i_stars=[0, 1, 2], eligible_reports=2)
            with (self.run_dir / 'training_data.p').open('wb') as file:
                pickle.dump(state, file)
            command.reset_mock()
            with patch('sys.argv', ['validate.py', 'trial']):
                runpy.run_module('validate', run_name='__main__')
        self.assertEqual(self.load('validation_data.p'), {0: 1.0, 1: 1.0})
        pairs = [call.args[0][-2:] for call in command.call_args_list]
        self.assertEqual(pairs[:4], pairs[4:])


if __name__ == '__main__':
    unittest.main()
