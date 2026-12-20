"""Exercise the two algorithms with repeatable (configuration, instance, seed) runtimes."""

import math
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ConfigSpace as CS
import numpy as np

from bounds import kl_lower, kl_upper, radius
from coup import COUP
from solver import FailedRun, Solver
from utils import config_key


class Synthetic:
    name = 'synthetic'

    def __init__(self, runtime=None):
        self.configspace = CS.ConfigurationSpace({'x': (1, 100)}, seed=43)
        self.runtime = runtime or (lambda config, instance, seed: (config['x'] + instance + seed) % 17 / 2)
        self.calls = []
        self.interrupt_at = None

    def run_capped(self, config, instance, seed, cap):
        if self.interrupt_at == len(self.calls):
            raise KeyboardInterrupt
        self.calls.append((config.config_id, instance, seed, cap))
        t = self.runtime(config, instance, seed)
        return min(t, cap), t <= cap


def utility(t):
    return 1 / max(t, 1)


def algorithm(solver=None, **kwargs):
    return COUP(solver or Synthetic(), range(43), utility,
                **dict(dict(seed=5528, n0=3, usemodel=False, utility_id='1/max(t,1)'), **kwargs))


def fixed(solver, n=2, **kwargs):
    configs = [CS.Configuration(solver.configspace, values={'x': x}) for x in range(1, n + 1)]
    return algorithm(solver, fixed_configs=configs, **kwargs)


class AlgorithmTests(unittest.TestCase):
    def test_real_spaces_round_trip_starts_and_resume_with_new_draws(self):
        for name in ('Spear-32_1.2.1', 'cryptominisat', 'lingeling', 'glucose_static'):
            def build(start=None, state=None, simple=False):
                solver = Solver(name, 'unused', seed=37)
                solver.input_identity = lambda _: 'fixed'
                solver.run_capped = lambda *args: (.3, True)
                if simple:
                    return algorithm(solver, fixed_configs=[start], state=state)
                return algorithm(solver, n0=2, start_config=start, state=state)

            space = Solver(name, 'unused', seed=42).configspace
            for start in (space.get_default_configuration(), space.sample_configuration(), None):
                with self.subTest(name=name, prescribed=start is not None):
                    loaded = pickle.loads(pickle.dumps(start))
                    full = build(loaded)
                    full.step()
                    saved = pickle.loads(pickle.dumps(full.get_state()))
                    resumed = build(start, saved)
                    for run in (full, resumed):
                        run.add_new_config()
                        run.step()
                    self.assertEqual(resumed.guarantee(), full.guarantee())
                    self.assertEqual(resumed.configs, full.configs)
                    if start is not None:
                        with self.assertRaisesRegex(ValueError, 'settings'):
                            build(space.sample_configuration(), saved)
                        fixed_state = pickle.loads(pickle.dumps(build(start, simple=True).get_state()))
                        self.assertEqual(build(loaded, fixed_state, simple=True).n, 1)

    def test_resume_checks_the_space_even_without_a_prescribed_start(self):
        saved = pickle.loads(pickle.dumps(algorithm().get_state()))
        other = Synthetic()
        other.configspace = CS.ConfigurationSpace({'x': (1, 200)}, seed=43)
        with self.assertRaisesRegex(ValueError, 'parameter space'):
            algorithm(other, state=saved)

    def test_exhausted_search_uses_next_unfiltered_independent_draw(self):
        c = algorithm(usemodel=True)
        control = algorithm()
        with patch.object(c, '_propose', return_value=None) as propose:
            for _ in range(2):
                c.add_new_config()
                control.add_new_config()
        propose.assert_called_once()
        self.assertEqual(c.random_count, 5)
        for i in (3, 4):
            self.assertEqual(c.configs[i]['source'], 'random')
            self.assertEqual(c.get_configuration(i), control.get_configuration(i))

    def test_initial_report_and_singleton(self):
        c = algorithm(n0=1)
        self.assertEqual(c.guarantee(), {'i_star': 0, 'epsilon': 0, 'gamma': 1})
        self.assertEqual(c.select(), [0])
        self.assertEqual(c.k[0], 1)
        for key in c._bounds:
            self.assertEqual(getattr(c, key)[0], int(key in ('U_hat_ucb', 'UCB')))
        s = fixed(Synthetic(), 1)
        self.assertEqual(s.optimize(), {'i_star': 0, 'epsilon': 0})
        self.assertEqual(s.solver.calls, [])
        self.assertFalse(s.step())

    def test_doubling_reuses_only_timeouts_and_replaces_old_utilities(self):
        # At cap 1 the old observation earns 1. At cap 2 it can either
        # complete, finish exactly at the cap, or time out again.
        for runtime in (1, 1.5, 2, 3):
            with self.subTest(runtime=runtime):
                s = Synthetic(lambda *_: runtime)
                c = fixed(s)
                c.step()
                c.step()
                self.assertEqual(c.m, {0: 1, 1: 1})
                self.assertEqual(c.F_hat[0], float(runtime == 1))
                self.assertEqual(c.U_hat[0], 1)
                self.assertEqual(c.k[0], 1)
                c.step()
                self.assertEqual(c.k[0], 2)
                self.assertEqual(c.m[0], 2)
                self.assertEqual(c.F_hat[0], float(runtime <= 2))
                self.assertEqual(c.U_hat[0], utility(min(runtime, 2)))
                self.assertEqual(len(c.configs[0]['completed']), 2 if runtime <= 2 else 0)
                self.assertEqual(len(s.calls), 3 if runtime == 1 else 4)
                if runtime > 1:
                    self.assertEqual(s.calls[0][:3], s.calls[2][:3])
                    self.assertEqual(s.calls[2][3], 2)
                self.assertEqual(c.total_cpu_time, sum(min(runtime, call[-1]) for call in s.calls))

    def test_skip_on_doubling_removes_stale_timeout_and_keeps_other_pairs_aligned(self):
        s = Synthetic()
        c = fixed(s)
        pairs = [c._pair(0, j) for j in range(4)]

        def runtime(config, instance, seed):
            return [10, 1.5, 5, 3][pairs.index((instance, seed))]

        s.runtime = runtime
        with patch.object(c, 'select', return_value=[0]):
            c.step()
            c.step()
            self.assertEqual(c.configs[0]['completed'], {1: 1.5})
            # Force another doubling. Only the earlier timeout needs a rerun.
            c.U_hat_ucb[0] = c.U_hat_lcb[0]

            def fail_first(config, instance, seed):
                if (instance, seed) == pairs[0]:
                    raise FailedRun("missing verdict", .1)
                return runtime(config, instance, seed)

            s.runtime = fail_first
            c.step()
            record = c.configs[0]
            self.assertEqual(record['skipped'], [dict(pair=pairs[0], cap=4, rerun=True)])
            self.assertEqual(record['next_draw'], 3)
            self.assertEqual(record['pairs'], pairs[1:3])
            self.assertEqual(record['runtimes'], {0: 1.5, 1: 4})
            self.assertEqual(record['completed'], {0: 1.5})
            self.assertEqual((c.m[0], c.F_hat[0]), (2, .5))
            self.assertAlmostEqual(c.U_hat[0], (utility(1.5) + utility(4)) / 2)
            c.U_hat_ucb[0] = c.U_hat_lcb[0]
            c.step()
            self.assertEqual(s.calls[-2:], [(0, *pairs[2], 8), (0, *pairs[3], 8)])
            self.assertEqual(record['completed'], {0: 1.5, 1: 5, 2: 3})
            self.assertEqual(record['pairs'], pairs[1:])

    def test_all_skipped_restores_unobserved_bounds_and_still_accepts_next_draw(self):
        s = Synthetic(lambda *_: 10)
        c = fixed(s)
        c.step()
        c.step()
        with patch.object(s, 'run_capped', side_effect=FailedRun('failure', .1)) as run:
            c.step()
        self.assertEqual(run.call_count, 6)  # a rerun and a fresh draw
        self.assertEqual((c.k[0], c.m[0]), (2, 0))
        self.assertEqual((c.LCB[0], c.UCB[0]), (0, 1))
        self.assertEqual((c.U_hat[0], c.F_hat[0]), (0, 0))
        self.assertEqual(c.configs[0]['pairs'], [])
        self.assertEqual(c.configs[0]['runtimes'], {})
        c.step()
        self.assertEqual(c.configs[0]['pairs'], [c._pair(0, 2)])
        self.assertEqual(c.U_hat[0], utility(2))

    def test_model_falls_back_if_no_labels_survive(self):
        c = algorithm(n0=1, usemodel=True)
        with patch.object(c.solver, 'run_capped', side_effect=FailedRun('failure', .1)):
            c.step()
        self.assertEqual(c.configs[1]['source'], 'random')
        self.assertEqual(c.configs[0]['next_draw'], 1)
        self.assertEqual(c.total_cpu_time, 0)

    def test_recompute_all_observations_after_each_round(self):
        c = fixed(Synthetic(), 4)
        for _ in range(1000):
            before = c.m.copy()
            selected = c.select()
            self.assertEqual(len(selected), 1)
            self.assertEqual(c.UCB[selected[0]], max(c.UCB))
            c.step()
            for i, config in c.configs.items():
                self.assertEqual(c.m[i], before[i] + (i in selected))
                self.assertEqual(c.m[i], len(config['pairs']))
                if not c.m[i]:
                    continue
                true = [c.solver.runtime(config['config'], c.instances[j], seed)
                        for j, seed in config['pairs']]
                times = [min(t, c.k[i]) for t in true]
                completed = {j: t for j, t in enumerate(true) if t <= c.k[i]}
                self.assertEqual(config['runtimes'], dict(enumerate(times)))
                self.assertEqual(config['completed'], completed)
                mean = math.fsum(utility(t) for t in times) / len(times)
                fraction = len(completed) / len(times)
                self.assertAlmostEqual(c.U_hat[i], mean, places=14)
                self.assertEqual(c.F_hat[i], fraction)
                a = math.log(36 * c.n**2 * c.m[i]**2 * (1 + math.log2(c.k[i]))**2 / c.delta) / c.m[i]
                self.assertAlmostEqual(c.UCB[i], kl_upper(mean, a), places=12)
                self.assertAlmostEqual(c.LCB[i], max(0, kl_lower(mean, a) - utility(c.k[i])
                                                     * (1 - kl_lower(fraction, a))), places=12)
            self.assertEqual(c.LCB[c.i_star], max(c.LCB))
            self.assertEqual(c.epsilon_full, max([0] + [c.UCB[i] - max(c.LCB)
                                                       for i in range(c.n) if i != c.i_star]))
        self.assertGreaterEqual(max(c.k.values()), 4)
        self.assertEqual(c.rerun_conflicts, 0)
        # Early bounds were clipped at zero. By now all are informative.
        self.assertGreater(min(c.LCB), 0)

    def test_mixed_completion_and_timeout_at_equal_observed_time(self):
        c = fixed(Synthetic())
        i = 0
        c._apply(dict(i=i, cap=1, jobs=[0], observations=[((0, 1), 1, True)]))
        c._apply(dict(i=i, cap=1, jobs=[1], observations=[((0, 2), 1, False)]))
        self.assertEqual(c.F_hat[i], .5)
        self.assertEqual(c.configs[i]['completed'], {0: 1})
        self.assertEqual(c.configs[i]['runtimes'], {0: 1, 1: 1})
        self.assertEqual(c._plan(i)['jobs'], [1, 2])

    def test_random_count_and_parity_with_prescribed_and_repeat_draws(self):
        for n0 in (19, 20):
            s = Synthetic()
            start = s.configspace.get_default_configuration()
            with patch.object(COUP, '_random_config', return_value=start), \
                    patch.object(COUP, '_propose', return_value=start):
                c = algorithm(s, n0=n0, usemodel=True, start_config=start)
                self.assertEqual(c.configs[0]['source'], 'prescribed')
                self.assertEqual(c.n, n0 + 1)
                self.assertEqual(c.random_count, n0)
                self.assertTrue(all(c.is_from_random_sample[1:]))
                for added in range(1, 7):
                    c.add_new_config()
                    self.assertEqual(c.configs[c.n-1]['source'], 'model' if added % 2 else 'random')
                    r = n0 + added // 2
                    self.assertEqual(c.random_count, r)
                    self.assertAlmostEqual(c.gamma, math.log(math.pi**2 * r**2 / (.03)) / r)
                self.assertEqual([c.get_configuration(i).config_id for i in range(c.n)], list(range(c.n)))

    def test_select_distinct_maxima_and_compare_the_right_group(self):
        s = Synthetic()
        c = algorithm(s, start_config=s.configspace.get_default_configuration())
        c.U_hat[:] = [.7, .9, .3, .2]
        c.UCB[:] = [.95, .99, .8, .7]
        c.LCB[:] = [.85, .2, .1, 0]
        # The start competes with the draws for the second pull. Without
        # a model proposal there is no third pull.
        self.assertEqual(c.select(), [1, 0])
        self.assertEqual(c.i_star, 0)
        self.assertAlmostEqual(c.epsilon_star, .14)
        c.LCB[1] = .87
        self.assertEqual(c.epsilon_star, 0)
        self.assertAlmostEqual(c.epsilon_full, .08)
        c.U_hat[0] = 1
        self.assertEqual(c.select(), [0, 1])

    def test_only_model_proposals_compete_for_the_third_pull(self):
        s = Synthetic()
        start = s.configspace.get_default_configuration()
        with patch.object(COUP, '_propose', return_value=start):
            c = algorithm(s, usemodel=True, start_config=start)
            c.add_new_config()
            c.add_new_config()
            c.add_new_config()
        self.assertEqual([record['source'] for record in c.configs.values()],
                         ['prescribed', 'random', 'random', 'random', 'model', 'random', 'model'])
        c.U_hat[:] = [.7, .9, .3, .2, .1, .1, .1]
        c.UCB[:] = [.95, .99, .8, .7, .5, .6, .4]
        self.assertEqual(c.select(), [1, 0, 4])
        c.UCB[0] = .75
        self.assertEqual(c.select(), [1, 2, 4])
        # The best observed mean is pulled first, whatever its group.
        c.U_hat[4] = 1
        self.assertEqual(c.select(), [4, 1, 6])
        self.assertEqual(c.random_count, 4)

    def test_poor_prescribed_start_is_not_pulled_in_every_round(self):
        # The start never finishes within 64 seconds. The other candidates do.
        def runtime(config, instance, seed):
            return 100 if config.config_id == 0 else (config['x'] + instance + seed) % 17 / 2

        for usemodel in (False, True):
            with self.subTest(usemodel=usemodel):
                s = Synthetic(runtime)
                start = s.configspace.get_default_configuration()
                with patch.object(COUP, '_propose', lambda optimizer: optimizer.get_configuration(1)):
                    c = algorithm(s, n0=5, usemodel=usemodel, start_config=start)
                    c.optimize(max_rounds=300, printmod=0)
                self.assertEqual(c.r, 300)
                self.assertEqual(c.configs[0]['source'], 'prescribed')
                # It shares the second pull with five to six draws.
                self.assertLess(c.m[0], c.r / 4)
                self.assertLess(c.m[0], max(c.m.values()))
                self.assertFalse(c.is_from_random_sample[0])
                sources = [record['source'] for record in c.configs.values()]
                self.assertEqual(c.random_count, sources.count('random'))

    def test_n_increase_recomputes_current_bounds_without_intersections(self):
        c = algorithm(Synthetic(lambda *_: .5), n0=3)
        c.step()
        n = c.n
        old_mean = c.U_hat.copy()
        old_lower = c.U_hat_lcb.copy()
        c.add_new_config()
        np.testing.assert_array_equal(c.U_hat[:n], old_mean)
        self.assertLess(c.U_hat_lcb[0], old_lower[0])
        a = radius(n + 1, 1, 1, c.delta)
        self.assertAlmostEqual(c.U_hat_lcb[0], math.exp(-a))
        self.assertAlmostEqual(c.F_hat_lcb[0], math.exp(-a))
        # One sample gives 2 exp(-a) - 1 < 0, which is clipped.
        self.assertEqual(c.LCB[0], 0)
        self.assertEqual((c.LCB[-1], c.UCB[-1]), (0, 1))

    def test_lower_bound_is_clipped_and_reports_name_candidates_with_data(self):
        s = Synthetic()
        start = s.configspace.get_default_configuration()
        runs = dict(draws=algorithm(n0=8), start=algorithm(s, n0=8, start_config=start),
                    simple=fixed(Synthetic(), 6))
        for name, c in runs.items():
            with self.subTest(name=name):
                self.assertEqual(c.i_stars, [0])
                for _ in range(60):
                    c.step()
                    self.assertGreater(c.m[c.i_stars[-1]], 0)
                    self.assertGreaterEqual(min(c.LCB), 0)
                    self.assertLessEqual(c.epsilon_fulls[-1], 1)
        # While every bound is zero, the best observed mean is reported.
        solver = Synthetic(lambda config, *_: float(config.config_id == 0))
        c = COUP(solver, range(43), lambda t: 1 - t / 2, n0=3, usemodel=False, seed=5528)
        c.step()
        self.assertEqual((c.m, list(c.U_hat), list(c.LCB)), ({0: 1, 1: 1, 2: 0}, [.5, 1, 0], [0, 0, 0]))
        self.assertEqual(c.i_stars, [0, 1])

    def test_model_draw_has_fresh_stream_and_cannot_shift_random_draws(self):
        def propose(optimizer):
            # Deliberately depend on training observations and consume many
            # candidates. Neither action may reuse or shift evaluation data.
            self.assertTrue(optimizer.configs[0]['pairs'])
            optimizer.solver.configspace.sample_configuration(size=300)
            return optimizer.get_configuration(0)

        with patch.object(COUP, '_propose', propose):
            c = algorithm(n0=1, usemodel=True)
            c.step()
            self.assertEqual(c.configs[1]['source'], 'model')
            c.step()
            self.assertEqual(c.configs[2]['source'], 'random')
            self.assertEqual(c.configs[0]['config'], c.configs[1]['config'])
            self.assertEqual(c.get_configuration(2), algorithm(n0=2).get_configuration(1))
            self.assertEqual(c.configs[1]['pairs'][0], c._pair(1, 0))
            self.assertNotEqual(c.configs[1]['pairs'][0], c.configs[0]['pairs'][0])
            self.assertEqual(c.random_counts, [1, 1, 1])
            self.assertEqual(c.random_count, 2)
        # Replacement is essential, even with only one possible pair.
        same = COUP(Synthetic(), [5], utility, maxseed=1, n0=2, usemodel=False)
        same.step()
        self.assertEqual(same.configs[0]['pairs'], same.configs[1]['pairs'])

    def test_last_report_is_not_best_historical_epsilon(self):
        c = algorithm(n0=1)
        c.optimize(max_rounds=5)
        self.assertEqual(c.epsilon_stars[0], 0)
        self.assertGreater(c.epsilon_stars[-1], 0)
        self.assertEqual(c.guarantee()['epsilon'], c.epsilon_stars[-1])
        self.assertEqual(len(c.i_stars), c.r + 1)

    def test_flags_observable_violation_of_fixed_runtime_assumption(self):
        c = fixed(Synthetic(lambda *_: 3))
        c.step()
        c.step()
        c.solver.runtime = lambda *_: .75
        with self.assertWarnsRegex(RuntimeWarning, "Inconsistent rerun"):
            c.step()
        self.assertEqual(c.rerun_conflicts, 1)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'training_data.p'

    def checkpoint(self):
        with self.path.open('rb') as file:
            return pickle.load(file)

    def assert_same(self, a, b):
        # Physical wall time is not reproducible, logical solver CPU time is.
        for field in a._fields:
            if field == 'observation_times_wallclock':
                continue
            x, y = getattr(a, field), getattr(b, field)
            if field in a._bounds:
                np.testing.assert_array_equal(x, y)
            else:
                self.assertEqual(x, y, field)
        self.assertEqual(a.select(), b.select())
        self.assertEqual(a.guarantee(), b.guarantee())

    def test_checkpoint_mid_retry_and_after_failed_rerun_does_not_reset_attempts(self):
        s = Synthetic(lambda *_: 3)
        c = fixed(s, savepath=self.path)
        c.optimize(max_rounds=2)
        with patch.object(s, 'run_capped', side_effect=FailedRun('failure', .25)) as run:
            c.optimize(interrupted=lambda: run.call_count == 1)
            resumed = fixed(s, state=self.checkpoint(), savepath=self.path)
            resumed.optimize(interrupted=lambda: run.call_count == 3)
        self.assertEqual(run.call_count, 3)
        self.assertEqual(resumed.failed_cpu_time, .75)
        self.assertEqual(self.checkpoint()['pending'][0]['observations'], [None])
        final = fixed(s, state=self.checkpoint())
        final.optimize(max_rounds=3)
        self.assertEqual(final.configs[0]['pairs'], [final._pair(0, 1)])
        self.assertEqual(len(final.configs[0]['skipped']), 1)
        self.assertEqual(final.total_cpu_time, 4)

    def test_version_six_resume_uses_sample_count_as_next_draw(self):
        c = algorithm()
        c.step()
        state = c.get_state()
        state['version'] = 6
        for record in state['configs'].values():
            del record['next_draw'], record['skipped']
        resumed = algorithm(state=state)
        resumed.step()
        c.step()
        self.assert_same(c, resumed)

    def test_budget_during_doubling_then_resume_before_next_sample(self):
        s = Synthetic(lambda *_: 1.5)
        c = fixed(s, savepath=self.path)
        last = c.optimize(max_cpu_time=3.5)
        self.assertEqual(c.r, 2)
        self.assertEqual(c.total_cpu_time, 3.5)
        self.assertEqual(c.m[0], 1)
        self.assertEqual(c.configs[0]['reruns'], 1)
        self.assertEqual(len(c.pending[0]['observations']), 1)
        self.assertEqual(last, c.guarantee())
        resumed = fixed(s, state=self.checkpoint())
        resumed.optimize(max_rounds=30)
        full = fixed(Synthetic(lambda *_: 1.5))
        full.optimize(max_rounds=30)
        self.assert_same(resumed, full)
        self.assertEqual(sum(r['reruns'] for r in resumed.configs.values()),
                         len(s.calls) - sum(resumed.m.values()))
        self.assertEqual(s.calls, full.solver.calls)

    def test_interrupted_mid_round_returns_last_report_without_reselection(self):
        s = Synthetic()
        s.interrupt_at = 1
        c = algorithm(s, savepath=self.path)
        first_report = c.guarantee()
        self.assertEqual(c.optimize(max_rounds=12), first_report)
        self.assertEqual(len(c.i_stars), 1)
        self.assertEqual(sum(c.m.values()), 1)
        s.interrupt_at = None
        resumed = algorithm(s, state=self.checkpoint())
        resumed.optimize(max_rounds=12)
        full = algorithm()
        full.optimize(max_rounds=12)
        self.assert_same(full, resumed)
        self.assertEqual(full.solver.calls, s.calls)

    def test_failed_solver_call_checkpoints_without_inventing_an_observation(self):
        c = algorithm(savepath=self.path)
        with patch.object(c.solver, 'run_capped', side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                c.optimize(max_rounds=1)
        snapshot = self.checkpoint()
        self.assertEqual(snapshot['pending'][0]['observations'], [])
        resumed = algorithm(state=snapshot)
        resumed.step()
        fresh = algorithm()
        fresh.step()
        self.assert_same(fresh, resumed)

    def test_interrupt_training_keeps_the_report_and_pending_addition(self):
        c = algorithm(n0=1, usemodel=True, savepath=self.path)
        with patch.object(COUP, '_propose', side_effect=KeyboardInterrupt):
            c.optimize(max_rounds=2)
        self.assertTrue(c.add_pending)
        self.assertEqual(c.r, 1)
        self.assertEqual(len(c.i_stars), 2)
        resumed = algorithm(n0=1, usemodel=True, state=self.checkpoint())
        full = algorithm(n0=1, usemodel=True)
        with patch.object(COUP, '_propose', return_value=c.get_configuration(0)):
            resumed.optimize(max_rounds=2)
            full.optimize(max_rounds=2)
        self.assert_same(full, resumed)

    def test_periodic_save_is_after_addition_and_snapshot_is_reusable(self):
        c = algorithm(n0=1)
        snapshots = []
        with patch.object(c, 'save_state', side_effect=lambda: snapshots.append(c.get_state())):
            c.optimize(max_rounds=10, savemod=1)
        checkpoint = snapshots[0]
        self.assertEqual(checkpoint['r'], 1)
        self.assertEqual(checkpoint['n'], 2)
        self.assertEqual(checkpoint['random_counts'], [1, 1])
        self.assertFalse(checkpoint['add_pending'])
        for _ in range(2):
            resumed = algorithm(n0=1, state=checkpoint)
            resumed.optimize(max_rounds=10)
            self.assert_same(c, resumed)
        self.assertEqual(checkpoint['m'], {0: 1, 1: 0})

    def test_timed_save_within_a_round_resumes_like_an_uninterrupted_run(self):
        full = algorithm(n0=2)
        full.optimize(max_rounds=40)
        c = algorithm(n0=2)
        snapshots = []
        with patch.object(c, 'save_state', side_effect=lambda: snapshots.append(c.get_state())):
            c.optimize(max_rounds=40, savemod=0, save_interval=0)
        self.assert_same(full, c)
        # One save before each solver call and each addition, and a final one.
        self.assertGreater(len(snapshots), len(c.solver.calls))
        within = [s for s in snapshots if s['pending'] and s['pending'][0]['observations']]
        adding = [s for s in snapshots if s['add_pending']]
        self.assertTrue(within and adding)
        # A run killed without warning resumes from the last such save.
        for snapshot in (within[0], within[len(within) // 2], adding[0], adding[-1]):
            resumed = algorithm(n0=2, state=snapshot)
            resumed.optimize(max_rounds=40)
            self.assert_same(full, resumed)
        # Without an interval only the rounds and the end of the run are saved.
        quiet = algorithm(n0=2)
        with patch.object(quiet, 'save_state') as save:
            quiet.optimize(max_rounds=40, savemod=20)
        self.assertEqual(save.call_count, 3)
        with patch.object(quiet, 'save_state') as save:
            quiet.optimize(max_rounds=80, savemod=0, printmod=0, save_interval=3600)
        self.assertEqual(save.call_count, 1)

    def test_old_or_mismatched_checkpoint_rejected(self):
        with self.assertRaisesRegex(ValueError, "Legacy"):
            algorithm(state={'r': 8})
        for version in (2, 3):
            with self.assertRaisesRegex(ValueError, "Legacy"):
                algorithm(state={'version': version})
        snapshot = algorithm().get_state()
        for kwargs in (dict(n0=8), dict(seed=33), dict(delta=.5), dict(utility_id='other')):
            with self.assertRaisesRegex(ValueError, 'settings'):
                algorithm(state=snapshot, **kwargs)
        with self.assertRaisesRegex(ValueError, "k0"):
            algorithm(k0=2)

    def test_unnamed_utilities_cannot_mix_old_and_new_observations(self):
        solver = Synthetic(lambda *_: .5)
        original = COUP(solver, [1], lambda t: max(0, 1-t), n0=2, usemodel=False,
                        utility_id='uniform-1')
        original.step()
        for settings in ({}, {'utility_id': 'uniform-0.5'}):
            with self.assertRaisesRegex(ValueError, 'utility_id|settings'):
                COUP(solver, [1], lambda t: max(0, 1-2*t), n0=2, usemodel=False,
                     state=original.get_state(), **settings)
        with self.assertRaisesRegex(ValueError, "utility_id"):
            COUP(solver, [1], utility, savepath=self.path)
        with self.assertRaisesRegex(ValueError, "utility_id"):
            COUP(solver, [1], utility, n0=1).get_state()

    def test_full_model_and_random_streams_across_restart(self):
        # Exercise the production XGBoost defaults, candidate pool and
        # ConfigSpace interface. Only the physical SAT solver is replaced.
        def make(**kwargs):
            solver = Solver('lingeling', 'unused', seed=73)
            solver.run_capped = lambda *args: (.25, True)
            solver.input_identity = lambda instances: 'fixed synthetic observations'
            return COUP(solver, range(11), lambda t: 0., n0=1, seed=73,
                        utility_id='zero', **kwargs)

        c = make(savepath=self.path)
        c.optimize(max_rounds=2, savemod=1)
        resumed = make(state=self.checkpoint())
        resumed.optimize(max_rounds=4)
        full = make()
        full.optimize(max_rounds=4)
        self.assert_same(resumed, full)
        self.assertEqual(resumed.random_counts, [1, 1, 1, 2, 2])
        self.assertEqual([record['source'] for record in resumed.configs.values()],
                         ['random', 'model', 'random', 'model', 'random'])
        # With a constant utility the model cannot rank anything. The second
        # proposal must still differ from the first and from every draw.
        keys = [config_key(record['config']) for record in resumed.configs.values()]
        self.assertEqual(len(set(keys)), len(keys))


if __name__ == '__main__':
    unittest.main()
