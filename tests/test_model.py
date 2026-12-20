import unittest
from copy import deepcopy
from unittest.mock import Mock, call, patch

import ConfigSpace as CS
import numpy as np
from scipy.stats import spearmanr

from model import Model
from solver import Solver
from utils import config_key


class ModelTests(unittest.TestCase):
    def setUp(self):
        space = CS.ConfigurationSpace({'x': (0, 20)}, seed=7)
        self.configs = [CS.Configuration(space, values={'x': i}) for i in range(12)]
        self.records = {
            0: {'config': self.configs[0], 'runtimes': {0: 2.0, 1: 4.0}},
            1: {'config': self.configs[1], 'runtimes': {}},
            2: {'config': self.configs[2], 'runtimes': {0: 1.0}},
        }

    def test_bootstrap_protocol_and_updated_means(self):
        model = Model(lambda t: 1 / t, ['x'], seed=11)
        expected_rng = np.random.default_rng(11)
        with patch('model.xgb.train') as train:
            starts = model.train(self.records)
            self.assertEqual(starts, [self.configs[2], self.configs[0]])
            self.assertEqual(train.call_count, 100)
            for args, kwargs in train.call_args_list:
                params, data = args
                self.assertEqual(params['objective'], 'reg:squarederror')
                self.assertEqual(params['max_depth'], 3)
                self.assertEqual(params['learning_rate'], .3)
                self.assertEqual(params['nthread'], 1)
                self.assertEqual(kwargs['num_boost_round'], 100)
                # The unobserved configuration supplies neither a target nor a start.
                expected = expected_rng.choice([0.375, 1.0], size=6, replace=True)
                np.testing.assert_array_equal(data.get_label(), expected)

            self.records[2]['runtimes'][0] = 8.0
            self.records[1]['runtimes'][0] = 2.0
            starts = model.train(self.records)
            self.assertEqual(starts, [self.configs[1], self.configs[0], self.configs[2]])
            self.assertEqual(train.call_args.args[1].num_row(), 6)

    def test_single_request_retains_the_entire_ensemble(self):
        model = Model(lambda t: 1 / t, ['x'])
        model.models = [Mock() for _ in range(3)]
        for member, value in zip(model.models, [0.1, 0.4, 0.9]):
            member.predict.return_value = np.array([value])
        predictions = model.predict(self.configs[0], average=False)
        np.testing.assert_array_equal(predictions, [0.1, 0.4, 0.9])
        self.assertAlmostEqual(np.percentile(predictions, 95), 0.85)
        self.assertAlmostEqual(model.predict(self.configs[0]), 1.4 / 3)

    def test_real_boosters_predict_consistently_and_use_private_randomness(self):
        def fit():
            model = Model(lambda t: 1 / t, ['x'], num_models=6, num_trees=3,
                          rng=np.random.default_rng(29))
            model.train(self.records)
            return model

        state = np.random.get_state()
        model = fit()
        batch = model.predict(self.configs[:3], average=False)
        self.assertEqual(batch.shape, (6, 3))
        self.assertGreater(np.ptp(batch[:, 0]), 0)
        np.testing.assert_array_equal(fit().predict(self.records, average=False), batch)
        for i, config in enumerate(self.configs[:3]):
            np.testing.assert_array_equal(model.predict(config, average=False), batch[:, i])
            self.assertTrue(np.isscalar(model.predict(config)))
            self.assertAlmostEqual(model.predict(config), np.mean(batch[:, i], dtype=float))
        np.testing.assert_equal(np.random.get_state(), state)

    def test_default_settings_fit_a_known_signal_and_separate_neighbours(self):
        # A learning rate too small for 100 rounds compresses the predictions
        # and gives most neighbours of a configuration the same score.
        solver = Solver('lingeling', 'unused', seed=73)
        space = solver.configspace
        names = list(space)
        weights = np.random.default_rng(1).normal(size=len(names))
        # Categorical entries of a vector are indices. Scale them all to [0, 1].
        sizes = np.array([max(1, len(getattr(space[name], 'choices', 'ab')) - 1) for name in names])

        def truth(config):
            return float(1 / (1 + np.exp(-1.5 * weights @ (config.get_array() / sizes - .5))))

        train = space.sample_configuration(size=150)
        fresh = space.sample_configuration(size=200)
        records = {i: {'config': c, 'runtimes': {0: truth(c)}} for i, c in enumerate(train)}
        model = Model(lambda t: t, names, num_models=10, seed=5)
        model.train(records)
        target = [truth(c) for c in fresh]
        predicted = model.predict(fresh)
        self.assertGreater(spearmanr(predicted, target)[0], .78)
        self.assertGreater(np.polyfit(target, predicted, 1)[0], .4)
        recorder = Mock()
        recorder.predict.side_effect = model.predict
        for config in train[:5]:
            solver.sample_best_neighbour(config, recorder, rng=np.random.default_rng(3))
            scores = model.predict(recorder.predict.call_args.args[0])
            self.assertGreater(len(np.unique(scores)), .8 * len(scores))

    def test_proposal_uses_percentile_to_continue_and_mean_to_choose(self):
        model = Model(lambda t: 1 / t, ['x'], num_models=3, num_trees=1, seed=7)
        rng = np.random.default_rng(5)
        solver, candidates = Mock(), Mock()
        first, second, third, random = self.configs[3:7]
        solver.sample_best_neighbour.side_effect = [first, second, third]
        candidates.sample_configuration.return_value = [random] * 10000
        # The second step raises the percentile but lowers the first prediction.
        # The third raises the mean but lowers the percentile, so it is rejected.
        scores = {first: [0.3, 0.3, 0.35], second: [0.2, 0.4, 1.0],
                  third: [0.6] * 3, random: [0.57] * 3}

        def predict(configs, average=True):
            if not average:
                return np.array(scores[configs])
            self.assertEqual(configs, [second] + [random] * 10000)
            return np.array([np.mean(scores[c]) for c in configs])

        with patch.object(model, 'predict', predict):
            result = model.propose(self.records, solver, rng, candidates, num_best_configs=1)
        self.assertIs(result, random)
        candidates.sample_configuration.assert_called_once_with(size=10000)
        existing = {config_key(config) for config in self.configs[:3]}
        self.assertEqual(solver.sample_best_neighbour.call_args_list, [
            call(config, model, rng=rng, exclude=existing)
            for config in [self.configs[2], first, second]
        ])

    def test_exhausted_search_pool_returns_no_proposal(self):
        model = Model(lambda t: 1 / t, ['x'], num_models=1, num_trees=1, seed=7)
        rng = np.random.default_rng(5)
        solver, pool = Mock(), Mock()
        solver.sample_best_neighbour.return_value = None
        # The model prefers small x, where every configuration is present.
        with patch.object(model, 'predict', lambda configs: np.array([-c['x'] for c in configs])):
            pool.sample_configuration.return_value = [self.configs[i] for i in (2, 1, 7, 5, 7, 0)]
            result = model.propose(self.records, solver, rng, pool, num_random_configs=6)
            self.assertIs(result, self.configs[5])
            pool.sample_configuration.return_value = [self.configs[i] for i in (2, 1, 2)]
            result = model.propose(self.records, solver, rng, pool, num_random_configs=3)
            self.assertIsNone(result)
            self.assertIsNone(model.propose(self.records, solver, rng, pool, num_random_configs=0))

    def test_configuration_key_ignores_parameter_order(self):
        self.assertEqual(config_key({'a': 1, 'b': 2}), config_key({'b': 2, 'a': 1}))

    def test_final_choice_skips_changes_overridden_by_plain(self):
        solver = Solver('lingeling', 'unused')
        start = solver.configspace.get_default_configuration()
        start['plain'] = 1
        redundant = deepcopy(start)
        redundant['locs'] = 123
        novel = deepcopy(start)
        novel['probe'] = 0
        pool = Mock()
        pool.sample_configuration.return_value = [redundant, novel]
        model = Model(lambda t: 0, [], seed=3)
        with patch.object(model, 'train', return_value=[]), \
                patch.object(model, 'predict', return_value=np.array([.9, .1])):
            proposal = model.propose({0: {'config': start}}, solver, None, pool, num_random_configs=2)
        self.assertIs(proposal, novel)

    def test_default_search_starts_at_ten_highest_current_means(self):
        records = {i: {'config': c, 'runtimes': {0: 12 - i}}
                   for i, c in enumerate(self.configs)}
        model = Model(lambda t: 1 / t, ['x'], num_models=1, num_trees=1, seed=7)
        solver = Mock()
        solver.sample_best_neighbour.return_value = None
        candidates = CS.ConfigurationSpace({'x': (0, 20)}, seed=11)
        model.propose(records, solver, np.random.default_rng(5), candidates,
                      num_random_configs=1)
        starts = [c.args[0] for c in solver.sample_best_neighbour.call_args_list]
        self.assertEqual(starts, self.configs[::-1][:10])

    def test_search_is_repeatable_and_leaves_random_draw_stream_untouched(self):
        solver = Solver('cryptominisat', 'unused', seed=10)
        records = {i: {'config': c, 'runtimes': {0: i + 1}}
                   for i, c in enumerate(solver.configspace.sample_configuration(size=5))}
        expected_next_draw = deepcopy(solver.configspace).sample_configuration()

        def propose():
            candidates = deepcopy(solver.configspace)
            candidates.seed(11)
            model = Model(lambda t: 1 / t, list(solver.configspace),
                          num_models=3, num_trees=2, seed=12)
            return model.propose(records, solver, np.random.default_rng(13), candidates,
                                 num_best_configs=2, num_random_configs=20)

        proposal = propose()
        proposal.check_valid_configuration()
        self.assertEqual(proposal, propose())
        self.assertEqual(expected_next_draw, solver.configspace.sample_configuration())
