import math

import numpy as np
import xgboost as xgb

from utils import config_key


class Model:
    """Bootstrap ensemble used only to propose configurations (Sections 3.6, 5.1)."""

    # The learning rate is XGBoost's default. With 100 boosting rounds a rate
    # of 0.01 leaves the trees far short of the targets. Predictions are then
    # compressed and most neighbours of a configuration receive equal scores.
    def __init__(self, u, feature_names, num_models=100, num_bootstrap_samples=None,
                 num_trees=100, max_depth=3, learning_rate=.3, validation_configs=None,
                 seed=None, *, rng=None):
        if seed is not None and rng is not None:
            raise ValueError("Pass either seed or rng")
        self.rng = np.random.default_rng(seed) if rng is None else rng
        self.u = u
        self.feature_names = feature_names
        self.num_models = num_models
        self.num_bootstrap_samples = num_bootstrap_samples
        self.num_trees = num_trees
        self.model_params = {
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'objective': 'reg:squarederror',
            'nthread': 1,
        }
        self.validation_configs = validation_configs
        self.models = []

    def train(self, configs):
        """Fit fresh models and return the observed configurations ranked by target."""
        observed, means = [], []
        for record in configs.values():
            times = record['runtimes']
            if not len(times):
                continue
            if isinstance(times, dict):
                times = times.values()
            observed.append(record['config'])
            means.append(math.fsum(self.u(t) for t in times) / len(times))
        if not observed:
            raise ValueError("Training requires at least one observed configuration")

        X = np.stack([c.get_array() for c in observed])
        y = np.asarray(means)
        size = self.num_bootstrap_samples
        if size is None:
            # Section 5.1 sets the sample size using the total configuration
            # count. Only configurations with observations can provide labels.
            size = 2 * len(configs)
        self.models = []
        for _ in range(self.num_models):
            sample = self.rng.choice(len(observed), size=size, replace=True)
            dboot = xgb.DMatrix(X[sample], label=y[sample],
                               feature_names=self.feature_names, nthread=1)
            self.models.append(xgb.train(self.model_params, dboot, num_boost_round=self.num_trees))
        order = sorted(range(len(observed)), key=means.__getitem__, reverse=True)
        return [observed[i] for i in order]

    def predict(self, configs, average=True):
        """Predict a batch or one configuration. The first axis indexes models."""
        single = hasattr(configs, 'get_array')
        if single:
            configs = [configs]
        elif isinstance(configs, dict):
            configs = [record['config'] for record in configs.values()]
        X = np.stack([c.get_array() for c in configs])
        data = xgb.DMatrix(X, feature_names=self.feature_names, nthread=1)
        predictions = np.stack([model.predict(data) for model in self.models])
        if average:
            predictions = predictions.mean(axis=0, dtype=float)
        return predictions.take(0, axis=-1) if single else predictions

    def propose(self, configs, solver, search_rng, candidate_space,
                num_best_configs=10, num_random_configs=10000):
        """Score local optima and a separate pool of random candidates by mean.

        Return None if the entire search pool is already in the candidate set.
        Selecting the best old candidate would start a copy with no data.
        """
        ranked = self.train(configs)
        solver_name = getattr(solver, 'name', None)
        existing = {config_key(record['config'], solver_name) for record in configs.values()}
        candidates = []
        for start in ranked[:num_best_configs]:
            # The neighbour search maximizes the mean over the neighbours
            # that are new. After its first step, accept further moves only
            # if the ensemble's 95th percentile improves.
            current = solver.sample_best_neighbour(start, self, rng=search_rng, exclude=existing)
            if current is None:
                continue
            score = np.percentile(self.predict(current, average=False), 95)
            while True:
                contender = solver.sample_best_neighbour(current, self, rng=search_rng,
                                                         exclude=existing)
                if contender is None:
                    break
                next_score = np.percentile(self.predict(contender, average=False), 95)
                if next_score <= score:
                    break
                current, score = contender, next_score
            candidates.append(current)

        # These candidate draws must never consume the independent draw stream
        # that counts towards gamma.
        if num_random_configs == 1:
            candidates.append(candidate_space.sample_configuration())
        elif num_random_configs > 1:
            candidates.extend(candidate_space.sample_configuration(size=num_random_configs))
        if not candidates:
            return None
        scores = self.predict(candidates)
        # A stable sort keeps the first of equal scores in front, as argmax does.
        for best in np.argsort(-scores, kind='stable'):
            if config_key(candidates[best], solver_name) not in existing:
                return candidates[best]
        return None
