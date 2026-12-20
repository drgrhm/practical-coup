"""COUP as in Algorithms 2 and 3 of main-fixed.tex."""

import math
import os
import time
import warnings
from bisect import bisect_right
from contextlib import contextmanager
from copy import deepcopy

import numpy as np
from ConfigSpace import Configuration

from bounds import gamma, kl, kl_lower, kl_upper, radius
from solver import MAX_ATTEMPTS, for_coup, input_identity, run_with_retries
from utils import choose_max, safe_save


# Each stream is addressed by its purpose and its position in the algorithm.
# In particular, the number of model candidates never affects the next draw.
_RANDOM, _EVALUATE, _BOOTSTRAP, _NEIGHBOURS, _CANDIDATES = range(5)


class _Interrupted(Exception):
    """An interruption at a point from which the current round can resume."""


def _space_signature(space):
    # ConfigSpace 1.2.2 can compare unequal to its own pickle round trip,
    # especially for conditional spaces. Vector positions also need to match.
    return tuple(space.keys()), space.to_serialized_dict()


def _settings_signature(settings):
    def signature(config):
        if isinstance(config, Configuration):
            return _space_signature(config.config_space), dict(config)
        return config

    fixed = settings['fixed']
    return dict(settings, start=signature(settings['start']),
                fixed=None if fixed is None else [signature(c) for c in fixed])


class COUP:
    """Full COUP by default. Supply fixed_configs for simple COUP.

    A solver exposes configspace and run_capped(config, instance, seed, cap).
    The latter must return (min(runtime, cap), runtime <= cap). A higher-cap
    rerun uses the same pair and must reveal more of the same runtime.
    """

    STATE_VERSION = 7
    _bounds = ('U_hat', 'F_hat', 'U_hat_ucb', 'U_hat_lcb', 'F_hat_lcb', 'UCB', 'LCB')
    _history = ('i_stars', 'epsilon_stars', 'epsilon_fulls', 'gammas', 'random_counts',
                'observation_times_wallclock', 'observation_times_cpu')
    _fields = _bounds + _history + (
        'seed', 'n', 'r', 'k', 'm', 'configs', 'is_from_random_sample',
        'total_cpu_time', 'total_capped_time', 'failed_cpu_time', 'failed_wallclock_time',
        'rerun_conflicts', 'pending', 'add_pending',
    )

    def __init__(self, solver, instances, u, delta=.01, n0=50, k0=1, state=None,
                 start_config=None, savepath=None, usemodel=True, oldaddcond=False,
                 maxseed=100_000_000, *, seed=None, fixed_configs=None, utility_id=None,
                 started_at=None):
        self._clock = time.monotonic() if started_at is None else started_at
        self._limits = (math.inf, math.inf)
        if state and state.get('version') not in (6, self.STATE_VERSION):
            raise ValueError("Incompatible COUP checkpoint. Legacy runs lack verified input "
                             "identities or used different selection, solver or reporting rules, "
                             "and cannot be resumed. Use a new run ID.")
        if (state or savepath is not None) and not utility_id:
            raise ValueError("Provide a stable utility_id including parameters to save or resume COUP")
        if not 0 < delta < 1 or k0 != 1 or not isinstance(n0, int) or n0 < 1:
            raise ValueError("COUP requires 0 < delta < 1, k0 = 1 and integer n0 >= 1")
        if oldaddcond:
            raise ValueError("Algorithm 3 uses epsilon over random draws. Remove --oldaddcond.")
        if int(maxseed) != maxseed or not 0 < maxseed <= 2**63 - 1:
            raise ValueError("maxseed must be a positive integer within int64 range")

        self.solver = for_coup(solver)
        self._spaces = {}
        self.instances = tuple(instances)
        if not self.instances:
            raise ValueError("COUP needs at least one instance")
        self.u = u
        self.delta = delta
        self.k0 = 1
        self.n0 = n0
        self.maxseed = int(maxseed)
        self.savepath = os.fspath(savepath) if savepath is not None else None
        self.simple = fixed_configs is not None
        if self.simple and (not len(fixed_configs) or start_config is not None):
            raise ValueError("Provide a nonempty fixed set without an extra start")
        self.usemodel = usemodel and not self.simple
        self._settings = dict(
            solver=solver.name, instances=self.instances, utility=utility_id,
            inputs=input_identity(solver, self.instances) if utility_id else None,
            delta=delta, n0=n0, maxseed=self.maxseed, model=self.usemodel,
            fixed=fixed_configs, start=start_config,
        )
        if state:
            if (_settings_signature(state['settings']) != _settings_signature(self._settings)
                    or (seed is not None and seed != state['seed'])):
                raise ValueError("Run settings differ from the checkpoint. Use the original "
                                 "arguments or a new run ID.")
            state = deepcopy(state)
            for field in self._fields:
                setattr(self, field, state[field])
            # Rebind the original vectors to the current solver's space.
            # All stored configurations share one space. Check it just once.
            verified = None
            for i, record in self.configs.items():
                # Version 6 could stop on a failure but never skipped a draw.
                if state['version'] == 6:
                    record.update(next_draw=self.m[i], skipped=[])
                config = record['config']
                if isinstance(config, Configuration):
                    if config.config_space is not verified:
                        self._check_space(config.config_space)
                        verified = config.config_space
                    record['config'] = Configuration(self.solver.configspace,
                                                     vector=config.get_array().copy(), config_id=i)
            self._limits = state['limits']
            self._elapsed = state['wallclock_time'] + self.failed_wallclock_time
            return

        self.seed = np.random.SeedSequence(seed).entropy
        self._elapsed = self.total_cpu_time = self.total_capped_time = 0.0
        self.failed_cpu_time = self.failed_wallclock_time = 0.0
        self.n = self.r = self.rerun_conflicts = 0
        self.pending = []
        self.add_pending = False
        self.configs, self.m, self.k = {}, {}, {}
        self.is_from_random_sample = []
        for name in self._bounds:
            setattr(self, name, np.empty(0))
        for name in self._history:
            setattr(self, name, [])

        if self.simple:
            for config in fixed_configs:
                self._insert(config, 'fixed')
        else:
            if start_config is not None:
                self._insert(start_config, 'prescribed')
            for draw in range(n0):
                self._insert(self._random_config(draw), 'random')
        self._report()

    def _key(self, *position):
        return np.random.SeedSequence(self.seed, spawn_key=position)

    def _space(self, purpose, index):
        # ConfigSpace owns a legacy RandomState. Reseed a private sampler
        # at each draw, independently of any previous calls or restarts.
        if purpose not in self._spaces:
            self._spaces[purpose] = deepcopy(self.solver.configspace)
        space = self._spaces[purpose]
        space.seed(self._key(purpose, index).generate_state(4))
        return space

    def _random_config(self, draw):
        return self._space(_RANDOM, draw).sample_configuration()

    def _pair(self, i, j):
        """The j-th evaluation draw for the i-th introduction (with replacement)."""
        rng = np.random.default_rng(self._key(_EVALUATE, i, j))
        return int(rng.integers(len(self.instances))), int(rng.integers(self.maxseed))

    def _check_space(self, space):
        current = self.solver.configspace
        if space is not current and _space_signature(space) != _space_signature(current):
            raise ValueError("Configuration does not match the solver's parameter space")

    def _insert(self, config, source):
        i = self.n
        if isinstance(config, Configuration):
            # Store the vector and one shared space, not a new parameter
            # graph and sampler state for every candidate in the checkpoint.
            self._check_space(config.config_space)
            config = Configuration(self.solver.configspace, vector=config.get_array().copy(), config_id=i)
        else:
            config = deepcopy(config)
            config.config_id = i
        self.configs[i] = dict(config=config, source=source, runtimes={}, completed={},
                               pairs=[], utility_sum=0.0, compensation=0.0,
                               reruns=0, failures=0, next_draw=0, skipped=[])
        self.is_from_random_sample.append(source == 'random')
        self.m[i], self.k[i] = 0, 1
        for name in self._bounds:
            initial = 1.0 if name in ('U_hat_ucb', 'UCB') else 0.0
            setattr(self, name, np.append(getattr(self, name), initial))
        self.n += 1

    def _propose(self):
        if not any(self.m.values()):
            return None  # No training labels if every request so far was skipped.
        # Training is stateless between additions. Restarting a pending
        # proposal reconstructs its own three streams from the same index.
        from model import Model
        model = Model(self.u, [hp.name for hp in self.solver.configspace.values()],
                      rng=np.random.default_rng(self._key(_BOOTSTRAP, self.n)))
        return model.propose(self.configs, self.solver,
                             np.random.default_rng(self._key(_NEIGHBOURS, self.n)),
                             self._space(_CANDIDATES, self.n))

    @contextmanager
    def _external_call(self):
        # Before a solver call or model fit, all finished work is consistent.
        # An interrupted subprocess may raise an ordinary exception instead
        # of KeyboardInterrupt. Never turn a failed call into an observation.
        try:
            yield
        except KeyboardInterrupt as exc:
            raise _Interrupted from exc
        except Exception:
            self.save_state()
            raise

    def add_new_config(self):
        """Alternate after n0 genuine draws, independent of the parity of n0."""
        if self.simple:
            raise ValueError("The set of configurations in simple COUP is fixed")
        additions = self.n - self.n0 - (self.configs[0]['source'] == 'prescribed')
        proposal = None
        if self.usemodel and additions % 2 == 0:
            with self._external_call():
                proposal = self._propose()
        if proposal is not None:
            self._insert(proposal, 'model')
        else:
            # Even if the model pool was exhausted, draw independently.
            # Rejecting repeats here would bias the sample used for gamma.
            self._insert(self._random_config(self.random_count), 'random')
        for i in range(self.n - 1):
            if self.m[i]:
                self.update_bounds(i)
        self.add_pending = False

    # Retain the names of the public numerical helpers.
    d = staticmethod(kl)
    dkl_ucb = staticmethod(kl_upper)
    dkl_lcb = staticmethod(kl_lower)

    def _utility(self, t):
        value = float(self.u(t))
        if not 0 <= value <= 1:
            raise ValueError("Utility must lie in [0, 1]")
        return value

    def update_bounds(self, i):
        """Use current means, cap and n, without scaling or past intersections."""
        a = radius(self.n, self.m[i], self.k[i], self.delta)
        self.F_hat_lcb[i] = kl_lower(self.F_hat[i], a)
        self.U_hat_lcb[i] = kl_lower(self.U_hat[i], a)
        self.U_hat_ucb[i] = kl_upper(self.U_hat[i], a)
        self.UCB[i] = self.U_hat_ucb[i]
        # Utilities are nonnegative, so zero is always a valid lower bound.
        # Every uninformative bound then ties at zero, where i_star prefers
        # the best observed mean to a configuration without data.
        self.LCB[i] = max(0.0, self.U_hat_lcb[i]
                          - self._utility(self.k[i]) * (1 - self.F_hat_lcb[i]))

    def select(self):
        """Select once per round. Empty challenger groups contribute no index."""
        if self.simple:
            if self.n == 1:
                return []
            return [max(range(self.n), key=lambda i: (self.UCB[i], -self.m[i]))]
        first = int(np.argmax(self.U_hat))
        selected = [first]
        # Model proposals compete for the third pull and every other candidate
        # for the second. That includes a prescribed start. It is not an
        # independent draw, so it stays out of the random count and epsilon,
        # but alone in the third group it would be pulled in every round.
        for proposals in (False, True):
            group = (i for i in range(self.n)
                     if (self.configs[i]['source'] == 'model') == proposals and i != first)
            best = max(group, key=lambda i: (self.UCB[i], -self.m[i]), default=None)
            if best is not None:
                selected.append(best)
        return selected

    def _plan(self, i):
        """A pull consists of zero or more reruns followed by one new draw."""
        cap = self.k[i]
        jobs = []
        if (self.m[i] and self.U_hat_ucb[i] - self.U_hat_lcb[i]
                <= self._utility(cap) * (1 - self.F_hat_lcb[i])):
            cap *= 2
            completed = self.configs[i]['completed']
            jobs = [j for j in range(self.m[i]) if j not in completed]
        jobs.append(self.m[i])
        return dict(i=i, cap=cap, jobs=jobs, observations=[])

    def _observe(self, pull, stop):
        i, cap = pull['i'], pull['cap']
        j = pull['jobs'][len(pull['observations'])]
        config = self.configs[i]
        rerun = j < self.m[i]
        pair = config['pairs'][j] if rerun else self._pair(i, config['next_draw'])
        index, seed = pair

        def failed(cpu, elapsed):
            config['failures'] += 1
            self.failed_cpu_time += cpu
            self.failed_wallclock_time += elapsed
            pull['failed_attempts'] = pull.get('failed_attempts', 0) + 1
            if pull['failed_attempts'] < MAX_ATTEMPTS and stop():
                raise _Interrupted

        with self._external_call():
            result = run_with_retries(
                self.solver, config['config'], self.instances[index], seed, cap,
                on_failure=failed, previous_failures=pull.get('failed_attempts', 0))
            pull.pop('failed_attempts', None)
            if result is None:
                config['skipped'].append(dict(pair=pair, cap=cap, rerun=rerun))
                pull['observations'].append(None)
                return
            runtime, completed = result
            if not (0 <= runtime <= cap and (completed or runtime == cap)):
                raise ValueError("Solver returned an inconsistent capped observation")
        if rerun and runtime <= self.k[i]:
            # A previously unfinished sample cannot subsequently finish at
            # or below its old cap under the paper's fixed-runtime assumption.
            if not self.rerun_conflicts:
                warnings.warn("Inconsistent rerun timing. The fixed-runtime assumption "
                              "does not hold for this trace.", RuntimeWarning)
            self.rerun_conflicts += 1
        # These diagnostics count returned calls, including a completed
        # prefix of a pending pull. Resumption must not count them again.
        if rerun:
            config['reruns'] += 1
        measured = getattr(self.solver, 'last_cpu_time', None)
        self.total_cpu_time += runtime if measured is None else measured
        self.total_capped_time += runtime
        pull['observations'].append((pair, float(runtime), bool(completed)))

    def _apply(self, pull):
        i, cap = pull['i'], pull['cap']
        config = self.configs[i]
        # The final job consumes a new draw even if it supplied no observation.
        # Its stream position must not depend on how many samples we retained.
        config['next_draw'] += 1
        for j, observation in zip(pull['jobs'], pull['observations']):
            if observation is None:
                # A failed rerun cannot carry its old timeout into the new mean.
                config['runtimes'].pop(j, None)
                continue
            pair, t, completed = observation
            if j == self.m[i]:
                config['pairs'].append(pair)
            config['runtimes'][j] = t
            if completed:
                config['completed'][j] = t
        # Only the last job is new. Rebuild after every cap change and use
        # compensated summation for the ordinary constant-time update.
        if cap != self.k[i]:
            if len(config['runtimes']) != len(config['pairs']):
                # Reindex the surviving pairs together for later cap increases.
                kept = list(config['runtimes'])
                config['pairs'] = [config['pairs'][j] for j in kept]
                config['runtimes'] = {k: config['runtimes'][j] for k, j in enumerate(kept)}
                config['completed'] = {k: config['completed'][j] for k, j in enumerate(kept)
                                       if j in config['completed']}
            self.k[i] = cap
            config['utility_sum'] = math.fsum(self._utility(t) for t in config['runtimes'].values())
            config['compensation'] = 0.0
        else:
            if pull['observations'][-1] is None:
                return
            _, new_time, _ = pull['observations'][-1]
            new = self._utility(new_time) - config['compensation']
            total = config['utility_sum'] + new
            config['compensation'] = (total - config['utility_sum']) - new
            config['utility_sum'] = total
        self.m[i] = len(config['pairs'])
        if not self.m[i]:
            for name in self._bounds:
                getattr(self, name)[i] = 1.0 if name in ('U_hat_ucb', 'UCB') else 0.0
            return
        self.U_hat[i] = config['utility_sum'] / self.m[i]
        self.F_hat[i] = len(config['completed']) / self.m[i]
        self.update_bounds(i)

    @property
    def random_count(self):
        return sum(self.is_from_random_sample)

    @property
    def i_star(self):
        return int(choose_max(self.LCB, self.U_hat))

    def _gap(self, incumbent, random_only):
        challengers = (self.UCB[i] - self.LCB[incumbent] for i in range(self.n)
                       if i != incumbent and (not random_only or self.is_from_random_sample[i]))
        return float(max(0.0, max(challengers, default=0.0)))

    @property
    def epsilon_star(self):
        return self._gap(self.i_star, random_only=not self.simple)

    @property
    def epsilon_full(self):
        return self._gap(self.i_star, random_only=False)

    @property
    def gamma(self):
        return None if self.simple else gamma(self.random_count, self.delta)

    @property
    def wallclock_time(self):
        return self._elapsed + (time.monotonic() - self._clock) - self.failed_wallclock_time

    def _report(self):
        i = self.i_star
        self.i_stars.append(i)
        self.epsilon_stars.append(self._gap(i, random_only=not self.simple))
        self.epsilon_fulls.append(self._gap(i, random_only=False))
        self.gammas.append(self.gamma)
        self.random_counts.append(self.random_count)
        self.observation_times_cpu.append(self.total_cpu_time)
        # The initial incumbent is available without any solver observations.
        self.observation_times_wallclock.append(self.wallclock_time if len(self.i_stars) > 1 else 0.0)

    @property
    def eligible_reports(self):
        """Keep overruns for a longer restart, but never report them early."""
        cpu, elapsed = self._limits
        return min(bisect_right(self.observation_times_cpu, cpu),
                   bisect_right(self.observation_times_wallclock, elapsed))

    def guarantee(self):
        """Return the last report completed within both cumulative budgets."""
        j = self.eligible_reports - 1
        report = dict(i_star=self.i_stars[j], epsilon=self.epsilon_stars[j])
        if not self.simple:
            report['gamma'] = self.gammas[j]
        return report

    def get_configuration(self, i):
        return self.configs[i]['config']

    def step(self, stop=lambda: False):
        """Finish one round. A budget can expire between any two solver calls."""
        if self.simple and self.n == 1:
            return False
        if self.add_pending:
            if stop():
                return False
            self.add_new_config()
        if not self.pending:
            self.pending = [self._plan(i) for i in self.select()]
        while self.pending:
            pull = self.pending[0]
            while len(pull['observations']) < len(pull['jobs']):
                if stop():
                    return False
                self._observe(pull, stop)
            self._apply(pull)
            self.pending.pop(0)

        self._report()
        self.r += 1
        if not self.simple and self.epsilon_stars[-1] < self.gammas[-1]:
            self.add_pending = True
            if not stop():
                self.add_new_config()
        return True

    def get_state(self):
        """Return a snapshot. The seed and logical indices identify every stream."""
        return deepcopy(self._state())

    def _state(self):
        if not self._settings['utility']:
            raise ValueError("Provide a stable utility_id at initialization to create a checkpoint")
        state = {key: getattr(self, key) for key in self._fields}
        state.update(version=self.STATE_VERSION, settings=self._settings, method='coup',
                     limits=self._limits, eligible_reports=self.eligible_reports,
                     n0=self.n0, k0=self.k0, wallclock_time=self.wallclock_time,
                     epsilon_primes=self.epsilon_stars)
        return state

    def save_state(self):
        if self.savepath is not None:
            safe_save(self._state(), self.savepath)

    def message(self):
        return (f"COUP round={self.r} n={self.n} last report={self.guarantee()} "
                f"CPU={self.total_cpu_time:.3f}s elapsed={self.wallclock_time:.3f}s")

    def optimize(self, max_cpu_time=math.inf, max_wallclock_time=math.inf, savemod=50,
                 printmod=50, *, max_rounds=None, interrupted=lambda: False,
                 save_interval=None):
        """Run to cumulative time/round limits. Return the last complete report.

        Save every savemod rounds. With save_interval, also save once that
        many seconds have passed since the last save, within a round if needed.
        """
        if not (max_cpu_time >= 0 and max_wallclock_time >= 0):
            raise ValueError("Time budgets must be nonnegative")
        self._limits = (max_cpu_time, max_wallclock_time)
        saved = time.monotonic()

        def save():
            nonlocal saved
            self.save_state()
            saved = time.monotonic()

        def stop():
            # A run can resume from the state at any call of this function,
            # so a round that takes hours can be saved before it is complete.
            if save_interval is not None and time.monotonic() - saved >= save_interval:
                save()
            return (interrupted() or self.total_cpu_time >= max_cpu_time
                    or self.wallclock_time >= max_wallclock_time)

        try:
            while not stop() and (max_rounds is None or self.r < max_rounds):
                if not self.step(stop):
                    break
                if savemod and self.r % savemod == 0:
                    save()
                if printmod and self.r % printmod == 0:
                    print(self.message(), flush=True)
        except _Interrupted:
            # A solver or proposal can be interrupted. Its unreturned result
            # has not been applied. Retain the completed prefix of this pull.
            print("COUP interrupted.", flush=True)
        self.save_state()
        return self.guarantee()
