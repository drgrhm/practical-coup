import os
import math
import time
import pickle
import numpy as np

from utils import baseline_utility


class Hyperband:
    """Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization.

    Li et al., JMLR 2018. Resource = total CPU time spent running a config
    on instance/seed pairs. Each config is run repeatedly (each run capped
    at k0) until its accumulated time reaches the stage budget r_i.

    Sweeps brackets s = s_max, s_max-1, ..., 0 once.
    Each bracket runs Successive Halving starting with n_s configs given
    total time budget r_s, doubling the budget and halving the survivors
    each stage until one config remains at the maximum budget R.

    Parameters
    ----------
    solver       : Solver object (provides configspace and run_capped)
    instances    : list of instance file paths
    u            : (function, parameters) from parse_u, or a unary utility function
    eta          : elimination rate (paper default: 3)
    R            : maximum captime; largest per-run budget
    k0           : minimum captime (smallest per-run budget)
    start_config : optional configuration to seed into the first bracket
    state        : optional saved state dict for resuming
    savepath     : path for pickling state
    maxseed      : upper bound for random seeds
    """

    def __init__(self, solver, instances, u, eta=3, R=300, k0=1,
                 start_config=None, state={}, savepath=None, maxseed=int(1e8)):
        self.solver = solver
        self.instances = instances
        self.u = u
        self.eta = eta
        self.k0 = k0
        self.start_config = start_config
        self.savepath = savepath
        self.maxseed = int(maxseed)

        # s_max = floor(log_eta(R / k0))
        # self.R = k0 * eta^s_max  (effective max resource; <= R)
        self.s_max = math.floor(math.log(R / k0) / math.log(eta))
        self.R = k0 * (eta ** self.s_max)

        self.init_state(state)

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def init_state(self, state):
        self.total_cpu_time = state.get('total_cpu_time', 0)
        self._wallclock_time = state.get('wallclock_time', 0)

        self.configs = state.get('configs', {})   # id -> {'config', 'runtimes', 'completed'}
        self.n_configs = state.get('n_configs', 0)
        self.n_total_runs = state.get('n_total_runs', 0)

        self.incumbent_id = state.get('incumbent_id', None)
        self.incumbent_utility = state.get('incumbent_utility', -np.inf)

        self.t0 = time.time()

    def get_state(self):
        state = {
            'total_cpu_time': self.total_cpu_time,
            'wallclock_time': self._wallclock_time,
            'configs': self.configs,
            'n_configs': self.n_configs,
            'n_total_runs': self.n_total_runs,
            'incumbent_id': self.incumbent_id,
            'incumbent_utility': self.incumbent_utility,
        }

        if self.solver.name == "synthetic":
            state['synthetic_params'] = self.solver.synthetic_params
            state['synthetic_data'] = self.solver.synthetic_data
        
        return state

    def save_state(self):
        with open(self.savepath + '.tmp', 'wb') as f:
            pickle.dump(self.get_state(), f)
        os.replace(self.savepath + '.tmp', self.savepath)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _add_config(self, config):
        cid = self.n_configs
        self.configs[cid] = {'config': config, 'runtimes': {}, 'completed': {}}
        self.n_configs += 1
        return cid

    def _run(self, config_id):
        """Run config once on a fresh random instance/seed with captime k0."""
        config = self.configs[config_id]['config']
        self.configs[config_id]['config'].config_id = config_id
        # if self.solver.name == 'synthetic':
        #     instance = ""
        # else:
        instance = self.instances[np.random.randint(len(self.instances))]

        seed = np.random.randint(0, self.maxseed)
        t, completed = self.solver.run_capped(config, instance, seed, self.k0)

        run_idx = len(self.configs[config_id]['runtimes'])
        self.configs[config_id]['runtimes'][run_idx] = t
        if completed:
            self.configs[config_id]['completed'][run_idx] = t

        self.total_cpu_time += t
        self.n_total_runs += 1
        return t, completed

    def _update_incumbent(self, config_id, utility):
        if utility > self.incumbent_utility:
            self.incumbent_id = config_id
            self.incumbent_utility = utility

    # ------------------------------------------------------------------
    # Successive Halving (inner loop / one bracket)
    # ------------------------------------------------------------------

    def _run_bracket(self, s, max_cpu_time, max_wallclock_time):
        """Run one Successive Halving bracket for parameter s.

        Resource r_i is total CPU time to spend on each config in a stage.
        Each config is run on fresh instance/seed pairs (each capped at k0)
        until its accumulated time reaches r_i. Ranking uses mean utility
        across all runs in that stage.
        Returns True if the global budget was exhausted mid-bracket.
        """
        n_s = math.ceil((self.s_max + 1) / (s + 1) * (self.eta ** s))
        r_s = self.k0 * (self.eta ** (self.s_max - s))  # starting time budget

        print(f"  Bracket s={s}: n={n_s} configs, r={r_s:.3g}", flush=True)

        # Sample n_s fresh random configurations.
        # If this is the very first bracket ever run, seed in start_config.
        config_ids = []
        if self.start_config is not None and self.n_configs == 0:
            print(f"    Using start_config as first configuration.", flush=True)
            config_ids.append(self._add_config(self.start_config))
        for _ in range(n_s - len(config_ids)):
            config_ids.append(self._add_config(
                self.solver.configspace.sample_configuration()
            ))

        # Successive Halving stages
        for i in range(s + 1):
            r_i = r_s * (self.eta ** i)              # total time budget per config
            n_i = math.floor(n_s * (self.eta ** (-i)))  # configs entering this stage

            print(f"    Stage {i}: {len(config_ids)} configs, time budget per config={r_i:.3g}", flush=True)

            stage_utilities = {}
            for ii, cid in enumerate(config_ids):
                print(f"        Config {cid} ({ii+1} of {len(config_ids)}). total_cpu_time={self.total_cpu_time:.4f} ", flush=True)
                config_time = 0.0
                run_utilities = []

                while config_time < r_i:
                    # print(f"        Config {cid}. config_time={config_time:.4f}", flush=True)
                    if (self.total_cpu_time >= max_cpu_time
                            or self.wallclock_time >= max_wallclock_time):
                        return True  # budget exhausted

                    t, completed = self._run(cid)
                    config_time += t
                    run_utilities.append(baseline_utility(self.u, t, completed))

                self._update_incumbent(cid, np.mean(run_utilities))

                stage_utilities[cid] = np.mean(run_utilities)

            # Keep top floor(n_i / eta) survivors for the next stage
            k = max(1, math.floor(n_i / self.eta))
            config_ids = sorted(
                config_ids, key=lambda cid: stage_utilities[cid], reverse=True
            )[:k]

        best_cid = config_ids[0]
        print(f"    Bracket s={s} winner: id={best_cid}, "
              f"utility={stage_utilities[best_cid]:.4f}", flush=True)
        return False  # budget not exhausted

    # ------------------------------------------------------------------
    # Main optimization loop
    # ------------------------------------------------------------------

    def optimize(self, max_cpu_time=float('inf'), max_wallclock_time=float('inf')):
        """Hyperband: single sweep of brackets s_max -> 0."""

        print(f"\nHyperband s_max={self.s_max}, eta={self.eta}, R={self.R:.3g}", flush=True)

        try:
            for s in range(self.s_max, -1, -1):
                exhausted = self._run_bracket(s, max_cpu_time, max_wallclock_time)
                self.save_state()
                if exhausted:
                    print(f"\nHyperband reached budget.", flush=True)
                    print(self.message())
                    return

        except KeyboardInterrupt:
            print(f"\nHyperband received KeyboardInterrupt. Saving state.\n")
            self.save_state()
            print(self.message())
            return

        print(f"\nHyperband finished.", flush=True)
        self.save_state()
        print(self.message())

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def message(self):
        out = (f"Hyperband: s_max={self.s_max}, eta={self.eta}, "
               f"R={self.R:.3g}, n_configs={self.n_configs}, "
               f"n_runs={self.n_total_runs}, "
               f"total_cpu_time={self.total_cpu_time:.1f}, ")
        if self.incumbent_id is not None:
            out += (f"incumbent_id={self.incumbent_id}, "
                    f"incumbent_utility={self.incumbent_utility:.4f}")
        return out

    def guarantee(self):
        return {
            'i_star': self.incumbent_id,
            'utility': self.incumbent_utility,
        }

    def get_configuration(self, config_id):
        return self.configs[config_id]['config']

    @property
    def wallclock_time(self):
        t1 = time.time()
        self._wallclock_time += (t1 - self.t0)
        self.t0 = t1
        return self._wallclock_time
