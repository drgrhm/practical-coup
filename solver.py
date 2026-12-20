import hashlib
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import numpy as np
from copy import copy
from pathlib import Path
from scipy.stats import truncnorm

from ConfigSpace import ConfigurationSpace, Categorical, Float, Integer, InCondition

from utils import config_key


def _digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _executable_digest(command):
    # Match subprocess lookup for both explicit paths and bare commands.
    path = command if os.path.dirname(command) else shutil.which(command)
    if not path:
        raise FileNotFoundError(f"Cannot locate executable {command!r} on PATH")
    return _digest(path)


def input_identity(solver, instances):
    """Custom in-memory solvers may supply their own stable input identity."""
    identify = getattr(solver, "input_identity", None)
    return identify(instances) if identify is not None else None


# class SyntheticConfigurationSpace(ConfigurationSpace):

#     def sample_configuration(self, size=None):
        
#         if size == None:
#             self.num_configs += 1
#             return Configuration(self, {'index': self.num_configs - 1})
#         else:
#             self.num_configs += size
#             return [Configuration(self, {'index': self.num_configs - size + i}) for i in range(size)]




# class SyntheticSolver():
#     def __init__(self, synthetic_params={}, synthetic_data={}, seed=None):
#         self._name = "synthetic"
#         self._synthetic_params = synthetic_params
#         self._synthetic_data = synthetic_data
#         self._parameters = [Integer("number", (0, 1e11), default=0)]
#         self._configspace = ConfigurationSpace(seed=seed)
#         self._configspace.add_hyperparameters(self._parameters)


#     @property
#     def name(self):
#         return self._name
    
#     @property
#     def configspace(self):
#         return self._configspace

#     @property
#     def synthetic_params(self):
#         return self._synthetic_params

#     @property
#     def synthetic_data(self):
#         return self._synthetic_data


#     def sample_synthetic_param(self):
#         """  """
#         mus = [2**x for x in range(12)]
#         ps = [1 / 2**x for x in range(12, 0, -1)]
#         ps[-1] += ps[0] 
#         return np.random.choice(mus, p=ps)


#     def dorun(self, config, instance, seed, captime, timemode="NA"):

#         i = config.config_id
#         j = instance
#         s = seed

#         print(f"DORUN: i={i}, j={j}, s={s}, k={captime}")

#         if i not in self._synthetic_params:
#             self._synthetic_params[i] = self.sample_synthetic_param()

#         if (i, j, s) not in self._synthetic_data:
#             t = np.random.exponential(self._synthetic_params[i])
#             self._synthetic_data[(i, j, s)] = t
#         else:
#             t = self._synthetic_data[(i, j, s)]

#         return min(t, captime)




class FailedRun(RuntimeError):
    """The solver returned without a verdict or timeout, with a valid CPU time."""

    def __init__(self, message, runtime):
        super().__init__(message)
        self.runtime = runtime


def for_coup(solver):
    """Opt in to COUP's solver protocol without changing a shared solver object."""
    if isinstance(solver, Solver) and not solver.coup:
        solver = copy(solver)
        solver.coup = True
    return solver


MAX_ATTEMPTS = 3


def run_with_retries(solver, config, instance, seed, cap, *, on_failure=None,
                     previous_failures=0):
    """Return None only when all attempts on the same draw ended without a verdict."""
    for _ in range(previous_failures, MAX_ATTEMPTS):
        started = time.monotonic()
        try:
            return solver.run_capped(config, instance, seed, cap)
        except FailedRun as error:
            if on_failure is not None:
                on_failure(error.runtime, time.monotonic() - started)
    return None


class Solver():
    """ Class to hold the parameters of different solvers used"""
    def __init__(self, solver_path, runsolver, seed=None, *, coup=False):
        self._path = solver_path
        self._runsolver = runsolver
        self._name = Path(solver_path).name
        self.coup = coup
        self.last_cpu_time = None
        self.failures = 0
        self.failure_log = None  # optional path, one line per such run
        self.interrupted = None  # optional callable: is this process stopping?
        self.terminate_requested = None  # urgent stop during a blocking solver call

        inf = 1e8 # the largest parameter vaule to use
        min_float_value = 1e-8 # the smallest float value to use

        if self._name == 'Spear-32_1.2.1':
            self._param_dict = {
                "--sp-var-dec-heur": {'type': Integer, 'lower': 0, 'upper': 19, 'default': 0, 'log': False},
                "--sp-learned-clause-sort-heur": {'type': Integer, 'lower': 0, 'upper': 19, 'default': 0, 'log': False},
                "--sp-orig-clause-sort-heur": {'type': Integer, 'lower': 0, 'upper': 19, 'default': 0, 'log': False},
                "--sp-res-order-heur": {'type': Integer, 'lower': 0, 'upper': 19, 'default': 0, 'log': False},
                "--sp-clause-del-heur": {'type': Integer, 'lower': 0, 'upper': 2, 'default': 2, 'log': False},
                "--sp-phase-dec-heur": {'type': Integer, 'lower': 0, 'upper': 6, 'default': 5, 'log': False},
                "--sp-resolution": {'type': Integer, 'lower': 0, 'upper': 2, 'default': 1, 'log': False},
                "--sp-variable-decay": {'type': Float, 'lower': 1, 'upper': 2, 'default': 1.4, 'log': True},
                "--sp-clause-decay": {'type': Float, 'lower': 1, 'upper': 2, 'default': 1.4, 'log': True},
                "--sp-restart-inc": {'type': Float, 'lower': 1.1, 'upper': 1.9, 'default': 1.5, 'log': False},
                "--sp-learned-size-factor": {'type': Float, 'lower': 0.1, 'upper': 1.6, 'default': 0.4, 'log': True},
                "--sp-learned-clauses-inc": {'type': Float, 'lower': 1.1, 'upper': 1.5, 'default': 1.3, 'log': False},
                "--sp-clause-activity-inc": {'type': Float, 'lower': 0.5, 'upper': 1.5, 'default': 1, 'log': False},
                "--sp-var-activity-inc": {'type': Float, 'lower': 0.5, 'upper': 1.5, 'default': 1, 'log': False},
                "--sp-rand-phase-dec-freq": {'type': Categorical, 'set': [0, 0.0001, 0.001, 0.005, 0.01, 0.05], 'default': 0.001},
                "--sp-rand-var-dec-freq": {'type': Categorical, 'set': [0, 0.0001, 0.001, 0.005, 0.01, 0.05], 'default': 0.001},
                "--sp-rand-var-dec-scaling": {'type': Float, 'lower': 0.3, 'upper': 1.1, 'default': 1, 'log': False},
                "--sp-rand-phase-scaling": {'type': Float, 'lower': 0.3, 'upper': 1.1, 'default': 1, 'log': False},
                "--sp-max-res-lit-inc": {'type': Float, 'lower': .25, 'upper': 4, 'default': 1, 'log': False},
                "--sp-first-restart": {'type': Integer, 'lower': 25, 'upper': 3200, 'default': 100, 'log': True},
                "--sp-res-cutoff-cls": {'type': Integer, 'lower': 2, 'upper': 20, 'default': 8, 'log': True},
                "--sp-res-cutoff-lits": {'type': Integer, 'lower': 100, 'upper': 1600, 'default': 400, 'log': True},
                "--sp-max-res-runs": {'type': Integer, 'lower': 1, 'upper': 32, 'default': 4, 'log': True},
                "--sp-update-dec-queue": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 1, 'log': False},
                "--sp-use-pure-literal-rule": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 1, 'log': False},
                "--sp-clause-inversion": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 1, 'log': False}
            }
            self._parameters = self.construct_parameters()
            self._configspace = ConfigurationSpace(seed=seed)
            self._configspace.add(self._parameters)
            self._conditions = [
                InCondition(self._configspace["--sp-rand-phase-dec-freq"], self._configspace["--sp-phase-dec-heur"], [0,1,3,4,5,6]),
                InCondition(self._configspace["--sp-rand-var-dec-scaling"], self._configspace["--sp-rand-var-dec-freq"], [0.0001, 0.001, 0.005, 0.01, 0.05]),
                InCondition(self._configspace["--sp-rand-phase-scaling"], self._configspace["--sp-rand-phase-dec-freq"], [0.0001, 0.001, 0.005, 0.01, 0.05]),
                InCondition(self._configspace["--sp-clause-inversion"], self._configspace["--sp-learned-clause-sort-heur"], [19]),
                InCondition(self._configspace["--sp-res-order-heur"], self._configspace["--sp-resolution"], [1, 2]),
                InCondition(self._configspace["--sp-max-res-lit-inc"], self._configspace["--sp-resolution"], [1, 2]),
                InCondition(self._configspace["--sp-res-cutoff-cls"], self._configspace["--sp-resolution"], [1, 2]),
                InCondition(self._configspace["--sp-res-cutoff-lits"], self._configspace["--sp-resolution"], [1, 2]),
                InCondition(self._configspace["--sp-max-res-runs"], self._configspace["--sp-resolution"], [1, 2]),
            ]
            self._configspace.add(self._conditions)
            self._solver_args = ("--time", "--dimacs={instance}", "--seed={seed}")
            
        elif self._name == 'cryptominisat':
            self._param_dict = {
                "--gluehist": {'type': Integer, 'lower': 80, 'upper': 300, 'default': 100, 'log': True},
                "--blkrest": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 1, 'log': False},
                "--burst": {'type': Categorical, 'set': [100,300,1000,2000], 'default': 300},
                "--clbtwsimp": {'type': Integer, 'lower': 1, 'upper': 5, 'default': 2, 'log': False}, # should be log=True but that doesnt seem right for predictions...
                "--blkrestlen": {'type': Integer, 'lower': 2000, 'upper': 10000, 'default': 5000, 'log': True},
                "--blkrestmultip": {'type': Float, 'lower': 1.1, 'upper': 2, 'default': 1.4, 'log': False},
                "--ltclean": {'type': Float, 'lower': 0.3, 'upper': 0.7, 'default': 0.5, 'log': False},
                "--cleanconflmult": {'type': Integer, 'lower': 0, 'upper': 2, 'default': 1, 'log': False},
                "--lockuip": {'type': Integer, 'lower': 50, 'upper': 1000, 'default': 500, 'log': True}, # should be log=False but that doesnt seem right for predictions...
                "--locktop": {'type': Integer, 'lower': 0, 'upper': 2000, 'default': 0, 'log': False}, 
                "--perfmult": {'type': Float, 'lower': 0.00001, 'upper': 0.8, 'default': 0.00001, 'log': True},
                "--startclean": {'type': Integer, 'lower': 100, 'upper': 50000, 'default': 10000, 'log': True}, 
                "--incclean": {'type': Float, 'lower': 1.02, 'upper': 1.8, 'default': 1.1, 'log': False},
                "--freq": {'type': Float, 'lower': 0, 'upper': 0.05, 'default': 0, 'log': False},
                "--dompickf": {'type': Integer, 'lower': 100, 'upper': 10000, 'default': 400, 'log': True}, 
                "--morebump": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 1, 'log': False}, 
                "--flippolf": {'type': Categorical, 'set': [0, 400], 'default': 0},
                "--calcpolar1st": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 1, 'log': False}, 
                "--calcpolarall": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 1, 'log': False}, 
                "--moreminimcache": {'type': Integer, 'lower': 20, 'upper': 600, 'default': 200, 'log': True}, 
                "--moreminimbin": {'type': Integer, 'lower': 20, 'upper': 5000, 'default': 100, 'log': True}, 
                "--probemaxm": {'type': Integer, 'lower': 800, 'upper': 4000, 'default': 1600, 'log': False}, 
                "--cachesize": {'type': Integer, 'lower': 1024, 'upper': 4096, 'default': 2048, 'log': True}, 
                "--calcreach": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 1, 'log': False}, 
                "--cachecutoff": {'type': Integer, 'lower': 600, 'upper': 5000, 'default': 2000, 'log': True}, 
                "--presimp": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 0, 'log': False}, 
                "--elimcoststrategy": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 0, 'log': False}, 
                "--bva2lit": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 1, 'log': False}, 
                "--eratio": {'type': Float, 'lower': 0.05, 'upper': 1, 'default': 0.12, 'log': True},
                "--occredmax": {'type': Integer, 'lower': 100, 'upper': 400, 'default': 200, 'log': True}, 
                "--sccperc": {'type': Float, 'lower': 0.001, 'upper': 0.5, 'default': 0.02, 'log': True},
                "--viviflongmaxm": {'type': Integer, 'lower': 5, 'upper': 80, 'default': 20, 'log': True}, 
                "--viviffastmaxm": {'type': Integer, 'lower': 100, 'upper': 1000, 'default': 400, 'log': True}, 
                "--restart": {'type': Categorical, 'set': ["geom", "agility", "glue", "glueagility"], 'default': "glue"},
                "--clean": {'type': Categorical, 'set': ["size", "glue", "activity", "prconf", "confdep"], 'default': "prconf"},
                "--updateglue": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 1, 'log': False}, 
            }
            self._parameters = self.construct_parameters()
            self._configspace = ConfigurationSpace(seed=seed)
            self._configspace.add(self._parameters)
            self._conditions = [
                InCondition(self._configspace["--blkrestlen"], self._configspace["--blkrest"], [1]),
                InCondition(self._configspace["--blkrestmultip"], self._configspace["--blkrest"], [1]),
            ]
            self._configspace.add(self._conditions)
            self._solver_args = ("--random={seed}", "--input={instance}")

        elif self._name == 'lingeling':
            self._param_dict = {
                "plain": {'type': Categorical, 'set': [0, 1], 'default': 0},
                "locs": {'type': Integer, 'lower': -1, 'upper': 2147483647, 'default': 0, 'log': False},
                "locsclim": {'type': Integer, 'lower': 0, 'upper': 8388607, 'default': 1000000, 'log': False},
                "locsrtc": {'type': Categorical, 'set': [0, 1], 'default': 0},
                "locswait": {'type': Categorical, 'set': [0, 1, 2], 'default': 2},
                "decompose": {'type': Categorical, 'set': [0, 1], 'default': 1},
                "elim": {'type': Categorical, 'set': [0, 1], 'default': 1},
                "elmrtc": {'type': Categorical, 'set': [0, 1], 'default': 0},
                "scincinc": {'type': Integer, 'lower': 0, 'upper': 10000, 'default': 200, 'log': False},
                "phase": {'type': Categorical, 'set': [-1, 0, 1], 'default': 0},
                "redlinit": {'type': Integer, 'lower': 0, 'upper': 100000000, 'default': 4000, 'log': False},
                "reduce": {'type': Categorical, 'set': [0, 1, 2, 3, 4], 'default': 2},
                "redfixed": {'type': Categorical, 'set': [0, 1], 'default': 0},
                "acts": {'type': Categorical, 'set': [0, 1, 2], 'default': 2},
                "agile": {'type': Categorical, 'set': [0, 1, 2], 'default': 1},
                "block": {'type': Categorical, 'set': [0, 1], 'default': 1},
                "boost": {'type': Categorical, 'set': [0, 1], 'default': 1},
                "cce": {'type': Categorical, 'set': [0, 1, 2, 3], 'default': 3},
                "gauss": {'type': Categorical, 'set': [0, 1], 'default': 1},
                "minimize": {'type': Categorical, 'set': [0, 1, 2], 'default': 2},
                "otfs": {'type': Categorical, 'set': [0, 1], 'default': 1},
                "probe": {'type': Categorical, 'set': [0, 1], 'default': 1},
                "restart": {'type': Categorical, 'set': [0, 1, 2, 3], 'default': 2},
                "restartinit": {'type': Integer, 'lower': 0, 'upper': 512, 'default': 0, 'log': False},
                "restartint": {'type': Integer, 'lower': 1, 'upper': 1024, 'default': 5, 'log': False},
                "restartintscale": {'type': Categorical, 'set': [-1, 0, 1], 'default': 0},
                "score": {'type': Categorical, 'set': [0, 1, 2, 3, 4, 5, 6], 'default': 5},
            }
            self._parameters = self.construct_parameters()
            self._configspace = ConfigurationSpace(seed=seed)
            self._configspace.add(self._parameters)
            self._solver_args = ("--seed={seed}", "{instance}")

        elif self._name == 'glucose_static':
            self._param_dict = {
                "-luby": {'type': Categorical, 'set': ["-luby", "-no-luby"], 'default': "-no-luby"},
                "-gr": {'type': Categorical, 'set': ["-gr", "-no-gr"], 'default': "-gr"},
                "-rinc": {'type': Float, 'lower': 1.1, 'upper': 4, 'default': 2, 'log': False},
                "-cla-decay": {'type': Float, 'lower': 0.9, 'upper': 0.99999, 'default': 0.999, 'log': True},
                "-max-var-decay": {'type': Float, 'lower': 0.9, 'upper': 0.99999, 'default': 0.95, 'log': False},
                "-var-decay": {'type': Float, 'lower': 0.6, 'upper': 0.99999, 'default': 0.8, 'log': False},
                "-phase-restart": {'type': Integer, 'lower': 0, 'upper': 1, 'default': 0, 'log': False},
                "-phase-saving": {'type': Integer, 'lower': 0, 'upper': 2, 'default': 2, 'log': False},
                "-ccmin-mode": {'type': Integer, 'lower': 0, 'upper': 2, 'default': 2, 'log': False},
                "-minLBDMinimizingClause": {'type': Integer, 'lower': 3, 'upper': 20, 'default': 6, 'log': False},
                "-minSizeMinimizingClause": {'type': Integer, 'lower': 3, 'upper': 100, 'default': 30, 'log': False},
                "-chanseok": {'type': Categorical, 'set': ["-chanseok", "-no-chanseok"], 'default': "-no-chanseok"},
                "-specialIncReduceDB": {'type': Integer, 'lower': 10, 'upper': 100000, 'default': 1000, 'log': True},
                "-minLBDFrozenClause": {'type': Integer, 'lower': 10, 'upper': 1000, 'default': 30, 'log': True},
                "-luby-factor": {'type': Integer, 'lower': 1, 'upper': 1024, 'default': 100, 'log': True},
                "-co": {'type': Integer, 'lower': 2, 'upper': 16, 'default': 5, 'log': False},
                "-firstReduceDB": {'type': Integer, 'lower': 100, 'upper': 10000, 'default': 2000, 'log': True},
                "-incReduceDB": {'type': Integer, 'lower': 100, 'upper': 10000, 'default': 300, 'log': True},
                "-R": {'type': Float, 'lower': 1, 'upper': 5, 'default': 1.4, 'log': False},
                "-K": {'type': Float, 'lower': 0.5, 'upper': 0.99999, 'default': 0.8, 'log': False},
                "-szTrailQueue": {'type': Integer, 'lower': 100, 'upper': 100000, 'default': 5000, 'log': True},
                "-szLBDQueue": {'type': Integer, 'lower': 10, 'upper': 1024, 'default': 50, 'log': True},
                "-asymm": {'type': Categorical, 'set': ["-asymm", "-no-asymm"], 'default': "-no-asymm"},
                "-elim": {'type': Categorical, 'set': ["-elim", "-no-elim"], 'default': "-elim"},
                "-simp-gc-frac": {'type': Float, 'lower': 0.1, 'upper': 0.9, 'default': 0.5, 'log': False},
                "-grow": {'type': Integer, 'lower': 0, 'upper': 10, 'default': 0, 'log': False},
                "-cl-lim": {'type': Integer, 'lower': 1, 'upper': 128, 'default': 20, 'log': False},
                "-sub-lim": {'type': Integer, 'lower': 100, 'upper': 10000, 'default': 1000, 'log': False},
                "-update-act-trick": {'type': Categorical, 'set': ["-update-act-trick", "-no-update-act-trick"], 'default': "-update-act-trick"},
                "-forceunsat": {'type': Categorical, 'set': ["-forceunsat", "-no-forceunsat"], 'default': "-forceunsat"},
                "-fix-phas-rest": {'type': Categorical, 'set': ["-fix-phas-rest", "-no-fix-phas-rest"], 'default': "-no-fix-phas-rest"},
                "-rnd-init": {'type': Categorical, 'set': ["-rnd-init", "-no-rnd-init"], 'default': "-no-rnd-init"},
                "-ratio-rem-clauses": {'type': Float, 'lower': 1.1, 'upper': 10, 'default': 2, 'log': False},
                "-step-inc-var-decay": {'type': Float, 'lower': 0.000001, 'upper': 0.1, 'default': 0.01, 'log': False},
                "-lower-block-restart": {'type': Float, 'lower': 100, 'upper': 100000, 'default': 10000, 'log': False},
                "-good-cl-thresh": {'type': Float, 'lower': 1, 'upper': 30, 'default': 3, 'log': False},
                "-freq-inc-var-decay": {'type': Float, 'lower': 1, 'upper': 1000000, 'default': 5000, 'log': False},
            }
            self._parameters = self.construct_parameters()
            self._configspace = ConfigurationSpace(seed=seed)
            self._configspace.add(self._parameters)
            self._conditions = [
                InCondition(self._configspace["-luby-factor"], self._configspace["-luby"], ["-luby"]),                
                InCondition(self._configspace["-co"], self._configspace["-chanseok"], ["-chanseok"]),
            ]
            self._configspace.add(self._conditions)
            self._solver_args = ("-rnd-seed={seed}", "-no-adapt", "{instance}")

        else:
            raise ValueError(f"Unrecognized solver: {self._name}")


    @property
    def name(self):
        return self._name
    
    @property
    def configspace(self):
        return self._configspace

    def input_identity(self, instances):
        """Bind a run to file contents even if an executable or CNF is replaced."""
        return {
            'solver_sha256': _executable_digest(self._path),
            'runsolver_sha256': _executable_digest(self._runsolver),
            'instance_sha256': tuple(_digest(path) for path in instances),
        }
        
    
    def config_string(self, config):
        """ need to specify the command line argument format for each solver here """
        arguments = []        
        if self._name == 'Spear-32_1.2.1':
            for k, v in config.items():
                arguments.append(k + "=" + str(v))
        elif self._name == 'cryptominisat':
            for k, v in config.items():
                arguments.append(k + "=" + str(v))
            arguments.append("--printsol=0") # suppress printing the solution
        elif self._name == 'lingeling':
            # CSSC14 applies --plain when it parses it. Keep ConfigSpace's
            # alphabetical order even for a start supplied as a mapping.
            for k, v in (sorted(config.items()) if self.coup else config.items()):
                arguments.append("--" + k + "=" + str(v))
        elif self._name == 'glucose_static':
            for k, v in config.items():
                if hasattr(self.configspace[k], 'choices'): # categorical hyperparameter 
                    arguments.append(str(v))
                else:
                    arguments.append(k + "=" + str(v))
        return " ".join(arguments)

    def _command(self, config, instance, seed, captime, timemode):
        # Glucose requires a positive double. Give logical seed zero its
        # own value instead of colliding with any positive integer seed.
        if self._name == 'glucose_static' and seed == 0:
            seed = 0.5
        # The bundled runsolver parses its limits as integers. Round upwards
        # there and apply the requested cap to the actual measured time.
        return [
            self._runsolver, f"--{timemode}-limit={math.ceil(captime)}", "--delay=0",
            self._path, *self.config_string(config).split(),
            *(arg.format(instance=instance, seed=seed) for arg in self._solver_args),
        ]

    def _invoke(self, command):
        """Forward a batch-only SIGTERM to this runsolver, outside the signal handler."""
        if self.terminate_requested is None:
            return subprocess.run(command, capture_output=True, check=True)
        if self.terminate_requested():
            raise RuntimeError("Interrupted before starting runsolver")
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
            while not self.terminate_requested():
                try:
                    out, err = child.communicate(timeout=0.25)
                except subprocess.TimeoutExpired:
                    continue
                result = subprocess.CompletedProcess(command, child.returncode, out, err)
                result.check_returncode()
                return result

            # The bundled runsolver forwards TERM to its solver in a separate
            # process group. Leave time for a checkpoint before Slurm's KILL.
            child.terminate()
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
            # The context manager closes the pipes and reaps the wrapper.
            # Never interpret its shutdown output as a solver observation.
            raise RuntimeError("Interrupted while waiting for runsolver")

    def execute(self, config, instance, seed, captime, timemode="cpu"):
        """Run once and classify the outcome, without deciding what it means.

        Return ('solved', T, verdict), ('timeout', None, None) or
        ('failed', T, how the solver ended). Raise if runsolver fails or
        its report is malformed.
        """
        if not math.isfinite(captime) or captime <= 0:
            raise ValueError("captime must be positive and finite")
        if timemode not in ("cpu", "wall-clock"):
            raise ValueError("timemode must be 'cpu' or 'wall-clock'")

        command = self._command(config, instance, seed, captime, timemode)
        output = self._invoke(command).stdout
        label = b"CPU" if timemode == "cpu" else b"Real"
        times = re.findall(rb"(?m)^" + label + rb" time \(s\):[ \t]*(\S+)", output)
        try:
            runtime = float(times[-1])
        except (IndexError, ValueError) as exc:
            raise RuntimeError(f"Malformed runsolver timing report for {instance}") from exc
        if not math.isfinite(runtime) or runtime < 0:
            raise RuntimeError(f"Invalid runsolver time {runtime} for {instance}")
        self.last_cpu_time = runtime
        # A limit notice alone can be a truncated report. A complete timeout
        # takes priority over SIGKILL/SIGTERM issued by runsolver itself.
        if re.search(rb"(?m)^Maximum (?:CPU|wall clock) time exceeded\b", output):
            return 'timeout', None, None
        verdicts = set(re.findall(rb"(?m)^[ \t]*(?:s[ \t]+)?((?:UN)?SATISFIABLE)[ \t\r]*$", output))
        if len(verdicts) > 1:
            raise RuntimeError(f"Contradictory solver verdicts for {instance}")
        if verdicts:
            return 'solved', runtime, verdicts.pop().decode()
        ended = re.findall(rb"(?m)^Child (?:status: \d+|ended because it received signal \d+ \(\w+\))",
                           output)
        if not ended:
            raise RuntimeError(f"Incomplete runsolver report for {instance}")
        ending = ended[-1].decode()
        # Without a limit notice these can indicate a failed exec, an OOM
        # kill or a scheduler signal. A successful control cannot rule it out.
        if ending in ('Child status: 126', 'Child status: 127'):
            raise RuntimeError(f"Check the solver executable ({ending}): {shlex.join(map(str, command))}")
        if any(f"({sig})" in ending for sig in
               ('SIGHUP', 'SIGINT', 'SIGQUIT', 'SIGTERM', 'SIGKILL', 'SIGUSR1', 'SIGUSR2')):
            raise RuntimeError(f"Interrupted solver run ({ending}): {shlex.join(map(str, command))}")
        return 'failed', runtime, ending

    def run_capped(self, config, instance, seed, captime, timemode="cpu"):
        """Return (min(T, captime), T <= captime) using runsolver's timing report."""
        if self.coup:
            return self._coup_attempt(config, instance, seed, captime, timemode)

        if not math.isfinite(captime) or captime <= 0:
            raise ValueError("captime must be positive and finite")
        if timemode not in ("cpu", "wall-clock"):
            raise ValueError("timemode must be 'cpu' or 'wall-clock'")

        # The bundled runsolver parses its limits as integers. Round upwards
        # there and apply the requested cap to the actual measured time below.
        command = [
            self._runsolver, f"--{timemode}-limit={math.ceil(captime)}", "--delay=0",
            self._path, *self.config_string(config).split(),
            *(arg.format(instance=instance, seed=seed) for arg in self._solver_args),
        ]
        output = subprocess.run(command, capture_output=True, check=True).stdout
        if b"Maximum CPU time exceeded" in output or b"Maximum wall clock time exceeded" in output:
            return captime, False

        if not re.search(rb"(?m)^\s*(?:s\s+)?(?:UN)?SATISFIABLE\s*$", output):
            raise RuntimeError(f"No SAT solver result for {self.name} on {instance}")
        label = b"CPU" if timemode == "cpu" else b"Real"
        times = re.findall(rb"(?m)^" + label + rb" time \(s\):[ \t]*(\S+)", output)
        try:
            runtime = float(times[-1])
        except (IndexError, ValueError) as exc:
            raise RuntimeError(f"Malformed runsolver timing report for {instance}") from exc
        if not math.isfinite(runtime) or runtime < 0:
            raise RuntimeError(f"Invalid runsolver time {runtime} for {instance}")
        return min(runtime, captime), runtime <= captime

    def _coup_attempt(self, config, instance, seed, captime, timemode):
        status, runtime, detail = self.execute(config, instance, seed, captime, timemode)
        if status == 'solved':
            return min(runtime, captime), runtime <= captime
        if status == 'timeout':
            return captime, False

        command = shlex.join(map(str, self._command(config, instance, seed, captime, timemode)))
        if self.interrupted is not None and self.interrupted():
            raise RuntimeError(f"Interrupted solver run ({detail}): {command}")
        self.failures += 1
        message = f"No verdict ({detail}, {runtime:g} s), no observation: {command}"
        print(message, file=sys.stderr, flush=True)
        if self.failure_log is not None:
            with open(self.failure_log, 'a', encoding='utf-8') as log:
                log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
        raise FailedRun(message, runtime)

    def dorun(self, config, instance, seed, captime, timemode="cpu"):
        """Numeric capped runtime for callers that do not use completion flags."""
        return self.run_capped(config, instance, seed, captime, timemode)[0]

    def construct_parameters(self):
        """ Build list of parameter objects from dict """
        params = []
        for name, param in self._param_dict.items():
            if param['type'] == Categorical:
                parameter = param['type'](name, param['set'], default=param['default'])
            else:
                parameter = param['type'](name, (param['lower'], param['upper']), default=param['default'], log=param['log'])
            params.append(parameter)
        return params

    def sample_best_neighbour(self, config, model, rng=None, exclude=()):
        """Score one-parameter neighbours by their ensemble mean (Section 3.6).

        Neighbours whose config_key is in exclude do not compete.
        """
        if rng is None:
            rng = np.random.default_rng()
        neighbours = []
        for hp in config:
            param = self._param_dict[hp]
            kind = param["type"]
            if kind is Categorical:
                values = param["set"]
            elif kind is Integer and param["upper"] - param["lower"] <= 200:
                values = range(param["lower"], param["upper"] + 1)
            else:
                lo, hi, centre = param["lower"], param["upper"], config[hp]
                if param["log"]:
                    lo, hi, centre = map(math.log, (lo, hi, centre))
                std = 0.2 * (hi - lo)
                values = truncnorm.rvs(
                    (lo - centre) / std, (hi - centre) / std,
                    loc=centre, scale=std, size=4, random_state=rng,
                )
                if param["log"]:
                    values = np.exp(values)
                if kind is Integer:
                    values = [round(x) for x in values]

            for value in values:
                if value == config[hp]:
                    continue
                # ConfigSpace copies the vector and updates active children on assignment.
                neighbour = copy(config)
                neighbour[hp] = value
                if not exclude or config_key(neighbour, self.name) not in exclude:
                    neighbours.append(neighbour)

        if not neighbours:
            return None
        return neighbours[np.argmax(model.predict(neighbours))]
