import math
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from hyperband import Hyperband
from solver import Solver
from utils import baseline_utility, parse_u, u_step


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())

    def test_continuous_and_later_deadlines_keep_capped_training_utility(self):
        for spec, expected in (
            ('u_pareto k0=0.5 a=1', .5),
            ('u_exp k0=1', math.exp(-1)),
            ('u_geometric k0=0.5 k1=2', .5),
            ('u_step k0=2', 1),
            ('u_satcomp T=2 c=2', .75),
        ):
            with self.subTest(spec=spec):
                utility = parse_u(spec)
                self.assertEqual(baseline_utility(utility, 1, True), expected)
                self.assertEqual(baseline_utility(utility, 1, False), expected)

    @patch('builtins.print')
    def test_hyperband_distinguishes_identical_times(self, _):
        for utility, at_deadline in (
            (parse_u('u_step k0=1'), 1),
            (parse_u('u_satcomp T=1 c=2'), .5),
            (lambda t: u_step(t, 1), 1),
        ):
            for completed in (True, False):
                with self.subTest(utility=utility, completed=completed):
                    solver = Mock()
                    solver.run_capped.return_value = (1, completed)
                    hb = Hyperband(solver, ['a.cnf'], utility, R=1, k0=1,
                                   start_config=SimpleNamespace())
                    self.assertFalse(hb._run_bracket(0, math.inf, math.inf))
                    self.assertEqual(hb.incumbent_utility, at_deadline if completed else 0)
                    self.assertEqual(hb.configs[0]['completed'], {0: 1} if completed else {})
                    self.assertEqual(hb.configs[0]['runtimes'], {0: 1})
                    self.assertEqual(hb.total_cpu_time, 1)

    @patch('builtins.print')
    def test_smac_callback_minimizes_one_minus_utility(self, _):
        # Exercise the runner's real training callback without requiring SMAC.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        Path('a.cnf').touch()

        def facade(scenario, train, **kwargs):
            smac = MagicMock()
            smac.optimize.side_effect = lambda: [train(None, 'a.cnf', 4) for _ in range(2)]
            return smac

        modules = {'smac': SimpleNamespace(AlgorithmConfigurationFacade=facade, Scenario=Mock()),
                   'pandas': Mock()}
        for spec, at_deadline in (('u_step k0=1', 1), ('u_satcomp T=1 c=2', .5)):
            argv = ['smac_runner.py', 'lingeling', './', '--overwrite',
                    '--max_solver_time=1', '--u=' + spec]
            with self.subTest(spec=spec), patch.dict(sys.modules, modules), \
                    patch.object(sys, 'argv', argv), patch.object(Solver, 'run_capped') as run:
                run.side_effect = [(1, True), (1, False)]
                state = runpy.run_module('smac_runner', run_name='__main__')
                self.assertEqual(state['smac_incumbent'], [1 - at_deadline, 1])
                self.assertEqual(state['total_cpu_time'], 2)


if __name__ == '__main__':
    unittest.main()
