"""Show how a solver's runs are classified, before an experiment depends on it.

On the machines that will run the experiment, try every solver on a satisfiable
instance, an unsatisfiable instance and an instance that exceeds the cap:

    python check_solver.py SOLVER SAT.cnf UNSAT.cnf HARD.cnf --captime 5

Each line reports one run as solved, with its verdict and time, as a timeout,
or as failed, with the way the solver ended. A failed run of the default
configuration means that the setup or the output parser needs attention.
"""
import argparse
import sys

from solver import Solver


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument("solver", help="path to solver")
    parser.add_argument("instances", nargs='+', help="paths to instances")
    parser.add_argument('--runsolver', default="../runsolver/runsolverx64/runsolver")
    parser.add_argument('--captime', help="cap for each run in seconds", default=5, type=float)
    parser.add_argument('--seed', help="solver seed and seed for the random configurations",
                        default=98, type=int)
    parser.add_argument('--random', help="also run this many random configurations",
                        default=0, type=int)
    args = parser.parse_args(argv)
    if args.random < 0:
        parser.error("--random must be nonnegative")

    solver = Solver(args.solver, args.runsolver, seed=args.seed, coup=True)
    configs = {'default': solver.configspace.get_default_configuration()}
    for i in range(args.random):
        configs[f'random {i}'] = solver.configspace.sample_configuration()
    failed = 0
    for instance in args.instances:
        for name, config in configs.items():
            status, runtime, detail = solver.execute(config, instance, args.seed, args.captime)
            failed += status == 'failed'
            took = "" if runtime is None else f" after {runtime:g} s"
            if status == 'solved' and runtime > args.captime:
                took += ", over the cap, so it counts as unsolved"
            print(f"{status} ({detail or f'cap {args.captime:g} s'}){took}: {name} on {instance}",
                  flush=True)
            if status == 'failed':
                print(f"    {solver.config_string(config)}", flush=True)
    print(f"{failed} of {len(args.instances) * len(configs)} runs failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
