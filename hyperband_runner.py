import os
import sys
import argparse
import pickle
import numpy as np

from solver import Solver
from hyperband import Hyperband
from utils import parse_u, u_to_str, ensure_directory


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    ## experimental setup
    parser.add_argument("solver", help="path to solver")
    parser.add_argument("instancedir", help="path to instance directory")
    parser.add_argument('--runid', help="a string to help identify the run", type=str)
    parser.add_argument('--u', help="utility function", nargs='?', default="u_pareto k0=.01 a=1", type=parse_u)
    parser.add_argument('--seed', help="random seed", nargs='?', default=98, type=int)
    parser.add_argument('--runsolver', help="path to runsolver", default="../runsolver/runsolverx64/runsolver", type=str)
    parser.add_argument('--overwrite', help="overwrite existing data for this run", action='store_true')
    parser.add_argument('--dont_use_default_config', help="start with a random config instead of the solver's default", action='store_true')
    parser.add_argument('--load_start_config_from_file', help="load the starting configuration from a given file path", nargs='?', default=None, type=str)
    parser.add_argument('--max_wallclock_time', help="max wallclock time for hyperband, seconds", nargs='?', default=1e10, type=float)
    parser.add_argument('--max_cpu_time', help="max cpu time for hyperband, seconds", nargs='?', default=1e10, type=float)

    ## hyperband parameters
    parser.add_argument('--eta', help="elimination rate (halving factor)", nargs='?', default=3, type=float)
    parser.add_argument('--R', help="maximum captime (largest per-run budget, seconds)", nargs='?', default=300, type=float)
    parser.add_argument('--k0', help="minimum captime (smallest per-run budget, seconds)", nargs='?', default=1, type=float)
    

    args = parser.parse_args()

    if args.k0 >= args.R:
        print(f"\nERROR: k0={args.k0} must be less than R={args.R}\n")
        sys.exit(1)

    if args.eta <= 1:
        print(f"\nERROR: eta={args.eta} must be greater than 1\n")
        sys.exit(1)

    u_str = u_to_str(args.u)

    solver = Solver(args.solver, args.runsolver, seed=args.seed)

    instances = [os.path.join(args.instancedir, f) for f in os.listdir(args.instancedir) if f.endswith('.cnf')]
    instances.sort()
    np.random.seed(args.seed)
    np.random.shuffle(instances)

    solver_name = args.solver.split('/')[-1]
    instance_name = args.instancedir.split('/')[-2]

    ensure_directory(f"data/{args.runid}")
    state_savepath = f"data/{args.runid}/training_data.p"

    if os.path.exists(state_savepath) and not args.overwrite:
        state = pickle.load(open(state_savepath, 'rb'))
        print(f"\nLoading saved state data found at {state_savepath}...\n")
    else:
        state = {}

    with open(f"data/{args.runid}/args.txt", 'w') as file:
        file.write(str(sys.argv))
    pickle.dump(args, open(f"data/{args.runid}/args.p", 'wb'))

    print(f"Optimizing utility function {u_str}")
    print(f"Running Hyperband with eta={args.eta}, R={args.R}, k0={args.k0}")

    if args.load_start_config_from_file:
        start_configs = pickle.load(open(args.load_start_config_from_file, 'rb'))
        start_config = start_configs[solver_name, instance_name]
    elif args.dont_use_default_config:
        start_config = solver.configspace.sample_configuration()
    else:
        start_config = None

    hb = Hyperband(
        solver,
        instances,
        args.u,
        eta=args.eta,
        R=args.R,
        k0=args.k0,
        start_config=start_config,
        state=state,
        savepath=state_savepath,
    )

    hb.optimize(
        max_cpu_time=args.max_cpu_time,
        max_wallclock_time=args.max_wallclock_time,
    )

    result = hb.guarantee()

    print(f"\nHyperband best config: id={result['i_star']}, utility={result['utility']:.4f}")
    if result['i_star'] is not None:
        print(hb.get_configuration(result['i_star']))
