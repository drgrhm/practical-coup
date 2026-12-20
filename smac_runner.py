import os
import sys
import argparse
import pickle
import numpy as np
import pandas as pd

from solver import Solver
from utils import baseline_utility, parse_u, u_to_str, ensure_directory, safe_save

from smac import AlgorithmConfigurationFacade as ACFacade
from smac import Scenario

from ConfigSpace import Configuration


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    
    ## experimental setup
    parser.add_argument("solver", help="path to solver")
    parser.add_argument("instancedir", help="path to instance directory")
    parser.add_argument('--runid', help="a string to help identify the run", nargs='?', default="runid", type=str)
    parser.add_argument('--u', help="utility function", nargs='?', default="u_pareto k0=.01 a=1", type=parse_u)
    parser.add_argument('--seed', help="random seed", nargs='?', default=98, type=int)
    parser.add_argument('--runsolver', help="path to runsolver", default="../runsolver/runsolverx64/runsolver", type=str)

    parser.add_argument("--instancefeatures", help="path to file describing instance features", nargs='?', default=None)
    parser.add_argument('--max_wallclock_time', help="wallclock time limit for smac, seconds", nargs='?', default=1e10, type=float)
    parser.add_argument('--max_cpu_time', help="cpu time limit for smac, seconds", nargs='?', default=1e10, type=float)
    parser.add_argument('--max_solver_time', help="cpu time limit for each execution of the solver", nargs='?', default=60, type=float)
    parser.add_argument('--logginglevel', help="logging verbosity", nargs='?', default=0, type=float)
    parser.add_argument('--overwrite', help="overwrite existing data for this runid", action='store_true')
    parser.add_argument('--dont_use_default_config', help="start with a random config instead of the solver's default", action='store_true')
    parser.add_argument('--load_start_config_from_file', help="load the starting configuration from a given file path", nargs='?', default=None, type=str)

    args = parser.parse_args()
    
    ensure_directory(f"data/{args.runid}")

    solver = Solver(args.solver, args.runsolver, seed=args.seed)
    solver_name = args.solver.split('/')[-1]

    instances = [os.path.join(args.instancedir, f) for f in os.listdir(args.instancedir) if f.endswith('.cnf')]
    instance_name = args.instancedir.split('/')[-2]
    instances.sort() # sort for reproducibility 
    np.random.seed(args.seed)
    np.random.shuffle(instances)
    
    u_str = u_to_str(args.u)
    print(f"Optimizing utility function {u_str}")

    print(f"Running SMAC with max cutoff time {args.max_solver_time}")

    training_savepath = f"data/{args.runid}/training_data.p"

    with open(f"data/{args.runid}/args.txt", 'w') as file: # save args used for this run 
        file.write(str(sys.argv)) # human readable 
    safe_save(args, f"data/{args.runid}/args.p")

    if args.instancefeatures is None:
        instance_features = dict([(inst, [i]) for i, inst in enumerate(instances)])
    else:
        df = pd.read_csv(args.instancefeatures, sep=',')
        df.set_index('INSTANCE_ID', inplace=True)
        instance_features = {}
        for inst, feat in df.iterrows():
            if "../aclib2/" + inst in instances:
                instance_features["../aclib2/" + inst] = list(feat)
    
    if os.path.exists(training_savepath) and not args.overwrite:
        state = pickle.load(open(training_savepath, 'rb'))
        observation_times_cpu = state['observation_times_cpu']
        incumbents = state['i_stars']
        configs = state['configs']
        total_cpu_time = observation_times_cpu[-1]
    else:
        observation_times_cpu = []
        incumbents = []
        configs = {}
        total_cpu_time = 0
    
    

    # The function passed to smac for doing runs. To be minimized. 
    # We keep track of the cpu time consumed here using runsolver for consistency with COUP. 
    def train(config, instance, seed=None):
        global total_cpu_time
        global smac
        
        # get the current incumbent from smac's runhistory
        if len(smac.runhistory) > 1:
            trialkey = list(smac.runhistory)[-2]
            trialvalue = smac.runhistory[trialkey]
            incumbent = trialvalue.additional_info['incumbent']            
        else:
            incumbent = None
        incumbents.append(incumbent)
        
        if incumbent and incumbent not in configs:
            configs[incumbent] = {'config': smac.runhistory.ids_config[incumbent]}

        # and the current total_cpu_time
        observation_times_cpu.append(total_cpu_time)

        # save the current incumbent and total_cpu_time
        data = {'observation_times_cpu': observation_times_cpu, 'i_stars': incumbents, 'configs': configs}
        safe_save(data, training_savepath)

        # do the next run
        t, completed = solver.run_capped(config, instance, seed, args.max_solver_time)
        total_cpu_time += t

        print(f"\nSMAC: total_cpu_time={total_cpu_time:.3f} of max_cpu_time={args.max_cpu_time}, incumbent={incumbent} \n")

        if total_cpu_time > args.max_cpu_time:
            raise KeyboardInterrupt

        return 1 - baseline_utility(args.u, t, completed)


    if args.load_start_config_from_file:
        use_default_config = False
        start_configs = pickle.load(open(args.load_start_config_from_file, 'rb'))
        start_config_dict = dict(start_configs[solver.name, instance_name])
    else:
        use_default_config = not args.dont_use_default_config
        start_config_dict = None
 
    scenario = Scenario(solver.configspace, instances=instances, instance_features=instance_features, start_config_dict=start_config_dict, use_default_config=use_default_config, seed=args.seed, name=args.runid, walltime_limit=args.max_wallclock_time, n_trials=1e10)
    smac = ACFacade(scenario, train, overwrite=args.overwrite, logging_level=args.logginglevel)

    try:
        smac_incumbent = smac.optimize()
    except KeyboardInterrupt:
        print(f"SMAC terminated at total_cpu_time={total_cpu_time}")

    
    print(f"\nSMAC returned incumbent with configuration:")
    print(smac.runhistory.ids_config[incumbents[-1]])





