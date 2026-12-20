import argparse
import os
import pickle
from pathlib import Path

import numpy as np

from solver import MAX_ATTEMPTS, Solver, for_coup, input_identity, run_with_retries
from utils import safe_save, u_to_str


def _validation_rng(seed, *key):
    # A separate namespace keeps validation independent even when the two
    # CLI seeds are equal. Each incumbent can be resumed in any order.
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0x56414C, *key)))


def sample_instances(paths, max_num_instances, seed):
    """Uniform sample without replacement from the same pool as training."""
    if max_num_instances < 1:
        raise ValueError("max_num_instances must be positive")
    instances = sorted(paths)
    _validation_rng(seed, 0).shuffle(instances)
    return instances[:max_num_instances]


def _load_partial(path, count):
    """Read the resolved prefix and the retry count for the next COUP pair."""
    with path.open("rb") as file:
        record = pickle.load(file)
    outcomes = record["outcomes"]
    failures = record["failures"]
    if (record["version"] != 1 or len(outcomes) > count
            or not 0 <= failures <= MAX_ATTEMPTS or (len(outcomes) == count and failures)
            or any(x is not None and not 0 <= x <= 1 for x in outcomes)):
        raise ValueError("Invalid validation checkpoint. Use --overwrite.")
    return record


def _validate_coup(i, config, instances, captime, solver, utility, seed, path, partial):
    """Checkpoint one incumbent at a time. None is a skip, zero is a score."""
    record = partial or dict(version=1, incumbent=i, outcomes=[], failures=0)
    outcomes = record["outcomes"]
    u_fn, u_params = utility

    def failed(cpu, elapsed):
        # Even the final failed attempt is durable. On restart an exhausted
        # retry budget returns a skip without invoking the solver again.
        record["failures"] += 1
        safe_save(record, str(path))

    # Recreate the common schedule from the beginning, including skipped
    # pairs. Advancing the RNG here never calls the solver for a saved pair.
    rng = _validation_rng(seed, 1)
    skipped = []
    for j, instance in enumerate(instances):
        solver_seed = int(rng.integers(100_000_000))
        if j == len(outcomes):
            result = run_with_retries(solver, config, instance, solver_seed, captime,
                                      on_failure=failed, previous_failures=record["failures"])
            if result is None:
                score = None
            else:
                t, completed = result
                score = float(u_fn(t, **u_params)) if completed else 0.0
            outcomes.append(score)
            record["failures"] = 0
            safe_save(record, str(path))
            if score is None:
                print(f"Skipping config {i} on {instance}, seed={solver_seed} after retries")
            else:
                print(f"Validating config {i} on instance {j + 1}/{len(instances)} "
                      f"cpu_time={t:.3f}, utility={score:.3f}")
        if outcomes[j] is None:
            skipped.append((instance, solver_seed))
    return [x for x in outcomes if x is not None], skipped


def validate(state, instances, captime, savepath, *, solver, utility, seed, overwrite=False,
             instance_pool=None):
    """Validate each distinct incumbent on fresh runs, scoring timeouts zero."""
    if not instances:
        raise ValueError("No instances to validate")
    coup = state.get("method") == "coup"
    if coup:
        solver = for_coup(solver)
    end = state["eligible_reports"] if coup else None
    incumbents = list(dict.fromkeys(state["i_stars"][:end]))
    configs = {i: state["configs"][i]["config"] for i in incumbents}
    u_fn, u_params = utility
    # Check the complete training pool before reading cached scores or writing
    # new ones, including when validation samples only a subset of the pool.
    training = state.get("settings", {})
    if instance_pool is None:
        instance_pool = training.get("instances", instances)
    pool = tuple(instance_pool)
    identity = input_identity(solver, pool)
    if "inputs" in training and (
        training["inputs"] != identity or training["instances"] != pool
        or training["solver"] != solver.name or training["utility"] != u_to_str(utility)
        or not set(instances).issubset(pool)
    ):
        raise ValueError("Validation inputs differ from the original training settings")

    # Keep validation_data.p compatible with existing plot scripts. Check the
    # protocol and actual configurations before reusing an incumbent's score.
    savepath = str(savepath)
    settings_path = savepath + ".settings"
    settings = {
        "seed": seed, "instances": tuple(instances), "captime": captime,
        "solver": solver.name, "utility": u_to_str(utility),
        "pool": pool, "inputs": identity,
        "training_seed": state.get("seed"), "training_version": state.get("version"),
    }
    if coup:
        settings["protocol"] = "coup-common-seeds-skip-v2"
    params = {i: dict(config) for i, config in configs.items()}
    scores = {}
    skipped = {}
    skipped_path = savepath + ".skipped"
    partial_path = Path(savepath + ".partial")
    partial = None
    if coup and overwrite:
        partial_path.unlink(missing_ok=True)
    if coup and partial_path.exists():
        partial = _load_partial(partial_path, len(instances))
    if not overwrite and (os.path.exists(savepath) or partial is not None):
        if not os.path.exists(settings_path):
            raise ValueError("Missing validation settings. Use --overwrite for a fresh validation.")
        with open(settings_path, "rb") as file:
            previous, old_params = pickle.load(file)
        if os.path.exists(savepath):
            with open(savepath, "rb") as file:
                scores = pickle.load(file)
        cached = set(scores)
        if partial is not None:
            cached.add(partial["incumbent"])
        if settings != previous or any(i not in params or params[i] != old_params.get(i) for i in cached):
            raise ValueError("Validation settings or configurations changed. Use --overwrite.")
        if coup and scores:
            if not os.path.exists(skipped_path):
                raise ValueError("Missing validation skip records. Use --overwrite.")
            with open(skipped_path, "rb") as file:
                skipped = pickle.load(file)
            if not scores.keys() <= skipped.keys():
                raise ValueError("Incomplete validation skip records. Use --overwrite.")
    elif overwrite:
        # Never pair old scores with new settings, even across an interruption.
        safe_save(scores, savepath)
    safe_save((settings, params), settings_path)

    if partial is not None:
        # Finish this incumbent first even if training has introduced others.
        # A crash after publishing its score can leave a redundant checkpoint.
        active = partial["incumbent"]
        if active in scores:
            partial_path.unlink()
            partial = None
        else:
            incumbents.remove(active)
            incumbents.insert(0, active)

    for i in incumbents:
        if i in scores:
            continue
        config = configs[i]
        if coup:
            utilities, skipped[i] = _validate_coup(
                i, config, instances, captime, solver, utility, seed, partial_path, partial)
            # Publish coverage first so a cached score always has its denominator.
            safe_save(skipped, skipped_path)
            if skipped[i]:
                print(f"Config {i}: scored {len(utilities)} of {len(instances)} pairs")
        else:
            rng = _validation_rng(seed, 1, int(i))
            utilities = []
            for j, instance in enumerate(instances):
                solver_seed = int(rng.integers(100_000_000))
                t, completed = solver.run_capped(config, instance, solver_seed, captime)
                score = u_fn(t, **u_params) if completed else 0.0
                utilities.append(score)
                print(f"Validating config {i} on instance {j + 1}/{len(instances)} "
                      f"cpu_time={t:.3f}, utility={score:.3f}")
        scores[i] = float(np.mean(utilities)) if utilities else float('nan')
        safe_save(scores, savepath)
        if coup:
            partial_path.unlink()
            partial = None

    return scores


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('runid', help="a string to help identify the run", nargs='?', default="runid", type=str)
    parser.add_argument('--seed', help="random seed", nargs='?', default=98, type=int)
    parser.add_argument('--runsolver', help="path to runsolver (defaults to the training command)")
    parser.add_argument('--captime', help="captime to be used for validation runs", default=60, type=float)
    parser.add_argument('--max_num_instances', help="the maximum number of instances to validate", default=200, type=int)
    parser.add_argument('--overwrite', help="overwrite existing data for this run", action='store_true')

    args = parser.parse_args()
    run_dir = Path("data") / args.runid
    with (run_dir / "args.p").open("rb") as file:
        run_args = pickle.load(file)

    runsolver = args.runsolver or getattr(run_args, 'runsolver', '../runsolver/runsolverx64/runsolver')
    pool = sorted(os.path.join(run_args.instancedir, f) for f in os.listdir(run_args.instancedir)
                  if f.endswith(".cnf"))
    instances = sample_instances(pool, args.max_num_instances, args.seed)

    with (run_dir / "training_data.p").open("rb") as file:
        state = pickle.load(file)
    solver = Solver(run_args.solver, runsolver, seed=args.seed, coup=state.get("method") == "coup")
    if solver.coup:
        solver.failure_log = run_dir / "validation_failures.txt"
    if "incumbent_id" in state and "i_stars" not in state:
        state['i_stars'] = [state['incumbent_id']]
    elif "smac" in args.runid and "version" not in state:
        state['i_stars'] = [1 if i is None else i for i in state['i_stars']]

    validation_savepath = run_dir / "validation_data.p"
    validate(state, instances, args.captime, validation_savepath, solver=solver,
             utility=run_args.u, seed=args.seed, overwrite=args.overwrite, instance_pool=pool)
    print(f"Finished validation for {args.runid}. Data saved to {validation_savepath}.")
    if solver.failures:
        print(f"Warning: {solver.failures} failed validation attempts excluded. "
              f"See {solver.failure_log}.")
