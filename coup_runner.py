import argparse
import hashlib
import json
import os
import pickle
import platform
import signal
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from coup import COUP
from solver import Solver
from utils import load_start_config, parse_u, safe_save, u_to_str

# The modules that determine what a COUP run does.
SOURCES = ('bounds.py', 'coup.py', 'coup_runner.py', 'model.py', 'solver.py', 'utils.py')
PACKAGES = ('numpy', 'scipy', 'xgboost', 'ConfigSpace')


def environment():
    """Identify the code and the packages, both of which determine a run."""
    code = hashlib.sha256()
    for name in SOURCES:
        source = (Path(__file__).resolve().parent / name).read_bytes()
        code.update(name.encode() + b'\0' + source.replace(b'\r\n', b'\n') + b'\0')
    found = {'code': code.hexdigest()[:16], 'python': platform.python_version()}
    # Scanning all distributions can take seconds on a network drive.
    for package in PACKAGES:
        candidates = ('xgboost', 'xgboost-cpu') if package == 'xgboost' else (package,)
        versions = []
        for name in candidates:
            try:
                versions.append(f"{name}=={metadata.version(name)}")
            except metadata.PackageNotFoundError:
                pass
        found[package] = ', '.join(versions) or None
    return found


def log_invocation(path, command, coup, resumed):
    """Append this invocation to the run's history. Report a changed environment."""
    entry = environment()
    if resumed and path.exists():
        try:
            previous = json.loads(path.read_text(encoding='utf-8').splitlines()[-1])
        except (IndexError, ValueError):
            previous = {}
        changed = sorted(key for key in entry if previous.get(key) != entry[key])
        if changed:
            print(f"Warning: {', '.join(changed)} changed since the previous invocation of this "
                  f"run. The result can differ from an uninterrupted run. See {path}.")
    entry.update(time=time.strftime('%Y-%m-%d %H:%M:%S'), host=platform.node(), command=command,
                 round=int(coup.r), total_cpu_time=float(coup.total_cpu_time))
    with path.open('a' if resumed else 'w', encoding='utf-8') as file:
        file.write(json.dumps(entry) + '\n')


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("solver", help="path to solver")
    parser.add_argument("instancedir", help="path to instance directory")
    parser.add_argument('--runid', required=True, help="a string to identify the run")
    parser.add_argument('--u', help="utility function", default="u_pareto k0=.01 a=1", type=parse_u)
    parser.add_argument('--seed', help="master seed", default=98, type=int)
    parser.add_argument('--runsolver', default="../runsolver/runsolverx64/runsolver")
    parser.add_argument('--overwrite', help="restart this run from scratch", action='store_true')
    start = parser.add_mutually_exclusive_group()
    start.add_argument('--dont_use_default_config', action='store_true',
                       help="start with only n0 random draws (Algorithm 3)")
    start.add_argument('--load_start_config_from_file',
                       help="supply an extra prescribed start instead of the solver default")

    parser.add_argument('--delta', help="failure probability", default=.01, type=float)
    parser.add_argument('--k0', help="initial captime in seconds", default=1, type=float, choices=[1])
    parser.add_argument('--n0', help="initial independent draws, excluding a prescribed start",
                        default=50, type=int)
    parser.add_argument('--max_wallclock_time', default=86400, type=float,
                        help="elapsed seconds excluding failed attempts (default: 24 hours)")
    parser.add_argument('--max_cpu_time', default=float('inf'), type=float,
                        help="optional limit on measured solver CPU seconds excluding failures")
    parser.add_argument('--savemod', help="checkpoint interval in rounds", default=50, type=int)
    parser.add_argument('--save_interval', default=600, type=float,
                        help="also checkpoint once this many seconds have passed, within a round "
                             "if needed (0: before every solver call)")
    parser.add_argument('--printmod', help="progress interval in rounds", default=50, type=int)
    parser.add_argument('--model', help="alternate model proposals and independent draws",
                        default=True, action=argparse.BooleanOptionalAction)
    return parser.parse_args(argv)


def main(argv=None):
    started_at = time.monotonic()
    args = parse_args(argv)
    u_fn, u_params = args.u
    solver = Solver(args.solver, args.runsolver, seed=args.seed, coup=True)
    instances = sorted(os.path.join(args.instancedir, f) for f in os.listdir(args.instancedir)
                       if f.endswith('.cnf'))
    run_dir = Path('data') / args.runid
    run_dir.mkdir(parents=True, exist_ok=True)
    solver.failure_log = run_dir / 'solver_failures.txt'
    savepath = run_dir / 'training_data.p'
    state = None
    if savepath.exists() and not args.overwrite:
        with savepath.open('rb') as file:
            state = pickle.load(file)
        print(f"Resuming {savepath}")

    if args.load_start_config_from_file:
        start = load_start_config(args.load_start_config_from_file, solver.name, args.instancedir)
    elif args.dont_use_default_config:
        start = None
    else:
        start = solver.configspace.get_default_configuration()

    coup = COUP(solver, instances, lambda t: u_fn(t, **u_params),
                delta=args.delta, n0=args.n0, k0=args.k0, state=state,
                start_config=start, savepath=savepath, usemodel=args.model,
                seed=args.seed, utility_id=u_to_str(args.u), started_at=started_at)

    # Only replace run metadata after checking checkpoint compatibility.
    command = sys.argv if argv is None else [sys.argv[0], *argv]
    if not state:
        coup.save_state()
        safe_save(args, str(run_dir / 'args.p'))
        (run_dir / 'args.txt').write_text(str(command), encoding='utf-8')
    log_invocation(run_dir / 'invocations.jsonl', command, coup, bool(state))

    # Signal handlers only set flags. Save at a safe boundary between calls.
    stopped = False
    urgent = False

    def request_stop(signum, frame):
        nonlocal stopped, urgent
        stopped = True
        if signum == signal.SIGTERM:
            urgent = True

    # A solver that this signal also stopped has not produced an observation.
    solver.interrupted = lambda: stopped
    # On Ada, the batch process can receive SIGTERM alone while runsolver
    # continues. A SIGUSR1 warning still lets the current call finish.
    solver.terminate_requested = lambda: urgent
    requests = [signal.SIGINT, signal.SIGTERM, *([signal.SIGUSR1] if hasattr(signal, 'SIGUSR1') else [])]
    previous = {request: signal.signal(request, request_stop) for request in requests}
    try:
        result = coup.optimize(max_cpu_time=args.max_cpu_time,
                               max_wallclock_time=args.max_wallclock_time,
                               savemod=args.savemod, printmod=args.printmod,
                               interrupted=lambda: stopped, save_interval=args.save_interval)
    except (RuntimeError, subprocess.CalledProcessError):
        # The signal can terminate runsolver before its timing report is
        # complete. COUP has already saved the unfinished pull in this case.
        if not stopped:
            raise
        result = coup.guarantee()
    finally:
        for request, handler in previous.items():
            signal.signal(request, handler)

    print(f"Last complete COUP report within budget: {result}")
    print(f"Elapsed={coup.wallclock_time:.3f}s, solver CPU={coup.total_cpu_time:.3f}s. "
          f"Excluded failed attempts: {coup.failed_wallclock_time:.3f}s elapsed, "
          f"{coup.failed_cpu_time:.3f}s CPU.")
    print(coup.get_configuration(result['i_star']))
    reruns = sum(record['reruns'] for record in coup.configs.values())
    failures = sum(record['failures'] for record in coup.configs.values())
    skipped = sum(len(record['skipped']) for record in coup.configs.values())
    print(f"Across all sessions: {coup.rerun_conflicts} conflicts in {reruns} reruns, "
          f"failed attempts: {failures}, observations skipped: {skipped}.")
    if skipped:
        print("Skipped observations can bias the reported means and error bounds.")
    if coup.rerun_conflicts:
        print(f"Warning: {coup.rerun_conflicts} reruns contradicted earlier timeouts. "
              "The fixed-runtime assumption failed for this trace.")
    if solver.failures:
        print(f"Warning: {solver.failures} solver runs in this session ended without a verdict "
              f"and were excluded. See {solver.failure_log}.")
    return result


if __name__ == "__main__":
    main()
