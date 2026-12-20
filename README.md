# COUP — Continuous, Optimistic Utilitarian Procrastination

COUP searches for algorithm configurations that maximize expected utility
under a user-supplied runtime utility function. At each complete round it
reports an incumbent and bounds on its performance.

## Installation and tests

Run these commands from the repository root in a fresh Python environment.
Use Python 3.11 or later for `hashlib.file_digest`. The pinned dependencies
were tested with Python 3.12.

```sh
python -m pip install -r requirements-coup.txt
python -m unittest discover -s tests -v
```

The tests use synthetic runtimes, simulated runsolver output, real ConfigSpace
configuration spaces and real XGBoost models. They require no SAT solver or
benchmark data.

## Run a short ACLib experiment

The examples below use Linux x86-64, the Lingeling CSSC14 binary shipped
with [ACLib](https://bitbucket.org/mlindauer/aclib2/), and the SWGCP instance
set. Other Lingeling releases can have different command-line options.
The commands assume a fresh setup with ACLib and runsolver alongside this
repository. See `solver_paths.txt` and `instance_paths.txt` for other choices.

```sh
git clone https://bitbucket.org/mlindauer/aclib2.git ../aclib2
curl -fL https://data.aclib.net/sat_SWGCP.tar.gz -o ../aclib2/sat_SWGCP.tar.gz
tar -xzf ../aclib2/sat_SWGCP.tar.gz -C ../aclib2
unzip runsolver.zip 'runsolver/runsolverx64/*' -d ..
solver=../aclib2/target_algorithms/sat/lingeling-cssc14/lingeling
instances=../aclib2/instances/sat/data/SWGCP/
chmod +x "$solver" ../runsolver/runsolverx64/runsolver
```

Use a **new run ID** for new experiments. COUP can resume version 6 and 7
training checkpoints. This example includes the solver default and stops training
at a budget of 60 solver CPU seconds or 120 wall-clock seconds, whichever
is reached first. COUP checks the budget between calls, so an ongoing
call can finish after the limit.

```sh
python coup_runner.py "$solver" "$instances" --runid=coup_lingeling_SWGCP_seed0 \
    --u='u_pareto k0=0.01 a=1.0' --seed=0 --max_cpu_time=60 --max_wallclock_time=120
python validate.py coup_lingeling_SWGCP_seed0 --seed=98 --captime=3 --max_num_instances=10
```

Validation has its own budget. The example runs each distinct incumbent
reported within the training budget on up to 10 instances with a three-second
cap per run. The paper's larger experiments used 24 hours of training and
up to 200 validation instances with a 60-second cap.

### COUP budgets and plots

By default `coup_runner.py` allows 24 hours (`--max_wallclock_time=86400`)
across invocations. This includes setup, input checks, solver launches,
model fitting and checkpointing. Time between invocations and time spent
on failed attempts are excluded. `--max_cpu_time` optionally limits measured
solver CPU time, including timeout overruns. The checkpoint records this as
`total_cpu_time` and the sum of capped runtimes as `total_capped_time`.
Both include reruns at higher caps and exclude failed attempts.

For a wall-time plot, read `data/<runid>/training_data.p` as `state` and
`validation_data.p` as `scores`. A round can finish over budget and remain
in the checkpoint for a longer restart. Use only the eligible reports.

```python
end = state["eligible_reports"]
times = state["observation_times_wallclock"][:end]
utilities = [scores[i] for i in state["i_stars"][:end]]
```

At each cutoff use the last report at or before that time. The initial
choice is available at time zero. Use `observation_times_cpu` for a separate
solver CPU plot.

### Optional SMAC comparison

The repository includes a modified SMAC 2.2.0 package. Install its dependencies
and pandas, then extract the bundled package into the repository root so
`smac_runner.py` imports the modified code. Use the same shell variables
as above.

```sh
python -m pip install 'smac==2.2.0' pandas
unzip smac.zip 'smac/*'
python smac_runner.py "$solver" "$instances" --runid=smac_lingeling_SWGCP_seed0 \
    --u='u_pareto k0=0.01 a=1.0' --seed=0 --max_cpu_time=60 --max_wallclock_time=120 \
    --max_solver_time=3
python validate.py smac_lingeling_SWGCP_seed0 --seed=98 --captime=3 --max_num_instances=10
```

For COUP and SMAC, match the incumbent IDs in `data/<runid>/training_data.p`
to the mean utilities in `data/<runid>/validation_data.p` to compare
recommendations over time.

### Optional calibration

To derive utilities or select a poor starting configuration, first sample
runtimes. Keep the trailing slash on the instance directory. This small
example takes up to 40 runs, each capped at two seconds.

```sh
python sample_runtime_data.py "$solver" "$instances" --num_configs=5 \
    --max_num_instances=4 --num_seeds=2 --captime=2
python derive_utility_functions.py
```

The derived utility parameters and starting configurations are saved under
`data/`. The calibration script reuses saved runtime samples for each
solver and instance set. Use a separate working directory for a different
calibration protocol or deliberately regenerate the samples with `--overwrite`.

## Choosing the COUP variant

- **Full COUP (Algorithm 3).** Use `--dont_use_default_config` to start
  with only `--n0` independent draws (default 50). Subsequent additions
  alternate between model proposals and independent draws, starting
  with a model proposal. The `--no-model` comparison adds only random
  draws. Each independent draw counts even if it repeats a configuration.
- **Prescribed start.** The runner includes the solver default unless
  `--dont_use_default_config` is set. Use `--load_start_config_from_file PATH`
  to include a preselected configuration instead. A prescribed start adds
  one candidate to the initial sample. It can win but never counts toward
  the random sample used for gamma. It competes with the independent draws
  for the second pull of a round. Only model proposals compete for the third.
  The start file maps a solver name and the name of the instance directory
  to a configuration.
- **Simple COUP (Algorithm 2).** Call
  `COUP(solver, instances, u, fixed_configs=configs)` in Python. This keeps
  the supplied set fixed, chooses one configuration by upper bound per round
  and reports the gap over the whole set. There is no quantile claim.

Both algorithms start at a one-second cap. The utility must be nonincreasing
with values in [0, 1]. A solve exactly at the cap counts as completed.
COUP training credits a timeout with the utility at the cap and separately
corrects the lower bound. Validation gives timeouts zero. For SMAC and
Hyperband, when a step or PAR deadline equals the run cap, only completed
runs earn credit at that deadline.

The proposal model uses 100 bootstrap models with 100 boosting rounds,
maximum depth 3 and learning rate 0.3. Each bootstrap draws twice the current
configuration count, with replacement, from configurations with observations.
Local searches start at the ten best observed capped means (or all if fewer).
Each search picks the eligible neighbor with the highest ensemble mean.
It takes the first available step, then continues only if the ensemble's
95th percentile strictly improves. The final choice maximizes the ensemble
mean over eligible search endpoints and 10,000 separately drawn candidates.

COUP excludes known equivalents of existing configurations from the
neighbors and final choice. The comparison accounts for options reset by Lingeling
CSSC14's `--plain=1` and three real-valued parameters parsed as integers
by ACLib's Glucose-Syrup. Other distinct settings can still have the same
behavior. If the entire search pool is exhausted, COUP uses the next
independent random draw for that slot. Like any other independent draw,
it may repeat by chance and counts toward gamma. Model scores only guide
proposals.

## Checking solvers and retrying failed runs

Before an experiment, run `python check_solver.py SOLVER INSTANCE...` for
every solver on the machines that will be used, with a satisfiable instance,
an unsatisfiable instance and one that exceeds `--captime`. It prints how each
run is classified. `--random N` adds random configurations.

When a solver finishes with valid timing but neither a verdict nor a timeout,
COUP training and validation retry the same configuration, instance, seed
and cap, up to three attempts in total per invocation. Each failed attempt
adds no observation and is logged to `solver_failures.txt` during training
or `validation_failures.txt` during validation in the run directory. Training
records the excluded time in `failed_cpu_time` and `failed_wallclock_time`.

After three failures, COUP logs the skipped request and moves on. Training
records the instance index, seed, cap and rerun flag in each configuration's
`skipped` list. A fresh draw advances `next_draw` even if it fails. If a
higher-cap rerun fails, the old timeout drops out of the current statistics.
Earlier reports and time already spent on genuine timeouts are unchanged.
The checkpoint preserves progress even between attempts.

Validation skips the pair only for the affected incumbent. It averages
the remaining scores, including zero for genuine timeouts. With no usable
pairs the score is `NaN`. The file `validation_data.p.skipped` lists skipped
(instance, seed) pairs by incumbent. Subtract the number of skips from the
scheduled sample size to recover each denominator. Report these counts.
Different omissions can bias the means and invalidate paired comparisons.
The theoretical bounds need the stated sampling assumptions, which can
fail when observations are omitted.

Suspected launch failures, unexplained kills, contradictory verdicts and
malformed timing reports still stop the run. These indicate problems with
the experiment itself.

## Reproducibility and interruptions

`--seed` determines separate streams for configuration draws, evaluation,
bootstrapping, neighborhood search and the model's candidate pool. Each
configuration introduction gets its own evaluation sequence. Glucose requires
a positive floating-point seed, so logical seed zero is passed to Glucose
as `0.5`. Other seeds and solvers are unchanged. A cap increase
reuses the recorded instance and solver seed for each unfinished run. The
analysis assumes the same underlying runtime on a rerun. Physical CPU times
can vary. Check `rerun_conflicts` for runs that subsequently finish at or below
a cap they previously exceeded. The checkpoint stores counts of `reruns`
and `failures` per configuration across invocations, including finished calls
in a pending pull. A zero conflict count cannot rule out all timing noise.

Reports include the initial choice and one entry per complete round. Entries
at the same index in `i_stars`, `epsilon_stars`, `gammas` and `random_counts`
describe the same report, before any subsequent addition. Epsilon bounds the gap
to the best random draw. Gamma bounds the probability that a fresh random
draw improves on the incumbent by more than epsilon. The additional
`epsilon_fulls` comparison includes all proposals. Bounds are recomputed at
the current configuration count, so either gap bound can increase.

The incumbent maximizes the lower bound clipped at zero. Ties favor the
highest observed capped mean, then the earliest candidate. For upper-bound
ties COUP prefers fewer observations, then the earliest candidate.

Repeat a COUP training command with the same run ID and settings to resume
`data/<runid>/training_data.p`. Increase the cumulative time limit if it was
reached. The checkpoint includes the bounds, sample pairs, unfinished work
and stream positions. A stream is reconstructed from the seed, its purpose
and logical indices. Use the same Python environment for the whole experiment.
For new COUP runs, both restart and validation check the contents of the
solver and runsolver executables and the full instance pool against the
training checkpoint.
For resumable runs with a custom Python utility, supply a stable `utility_id`
that identifies both the function and its parameters.

Ctrl+C and SIGUSR1 (where available) ask `coup_runner.py` to stop at a
safe point before the next solver call. SIGTERM also requests termination
of the active runsolver process, allowing it up to five seconds to shut
down. Interrupted calls stay pending for the next invocation. The runner
saves and prints the last complete report within budget when it stops.

For Slurm, request an early warning in the batch script, for example
`#SBATCH --signal=B:USR1@300`, and end the script with
`exec python coup_runner.py ...` so the runner itself receives batch
signals. Allow time for a long solver call or model proposal and for
writing the checkpoint. Slurm can send the warning early.

The runner saves every `--savemod` rounds and at the next safe point
after `--save_interval` seconds (default 600), even within a round.
A long operation can delay a save beyond that interval. After a hard
kill the runner repeats any work since the last successful checkpoint.

Each invocation of `coup_runner.py` appends a line to
`data/<runid>/invocations.jsonl` with the time, host, command, round reached,
the versions of Python and the main packages, and a digest of the COUP source
files. A resumed run warns if the digest or a version has changed since the
previous invocation.

### Resuming validation

COUP saves each validation result, timeout or skip in
`data/<runid>/validation_data.p.partial` while an incumbent is in progress.
It also saves the number of failed attempts on the current pair. Repeat the
same validation command after an interruption. The first unfinished pair
keeps its original instance, seed and remaining retries. A call interrupted
before its result was saved can run again. Use one validator per run ID.

Only complete incumbent means appear in `validation_data.p`. The validator
removes the partial file after publishing the score and skip records.
Existing complete COUP scores with matching settings and skip records remain
usable. Keep the partial file alongside them when moving an unfinished run.
Other methods still resume at the first unfinished incumbent.

Validation samples without replacement from the training pool using separate
random streams, even when both commands use the same seed. Only COUP uses
the same scheduled instance and solver seed pairs for every incumbent. Keep
`validation_data.p.settings` and, for COUP, `validation_data.p.skipped`
with the scores. If validation settings or
incumbent parameters change, use a new run or explicitly recompute validation
with `validate.py RUNID --overwrite`.

## 2023 International SAT Competition

This separate analysis uses the main track of the
[2023 SAT Competition detailed results](https://satcompetition.github.io/2023/downloads.html).
Extract the CSV into `data/sc2023-detailed-results/results_main_detailed.csv`.

```sh
python -m pip install pandas matplotlib
mkdir -p data/sc2023-detailed-results
curl -fL https://satcompetition.github.io/2023/downloads/sc2023-detailed-results.zip \
    -o data/sc2023-detailed-results.zip
unzip data/sc2023-detailed-results.zip results_main_detailed.csv -d data/sc2023-detailed-results
python satcomp_experiment.py
```

The script saves plots under `img/`. A PAR-2 score of 10,000 indicates an
unsolved run. Such runs earn zero PAR and step utility. The exponential
utility analysis uses the capped time of 5,000 seconds.
