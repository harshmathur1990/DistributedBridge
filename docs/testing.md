# Testing and validation

The regression suite runs without any application, data set or trained model: every test uses synthetic arrays whose
correct values can be computed independently.

## Running it

```bash
./run_regression.sh OUTPUT_DIR            # every part
./run_regression.sh OUTPUT_DIR mpi        # one part
```

| Part | What it runs | Where |
|---|---|---|
| julia | `Pkg.test()`: the serial Julia tests | any machine with Julia |
| mpi | `test/mpi/run.jl`: each MPI program in `test/mpi/workers/` on 1 to 4 ranks | a machine with Julia and MPI |
| python | `tests/` with unittest, including multi-process Gloo tests | a machine with Python (and PyTorch for the distributed tests) |
| integration | `test/integration/workers.jl`: the Julia client against a Python worker of 1 process and of 3 Gloo ranks | a machine with Julia, Python and PyTorch (the Python host) |

Each part writes a log to `OUTPUT_DIR/<part>.log`, and `OUTPUT_DIR/summary.txt` lists PASS or FAIL per part. Hosts and
interpreters can be set per site with `REGRESSION_ENV=/path/to/site.env` (see the script's header).

## Deadlocks and dead ranks are failures

A communication bug often shows as a hang rather than a wrong number. Every multi-rank test therefore runs with a hard
timeout:

- `test/mpi/harness.jl` runs an MPI program, kills it after its timeout and reports `:timeout`; a program that exits
  nonzero is `:failed`.
- `tests/harness.py` runs a function on several processes; a worker that raises ends the others (`WorkerFailed`), and
  workers still running at the deadline are killed (`WorkersTimedOut`). Process groups meet through a file, so no port
  has to be found free first.
- `run_regression.sh` kills a part that runs longer than `REGRESSION_PART_TIMEOUT` seconds (default 3600).

The harnesses are tested themselves: a deliberate deadlock must be reported as a timeout, and a rank that fails must be
reported as a failure, within bounded time.

## Checks of the library's independence

The Julia suite checks that `Project.toml` depends only on MPI.jl and the standard library and pins no source checkout.
The Python suite checks that the package imports only the standard library and numpy (and PyTorch inside
`distributed_bridge.torch`).

## What is not verified here

Tests that need hardware the machine does not have (several GPUs, several nodes) are skipped and reported as skipped;
a skipped test is unverified, not passed.
