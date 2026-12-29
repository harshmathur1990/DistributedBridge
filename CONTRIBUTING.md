# Contributing

## Development checkout

Julia:

```bash
git clone https://github.com/harshmathur1990/DistributedBridge.git
cd DistributedBridge
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

To use the checkout from an application's environment instead of the pinned release, run
`Pkg.develop(path="/path/to/DistributedBridge")` in that environment, and `Pkg.free("DistributedBridge")` to go back.

Python:

```bash
pip install -e "python[torch]"     # or just -e python without PyTorch
```

## Tests

`./run_regression.sh OUTPUT_DIR` runs every part (see its header). Each part can also run alone, for example
`./run_regression.sh /tmp/out mpi`. Settings for a site (hosts, interpreters, setup commands) go in a file passed as
`REGRESSION_ENV=/path/to/site.env`; keep that file outside the repository.

## Changes

- One change per pull request. Do not combine moving code with changing what it does.
- A communication defect is fixed here, with a regression test that fails without the fix, then released; applications
  update their pinned version explicitly.
- Add a line to `CHANGELOG.md` under "Unreleased".
- Follow `AGENTS.md`; it applies to people too.
