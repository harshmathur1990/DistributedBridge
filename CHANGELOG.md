# Changelog

Versions follow [Semantic Versioning](https://semver.org); before 1.0 a minor version may change the API. The Julia
and Python packages are released together with the same version number.

## Unreleased

- Julia package `DistributedBridge` and Python package `distributed-bridge` (no communication operations yet).
- Test harnesses that run MPI programs and multi-process PyTorch workers with a hard timeout, reporting a deadlock or
  a dead rank as a failure.
- `run_regression.sh` (parts julia, mpi, python), continuous integration, documentation site.
- Design documents: the architectural audit of FFNOML (`docs/design/phase0-audit.md`) and the roadmap
  (`docs/design/roadmap.md`).
