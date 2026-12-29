# DistributedBridge

DistributedBridge is a high-performance computing library for distributed array communication and the coupling of
independently parallelised scientific applications. It provides reusable communication operations for Julia and
Python, including domain decomposition, distributed data exchange, persistent computational workers and adjoint-aware
redistribution.

**Status:** no release yet. The library is being extracted from FFNOML; this version contains the packages, the test
harnesses, the regression suite and the design. See [docs/design/phase0-audit.md](docs/design/phase0-audit.md) for the
planned API and migration, and [docs/design/roadmap.md](docs/design/roadmap.md) for the release plan.

| Path | Content |
|---|---|
| `Project.toml`, `src/`, `test/` | Julia package `DistributedBridge` and its tests (`test/mpi/`: multi-rank tests) |
| `python/` | Python package `distributed-bridge` (`import distributed_bridge`) |
| `tests/` | Python tests |
| `docs/`, `mkdocs.yml` | documentation (MkDocs Material, Read the Docs) |
| `run_regression.sh` | the complete regression; run it before every commit, push, pull request or release |

Licensed under the MIT License (see [LICENSE](LICENSE)).
