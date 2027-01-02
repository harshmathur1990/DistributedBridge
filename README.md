# DistributedBridge

DistributedBridge is a high-performance computing library for distributed array communication and the coupling of
independently parallelised scientific applications. It provides reusable communication operations for Julia and
Python, including domain decomposition, distributed data exchange, persistent computational workers and adjoint-aware
redistribution.

**Status:** no release yet. The communication operations are added one at a time, each with its tests and
documentation; [the documentation](docs/index.md) lists those available. The design notes behind the library and its
release plan are in [docs/design/](docs/design/) (not part of the published documentation).

| Path | Content |
|---|---|
| `Project.toml`, `src/`, `test/` | Julia package `DistributedBridge` and its tests (`test/mpi/`: multi-rank tests) |
| `python/` | Python package `distributed-bridge` (`import distributed_bridge`) |
| `tests/` | Python tests |
| `docs/`, `mkdocs.yml` | documentation (MkDocs Material, Read the Docs) |
| `run_regression.sh` | the complete regression; run it before every commit, push, pull request or release |

Licensed under the MIT License (see [LICENSE](LICENSE)).
