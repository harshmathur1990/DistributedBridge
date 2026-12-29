# Installation

There is no release yet; until there is, install from a commit of the repository.

## Julia

DistributedBridge needs Julia 1.10 or later and MPI.jl.

An application pins one commit or tag. How depends on the Julia version, because the `[sources]` section of
`Project.toml` exists only from Julia 1.11 on.

**Julia 1.11 and later:** name the source in the application's own `Project.toml` (the active project, not a package
it depends on), then `Pkg.instantiate()`:

```toml
[deps]
DistributedBridge = "64202314-daea-4b2d-9f4c-7f5aafdeda5f"

[sources]
DistributedBridge = {url = "https://github.com/harshmathur1990/DistributedBridge.git", rev = "<commit or tag>"}
```

**Julia 1.10:** add the package from the repository at that revision, and commit the application's `Manifest.toml`,
which records the exact commit (`[sources]` is ignored on 1.10):

```julia
using Pkg
Pkg.add(url = "https://github.com/harshmathur1990/DistributedBridge.git", rev = "<commit or tag>")
```

Both record the resolved commit in `Manifest.toml`; `Pkg.instantiate()` installs exactly that commit afterwards.

On an HPC system, MPI.jl should use the system's MPI library (the one `srun` or `mpiexec` launches). Bind it once per
environment with MPIPreferences:

```julia
using MPIPreferences
MPIPreferences.use_system_binary()      # see the MPIPreferences documentation for mpiexec and ABI options
```

## Python

DistributedBridge needs Python 3.10 or later and numpy. The PyTorch parts need PyTorch 2.4 or later; on HPC systems use
the site's PyTorch build (CUDA or ROCm) rather than letting pip install one.

```bash
pip install "distributed-bridge @ git+https://github.com/harshmathur1990/DistributedBridge.git@<commit>#subdirectory=python"
```

## Offline compute nodes

Install on a node with network access (a login node) into a shared depot or virtual environment. Running needs no
network: neither package downloads anything at run time.
