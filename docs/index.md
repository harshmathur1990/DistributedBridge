# DistributedBridge

DistributedBridge is a high-performance computing library for distributed array communication and the coupling of
independently parallelised scientific applications. It provides reusable communication operations for Julia and
Python, including domain decomposition, distributed data exchange, persistent computational workers and adjoint-aware
redistribution.

!!! warning "Status"
    No release yet. The communication operations are added one at a time, each with its tests and documentation.
    Available now: the Julia
    [context, collectives and Cartesian layouts](julia-context.md), [scatter and gather plans](julia-transfers.md), [halo exchange plans](julia-halos.md),
    [irregular exchanges and pieces](julia-irregular.md), the Python
    [slab scatter and gather](python-slabs.md), and the [Julia client and Python worker](workers.md), with the root's
    work while the other ranks wait (`root_execute`).

## Why a separate library

Scientific codes that run on many nodes mix two kinds of work: the computation itself, and moving data between
processes (domain decomposition, halo exchanges, gathering to a root, scattering to GPU workers, coupling a Julia solver
to a Python neural network). When both live in the same functions, a change to the science or to memory use can break
the communication, and the breakage often shows only on many nodes.

DistributedBridge holds the communication part, with its own tests. An application describes its arrays (element
type, size, decomposition) and what it wants done with them; the library chooses message order, tags and buffers,
packs and unpacks, and reports failures. [How the pieces fit](overview.md) follows one example application, an ocean
model fitted to acoustic measurements, through every operation the library provides.

## Design goals

- Independent of any application, physics or neural network architecture.
- Usable from Julia alone, from Python alone, or to couple a Julia MPI application with a Python (PyTorch) application
  that has its own number of processes and its own decomposition.
- Usable without a GPU; single process, single node and multi-node.
- Built for repeated use inside iterative algorithms: plans are prepared once and executed without allocating.
- Linear communication operations come with their adjoints (transpose), for derivative computations.
- Built on MPI.jl, PyTorch Distributed (NCCL, Gloo) and sockets.

## Related projects

DISPATCH is an astrophysics simulation framework with its own task-based scheduling; PhyDLL couples physics solvers
with deep-learning inference; SmartSim couples simulations with machine-learning through an in-memory database.
DistributedBridge is not a framework: it does not schedule an application or store data, and it has no server
component other than the worker an application starts itself. It provides communication operations that an existing
MPI or PyTorch application calls directly.

## Where to go next

- [How the pieces fit: an example application](overview.md)
- [Installation](installation.md)
- [Testing and validation](testing.md)
- [Development](development.md)
