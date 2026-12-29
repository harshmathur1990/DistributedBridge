# Roadmap: Julia first, C second

## Decision

DistributedBridge is built in two stages.

1. **Extraction.** The communication code that already runs in FFNOML (Julia with MPI.jl, Python with PyTorch
   Distributed, TCP sockets between them) is moved into this library and generalised, without rewriting its
   algorithms. This gives a working, tested library and a reference implementation.
2. **C core.** A C17 shared library then reimplements the communication core (decomposition, transfers, halo
   exchanges and their adjoints, buffer management, scheduling, socket transport). The Julia implementation is the
   reference it is checked against. Julia, Python and Fortran call the C core through thin bindings.

Framework integrations stay in their own languages: PyTorch process groups, NCCL use through PyTorch, and automatic
differentiation rules (`torch.autograd.Function`) remain Python.

The reason for a C core is language independence: Fortran and C/C++ applications could use the library without a
Julia installation. It is not expected to be faster, since both versions call the same MPI library.

## What this means for the API now

The public API must not change when the backend does. From the first release:

- Contexts and plans are opaque objects with explicit creation and `close`; their state is never exposed, so it can be
  a C handle later.
- Arrays are described explicitly: element type, dimensions, strides, which axes are decomposed, who owns the memory
  and for how long.
- Communication operations never call back into application code.
- Generic signatures do not take MPI.jl or PyTorch types, except the constructors that accept a caller's communicator
  or process group.
- Tests are written against the public API, so the same suite can run against both backends.

No speculative functionality is added for the C core; these rules only keep the door open.

## Releases

| Version | Content |
|---|---|
| v0.1 | Julia and Python library extracted from FFNOML; FFNOML uses the pinned release |
| v0.2 | Stable communication API and a complete regression suite |
| v0.3 | Used by HSEMHS as well, which tests that the API is general |
| v0.4 | Experimental C backend |
| v0.5 | Julia and C backends at parity (results, allocations, memory, time) |
| v0.6 | C backend by default |
| v1.0 | Stable C core with Julia, Python and Fortran bindings |

The C work begins after v0.3 and is a separate milestone. The Julia backend is retired only after the C backend has
run in production.
