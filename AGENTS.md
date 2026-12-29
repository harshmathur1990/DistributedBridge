# Instructions for coding agents

- Do not mention the AI assistant that wrote or helped with a change anywhere in this repository: no assistant
  names, bylines, "written by" notes, chat, session or artifact links, and no files named after an assistant. This
  holds for code, comments, docstrings, docs, reports, configs and commit messages. The `Co-Authored-By` trailer on
  a commit is the only acknowledgment.
- Before any commit, push, pull request or release, run the complete regression: `./run_regression.sh OUTPUT_DIR`. Its
  header says what each part runs and where. Report every part's result; a change is tested only when all pass. Report
  a test that could not run (no GPU, no second node) as unverified, never as passed.

## What belongs here

DistributedBridge is communication infrastructure. It must stay independent of every application that uses it.

- No application knowledge: no physics, no model architectures, no assumptions about what an array means, how many
  channels or levels it has, or which axis is height. Applications pass arrays, layouts, element types and names of
  operations; the library moves bytes.
- No dependency on any application (FFNOML, HSEMHS or others). The Julia package depends only on MPI.jl and the
  standard library; the Python core only on numpy, and `distributed_bridge.torch` additionally on PyTorch. Tests check
  this.
- Remote operations (`execute!`) are registered by the application by name; the library never hardcodes them.

## How communication code is written

- The library owns communication order, MPI tags, message matching, buffers, packing and failure handling.
  Applications never choose a tag.
- Do not change the order of messages, which ranks take part in a collective, or how point-to-point operations are
  batched, without a test that records the schedule (which ranks, which peers, how many operations per batch). A
  schedule that works on two ranks or one node can deadlock on more (a per-peer NCCL batch hung a multi-node run).
- Every decision that changes which collectives follow must be the same on every rank: agree on it (a reduction or a
  broadcast) before branching.
- Plans are built once and executed many times. Executing a plan must not allocate (check with `@allocated` inside a
  function after a warm-up call); buffers belong to the plan and are reused.
- Keep element types, memory layouts and CPU/GPU residency as the caller gave them; do not add copies,
  synchronisations or barriers.
- Every linear communication operation with an adjoint is tested with the dot-product identity
  ⟨P x, y⟩ = ⟨x, Pᵀ y⟩ and against a serial reference, not only by a round trip.
- Every multi-rank or multi-process test has a hard timeout, so a deadlock is a reported failure.

## Designed for a C core

The Julia implementation is the reference for a later C17 core (see `docs/design/roadmap.md`). Keep public types
opaque (contexts and plans with explicit `close`), describe arrays explicitly (element type, dimensions, strides,
owner), and never call back into Julia or Python code from inside a communication operation. Write tests against the
public API only, so the same tests can run against another backend.
