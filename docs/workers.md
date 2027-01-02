# Julia client and Python worker

A Julia program (usually its MPI root) can hand work to a Python program that runs on its own processes: a neural
network on GPUs, a library that exists only in Python. The Python program is a **worker**: it registers operations by
name, each with the arrays it takes and returns, and serves them over one socket. The Julia side is a **client**: it
starts the worker (or connects to a running one) and sends requests. The worker may have one process or many (under
`torchrun` or `srun`); its rank 0 talks to the client and spreads each request over the others.

```julia
using DistributedBridge

worker = launch_worker(`python my_worker.py`; directory = "logs")   # starts it, waits for it to answer
y = zeros(Float32, 3, 512, 512)
execute!((y = y,), worker, :smooth, (x = x,); metadata = (width = 2.5,))
close(worker)                                                       # asks it to stop; stops the process if needed
```

```python
import numpy as np
from distributed_bridge.worker import ArraySpec, Operation, Refused, Server, environment

def smooth(metadata, inputs):
    return {"y": my_filter(inputs["x"], metadata["width"])}

def check(metadata, shapes, world):
    if metadata["width"] <= 0:
        raise Refused("width must be positive")

operations = {"smooth": Operation([ArraySpec("x", "float32", 3, axis=2)],
                                  [ArraySpec("y", "float32", 3, axis=2)], smooth, check)}
launch = environment()                       # the token and port file the client passed
listener, port = Server.listen(launch["port"], launch["bind_host"], launch["port_file"])
Server(launch["token"], operations).serve(listener)
```

## Operations and their arrays

An `Operation` lists its inputs and outputs, each an `ArraySpec(name, dtype, ndims, axis=None, reusable=False,
optional=False)`:

- `dtype`: `"float32"`, `"float64"`, `"int32"`, `"int64"` or `"uint8"`: the type the array has on the wire and in the
  operation.
- `axis` (1-based): the dimension along which a worker of several ranks splits the array (each rank gets a contiguous
  slab, balanced as `partition_range` gives). Without it the array stays on rank 0.
- `reusable` (inputs): the worker may keep the array for later requests (below).
- `optional` (outputs): the operation does not always return it.

`run(metadata, inputs)` runs on every rank with this rank's slab of each input (a dict by name) and returns a dict of
this rank's slabs of the outputs. The outputs it returns that are split over the ranks must be the same on every rank
(decided from the request, never from local data); an output without an axis comes from rank 0, and the other ranks may
leave it out. `validate(metadata, shapes, world)` is optional: it sees the metadata and the global shape of every
input, runs on every rank alike before any data moves, and refuses the request by raising `Refused`.

When the client connects, the worker announces every operation with its arrays; `worker_operations(worker)` returns
them, and the client checks each request against them before it sends anything.

## Requests

`execute!(outputs, worker, operation, inputs; metadata, inputs_name, reuse_inputs, timeout)`:

- `inputs`: a NamedTuple of arrays, by the names the worker announced. Each is sent as the announced element type,
  from its own memory when it already is a dense array of that type, otherwise converted a chunk (16 MiB) at a time, so
  nothing the size of the array is allocated.
- `metadata`: a NamedTuple of `Bool`, integer, float and string values, sent in binary (a `Float32` value arrives exact).
- `outputs`: a NamedTuple of arrays of the right sizes, of any element type: each output is received into its array,
  converted as it arrives. The result says, per name, whether the worker returned it (an absent optional output leaves
  its array as it was).

Arrays cross in column-major order: a Julia array and the numpy array the operation sees have the same shape and the
same index order. Every input and output array must be indexed from 1 (an offset array is refused before anything is
sent). Requests are one at a time; calls from several tasks are serialized.

**Reused inputs.** A request with `inputs_name = "set"` lets the worker keep its `reusable` inputs under that name. A
later request with `reuse_inputs = true` and the same name leaves them out, and the operation receives the very same
objects it received before, so it can tell by identity (`is`) that two requests share their inputs. Another operation
may reuse them too, if it declares those inputs alike (name, dtype, number of dimensions, axis); otherwise the worker
refuses the request. Only the client knows whether the inputs are unchanged; the worker checks what it kept them as.

## Failures

| What happened | What the client sees | The worker |
|---|---|---|
| the request breaks the announced contract (a missing or unknown input, wrong number of dimensions) | `ArgumentError`, nothing sent | keeps serving |
| the worker refuses it (its validation, inputs to reuse that it does not hold, an unknown operation) | `WorkerError` with `fatal = false` | keeps serving |
| an output array of the wrong size | `DimensionMismatch`, after the reply was read to its end | keeps serving |
| the operation raised, or a rank died | `WorkerError` with `fatal = true`, or the closed connection | has stopped; the client is closed |
| no answer within `timeout` seconds | an error; the connection is closed | stops when it finds the connection closed |

A fatal error ends the failing rank at once, without waiting for the others (they may be waiting in a collective it
will not join): the launcher (`torchrun`, `srun --kill-on-bad-exit`) ends them. Only a shutdown, or a connection the
client closed between requests, makes every rank wait for the others before the worker exits.

A refusal is decided on every rank alike, from the same broadcast description of the request, before any data moves.
The worker then reads and drops the payloads, so the connection stays in step.

## Starting and stopping

`launch_worker(command; host, directory, name, timeout, environment)` starts the worker with its output in a log file in
`directory`, and passes it a fresh secret token and a port file through the environment (`BRIDGE_WORKER_TOKEN`,
`BRIDGE_WORKER_PORT_FILE`, `BRIDGE_WORKER_PORT`); `environment()` reads them in Python. The worker binds a free port and
writes it to the port file, which the client waits for, so no port has to be found free first. A worker that exits, or
does not answer within `timeout` seconds (also one that accepts the connection but never answers the handshake), is
stopped and the launch throws. `connect_worker(host, port; token, ...)`
connects to a worker started some other way (for example by a batch script on GPU nodes).

`close(worker; timeout)` sends a shutdown, which the worker acknowledges before every rank leaves; then it waits for
the worker's process. `timeout` seconds bound both the acknowledgment and the wait (a worker that never acknowledges
does not hold the client); then the process is terminated, and killed 10 s later. A request still running in another
task gets until the same deadline to finish; then `close` cancels it (it closes the connection, and that request throws)
and stops the worker. It returns the problems it met,
and never throws. A worker whose client closes the connection between requests stops too.

`worker_memory(worker)` returns every rank's memory (on a GPU rank: peak allocated since the last call, reserved, the
device's total; on a CPU rank: the process's peak and resident memory and the node's).

## The root's work, the other ranks waiting

A worker is usually driven by the Julia root alone, while the other Julia ranks have nothing to do until the result is
scattered back. `root_execute(f, context)` runs `f()` on the root and makes every other rank wait for its verdict
outside MPI, in a read on a TCP connection made for the call: no rank spins in an MPI collective while the root works,
which matters when the worker runs on the same nodes and needs those cores. When `f` throws, every rank throws with the
root's error.

```julia
result = root_execute(context; connect_timeout = 30) do      # collective
    execute!((mixed = mixed,), worker, :mix, (field = field,))   # on the root only
end
# every rank continues here; the root has the result, the others nothing
```

After `f` returns, the root sends each rank its status and waits for every acknowledgement before it lets them into the
final barrier; if a rank gave up waiting (`status_timeout`) or an acknowledgement is missing, the root cancels the call
on every rank instead and all of them throw, so that no rank is left in the barrier. A failure that leaves it unknown
whether a rank is in the barrier already aborts the job (with `label`). Before the root's work, the ranks agree that
the arguments are valid, that the root listens and that every connection is made (the connect timeout bounds each
connection, a peer that connects but never says which rank it is included): a failure on any rank fails the call on
every rank, none left in a collective. `events(kind, name; data...)`, if given, is told each step, for an application's
diagnostics; an exception it throws is a warning, never the call's failure.

## A worker of several ranks

Under `torchrun` (or any launcher that sets the PyTorch environment), the worker starts its process group and passes
`TorchRanks` to the server:

```python
import torch
from distributed_bridge.torch import TorchRanks, start_process_group

start_process_group(device)
ranks = TorchRanks(device)
listener = None
if ranks.rank == 0:
    listener, port = Server.listen(launch["port"], launch["bind_host"], launch["port_file"])
Server(launch["token"], operations, ranks).serve(listener)
```

Rank 0 reads each request and broadcasts its description on a gloo group (the other ranks wait there between requests,
without a time limit and without spinning a GPU). The inputs with an axis are scattered and the outputs gathered with
[`scatter_slabs` and `gather_slabs`](python-slabs.md), through `device`; no device memory is held between requests.

The messages are described in `docs/design/worker-protocol.md` in the repository.

## Tests

`tests/test_worker.py` runs the server on one process against a client written from the protocol: the handshake, every
dtype, refusals, reused inputs, the memory request, shutdown and a failing operation. `test/integration/workers.jl`
(the regression's `integration` part) runs the Julia client against `tests/worker_fixture.py`, on one process and on
three gloo ranks under `torchrun`: round trips (an array larger than the conversion chunk, conversions both ways,
binary metadata), refusals, reused inputs and their identity, optional outputs, the memory request, allocations that do
not grow with the array, a timeout, an operation that fails on one rank while the others wait in the gather, a rank
that dies, a rejected token, and workers that never answer the handshake or the shutdown (`tests/worker_hang.py`).
`tests/test_worker.py` also checks reuse across operations and that a C-ordered output is sent without a copy of
itself.
