"""The worker side of the worker protocol (docs/design/worker-protocol.md): operations registered by name with their
array contracts, the handshake, the request loop, refusals before any data moves, reused inputs and shutdown. numpy
only: a worker of one process uses `SingleRank`; `distributed_bridge.torch.worker.TorchRanks` spreads each request over
the ranks of a PyTorch process group."""

import os
import socket
from pathlib import Path

import numpy as np

from distributed_bridge.worker import protocol as P


class Refused(Exception):
    """Raised by an operation's validation: the request is refused with this message (an ERROR frame, not fatal)."""


class HandshakeRefused(P.ProtocolError):
    """A handshake the worker refused: the client has already been sent the error frame that says why."""


class ArraySpec:
    """An input or output array of an operation: its name, dtype (a name: "float32", …), number of dimensions, the
    dimension (1-based) a multi-rank worker splits it along (None: the array stays on rank 0), whether an input may be
    kept for the next request (`reusable`) and whether an output may be absent (`optional`)."""

    def __init__(self, name, dtype, ndims, axis=None, reusable=False, optional=False):
        if dtype not in P.CODES:
            raise ValueError(f"array {name!r}: dtype {dtype!r} is not one of {', '.join(P.CODES)}")
        if axis is not None and not 1 <= axis <= ndims:
            raise ValueError(f"array {name!r}: axis {axis} is not one of its {ndims} dimensions")
        if "," in name or ":" in name or not name:
            raise ValueError(f"array name {name!r}: nonempty, without ',' or ':'")
        self.name, self.dtype, self.ndims, self.axis = name, dtype, int(ndims), axis
        self.reusable, self.optional = bool(reusable), bool(optional)

    @property
    def code(self):
        return P.CODES[self.dtype]

    def contract(self):
        parts = [self.name, self.dtype, str(self.ndims)]
        self.axis is None or parts.append(f"axis={self.axis}")
        self.reusable and parts.append("reusable")
        self.optional and parts.append("optional")
        return ":".join(parts)


class Operation:
    """An operation the client can request by name. `run(metadata, inputs)` runs on every rank with this rank's slab of
    each input (a dict by name; reused inputs are the objects kept from the request that carried them) and returns a dict
    of this rank's slabs of the outputs; the outputs it returns must be the same on every rank (decided from the
    request). `validate(metadata, shapes, world)` (optional) raises `Refused` to refuse a request before any data moves;
    it sees the metadata and the global shape of every input, reused ones included, and runs on every rank alike."""

    def __init__(self, inputs, outputs, run, validate=None):
        self.inputs, self.outputs, self.run, self.validate = list(inputs), list(outputs), run, validate
        names = [a.name for a in self.inputs] + [a.name for a in self.outputs]
        if len(set(a.name for a in self.inputs)) != len(self.inputs) or \
                len(set(a.name for a in self.outputs)) != len(self.outputs):
            raise ValueError(f"array names repeated in {names}")
        if any(a.optional for a in self.inputs) or any(a.reusable for a in self.outputs):
            raise ValueError("inputs cannot be optional, outputs cannot be reusable")
        # an output split over the ranks is gathered to the length the split inputs have along their axes
        if any(a.axis is not None for a in self.outputs) and all(a.axis is None for a in self.inputs):
            raise ValueError("outputs split over the ranks need an input split over them")


class SingleRank:
    """The ranks of a worker of one process: every array stays whole, nothing is communicated."""

    rank, world = 0, 1

    def broadcast(self, value):
        return value

    def scatter(self, value, shape, axis, dtype):
        return value

    def gather(self, value, shape, axis, dtype):
        return value

    def gather_objects(self, value):
        return [value]

    def finish(self):
        pass


def _memory_entry():
    """(host, local rank, peak bytes, resident bytes, total bytes) of this process: its peak and current resident memory
    and the node's."""
    host = socket.gethostname()
    local = int(os.environ.get("LOCAL_RANK", 0))
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except (ImportError, OSError):
        peak = 0
    try:
        resident = int(Path(f"/proc/{os.getpid()}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        resident = total = 0
    return (host, local, peak, resident, total)


MEMORY = "bridge.memory"    # the built-in operation: every rank's memory entry


def environment():
    """The launch a client gave this worker (Julia's launch_worker): the token, and where to listen (port, bind host,
    port file), from BRIDGE_WORKER_TOKEN, BRIDGE_WORKER_PORT (default 0: a free port), BRIDGE_WORKER_BIND_HOST (default
    0.0.0.0) and BRIDGE_WORKER_PORT_FILE."""
    token = os.environ.get("BRIDGE_WORKER_TOKEN")
    if not token:
        raise RuntimeError("BRIDGE_WORKER_TOKEN is not set: this worker was not launched by a client")
    return {"token": token, "port": int(os.environ.get("BRIDGE_WORKER_PORT", "0")),
            "bind_host": os.environ.get("BRIDGE_WORKER_BIND_HOST", "0.0.0.0"),
            "port_file": os.environ.get("BRIDGE_WORKER_PORT_FILE")}


class Server:
    """A worker: the operations (a dict by name), the launch's token and the ranks (`SingleRank` by default). `listen`
    binds rank 0's port; `serve` runs the handshake and the request loop on every rank until a shutdown or a closed
    connection. `memory_entry` (a function returning (host, local rank, peak, current, total) bytes) answers the
    built-in `bridge.memory` request; the torch ranks give device memory."""

    def __init__(self, token, operations, ranks=None, memory_entry=None, log=None):
        if MEMORY in operations:
            raise ValueError(f"{MEMORY!r} is the built-in memory request")
        for name in operations:
            if not name or name.startswith("bridge."):
                raise ValueError(f"operation name {name!r}: nonempty, not starting with 'bridge.'")
        self.token, self.operations = token, dict(operations)
        self.ranks = ranks if ranks is not None else SingleRank()
        self.memory_entry = memory_entry or getattr(self.ranks, "memory_entry", _memory_entry)
        self.log = log or (lambda message: print(message, flush=True))
        self.held = {}          # inputs name -> {array name: this rank's slab}, and their global shapes
        self.requests = 0

    # ---- rank 0's socket ----

    @staticmethod
    def listen(port=0, bind_host="0.0.0.0", port_file=None):
        """Rank 0's listening socket on `port` (0: a free one, written to `port_file` whole or not at all)."""
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((bind_host, int(port)))
        listener.listen(1)
        chosen = listener.getsockname()[1]
        if port_file:
            path = Path(port_file)
            staging = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            staging.write_text(f"{chosen}\n")
            os.replace(staging, path)
        return listener, chosen

    def _handshake(self, stream, reader):
        hello = reader.head()
        if hello is None or hello.kind != P.HELLO:
            raise P.ProtocolError("the client did not start with HELLO")
        low, high = hello.metadata.get("min_version"), hello.metadata.get("max_version")
        problem = None
        if hello.metadata.get("token") != self.token:
            problem = "the client's token is not this worker's"
        elif not (isinstance(low, int) and isinstance(high, int)) or high < P.MIN_VERSION or low > P.VERSION:
            problem = f"no common protocol version: the client speaks {low}-{high}, this worker {P.MIN_VERSION}-{P.VERSION}"
        if problem:
            P.write_frame(stream, P.error_frame(0, "handshake", problem, fatal=True))
            raise HandshakeRefused(problem)
        metadata = {"world": self.ranks.world}
        for name, op in sorted(self.operations.items()):
            metadata[f"op.{name}.inputs"] = ",".join(a.contract() for a in op.inputs)
            metadata[f"op.{name}.outputs"] = ",".join(a.contract() for a in op.outputs)
        P.write_frame(stream, P.Frame(P.READY, metadata=metadata, version=min(high, P.VERSION)))

    # ---- every rank ----

    def serve(self, listener=None):
        """The handshake (rank 0, on a connection accepted from `listener`) and the request loop (every rank). Returns
        after a shutdown or when the client closed the connection between requests, once every rank has left the loop
        (`ranks.finish`). Raises after a fatal error at once, without waiting for the other ranks (which may be waiting
        in a collective this rank will never join: the launcher ends them when this process exits); rank 0 has sent a
        FATAL error frame, for the request being served, when it could."""
        rank0 = self.ranks.rank == 0
        stream = reader = None
        request_id = 0
        try:
            if rank0:
                stream, address = listener.accept()
                stream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                reader = P.Reader(stream)
                self._handshake(stream, reader)
                self.log(f"BRIDGE_WORKER_CONNECTED address={address[0]} world={self.ranks.world}")
            while True:
                head = reader.head() if rank0 else None
                description = None if not rank0 else (
                    ("closed",) if head is None else
                    (head.kind, head.name, head.flags, head.request_id, head.metadata,
                     [(a.name, a.code, a.dims) for a in head.arrays]))
                description = self.ranks.broadcast(description)
                if description[0] == "closed" or description[0] == P.SHUTDOWN:
                    if rank0 and description[0] == P.SHUTDOWN:
                        P.write_frame(stream, P.Frame(P.BYE))
                    break
                kind, name, flags, request_id, metadata, arrays = description
                arrays = [P.ArrayDescriptor(*a) for a in arrays]
                if kind != P.REQUEST:
                    problem = ("protocol", f"a {P.KINDS[kind]} frame where a request was expected")
                else:
                    problem = self._check(name, flags, metadata, arrays)
                if problem is not None:
                    if rank0:
                        for a in arrays:
                            reader.skip(a)
                        P.write_frame(stream, P.error_frame(request_id, *problem))
                    continue
                self._run(name, flags, request_id, metadata, arrays, stream, reader)
                request_id = 0
        except Exception as exception:
            # one error frame per failure: a refused handshake has sent its own
            if rank0 and stream is not None and not isinstance(exception, HandshakeRefused):
                try:
                    P.write_frame(stream, P.error_frame(request_id, type(exception).__name__, str(exception),
                                                        fatal=True))
                except OSError:
                    pass
            raise
        finally:
            if stream is not None:
                stream.close()
        # every rank left the loop on the same broadcast (a shutdown, or the connection closed between requests)
        self.ranks.finish()

    def _check(self, name, flags, metadata, arrays):
        """(error class, message) if the request is refused, else None: the same on every rank."""
        if name == MEMORY:
            return None if not arrays else ("arguments", f"{MEMORY} takes no arrays")
        op = self.operations.get(name)
        if op is None:
            return ("unknown-operation", f"no operation {name!r}; this worker has {', '.join(sorted(self.operations))}")
        reuse = bool(flags & P.REUSE_INPUTS)
        handle = metadata.get("inputs")
        if (reuse or handle is not None) and not isinstance(handle, str):
            return ("arguments", "REUSE_INPUTS, or inputs to keep, need the metadata 'inputs' (a string)")
        sent = {a.name: a for a in arrays}
        shapes = {}
        expected = [a for a in op.inputs if not (reuse and a.reusable)]
        extra = set(sent) - {a.name for a in expected}
        if extra:
            return ("arguments", f"{name}: unexpected arrays {sorted(extra)}")
        for spec in expected:
            got = sent.get(spec.name)
            if got is None:
                return ("arguments", f"{name}: the array {spec.name!r} is missing")
            if got.code != spec.code or len(got.dims) != spec.ndims:
                return ("arguments", f"{name}: {got} is not a {spec.dtype} array of {spec.ndims} dimensions")
            shapes[spec.name] = got.dims
        if reuse:
            held = self.held.get(handle)
            if held is None:
                return ("reuse", f"{name}: no inputs kept under {handle!r}")
            for spec in op.inputs:
                if spec.reusable:
                    kept = held["kept"].get(spec.name)
                    if kept is None:
                        return ("reuse", f"{name}: {handle!r} holds no {spec.name!r}")
                    code, dims, axis = kept
                    if code != spec.code or len(dims) != spec.ndims or axis != spec.axis:
                        return ("reuse", f"{name}: {handle!r} holds {spec.name!r} as {P.DTYPE_NAMES[code]} of "
                                         f"{len(dims)} dimensions split along {axis}, not {spec.contract()}")
                    shapes[spec.name] = dims
        split = {shapes[a.name][a.axis - 1] for a in op.inputs if a.axis is not None and a.name in shapes}
        if self.ranks.world > 1 and len(split) > 1:
            return ("arguments", f"{name}: the inputs split over the ranks have different lengths {sorted(split)}")
        if self.ranks.world > 1 and split and min(split) < self.ranks.world:
            return ("arguments", f"{name}: a split length of {min(split)} over {self.ranks.world} ranks")
        if op.validate is not None:
            try:
                op.validate(metadata, shapes, self.ranks.world)
            except Refused as refusal:
                return ("refused", str(refusal))
        return None

    def _run(self, name, flags, request_id, metadata, arrays, stream, reader):
        rank0 = self.ranks.rank == 0
        if name == MEMORY:
            entries = [e for part in self.ranks.gather_objects(self.memory_entry()) for e in
                       (part if isinstance(part, list) else [part])]
            if rank0:
                numbers = {key: np.array([e[i] for e in entries], dtype="<i8")
                           for i, key in ((1, "local_rank"), (2, "peak"), (3, "current"), (4, "total"))}
                frame = P.Frame(P.RESPONSE, name, {"hosts": ",".join(e[0] for e in entries)},
                                [P.describe(k, v) for k, v in numbers.items()], request_id=request_id)
                P.write_frame(stream, frame, list(numbers.values()))
            return
        op = self.operations[name]
        reuse = bool(flags & P.REUSE_INPUTS)
        handle = metadata.get("inputs")
        specs = {a.name: a for a in op.inputs}
        inputs = {}
        for descriptor in arrays:                           # in the order of the payloads
            spec = specs[descriptor.name]
            whole = reader.payload(descriptor) if rank0 else None
            if spec.axis is None:
                inputs[spec.name] = whole
            else:
                inputs[spec.name] = self.ranks.scatter(whole, descriptor.dims, spec.axis - 1, descriptor.dtype)
            del whole
        split = next((d.dims[specs[d.name].axis - 1] for d in arrays if specs[d.name].axis is not None), None)
        if reuse:
            held = self.held[handle]
            for spec in op.inputs:
                if spec.reusable:
                    inputs[spec.name] = held["arrays"][spec.name]
            split = split if split is not None else held["split"]
        elif handle is not None and any(s.reusable for s in op.inputs):
            kept = {s.name: inputs[s.name] for s in op.inputs if s.reusable}
            # with each array, what a reuse must agree with: dtype, global shape and the axis its slabs were cut along
            self.held[handle] = {"arrays": kept, "split": split,
                                 "kept": {d.name: (d.code, d.dims, specs[d.name].axis) for d in arrays if d.name in kept}}
        outputs = op.run(metadata, inputs) or {}
        # an output split over the ranks is gathered (present on every rank or on none: the operation decides from the
        # request); one that is not comes from rank 0 alone, and the other ranks may leave it out
        present, gathered, missing = [], [], []
        for spec in op.outputs:
            value = outputs.get(spec.name)
            if spec.axis is None or self.ranks.world == 1:
                if not rank0:
                    continue
                if value is None:
                    spec.optional or missing.append(spec.name)
                    continue
                present.append(spec)
                gathered.append(np.asarray(value))
            elif value is None:
                spec.optional or missing.append(spec.name)
            else:
                local = np.asarray(value)
                shape = list(local.shape)
                shape[spec.axis - 1] = split
                present.append(spec)
                gathered.append(self.ranks.gather(local, tuple(shape), spec.axis - 1, P.DTYPES[spec.code]))
        if missing:
            raise RuntimeError(f"{name} returned no {missing}")
        if rank0:
            values = [np.asarray(v) for v in gathered]                  # converted a chunk at a time as they are sent
            frame = P.Frame(P.RESPONSE, name, arrays=[P.ArrayDescriptor(s.name, s.code, v.shape)
                                                      for s, v in zip(present, values)], request_id=request_id)
            P.write_frame(stream, frame, values)
        self.requests += 1
