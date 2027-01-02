# Worker protocol, version 1

The protocol between a client (a Julia program, usually its MPI root) and a worker (a Python program of one or more
processes) that runs operations the application registered by name. One TCP connection, from the client to the
worker's rank 0; one request at a time, answered before the next. The worker's other ranks never touch the socket.

This replaces the text protocol FFNOML's service used (audit B, §1): the frames describe themselves, so no side infers
a byte count from a text header; scalars travel in binary; a request that the worker refuses gets an error frame
instead of a closed connection; the operations and their arrays are announced at the handshake.

## Frames

Every message is one frame. All integers are little-endian; strings are UTF-8.

| Field | Size | Content |
|---|---|---|
| magic | 4 | `DBWK` |
| version | u16 | the protocol version of this frame (the one agreed at the handshake; a HELLO carries the client's highest) |
| kind | u8 | 1 HELLO, 2 READY, 3 REQUEST, 4 RESPONSE, 5 ERROR, 6 SHUTDOWN, 7 BYE |
| flags | u8 | REQUEST: bit 0 `REUSE_INPUTS`. ERROR: bit 0 `FATAL`. Other bits 0 |
| request id | u64 | set by the client, increasing; a RESPONSE or ERROR repeats it (0 for the handshake and shutdown) |
| name | u16 length + bytes | REQUEST: the operation; RESPONSE: the same; ERROR: an error class; otherwise empty |
| metadata count | u32 | then each entry: key (u16 length + bytes), type (u8), value |
| array count | u32 | then each array's descriptor: name (u16 length + bytes), dtype (u8), ndims (u8), dims (u64 each), byte length (u64) |
| payloads | | every array's payload, in the order of the descriptors |

The descriptors come before the payloads, so a reader knows the whole request (and can refuse it) before it reads the
data.

Metadata value types: 0 bool (u8), 1 int64, 2 float64, 3 string (u32 length + bytes). Keys are unique within a frame.

Array dtypes: 1 float32, 2 float64, 3 int32, 4 int64, 5 uint8. The payload is the array's elements in column-major
linear order (the first index fastest), little-endian, `prod(dims) × size` bytes; the byte length repeats that number
so a reader can check it before reading. An array of zero elements has no payload. Names are unique within a frame.

A frame's header and descriptors are small; a payload can be gigabytes, and each side moves it between the socket and
the array's own memory, in chunks when the element type is converted or the array is not already column-major, never
through a copy of the whole array.

## Handshake

1. The client connects and sends HELLO: metadata `token` (string, the secret the client gave the worker at launch),
   `min_version` and `max_version` (int64, the versions it speaks).
2. The worker checks the token and picks the highest version both speak. It answers READY in that version, with
   metadata `world` (int64, its number of ranks) and, for every registered operation `op`, the keys `op.<op>.inputs`
   and `op.<op>.outputs` (strings, below). A bad token or no common version: an ERROR frame (FATAL), then the worker
   closes the connection and exits.

An array list is comma-separated entries `name:dtype:ndims[:axis=a][:reusable][:optional]`: dtype as a name
(`float32`, …), `ndims` the number of dimensions, `axis` (1-based) the dimension along which a multi-rank worker splits
the array over its ranks (none: the array stays on rank 0), `reusable` an input the worker may keep for the next request
(below), `optional` an output the operation does not always return.

## Requests

A REQUEST names an operation and carries its metadata (the operation's scalar arguments, in binary) and its input
arrays. The worker checks every array against the operation's list (names, dtypes, numbers of dimensions, none missing
or extra) and calls the operation's own validation with the metadata and the shapes. On a multi-rank worker these
checks run on every rank, on the same broadcast description of the request, before any data moves, so a refusal is the
same everywhere: the worker answers ERROR (not FATAL), reads and discards the payloads it has not read, and waits for
the next request.

Then the inputs are split along their axes over the ranks, the operation runs on every rank with its slabs, and the
outputs are gathered along their axes to rank 0, which answers RESPONSE with them (an `optional` output the operation did
not return is absent). A failure once data has moved (in the operation, or a rank's death) is FATAL: rank 0 sends ERROR
with the FATAL flag and the request's id if it still can, and the worker exits at once, without waiting for its other
ranks (which may be waiting in a collective it will not join; the launcher ends them); the client reports the error and
treats the worker as closed. Only a coordinated end (below) waits for every rank.

**Reused inputs.** With the `REUSE_INPUTS` flag and metadata `inputs` (a string, the client's name for the set), the
request omits its `reusable` inputs: the worker passes the operation the arrays it kept under that name, the very same
objects, so an operation can tell by identity that two requests share their inputs. A request that carries its
reusable inputs with metadata `inputs` keeps them under that name, replacing what it held, together with each array's
dtype, global shape and the axis its slabs were cut along. Another operation may reuse them if it declares them alike
(same name, dtype, number of dimensions and axis). Reusing a name the worker does not hold, or arrays declared otherwise,
is refused (not FATAL).

## Shutdown

SHUTDOWN: the worker answers BYE, every rank leaves its loop, the ranks wait for each other, and the worker exits. A
connection closed by the client between requests ends the worker the same way, without BYE. A client that gets no BYE
in time stops the worker process itself (terminate, then kill).

## Timeouts

The client bounds the connection (a launch that never reports its port, a connection attempt, a worker that accepts the
connection but never answers HELLO), the shutdown (a worker that never answers BYE) and, optionally, each request: a
wait that outlasts its deadline closes the connection, which ends the worker. The worker's ranks wait between
requests without a limit (a client may work for hours between requests); a rank that dies takes the launcher's other
ranks with it (the launcher's business: `srun --kill-on-bad-exit`, torchrun).

## Port

The worker binds the port the client chose, or with port 0 a free one, which it writes to the client's port file (whole
or not at all: written to a temporary name and renamed); the client waits for the file. No port is reserved and
released first, so no other process can take it in between.
