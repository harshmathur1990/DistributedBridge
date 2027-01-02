"""The frames of the worker protocol (docs/design/worker-protocol.md): encoding, decoding and the streaming of payloads
between a socket and the arrays' own memory. numpy only."""

import struct

import numpy as np

MAGIC = b"DBWK"
VERSION = 1
MIN_VERSION = 1

HELLO, READY, REQUEST, RESPONSE, ERROR, SHUTDOWN, BYE = range(1, 8)
KINDS = {HELLO: "HELLO", READY: "READY", REQUEST: "REQUEST", RESPONSE: "RESPONSE", ERROR: "ERROR",
         SHUTDOWN: "SHUTDOWN", BYE: "BYE"}
REUSE_INPUTS = 1        # REQUEST flag
FATAL = 1               # ERROR flag

# dtype codes and their little-endian numpy types
DTYPES = {1: np.dtype("<f4"), 2: np.dtype("<f8"), 3: np.dtype("<i4"), 4: np.dtype("<i8"), 5: np.dtype("u1")}
DTYPE_NAMES = {1: "float32", 2: "float64", 3: "int32", 4: "int64", 5: "uint8"}
CODES = {name: code for code, name in DTYPE_NAMES.items()}

_HEADER = struct.Struct("<4sHBBQ")
_BOOL, _INT, _FLOAT, _STRING = range(4)


class ProtocolError(Exception):
    """A frame that breaks the protocol, or a connection closed in the middle of one."""


class ArrayDescriptor:
    """An array of a frame: its name, dtype code and dimensions (column-major)."""

    __slots__ = ("name", "code", "dims")

    def __init__(self, name, code, dims):
        self.name, self.code, self.dims = name, int(code), tuple(int(d) for d in dims)

    @property
    def dtype(self):
        return DTYPES[self.code]

    @property
    def nbytes(self):
        return int(np.prod(self.dims, dtype=np.int64)) * self.dtype.itemsize

    def __repr__(self):
        return f"{self.name}:{DTYPE_NAMES[self.code]}{list(self.dims)}"


class Frame:
    """A frame without its payloads: kind, version, flags, request id, name, metadata (dict) and array descriptors.
    The payloads follow on the stream, in the order of `arrays`."""

    __slots__ = ("kind", "version", "flags", "request_id", "name", "metadata", "arrays")

    def __init__(self, kind, name="", metadata=None, arrays=(), flags=0, request_id=0, version=VERSION):
        self.kind, self.name, self.flags, self.request_id, self.version = kind, name, flags, request_id, version
        self.metadata = dict(metadata or {})
        self.arrays = list(arrays)


def _pack_string(value, width="<H"):
    data = value.encode("utf-8")
    return struct.pack(width, len(data)) + data


def _pack_metadata(metadata):
    parts = [struct.pack("<I", len(metadata))]
    for key, value in metadata.items():
        parts.append(_pack_string(key))
        if isinstance(value, (bool, np.bool_)):
            parts.append(struct.pack("<BB", _BOOL, bool(value)))
        elif isinstance(value, (int, np.integer)):
            parts.append(struct.pack("<Bq", _INT, int(value)))
        elif isinstance(value, (float, np.floating)):
            parts.append(struct.pack("<Bd", _FLOAT, float(value)))
        elif isinstance(value, str):
            parts.append(struct.pack("<B", _STRING) + _pack_string(value, "<I"))
        else:
            raise TypeError(f"metadata {key!r}: a {type(value).__name__} is not a bool, integer, float or string")
    return b"".join(parts)


def encode_head(frame):
    """The bytes of a frame up to its payloads."""
    parts = [_HEADER.pack(MAGIC, frame.version, frame.kind, frame.flags, frame.request_id), _pack_string(frame.name),
             _pack_metadata(frame.metadata), struct.pack("<I", len(frame.arrays))]
    for a in frame.arrays:
        parts.append(_pack_string(a.name) + struct.pack("<BB", a.code, len(a.dims)))
        parts.append(struct.pack(f"<{len(a.dims)}Q", *a.dims) + struct.pack("<Q", a.nbytes))
    return b"".join(parts)


class Reader:
    """Reads frames from a socket (anything with recv_into)."""

    def __init__(self, stream):
        self.stream = stream

    def exact(self, n):
        buffer = bytearray(n)
        self.into(memoryview(buffer))
        return bytes(buffer)

    def into(self, view):
        offset = 0
        while offset < view.nbytes:
            received = self.stream.recv_into(view[offset:])
            if received == 0:
                raise ProtocolError("the connection closed in the middle of a frame")
            offset += received

    def _string(self, width=2):
        (n,) = struct.unpack("<H" if width == 2 else "<I", self.exact(width))
        return self.exact(n).decode("utf-8")

    def head(self):
        """The next frame up to its payloads, or None when the connection closed between frames."""
        first = bytearray(_HEADER.size)
        view = memoryview(first)
        received = self.stream.recv_into(view)
        if received == 0:
            return None
        if received < len(first):
            self.into(view[received:])
        magic, version, kind, flags, request_id = _HEADER.unpack(first)
        if magic != MAGIC:
            raise ProtocolError(f"not a worker-protocol frame (magic {magic!r})")
        if kind not in KINDS:
            raise ProtocolError(f"unknown frame kind {kind}")
        name = self._string()
        (count,) = struct.unpack("<I", self.exact(4))
        metadata = {}
        for _ in range(count):
            key = self._string()
            (kind_of,) = struct.unpack("<B", self.exact(1))
            if kind_of == _BOOL:
                value = bool(self.exact(1)[0])
            elif kind_of == _INT:
                (value,) = struct.unpack("<q", self.exact(8))
            elif kind_of == _FLOAT:
                (value,) = struct.unpack("<d", self.exact(8))
            elif kind_of == _STRING:
                value = self._string(4)
            else:
                raise ProtocolError(f"metadata {key!r}: unknown value type {kind_of}")
            if key in metadata:
                raise ProtocolError(f"metadata key {key!r} repeated")
            metadata[key] = value
        (count,) = struct.unpack("<I", self.exact(4))
        arrays = []
        for _ in range(count):
            array_name = self._string()
            code, ndims = struct.unpack("<BB", self.exact(2))
            if code not in DTYPES:
                raise ProtocolError(f"array {array_name!r}: unknown dtype code {code}")
            dims = struct.unpack(f"<{ndims}Q", self.exact(8 * ndims)) if ndims else ()
            (nbytes,) = struct.unpack("<Q", self.exact(8))
            descriptor = ArrayDescriptor(array_name, code, dims)
            if nbytes != descriptor.nbytes:
                raise ProtocolError(f"array {array_name!r}: {nbytes} bytes for {descriptor}")
            if any(a.name == array_name for a in arrays):
                raise ProtocolError(f"array {array_name!r} repeated")
            arrays.append(descriptor)
        return Frame(kind, name, metadata, arrays, flags, request_id, version)

    def payload(self, descriptor):
        """The next payload as a new array of the descriptor (column-major), read into its own memory."""
        value = np.empty(int(np.prod(descriptor.dims, dtype=np.int64)), dtype=descriptor.dtype)
        self.into(memoryview(value).cast("B"))
        return value.reshape(descriptor.dims, order="F")

    def skip(self, descriptor):
        """Reads and drops the next payload, a chunk at a time."""
        remaining = descriptor.nbytes
        chunk = bytearray(min(remaining, 1 << 24))
        view = memoryview(chunk)
        while remaining:
            n = min(remaining, len(chunk))
            self.into(view[:n])
            remaining -= n


CHUNK_ELEMENTS = 1 << 21          # a converted or reordered payload moves this many elements at a time


def write_frame(stream, frame, payloads=()):
    """Sends a frame and its payloads (arrays matching its descriptors, in order). An array already of the descriptor's
    dtype and column-major is sent from its own memory; any other (another dtype, C order, a strided view) is converted
    and reordered a chunk at a time, so nothing the size of the array is allocated."""
    stream.sendall(encode_head(frame))
    for descriptor, value in zip(frame.arrays, payloads):
        array = np.asarray(value)
        if array.shape != descriptor.dims:
            raise ValueError(f"array {descriptor.name!r} of shape {array.shape} for {descriptor}")
        if array.size == 0:
            continue
        if array.dtype == descriptor.dtype and array.flags.f_contiguous:
            stream.sendall(memoryview(array.reshape(-1, order="F")).cast("B"))
            continue
        chunks = np.nditer(array, flags=["external_loop", "buffered"], op_flags=[["readonly"]], order="F",
                           op_dtypes=[descriptor.dtype], casting="unsafe", buffersize=CHUNK_ELEMENTS)
        for chunk in chunks:
            stream.sendall(memoryview(np.ascontiguousarray(chunk)).cast("B"))


def describe(name, value):
    """The descriptor of a numpy array sent under `name`."""
    array = np.asarray(value)
    key = array.dtype.newbyteorder("<").name if array.dtype.byteorder not in "=<|" else array.dtype.name
    if key not in CODES:
        raise TypeError(f"array {name!r}: dtype {array.dtype} is not one of {', '.join(CODES)}")
    return ArrayDescriptor(name, CODES[key], array.shape)


def error_frame(request_id, kind, message, fatal=False):
    return Frame(ERROR, kind, {"message": message}, flags=FATAL if fatal else 0, request_id=request_id)
