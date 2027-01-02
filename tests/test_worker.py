"""The worker protocol's server on one process (numpy only), against a client written here from the specification: the
handshake (token, versions, the announced operations), round trips of every dtype in column-major order with binary
metadata, refusals that leave the worker serving (unknown operation, missing, extra or mistyped arrays, the operation's
own validation, reuse of inputs not held), reused inputs passed as the very same objects, optional outputs, the memory
request, shutdown, a connection closed between requests, and a fatal failure inside an operation."""
import hashlib
import socket
import struct
import threading
import unittest

import numpy as np

from distributed_bridge.worker import ArraySpec, Operation, Refused, Server
from distributed_bridge.worker import protocol as P

TOKEN = "secret"


class Client:
    """A minimal client of the protocol, for the tests."""

    def __init__(self, port, token=TOKEN, versions=(1, 1)):
        self.stream = socket.create_connection(("127.0.0.1", port), timeout=30)
        self.reader = P.Reader(self.stream)
        self.next_id = 0
        P.write_frame(self.stream, P.Frame(P.HELLO, metadata={"token": token, "min_version": versions[0],
                                                              "max_version": versions[1]}))
        self.ready = self.reader.head()

    def request(self, name, arrays=(), metadata=None, reuse=False):
        self.next_id += 1
        descriptors = [P.describe(k, v) for k, v in arrays]
        P.write_frame(self.stream, P.Frame(P.REQUEST, name, metadata, descriptors, P.REUSE_INPUTS if reuse else 0,
                                           self.next_id), [v for _, v in arrays])
        head = self.reader.head()
        values = {a.name: self.reader.payload(a) for a in head.arrays}
        return head, values

    def shutdown(self):
        P.write_frame(self.stream, P.Frame(P.SHUTDOWN))
        return self.reader.head()

    def close(self):
        self.stream.close()


class WorkerTest(unittest.TestCase):
    def start(self, operations):
        listener, port = Server.listen(0, "127.0.0.1")
        self.server = Server(TOKEN, operations, log=lambda message: None)
        self.outcome = {}

        def serve():
            try:
                self.server.serve(listener)
                self.outcome["ok"] = True
            except Exception as exception:          # the test checks it
                self.outcome["error"] = exception
            finally:
                listener.close()

        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        return port

    def finish(self):
        self.thread.join(timeout=30)
        self.assertFalse(self.thread.is_alive(), "the worker did not stop")

    def operations(self):
        seen = {}

        def scale(metadata, inputs):
            seen["x"] = inputs["x"]
            return {"y": inputs["x"] * metadata["factor"], "n": np.array([inputs["x"].size], dtype=np.int64)}

        def check(metadata, shapes, world):
            if metadata.get("factor", 0) < 0:
                raise Refused("factor must not be negative")

        def product(metadata, inputs):
            seen["a"] = inputs["a"]
            out = {"c": inputs["a"] * inputs["b"]}
            if metadata.get("both", True):
                out["d"] = inputs["a"] + inputs["b"]
            return out

        ops = {"scale": Operation([ArraySpec("x", "float64", 3, axis=2)],
                                  [ArraySpec("y", "float64", 3, axis=2), ArraySpec("n", "int64", 1)], scale, check),
               "product": Operation([ArraySpec("a", "float32", 2, axis=2, reusable=True),
                                     ArraySpec("b", "float32", 2, axis=2)],
                                    [ArraySpec("c", "float32", 2, axis=2), ArraySpec("d", "float32", 2, axis=2,
                                                                                    optional=True)], product),
               "fail": Operation([], [ArraySpec("z", "int32", 1)], lambda m, i: 1 / 0),
               # reuses product's kept "a": compatible (float32, 2 dimensions, axis 2) or not (int64, 1 dimension)
               "sum": Operation([ArraySpec("a", "float32", 2, axis=2, reusable=True)],
                                [ArraySpec("s", "float64", 1)], lambda m, i: {"s": np.array([i["a"].sum()])}),
               "other": Operation([ArraySpec("a", "int64", 1, reusable=True)], [ArraySpec("s", "int64", 1)],
                                  lambda m, i: {"s": i["a"]}),
               "moved": Operation([ArraySpec("a", "float32", 2, axis=1, reusable=True)], [ArraySpec("s", "float64", 1)],
                                  lambda m, i: {"s": np.array([0.0])})}
        return ops, seen

    def test_handshake_and_round_trips(self):
        ops, seen = self.operations()
        client = Client(self.start(ops))
        self.assertEqual(client.ready.kind, P.READY)
        self.assertEqual(client.ready.metadata["world"], 1)
        self.assertEqual(client.ready.metadata["op.scale.inputs"], "x:float64:3:axis=2")
        self.assertEqual(client.ready.metadata["op.product.outputs"], "c:float32:2:axis=2,d:float32:2:axis=2:optional")
        x = np.asfortranarray(np.arange(24, dtype=np.float64).reshape(2, 3, 4))
        head, values = client.request("scale", [("x", x)], {"factor": 2.5})
        self.assertEqual((head.kind, head.name, head.request_id), (P.RESPONSE, "scale", 1))
        np.testing.assert_array_equal(values["y"], 2.5 * x)
        self.assertEqual(values["y"].shape, (2, 3, 4))
        self.assertTrue(values["y"].flags.f_contiguous)
        self.assertEqual(values["n"].tolist(), [24])
        # a C-ordered array is sent in column-major order all the same
        c = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
        np.testing.assert_array_equal(client.request("scale", [("x", c)], {"factor": 1.0})[1]["y"], c)
        # every dtype crosses unchanged, and binary metadata keeps float32 values exact (no text formatting)
        for dtype in ("float32", "float64", "int32", "int64", "uint8"):
            value = np.arange(6, dtype=dtype).reshape(2, 3)
            frame = P.Frame(P.REQUEST, "x", {"f": float(np.float32(1e-7)), "i": -3, "b": True, "s": "é"},
                            [P.describe("v", value)])
            data = P.encode_head(frame)
            reader = P.Reader(_Bytes(data + value.tobytes(order="F")))
            head = reader.head()
            self.assertEqual(head.metadata, {"f": float(np.float32(1e-7)), "i": -3, "b": True, "s": "é"})
            np.testing.assert_array_equal(reader.payload(head.arrays[0]), value)
        self.assertEqual(client.shutdown().kind, P.BYE)
        client.close()
        self.finish()
        self.assertTrue(self.outcome.get("ok"))

    def test_refusals_keep_the_worker_serving(self):
        ops, seen = self.operations()
        client = Client(self.start(ops))
        x = np.ones((2, 3, 4))
        cases = [("missing", [("x", x)], {}, "unknown-operation"),
                 ("scale", [], {"factor": 1.0}, "arguments"),                                  # missing array
                 ("scale", [("x", x), ("extra", x)], {"factor": 1.0}, "arguments"),
                 ("scale", [("x", x.astype(np.float32))], {"factor": 1.0}, "arguments"),       # dtype
                 ("scale", [("x", np.ones((2, 3)))], {"factor": 1.0}, "arguments"),            # dimensions
                 ("scale", [("x", x)], {"factor": -1.0}, "refused"),                           # its validation
                 ("product", [("b", np.ones((2, 2), np.float32))], {"inputs": "h"}, "reuse")]  # nothing kept
        for name, arrays, metadata, kind in cases:
            with self.subTest(case=kind, name=name):
                head, _ = client.request(name, arrays, metadata, reuse=name == "product")
                self.assertEqual((head.kind, head.name, head.flags), (P.ERROR, kind, 0))
                self.assertIn("message", head.metadata)
        # the payloads of the refused requests were read and dropped: the stream is still in step
        self.assertEqual(client.request("scale", [("x", x)], {"factor": 3.0})[1]["y"].sum(), 72.0)
        client.close()                                  # closed between requests: the worker ends without BYE
        self.finish()
        self.assertTrue(self.outcome.get("ok"))

    def test_reused_inputs_are_the_same_objects(self):
        ops, seen = self.operations()
        client = Client(self.start(ops))
        a = np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3))
        b = np.full((2, 3), 2, dtype=np.float32)
        _, values = client.request("product", [("a", a), ("b", b)], {"inputs": "h"})
        kept = seen["a"]
        np.testing.assert_array_equal(values["c"], a * b)
        head, values = client.request("product", [("b", 3 * b)], {"inputs": "h", "both": False}, reuse=True)
        self.assertIs(seen["a"], kept)                  # the operation sees the object it saw before
        np.testing.assert_array_equal(values["c"], 3 * a * b)
        self.assertNotIn("d", values)                   # an optional output not returned
        self.assertEqual([x.name for x in head.arrays], ["c"])
        # another operation may reuse them when it declares them alike (dtype, dimensions, split axis); otherwise the
        # reuse is refused and the worker keeps serving
        self.assertEqual(client.request("sum", [], {"inputs": "h"}, reuse=True)[1]["s"].tolist(), [float(a.sum())])
        for name, needle in (("other", "int64"), ("moved", "axis=1")):
            with self.subTest(operation=name):
                head, _ = client.request(name, [], {"inputs": "h"}, reuse=True)
                self.assertEqual((head.kind, head.name, head.flags), (P.ERROR, "reuse", 0))
                self.assertIn(needle, head.metadata["message"])
        # sending the inputs again replaces what is kept
        client.request("product", [("a", a + 1), ("b", b)], {"inputs": "h"})
        self.assertIsNot(seen["a"], kept)
        client.close()
        self.finish()

    def test_memory(self):
        client = Client(self.start({}))
        head, values = client.request("bridge.memory")
        self.assertEqual(head.kind, P.RESPONSE)
        self.assertEqual(len(head.metadata["hosts"].split(",")), 1)
        self.assertEqual(sorted(values), ["current", "local_rank", "peak", "total"])
        self.assertTrue(values["total"][0] > 0)
        client.close()
        self.finish()

    def test_handshake_refusals(self):
        for token, versions, needle in ((TOKEN + "x", (1, 1), "token"), (TOKEN, (2, 3), "no common protocol version")):
            with self.subTest(needle=needle):
                client = Client(self.start({}), token=token, versions=versions)
                self.assertEqual((client.ready.kind, client.ready.flags & P.FATAL), (P.ERROR, P.FATAL))
                self.assertIn(needle, client.ready.metadata["message"])
                self.assertIsNone(client.reader.head())     # one error frame, then the connection closes
                client.close()
                self.finish()
                self.assertIsInstance(self.outcome.get("error"), P.ProtocolError)

    def test_a_failing_operation_is_fatal(self):
        ops, _ = self.operations()
        client = Client(self.start(ops))
        client.request("scale", [("x", np.ones((1, 1, 1)))], {"factor": 1.0})
        head, _ = client.request("fail")
        self.assertEqual((head.kind, head.flags & P.FATAL, head.name), (P.ERROR, P.FATAL, "ZeroDivisionError"))
        self.assertEqual(head.request_id, 2)          # the request that failed
        client.close()
        self.finish()
        self.assertIsInstance(self.outcome.get("error"), ZeroDivisionError)

    def test_outputs_are_sent_in_bounded_memory(self):
        """A C-ordered output, or one of another dtype, is reordered and converted a chunk at a time, not copied whole."""
        import tracemalloc
        value = np.arange(6 * 10**6, dtype=np.float64).reshape(3000, 2000)         # 48 MB, C order
        for dtype in ("float64", "float32"):
            with self.subTest(dtype=dtype):
                sink = _Sink()
                frame = P.Frame(P.RESPONSE, "x", arrays=[P.ArrayDescriptor("v", P.CODES[dtype], value.shape)])
                tracemalloc.start()
                P.write_frame(sink, frame, [value])
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                self.assertLess(peak, 40 * 2**20)       # chunks of 2^21 elements, never the whole array
                expected = hashlib.sha256(P.encode_head(frame) + value.astype(dtype).tobytes(order="F"))
                self.assertEqual(sink.digest.hexdigest(), expected.hexdigest())

    def test_operation_contracts(self):
        with self.assertRaises(ValueError):
            ArraySpec("x", "complex64", 1)
        with self.assertRaises(ValueError):
            ArraySpec("x", "float32", 2, axis=3)
        with self.assertRaises(ValueError):
            ArraySpec("a,b", "float32", 1)
        with self.assertRaises(ValueError):
            Operation([ArraySpec("x", "float32", 1, optional=True)], [], None)
        with self.assertRaises(ValueError):
            Server(TOKEN, {"bridge.memory": Operation([], [], None)})
        with self.assertRaises(ValueError):                     # a split output with no split input to size it
            Operation([ArraySpec("x", "float32", 1)], [ArraySpec("y", "float32", 1, axis=1)], None)
        with self.assertRaises(P.ProtocolError):
            P.Reader(_Bytes(b"XXXX" + bytes(12))).head()
        # a byte length that disagrees with the dimensions is refused before any payload is read
        frame = P.encode_head(P.Frame(P.REQUEST, "x", arrays=[P.ArrayDescriptor("v", 1, (2, 2))]))
        with self.assertRaises(P.ProtocolError):
            P.Reader(_Bytes(frame[:-8] + struct.pack("<Q", 15))).head()


class _Sink:
    """A stream that keeps only a hash of what is sent (so that it holds no copy of it)."""

    def __init__(self):
        self.digest = hashlib.sha256()

    def sendall(self, data):
        self.digest.update(data)


class _Bytes:
    """A stream over bytes, with recv_into."""

    def __init__(self, data):
        self.data, self.offset = data, 0

    def recv_into(self, view):
        n = min(len(view), len(self.data) - self.offset)
        view[:n] = self.data[self.offset:self.offset + n]
        self.offset += n
        return n


if __name__ == "__main__":
    unittest.main()
