"""Slab scatter and gather (distributed_bridge.torch.slabs).

On CPU ranks over gloo: every rank receives exactly its slab of a Fortran-ordered array held by rank 0, and rank 0
reassembles the slabs into the same array in Fortran order; sizes that do not divide evenly over the ranks; empty slabs;
rank 0's slab unchanged when rank 0 overwrites its array after the scatter, also for the inputs whose slab is already a
contiguous view (a 1-D array, a C-ordered array cut along its first axis). A failed start leaves the batch setting as it
was.
The point-to-point schedule, recorded from the real dist.batch_isend_irecv calls: rank 0 posts its transfers to all
peers in one batch (one batch per peer hung an 8-node NCCL job), or in batches of k peers over gloo when asked; the
batch setting is checked before any communication; one rank posts none. With three or more GPUs, the same over NCCL
with several peers: sequences of transfers repeated, empty slabs between them, every slab exact, no device memory left
after a transfer, and each
rank's peak device memory during a transfer at most its slabs (rank 0: the other ranks' slabs, at once). Over NCCL every
rank's first operation is the warm-up all-reduce of start_process_group.

GPU tests are skipped without enough GPUs, unless DISTRIBUTED_BRIDGE_REQUIRE_GPUS asks for at least that many, in which
case they fail. Every run of workers has a hard timeout (tests/harness.py).
"""
import contextlib
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from harness import spawn

try:
    import torch
except ImportError:  # the core package does not need PyTorch, but run_regression.sh requires it
    if os.environ.get("DISTRIBUTED_BRIDGE_REQUIRE_TORCH") == "1":
        raise
    torch = None

# (global shape, slab axis): arrays of 4 and 3 dimensions cut along an inner and an outer axis; 7 is uneven over 2-4;
# a 1-D array, whose slabs are contiguous views of it
CASES = (((6, 5, 7, 4), 2), ((5, 7, 4), 1), ((5, 7, 4, 6), 1), ((3, 2, 5), 1), ((13,), 0))
# an axis of 2: over 3 or 4 ranks some own empty slabs
EMPTY = (("scatter", ((3, 2, 5), 1)), ("gather", ((3, 2, 5), 1)))
# a sequence of transfers as an iterative application repeats it: three arrays out, one or two back; 11 is uneven
A, B, C = ((6, 9, 11, 5), 2), ((9, 11, 5), 1), ((9, 11, 5, 6), 1)
SEQUENCES = ((("scatter", A), ("scatter", B), ("gather", C)),
             (("scatter", A), ("scatter", B), ("scatter", A), ("gather", C)),
             (("scatter", A), ("scatter", B), ("scatter", C), ("gather", A), ("gather", B)))
TIMEOUT = 120          # seconds for one run of the workers; their process group times out after half of it


def _gpus():
    return torch.cuda.device_count() if torch is not None and torch.cuda.is_available() else 0


def needs_gpus(count):
    """Skips a test on fewer than `count` GPUs, or fails it if DISTRIBUTED_BRIDGE_REQUIRE_GPUS is at least `count`."""
    required = int(os.environ.get("DISTRIBUTED_BRIDGE_REQUIRE_GPUS", "0") or 0)

    def decorate(test):
        if _gpus() >= count:
            return test
        if required >= count:
            def fail(self):
                self.fail(f"needs {count} GPUs, {_gpus()} visible, and DISTRIBUTED_BRIDGE_REQUIRE_GPUS={required}")
            return fail
        return unittest.skip(f"needs {count} GPUs, {_gpus()} visible")(test)
    return decorate


def _slab_elements(shape, axis, rank, world):
    from distributed_bridge.partition import partition_range
    a, b = partition_range(shape[axis], rank, world)
    return int(np.prod(shape)) // shape[axis] * (b - a)


def _allocated_bytes(elements, device):
    """What the CUDA caching allocator counts for one float32 tensor of `elements`, whatever its rounding."""
    before = torch.cuda.memory_allocated(device)
    probe = torch.empty(elements, dtype=torch.float32, device=device)
    size = torch.cuda.memory_allocated(device) - before
    del probe
    return size


# collectives the slab functions must never call (any of them would change who takes part and when)
OTHER_COLLECTIVES = ("barrier", "broadcast", "broadcast_object_list", "all_gather", "all_gather_object",
                     "all_gather_into_tensor", "reduce", "reduce_scatter", "reduce_scatter_tensor", "all_to_all",
                     "all_to_all_single", "gather", "scatter", "send", "recv")


class _Request:
    """A request of batch_isend_irecv whose wait is recorded with its position in the batch."""

    def __init__(self, request, events, index):
        self._request, self._events, self._index = request, events, index

    def wait(self, *args, **kwargs):
        self._events.append(f"wait {self._index}")
        return self._request.wait(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._request, name)


def _worker(rank, world, init_file, output, backend, batch, plan, dtype="float32"):
    """Runs the transfers of `plan` ((kind, (shape, axis)), ...) and writes this rank's failures and, per transfer, its
    dist.batch_isend_irecv calls, each as [(op, peer, elements), ...]; its events in order ("batch N" for a batch
    returning N requests, "wait K" for its K-th request waited on, the name of any other collective); and, per copy of a tensor to
    the host, how many of the receive buffers of the transfer were still alive. Rank 0 overwrites its array after each
    scatter and checks that its slab is unchanged."""
    import weakref
    import torch.distributed as dist
    from distributed_bridge.partition import partition_range
    from distributed_bridge.torch import gather_slabs, scatter_slabs, start_process_group

    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    calls, events, received, alive = [], [], [], []
    batch_isend_irecv, all_reduce, to_host = dist.batch_isend_irecv, dist.all_reduce, torch.Tensor.cpu

    def recording(operations):      # the real transfers, recorded
        calls.append([(op.op.__name__, op.peer, op.tensor.numel()) for op in operations])
        received.extend(weakref.ref(op.tensor) for op in operations if op.op is dist.irecv)
        requests = batch_isend_irecv(operations)
        events.append(f"batch {len(requests)}")
        return [_Request(request, events, index) for index, request in enumerate(requests)]

    def recording_all_reduce(tensor, *args, **kwargs):
        events.append(f"all_reduce {tensor.numel()} {tensor.device.type}")
        return all_reduce(tensor, *args, **kwargs)

    def recording_to_host(tensor, *args, **kwargs):
        alive.append(sum(reference() is not None for reference in received))
        return to_host(tensor, *args, **kwargs)

    def other(name):
        original = getattr(dist, name)

        def call(*args, **kwargs):
            events.append(name)
            return original(*args, **kwargs)
        return call

    failures, transfers, startup = [], [], []
    try:
        with contextlib.ExitStack() as patches:
            patches.enter_context(mock.patch.object(dist, "batch_isend_irecv", recording))
            patches.enter_context(mock.patch.object(dist, "all_reduce", recording_all_reduce))
            patches.enter_context(mock.patch.object(torch.Tensor, "cpu", recording_to_host))
            for name in OTHER_COLLECTIVES:
                if hasattr(dist, name):
                    patches.enter_context(mock.patch.object(dist, name, other(name)))
            start_process_group(device, batch, init_method=f"file://{init_file}", rank=rank, world_size=world,
                                timeout=timedelta(seconds=TIMEOUT // 2))
            startup = events[:]
            for step, (kind, (shape, axis)) in enumerate(plan):
                reversed_views = dtype == "reversed"        # float32 arrays handed over as reversed views
                element = "float32" if dtype in ("reversed", "packed", "c_order") else dtype
                value = np.asfortranarray(np.random.default_rng(step).standard_normal(shape) * 100).astype(element)
                a, b = partition_range(shape[axis], rank, world)
                expected = np.take(value, np.arange(a, b), axis=axis)
                given_value = value[::-1, ::-1].copy()[::-1, ::-1] if reversed_views else value
                given_slab = expected[::-1].copy()[::-1] if reversed_views else expected
                if dtype == "packed":       # float32 fields of packed records: strides that are not whole elements
                    element = "float32"
                    value = value.astype(element) if value.dtype != element else value
                    expected = np.take(value, np.arange(a, b), axis=axis)
                    def packed(array):
                        records = np.zeros(array.shape, dtype=np.dtype([("flag", "u1"), ("x", "<f4")], align=False))
                        records["x"] = array
                        return records["x"]
                    given_value, given_slab = packed(value), packed(expected)
                if dtype == "c_order":      # C-ordered arrays: cut along the first axis, a slab is a contiguous view
                    given_value, given_slab = np.ascontiguousarray(value), np.ascontiguousarray(expected)
                first, first_event = len(calls), len(events)
                received.clear()
                alive.clear()
                if device.type == "cuda":
                    # the peak during the transfer: rank 0 the other ranks' slabs at once, the others their own
                    slabs = range(1, world) if rank == 0 else (rank,)
                    bound = sum(_allocated_bytes(_slab_elements(shape, axis, r, world), device) for r in slabs)
                    torch.cuda.reset_peak_memory_stats(device)
                if kind == "scatter":
                    local = scatter_slabs(given_value if rank == 0 else None, shape, axis, device, dtype=element)
                    if not (local.device.type == "cpu" and local.is_contiguous() and local.numpy().dtype == element
                            and np.array_equal(local.numpy(), expected)):
                        failures.append(f"step {step} scatter {shape}: rank {rank}'s slab differs")
                    if rank == 0:       # the array reused after the scatter: rank 0's slab is not a view of it
                        given_value[...] = 0
                        if not np.array_equal(local.numpy(), expected):
                            failures.append(f"step {step} scatter {shape}: rank 0's slab changed with its array")
                else:
                    gathered = gather_slabs(given_slab, shape, axis, device, dtype=element)
                    if rank == 0 and not (gathered.flags.f_contiguous and gathered.shape == shape
                                          and gathered.dtype == element and np.array_equal(gathered, value)):
                        failures.append(f"step {step} gather {shape}: the gathered array differs")
                    if rank != 0 and gathered is not None:
                        failures.append(f"step {step} gather {shape}: rank {rank} got an array")
                transfers.append({"kind": kind, "shape": list(shape), "axis": axis, "calls": calls[first:],
                                  "events": events[first_event:], "alive": alive[:]})
                if device.type == "cuda":
                    if torch.cuda.memory_allocated(device) != 0:
                        failures.append(f"step {step} rank {rank}: {torch.cuda.memory_allocated(device)} bytes left "
                                        "on the GPU")
                    peak = torch.cuda.max_memory_allocated(device)
                    transfers[-1].update(peak_bytes=peak, slab_bytes=bound)
                    if peak > bound:
                        failures.append(f"step {step} {kind} {shape} rank {rank}: peak device memory {peak} bytes, "
                                        f"more than the {bound} of its slabs")
    except Exception as error:      # noqa: BLE001 -- reported by the test, with the schedule so far
        failures.append(f"rank {rank}: {type(error).__name__}: {error}")
    finally:
        Path(output, f"rank{rank}.json").write_text(json.dumps({"failures": failures, "transfers": transfers,
                                                                "startup": startup}))
        if dist.is_initialized():
            dist.destroy_process_group()


def _round_trip_plan():
    return tuple(step for case in CASES for step in (("scatter", case), ("gather", case)))


def _sequence_plan(repeats):
    return tuple(step for _ in range(repeats) for sequence in SEQUENCES for step in sequence)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class SlabTest(unittest.TestCase):
    def _run(self, world, backend="gloo", batch=0, plan=None, dtype="float32"):
        """Every rank's failures, and every rank's transfers with their P2P batches."""
        plan = plan or _round_trip_plan()
        with tempfile.TemporaryDirectory() as output:
            spawn(_worker, (output, backend, batch, plan, dtype), world, timeout=TIMEOUT)
            data = [json.loads(Path(output, f"rank{r}.json").read_text()) for r in range(world)]
        failures = [f for d in data for f in d["failures"]]
        transfers = [d["transfers"] for d in data]
        if not failures:
            self.assertEqual([len(t) for t in transfers], [len(plan)] * world)
            # over NCCL every rank's first operation is the warm-up (one element on its GPU), before any P2P, and
            # nothing else
            self.assertEqual([d["startup"] for d in data], [["all_reduce 1 cuda"] if backend == "nccl" else []] * world)
        return failures, transfers

    def assertSchedule(self, transfers, world, groups):
        """Per transfer, rank 0 posts one batch per group of peers, each with the slabs of every peer in the group in the
        transfer's direction; every other rank one batch with its own slab to or from rank 0. Every request of a batch
        is waited on before the next batch or the end of the transfer, and no other collective is called. In a gather,
        rank 0 releases each receive buffer once it is on the host: at its i-th copy of a group of k, k - i are alive."""
        for rank in range(world):
            for transfer in transfers[rank]:
                events = transfer["events"]
                i = 0
                while i < len(events):
                    self.assertTrue(events[i].startswith("batch "), f"rank {rank}: {events} in the {transfer['kind']}")
                    n = int(events[i].split()[1])
                    waits = events[i + 1:i + 1 + n]
                    # every request of the batch waited on exactly once before anything else
                    self.assertEqual(sorted(waits), sorted(f"wait {k}" for k in range(n)), f"rank {rank}: {events}")
                    i += 1 + n
                self.assertEqual(sum(e.startswith("batch ") for e in events), len(transfer["calls"]))
        for transfer in transfers[0]:
            if transfer["kind"] == "gather":
                self.assertEqual(transfer["alive"], [n for group in groups for n in range(len(group), 0, -1)],
                                 f"rank 0's live receive buffers at each copy in the gather of {transfer['shape']}")
        for transfer in transfers[0]:
            shape, axis = transfer["shape"], transfer["axis"]
            op = "isend" if transfer["kind"] == "scatter" else "irecv"
            expected = [[[op, peer, _slab_elements(shape, axis, peer, world)] for peer in group] for group in groups]
            self.assertEqual(transfer["calls"], expected, f"rank 0's batches in the {transfer['kind']} of {shape}")
        for rank in range(1, world):
            for transfer in transfers[rank]:
                shape, axis = transfer["shape"], transfer["axis"]
                op = "irecv" if transfer["kind"] == "scatter" else "isend"
                expected = [[[op, 0, _slab_elements(shape, axis, rank, world)]]]
                self.assertEqual(transfer["calls"], expected, f"rank {rank}'s batches in the {transfer['kind']} of {shape}")

    def test_one_rank_posts_no_transfers(self):
        failures, transfers = self._run(1, plan=_sequence_plan(1))
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 1, [])

    def test_two_ranks_round_trip(self):
        failures, transfers = self._run(2)
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 2, [[1]])

    def test_three_ranks_round_trip(self):
        failures, transfers = self._run(3)
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 3, [[1, 2]])

    def test_four_ranks_post_every_peer_in_one_batch(self):
        """The schedule that must not regress: per scatter one batch of rank 0 with its three sends, per gather one with
        its three receives, over repeated sequences of transfers."""
        failures, transfers = self._run(4, plan=_sequence_plan(2))
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 4, [[1, 2, 3]])

    def test_four_ranks_in_batches_of_two(self):
        failures, transfers = self._run(4, batch=2)
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 4, [[1, 2], [3]])

    def test_more_ranks_than_slab_elements(self):
        """An axis of 2 over 4 ranks: two ranks own empty slabs and still take part in every transfer."""
        failures, transfers = self._run(4, plan=EMPTY)
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 4, [[1, 2, 3]])

    def test_other_element_types(self):
        """float64 and int32 arrays keep their type and values on every rank (send and receive buffers agree)."""
        for dtype in ("float64", "int32"):
            with self.subTest(dtype=dtype):
                failures, transfers = self._run(3, dtype=dtype)
                self.assertEqual(failures, [])
                self.assertSchedule(transfers, 3, [[1, 2]])

    def test_reversed_and_wrongly_shaped_inputs(self):
        """Arrays with negative strides (reversed views) or strides that are not whole elements (fields of packed
        records) are accepted on every rank; a slab of the wrong shape raises on its rank before any communication."""
        for layout in ("reversed", "packed"):     # negative strides; strides that are not whole elements
            with self.subTest(layout=layout):
                failures, _ = self._run(3, plan=(("scatter", ((5, 7, 4), 1)), ("gather", ((5, 7, 4), 1))),
                                        dtype=layout)
                self.assertEqual(failures, [])
        with self.subTest(layout="c_order"):    # C-ordered: rank 0's slab cut along the first axis is a contiguous view
            failures, _ = self._run(3, plan=(("scatter", ((8, 3), 0)), ("gather", ((8, 3), 0))), dtype="c_order")
            self.assertEqual(failures, [])
        from distributed_bridge.torch import gather_slabs
        import torch.distributed as dist
        with mock.patch.object(dist, "get_rank", return_value=0), mock.patch.object(dist, "get_world_size",
                                                                                    return_value=2), \
                mock.patch.object(dist, "batch_isend_irecv") as transfer, self.assertRaises(ValueError):
            gather_slabs(np.zeros((5, 3, 4), dtype=np.float32), (5, 7, 4), 1, torch.device("cpu"))
        transfer.assert_not_called()

    def test_none_is_not_an_element_type(self):
        from distributed_bridge.torch import gather_slabs, scatter_slabs
        for function in (scatter_slabs, gather_slabs):
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(np.zeros((2, 3), dtype=np.float32), (2, 3), 1, torch.device("cpu"), dtype=None)

    def test_p2p_batch_setting_is_checked(self):
        from distributed_bridge.torch import check_p2p_batch
        for size, backend in ((0, "nccl"), (0, "gloo"), (2, "gloo"), (3, "gloo")):
            self.assertEqual(check_p2p_batch(size, backend), size)
        for size, backend in ((-1, "gloo"), ("2", "gloo"), (1.5, "gloo"), (True, "gloo"), (1, "nccl"), (2, "nccl")):
            with self.subTest(size=size, backend=backend), self.assertRaises(ValueError):
                check_p2p_batch(size, backend)

    def test_a_bad_setting_stops_before_any_communication(self):
        """start_process_group rejects a bounded batch over NCCL before it creates the process group."""
        import torch.distributed as dist
        from distributed_bridge.torch import start_process_group
        with mock.patch.object(dist, "init_process_group") as init, self.assertRaises(ValueError):
            start_process_group(torch.device("cuda", 0), 2)
        init.assert_not_called()

    def test_a_failed_start_keeps_the_batch_setting(self):
        """A process group that fails to start (gloo or NCCL, or the NCCL warm-up) leaves the P2P batch setting as it
        was: a later transfer over a group still up keeps its schedule. A failed warm-up destroys the group it was the
        first operation of, raising the warm-up's error, so that nothing of it remains (a later start in the same
        process, as the mocks model it, succeeds; jobs are told to restart instead); if destroying it fails too,
        that error is raised, with the warm-up's as its context."""
        import torch.distributed as dist
        from distributed_bridge.torch import slabs
        failed = RuntimeError("no process group")
        groups = []         # the default group as the mocks model it: [] or ["up"]

        def init(*args, **kwargs):
            if groups:
                raise RuntimeError("the default process group is already initialised")
            groups.append("up")

        def warm_up_fails(*args, **kwargs):
            raise failed

        with mock.patch.object(slabs, "_P2P_BATCH", 0):
            with mock.patch.object(dist, "init_process_group", side_effect=failed), self.assertRaises(RuntimeError):
                slabs.start_process_group(torch.device("cpu"), 1)
            self.assertEqual(slabs.p2p_groups([1, 2, 3]), [[1, 2, 3]])
            with mock.patch.object(dist, "init_process_group"):
                self.assertEqual(slabs.start_process_group(torch.device("cpu"), 2), 2)
            for init_error, warm_up in ((failed, None), (None, warm_up_fails), (None, None)):
                with mock.patch.object(torch.cuda, "set_device"), \
                        mock.patch.object(dist, "init_process_group", side_effect=init_error or init), \
                        mock.patch.object(dist, "destroy_process_group", side_effect=groups.clear) as destroy, \
                        mock.patch.object(torch, "zeros", return_value=torch.empty(1)), \
                        mock.patch.object(dist, "all_reduce", side_effect=warm_up) as all_reduce:
                    if init_error is None and warm_up is None:      # a later start finds no group left
                        self.assertEqual(slabs.start_process_group(torch.device("cuda", 0), 0), 0)
                        self.assertEqual((groups, slabs.p2p_groups([1, 2, 3])), (["up"], [[1, 2, 3]]))
                        destroy.assert_not_called()
                        continue
                    with self.assertRaises(RuntimeError) as raised:
                        slabs.start_process_group(torch.device("cuda", 0), 0)
                self.assertIs(raised.exception, failed)
                self.assertEqual(all_reduce.called, warm_up is not None)
                self.assertEqual(destroy.called, warm_up is not None)
                self.assertEqual(groups, [])
                self.assertEqual(slabs.p2p_groups([1, 2, 3]), [[1, 2], [3]])
            groups.clear()      # that start's group ended; the next start's warm-up and teardown both fail
            teardown = RuntimeError("the group could not be destroyed")
            with mock.patch.object(torch.cuda, "set_device"), mock.patch.object(dist, "init_process_group",
                                                                                side_effect=init), \
                    mock.patch.object(dist, "destroy_process_group", side_effect=teardown), \
                    mock.patch.object(torch, "zeros", return_value=torch.empty(1)), \
                    mock.patch.object(dist, "all_reduce", side_effect=warm_up_fails), \
                    self.assertRaises(RuntimeError) as raised:
                slabs.start_process_group(torch.device("cuda", 0), 0)
            self.assertIs(raised.exception, teardown)
            self.assertIs(raised.exception.__context__, failed)
            self.assertEqual(groups, ["up"])        # still installed, as the error says it may be
            self.assertEqual(slabs.p2p_groups([1, 2, 3]), [[1, 2, 3]])     # that start's setting, unchanged

    @needs_gpus(1)
    def test_one_gpu_rank_warms_up_and_posts_no_transfers(self):
        failures, transfers = self._run(1, backend="nccl", plan=_sequence_plan(1))
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 1, [])

    @needs_gpus(2)
    def test_two_gpu_ranks_leave_no_device_memory(self):
        failures, transfers = self._run(2, backend="nccl")
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 2, [[1]])

    @needs_gpus(3)
    def test_gpu_ranks_with_every_peer_over_nccl(self):
        """Three or four GPU ranks: repeated sequences of transfers, uneven slabs, every peer in one batch; between
        them a round trip in which one or two ranks own empty slabs (zero-element NCCL transfers)."""
        world = min(_gpus(), 4)
        plan = _sequence_plan(1) + EMPTY + _sequence_plan(1) + EMPTY + _sequence_plan(1)
        failures, transfers = self._run(world, backend="nccl", plan=plan)
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, world, [list(range(1, world))])
        # rank 0 holds every other rank's slab on its device during a transfer, and nothing more
        self.assertEqual([t["peak_bytes"] for t in transfers[0]], [t["slab_bytes"] for t in transfers[0]])


if __name__ == "__main__":
    unittest.main()
