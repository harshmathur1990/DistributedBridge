"""Slab scatter and gather (distributed_bridge.torch.slabs).

On CPU ranks over gloo: every rank receives exactly its slab of a Fortran-ordered array held by rank 0, and rank 0
reassembles the slabs into the same array in Fortran order; sizes that do not divide evenly over the ranks; empty slabs.
The point-to-point schedule, recorded from the real dist.batch_isend_irecv calls: rank 0 posts its transfers to all
peers in one batch (one batch per peer hung an 8-node NCCL job), or in batches of k peers over gloo when asked; the
batch setting is checked before any communication; one rank posts none. With three or more GPUs, the same over NCCL
with several peers: sequences of transfers repeated, every slab exact, no device memory left after a transfer, and each
rank's peak device memory during a transfer at most its slabs (rank 0: the other ranks' slabs, at once). Over NCCL every
rank's first operation is the warm-up all-reduce of start_process_group.

GPU tests are skipped without enough GPUs, unless DISTRIBUTED_BRIDGE_REQUIRE_GPUS asks for at least that many, in which
case they fail. Every run of workers has a hard timeout (tests/harness.py).
"""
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

# (global shape, slab axis): arrays of 4 and 3 dimensions cut along an inner and an outer axis; 7 is uneven over 2-4
CASES = (((6, 5, 7, 4), 2), ((5, 7, 4), 1), ((5, 7, 4, 6), 1), ((3, 2, 5), 1))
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


def _worker(rank, world, init_file, output, backend, batch, plan):
    """Runs the transfers of `plan` ((kind, (shape, axis)), ...) and writes this rank's failures and, per transfer, its
    dist.batch_isend_irecv calls, each as [(op, peer, elements), ...]."""
    import torch.distributed as dist
    from distributed_bridge.partition import partition_range
    from distributed_bridge.torch import gather_slabs, scatter_slabs, start_process_group

    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    calls = []
    batch_isend_irecv, all_reduce = dist.batch_isend_irecv, dist.all_reduce

    def recording(operations):      # the real transfers, recorded
        calls.append([(op.op.__name__, op.peer, op.tensor.numel()) for op in operations])
        return batch_isend_irecv(operations)

    def recording_all_reduce(tensor, *args, **kwargs):
        calls.append("all_reduce")
        return all_reduce(tensor, *args, **kwargs)

    failures, transfers, startup = [], [], []
    try:
        with mock.patch.object(dist, "batch_isend_irecv", recording), \
                mock.patch.object(dist, "all_reduce", recording_all_reduce):
            start_process_group(device, batch, init_method=f"file://{init_file}", rank=rank, world_size=world,
                                timeout=timedelta(seconds=TIMEOUT // 2))
            startup = calls[:]
            for step, (kind, (shape, axis)) in enumerate(plan):
                value = np.asfortranarray(np.random.default_rng(step).standard_normal(shape).astype(np.float32))
                a, b = partition_range(shape[axis], rank, world)
                expected = np.take(value, np.arange(a, b), axis=axis)
                first = len(calls)
                if device.type == "cuda":
                    # the peak during the transfer: rank 0 the other ranks' slabs at once, the others their own
                    slabs = range(1, world) if rank == 0 else (rank,)
                    bound = sum(_allocated_bytes(_slab_elements(shape, axis, r, world), device) for r in slabs)
                    torch.cuda.reset_peak_memory_stats(device)
                if kind == "scatter":
                    local = scatter_slabs(value if rank == 0 else None, shape, axis, device)
                    if not (local.device.type == "cpu" and local.is_contiguous()
                            and np.array_equal(local.numpy(), expected)):
                        failures.append(f"step {step} scatter {shape}: rank {rank}'s slab differs")
                else:
                    gathered = gather_slabs(expected, shape, axis, device)
                    if rank == 0 and not (gathered.flags.f_contiguous and gathered.shape == shape
                                          and np.array_equal(gathered, value)):
                        failures.append(f"step {step} gather {shape}: the gathered array differs")
                    if rank != 0 and gathered is not None:
                        failures.append(f"step {step} gather {shape}: rank {rank} got an array")
                transfers.append({"kind": kind, "shape": list(shape), "axis": axis, "calls": calls[first:]})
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
    def _run(self, world, backend="gloo", batch=0, plan=None):
        """Every rank's failures, and every rank's transfers with their P2P batches."""
        plan = plan or _round_trip_plan()
        with tempfile.TemporaryDirectory() as output:
            spawn(_worker, (output, backend, batch, plan), world, timeout=TIMEOUT)
            data = [json.loads(Path(output, f"rank{r}.json").read_text()) for r in range(world)]
        failures = [f for d in data for f in d["failures"]]
        transfers = [d["transfers"] for d in data]
        if not failures:
            self.assertEqual([len(t) for t in transfers], [len(plan)] * world)
            # over NCCL every rank's first operation is the warm-up, before any P2P
            self.assertEqual([d["startup"] for d in data], [["all_reduce"] if backend == "nccl" else []] * world)
        return failures, transfers

    def assertSchedule(self, transfers, world, groups):
        """Per transfer, rank 0 posts one batch per group of peers, each with the slabs of every peer in the group in the
        transfer's direction; every other rank one batch with its own slab to or from rank 0."""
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
        plan = (("scatter", ((3, 2, 5), 1)), ("gather", ((3, 2, 5), 1)))
        failures, transfers = self._run(4, plan=plan)
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, 4, [[1, 2, 3]])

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
        """Three or four GPU ranks: repeated sequences of transfers, uneven slabs, every peer in one batch."""
        world = min(_gpus(), 4)
        failures, transfers = self._run(world, backend="nccl", plan=_sequence_plan(3))
        self.assertEqual(failures, [])
        self.assertSchedule(transfers, world, [list(range(1, world))])
        # rank 0 holds every other rank's slab on its device during a transfer, and nothing more
        self.assertEqual([t["peak_bytes"] for t in transfers[0]], [t["slab_bytes"] for t in transfers[0]])


if __name__ == "__main__":
    unittest.main()
