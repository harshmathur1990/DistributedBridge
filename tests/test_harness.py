"""The multi-process harness: gloo ranks that finish, a rank that fails and a deadlock, each reported within bounds.

The negative cases leave a marker file just before the deliberate failure or hang, so a failure during start-up (import,
rendezvous) cannot pass for them.
"""
import os
from pathlib import Path
import tempfile
import time
import unittest

from harness import WorkerFailed, WorkersTimedOut, spawn

try:
    import torch
    import torch.distributed as dist
except ImportError:  # the core package does not need PyTorch, but run_regression.sh requires it
    if os.environ.get("DISTRIBUTED_BRIDGE_REQUIRE_TORCH") == "1":
        raise
    torch = None


def _sum_over_ranks(rank, world, init_file):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    value = torch.tensor([float(rank)])
    dist.all_reduce(value)
    assert value.item() == world * (world - 1) / 2, value
    dist.destroy_process_group()


def _last_rank_fails(rank, world, init_file, markers):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    dist.barrier()
    if rank == world - 1:
        Path(markers, "failure_injected").touch()
        raise RuntimeError("injected failure")
    dist.barrier()


def _deadlock(rank, world, init_file, markers):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    dist.barrier()
    if rank == 0:
        Path(markers, "stall_reached").touch()
        dist.recv(torch.zeros(1), src=1)
    else:
        time.sleep(3600)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class HarnessTest(unittest.TestCase):
    def test_ranks_that_finish(self):
        for world in (1, 2, 3, 4):
            with self.subTest(world=world):
                spawn(_sum_over_ranks, world=world, timeout=120)

    def test_a_failed_rank_ends_the_others(self):
        with tempfile.TemporaryDirectory() as markers:
            started = time.monotonic()
            with self.assertRaises(WorkerFailed):
                spawn(_last_rank_fails, args=(markers,), world=3, timeout=120)
            self.assertLess(time.monotonic() - started, 100)
            self.assertTrue(Path(markers, "failure_injected").exists(), "failed before the injected failure")

    def test_a_deadlock_is_killed(self):
        with tempfile.TemporaryDirectory() as markers:
            started = time.monotonic()
            with self.assertRaises(WorkersTimedOut):
                spawn(_deadlock, args=(markers,), world=2, timeout=30)
            self.assertLess(time.monotonic() - started, 90)
            self.assertTrue(Path(markers, "stall_reached").exists(), "timed out before the deadlock was reached")


if __name__ == "__main__":
    unittest.main()
