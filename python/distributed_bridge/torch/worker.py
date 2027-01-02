"""The ranks of a worker of several processes, for distributed_bridge.worker.Server: the request's description goes to
every rank over a gloo command group, each input is split over the ranks along its axis (scatter_slabs) and each output
gathered back to rank 0 (gather_slabs). Needs PyTorch."""

from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist

from distributed_bridge.torch.slabs import gather_slabs, scatter_slabs
from distributed_bridge.worker.server import _memory_entry

# Between requests every rank but 0 waits in the command broadcast while the client works on its own, possibly for
# hours, so that wait has no practical limit; a dead client ends the worker through rank 0's socket.
COMMAND_TIMEOUT = timedelta(days=7)


class TorchRanks:
    """The ranks of the default process group (started with start_process_group). Requests' descriptions travel on a
    gloo group of their own (`command_group`, made here unless given), so that idle ranks wait in a socket rather than
    spinning in an NCCL object broadcast; data travels on the default group through `device`."""

    def __init__(self, device, command_group=None, command_timeout=COMMAND_TIMEOUT):
        self.device = device
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.command_group = command_group if command_group is not None else \
            dist.new_group(backend="gloo", timeout=command_timeout)

    def broadcast(self, value):
        values = [value if self.rank == 0 else None]
        dist.broadcast_object_list(values, src=0, group=self.command_group)
        return values[0]

    def scatter(self, value, shape, axis, dtype):
        return scatter_slabs(value, shape, axis, self.device, dtype=np.dtype(dtype)).numpy()

    def gather(self, value, shape, axis, dtype):
        return gather_slabs(value, shape, axis, self.device, dtype=np.dtype(dtype))

    def gather_objects(self, value):
        values = [None] * self.world
        dist.all_gather_object(values, value, group=self.command_group)
        return values

    def memory_entry(self):
        """(host, local rank, peak allocated, reserved, total) bytes of this rank's GPU since the last call (the peak is
        reset); a CPU rank's process and node memory."""
        host, local, *_ = _memory_entry()
        if self.device.type != "cuda" or not torch.cuda.is_initialized():
            return _memory_entry()
        _, total = torch.cuda.mem_get_info(self.device)
        entry = (host, local, torch.cuda.max_memory_allocated(self.device), torch.cuda.memory_reserved(self.device), total)
        torch.cuda.reset_peak_memory_stats(self.device)
        return entry

    def finish(self):
        """After a coordinated shutdown only (Server.serve never calls it after a fatal error): every rank waits for the
        others before the process groups are destroyed."""
        dist.barrier()
