"""Running a function on several processes with a hard timeout, so a deadlock becomes a reported failure."""
import multiprocessing
import os
import tempfile
import time


class WorkersTimedOut(AssertionError):
    pass


class WorkerFailed(AssertionError):
    pass


def spawn(worker, args=(), world=1, timeout=120):
    """Runs worker(rank, world, init_file, *args) on `world` spawned processes and waits for all of them.

    `init_file` is a fresh path for torch.distributed's file rendezvous (init_method="file://" + init_file), so no port
    has to be found free first. A worker that raises or exits nonzero ends the others and raises WorkerFailed; after
    `timeout` seconds every worker is killed and WorkersTimedOut is raised.
    """
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as directory:
        init_file = os.path.join(directory, "rendezvous")
        deadline = time.monotonic() + timeout
        processes = []
        try:
            for rank in range(world):
                process = context.Process(target=worker, args=(rank, world, init_file, *args))
                process.start()
                processes.append(process)
            while any(process.is_alive() for process in processes):
                failed = [rank for rank, process in enumerate(processes) if process.exitcode not in (None, 0)]
                if failed:
                    raise WorkerFailed(f"rank(s) {failed} exited with {[processes[r].exitcode for r in failed]}")
                if time.monotonic() >= deadline:
                    raise WorkersTimedOut(f"workers still running after {timeout} s: killed")
                time.sleep(0.1)
            failed = [rank for rank, process in enumerate(processes) if process.exitcode != 0]
            if failed:
                raise WorkerFailed(f"rank(s) {failed} exited with {[processes[r].exitcode for r in failed]}")
        finally:
            for process in processes:
                if process.is_alive():
                    process.kill()
            for process in processes:
                process.join()
