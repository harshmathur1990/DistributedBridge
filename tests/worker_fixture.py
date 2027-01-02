"""A worker for the Julia-Python integration tests (test/integration/workers.jl): operations that scale, multiply (with a
reusable input whose identity it reports), echo other dtypes, wait, fail and die. One process, or several under
torchrun (gloo on CPUs, one TorchRanks). Launched by the Julia client, which gives it its token and port file."""
import os
import sys
import time

import numpy as np

from distributed_bridge.worker import ArraySpec, Operation, Refused, Server, SingleRank, environment


def operations(ranks):
    seen = {}

    def scale(metadata, inputs):
        return {"y": inputs["x"] * metadata["factor"]}

    def refuse_negative(metadata, shapes, world):
        if metadata["factor"] < 0:
            raise Refused(f"factor {metadata['factor']} is negative")

    def product(metadata, inputs):
        same = seen.get("a") is inputs["a"]
        seen["a"] = inputs["a"]
        out = {"c": inputs["a"] * inputs["b"], "same": np.array([int(same)], dtype=np.int64),
               "rank_rows": np.full((1, inputs["a"].shape[1]), ranks.rank, dtype=np.int32)}
        if metadata.get("both", True):
            out["d"] = inputs["a"] + inputs["b"]
        return out

    def types(metadata, inputs):
        return {"i": inputs["i"] + 1, "u": inputs["u"][::-1].copy()}

    def wait(metadata, inputs):
        time.sleep(metadata["seconds"])
        return {}

    def die(metadata, inputs):
        if ranks.rank == metadata.get("rank", 0):
            os._exit(3)
        time.sleep(600)
        return {}

    def fail(metadata, inputs):
        if ranks.rank == metadata.get("rank", ranks.rank):
            raise ValueError("the operation failed on purpose")
        return {"z": inputs["x"]}                   # the others go on to the gather

    return {
        "scale": Operation([ArraySpec("x", "float64", 3, axis=2)], [ArraySpec("y", "float64", 3, axis=2)], scale,
                           refuse_negative),
        "product": Operation([ArraySpec("a", "float32", 2, axis=2, reusable=True), ArraySpec("b", "float32", 2, axis=2)],
                             [ArraySpec("c", "float32", 2, axis=2), ArraySpec("d", "float32", 2, axis=2, optional=True),
                              ArraySpec("same", "int64", 1), ArraySpec("rank_rows", "int32", 2, axis=2)], product),
        "types": Operation([ArraySpec("i", "int32", 1), ArraySpec("u", "uint8", 1)],
                           [ArraySpec("i", "int32", 1), ArraySpec("u", "uint8", 1)], types),
        "wait": Operation([], [], wait),
        "die": Operation([], [], die),
        "fail": Operation([ArraySpec("x", "int32", 2, axis=2)], [ArraySpec("z", "int32", 2, axis=2)], fail),
    }


def main():
    launch = environment()
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        import torch
        from distributed_bridge.torch import TorchRanks, start_process_group
        start_process_group(torch.device("cpu"))
        ranks = TorchRanks(torch.device("cpu"))
    else:
        ranks = SingleRank()
    listener = None
    if ranks.rank == 0:
        listener, port = Server.listen(launch["port"], launch["bind_host"], launch["port_file"])
        print(f"FIXTURE_LISTENING port={port} world={ranks.world}", flush=True)
    Server(launch["token"], operations(ranks), ranks).serve(listener)
    print(f"FIXTURE_DONE rank={ranks.rank}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
