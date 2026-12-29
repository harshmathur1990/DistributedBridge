"""Balanced partitions of an index range over ranks: the first n % world ranks get one element more."""


def partition_range(n, rank, world_size):
    """The half-open range [start, stop) of `n` elements that `rank` of `world_size` owns."""
    base = n // world_size
    rem = n % world_size
    start = rank * base + min(rank, rem)
    stop = start + base + (1 if rank < rem else 0)
    return start, stop


def partition_sizes(n, world_size):
    """The number of elements each rank owns, in rank order."""
    return [partition_range(n, r, world_size)[1] - partition_range(n, r, world_size)[0] for r in range(world_size)]
