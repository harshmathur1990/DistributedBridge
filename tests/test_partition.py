"""Balanced partitions, against an independent definition: sizes differ by at most one, larger ones first, and the ranges
tile [0, n) in rank order."""
import unittest

from distributed_bridge.partition import partition_range, partition_sizes


class PartitionTest(unittest.TestCase):
    def test_ranges_tile_the_axis(self):
        for n in range(0, 40):
            for world in range(1, 9):
                with self.subTest(n=n, world=world):
                    ranges = [partition_range(n, r, world) for r in range(world)]
                    self.assertEqual(ranges[0][0], 0)
                    self.assertEqual(ranges[-1][1], n)
                    for (_, stop), (start, _) in zip(ranges, ranges[1:]):
                        self.assertEqual(stop, start)
                    sizes = partition_sizes(n, world)
                    self.assertEqual(sizes, [b - a for a, b in ranges])
                    self.assertEqual(sizes, [n // world + (1 if r < n % world else 0) for r in range(world)])

    def test_known_values(self):
        self.assertEqual(partition_sizes(11, 4), [3, 3, 3, 2])
        self.assertEqual(partition_range(11, 3, 4), (9, 11))
        self.assertEqual(partition_sizes(2, 4), [1, 1, 0, 0])      # more ranks than elements: empty slabs


if __name__ == "__main__":
    unittest.main()
