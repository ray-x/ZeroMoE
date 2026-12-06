import unittest

from textstats.stats import mean, median, percentile


class StatsTest(unittest.TestCase):
    def test_mean(self):
        self.assertAlmostEqual(mean([1, 2, 3, 4]), 2.5)

    def test_median_odd(self):
        self.assertEqual(median([5, 1, 3]), 3)

    def test_median_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)

    def test_percentile_edges(self):
        data = [10, 20, 30, 40, 50]
        self.assertEqual(percentile(data, 0), 10)
        self.assertEqual(percentile(data, 100), 50)

    def test_percentile_interpolates(self):
        self.assertAlmostEqual(percentile([10, 20, 30, 40], 50), 25.0)
        self.assertAlmostEqual(percentile([1, 2, 3, 4, 5], 90), 4.6)

    def test_empty(self):
        with self.assertRaises(ValueError):
            median([])


if __name__ == "__main__":
    unittest.main()
