import unittest
from collections import Counter

import numpy as np

from python_code.hadamard_sampler import (
    sportiello_pair_sampler,
    sportiello_size_attempt,
    sportiello_size_sampler,
)


class TestSportielloSizeSampler(unittest.TestCase):
    def test_single_attempt_is_rejection_or_valid_size(self):
        rng = np.random.default_rng(2025)
        p = [0.5, 0.5]
        q = [0.5, 0.5]
        result = sportiello_size_attempt(p, q, 1.0, 1.0, rng)
        self.assertTrue(result is None or result in (0, 1))

    def test_output_follows_pointwise_product_distribution(self):
        rng = np.random.default_rng(2025)
        p = [0.6, 0.4]
        q = [0.25, 0.75]

        samples = [
            sportiello_size_sampler(
                p, q, lam=1.0, mu=1.0, rng=rng, max_attempts=10000
            )
            for _ in range(3000)
        ]
        frequencies = Counter(samples)

        # p*q = (0.15, 0.30), so the normalized target is (1/3, 2/3).
        self.assertAlmostEqual(frequencies[0] / len(samples), 1.0 / 3.0, delta=0.035)
        self.assertAlmostEqual(frequencies[1] / len(samples), 2.0 / 3.0, delta=0.035)

    def test_zero_size_is_part_of_the_hadamard_product(self):
        rng = np.random.default_rng(17)
        for _ in range(50):
            size = sportiello_size_sampler(
                [1.0], [1.0], lam=1.0, mu=1.0,
                rng=rng, max_attempts=10000,
            )
            self.assertEqual(size, 0)

    def test_invalid_probability_mass_functions_are_rejected(self):
        with self.assertRaises(ValueError):
            sportiello_size_attempt([0.2, 0.2], [0.5, 0.5], 1.0, 1.0)
        with self.assertRaises(ValueError):
            sportiello_size_attempt([1.1, -0.1], [0.5, 0.5], 1.0, 1.0)

    def test_disjoint_support_is_rejected(self):
        with self.assertRaises(ValueError):
            sportiello_size_sampler([1.0, 0.0], [0.0, 1.0], 1.0, 1.0)

    def test_attempt_limit_is_reported(self):
        rng = np.random.default_rng(7)
        with self.assertRaises(RuntimeError):
            sportiello_size_sampler(
                [1.0], [1.0], lam=1e-12, mu=1e-12,
                rng=rng, max_attempts=1,
            )


class TestSportielloObjectPairSampler(unittest.TestCase):
    def test_returned_objects_have_equal_sizes(self):
        rng = np.random.default_rng(99)
        pmf = np.array([0.4, 0.6])

        def draw_a(generator):
            return ("A", int(generator.choice(2, p=pmf)))

        def draw_b(generator):
            return ("B", int(generator.choice(2, p=pmf)))

        for _ in range(100):
            object_a, object_b = sportiello_pair_sampler(
                draw_a=draw_a,
                size_a=lambda obj: obj[1],
                draw_b=draw_b,
                size_b=lambda obj: obj[1],
                lam=1.0,
                mu=1.0,
                rng=rng,
                max_attempts=10000,
            )
            self.assertEqual(object_a[1], object_b[1])
            self.assertEqual(object_a[0], "A")
            self.assertEqual(object_b[0], "B")


if __name__ == "__main__":
    unittest.main()
