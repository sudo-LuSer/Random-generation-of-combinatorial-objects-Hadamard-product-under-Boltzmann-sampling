import unittest

import numpy as np

from python_code.grad_boltzmann import (
    compute_success_probability,
    log_success_gradient,
    log_success_probability,
)


class TestSuccessProbability(unittest.TestCase):
    def test_probability_is_between_zero_and_one(self):
        pmf = [0.5, 0.5]
        probability = compute_success_probability(pmf, pmf, 1.0, 1.0)
        self.assertGreater(probability, 0.0)
        self.assertLessEqual(probability, 1.0)

    def test_log_gradient_matches_finite_differences(self):
        p = [0.5, 0.5]
        q = [0.3, 0.7]
        lam, mu = 1.2, 0.8
        analytical = log_success_gradient(p, q, lam, mu)

        step = 1e-6
        center = np.log([lam, mu])
        numerical = np.empty(2)
        for axis in range(2):
            plus = center.copy()
            minus = center.copy()
            plus[axis] += step
            minus[axis] -= step
            f_plus = log_success_probability(p, q, *np.exp(plus))
            f_minus = log_success_probability(p, q, *np.exp(minus))
            numerical[axis] = (f_plus - f_minus) / (2.0 * step)

        np.testing.assert_allclose(analytical, numerical, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
