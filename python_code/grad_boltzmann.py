"""Numerical evaluation and optimization of the Sportiello success probability.

The closed-form expression implemented here is the finite-support version of
the success-probability formula derived in the HAL-05170185 research report.
For infinite-support distributions, the caller must choose and document a
truncation strategy before passing the normalized probability arrays.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _validate_pmf(values: Sequence[float], name: str) -> np.ndarray:
    pmf = np.asarray(values, dtype=float)
    if pmf.ndim != 1 or pmf.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence.")
    if not np.all(np.isfinite(pmf)) or np.any(pmf < 0):
        raise ValueError(f"{name} must contain finite, non-negative probabilities.")
    if not np.isclose(float(pmf.sum()), 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be normalized (sum to one).")
    return pmf


def _padded_pmfs(
    p: Sequence[float],
    q: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    pmf_p = _validate_pmf(p, "p")
    pmf_q = _validate_pmf(q, "q")
    length = max(pmf_p.size, pmf_q.size)
    return (
        np.pad(pmf_p, (0, length - pmf_p.size)),
        np.pad(pmf_q, (0, length - pmf_q.size)),
    )


def log_success_probability(
    p: Sequence[float],
    q: Sequence[float],
    lam: float,
    mu: float,
) -> float:
    """Return log P_success for finite-support size distributions.

    P_success = exp(-lam-mu) * lam * mu * S / 3 *
        product_n(1 + lam*p_n + mu*q_n
                  + (lam*p_n)^2/2 + (mu*q_n)^2/2),
    where S = sum_n p_n*q_n.

    Log-space evaluation avoids overflow/underflow for moderately large
    Poisson parameters. A zero-overlap pair of distributions has probability
    zero and returns negative infinity.
    """
    if not np.isfinite(lam) or lam <= 0 or not np.isfinite(mu) or mu <= 0:
        raise ValueError("lam and mu must be finite and strictly positive.")

    pmf_p, pmf_q = _padded_pmfs(p, q)
    overlap = float(np.dot(pmf_p, pmf_q))
    if overlap <= 0.0:
        return float("-inf")

    terms = (
        1.0
        + lam * pmf_p
        + mu * pmf_q
        + 0.5 * (lam * pmf_p) ** 2
        + 0.5 * (mu * pmf_q) ** 2
    )
    return (
        np.log(lam)
        + np.log(mu)
        - np.log(3.0)
        - lam
        - mu
        + np.log(overlap)
        + float(np.log(terms).sum())
    )


def compute_success_probability(
    p: Sequence[float],
    q: Sequence[float],
    lam: float,
    mu: float,
) -> float:
    """Return the finite-support Sportiello success probability."""
    log_probability = log_success_probability(p, q, lam, mu)
    if np.isneginf(log_probability):
        return 0.0
    return float(np.exp(log_probability))


def log_success_gradient(
    p: Sequence[float],
    q: Sequence[float],
    lam: float,
    mu: float,
) -> np.ndarray:
    """Gradient of log(P_success) with respect to (log(lam), log(mu))."""
    if not np.isfinite(lam) or lam <= 0 or not np.isfinite(mu) or mu <= 0:
        raise ValueError("lam and mu must be finite and strictly positive.")

    pmf_p, pmf_q = _padded_pmfs(p, q)
    if float(np.dot(pmf_p, pmf_q)) <= 0:
        raise ValueError("p and q must have overlapping support.")

    terms = (
        1.0
        + lam * pmf_p
        + mu * pmf_q
        + 0.5 * (lam * pmf_p) ** 2
        + 0.5 * (mu * pmf_q) ** 2
    )
    derivative_log_lam = 1.0 - lam + float(
        ((lam * pmf_p + (lam * pmf_p) ** 2) / terms).sum()
    )
    derivative_log_mu = 1.0 - mu + float(
        ((mu * pmf_q + (mu * pmf_q) ** 2) / terms).sum()
    )
    return np.asarray([derivative_log_lam, derivative_log_mu], dtype=float)


def optimize_poisson_parameters(
    p: Sequence[float],
    q: Sequence[float],
    initial: tuple[float, float] = (1.0, 1.0),
    log_bounds: tuple[float, float] = (-12.0, 12.0),
    max_iterations: int = 1000,
) -> dict[str, float | str | bool]:
    """Numerically maximize P_success over positive Poisson parameters.

    SciPy is imported lazily and is required only for this optimization
    routine. Optimization is carried out in log-parameter space to enforce
    lambda, mu > 0. Compare multiple initial points when global optimality
    matters; this routine is a local numerical optimizer.
    """
    pmf_p, pmf_q = _padded_pmfs(p, q)
    if float(np.dot(pmf_p, pmf_q)) <= 0:
        raise ValueError("p and q must have overlapping support.")
    if len(initial) != 2 or any(
        not np.isfinite(value) or value <= 0 for value in initial
    ):
        raise ValueError("initial must contain two finite, positive values.")
    lower, upper = log_bounds
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        raise ValueError("log_bounds must be finite and strictly increasing.")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive.")

    try:
        from scipy.optimize import minimize
    except ImportError as error:
        raise ImportError(
            "SciPy is required for parameter optimization. Install it with "
            "'python -m pip install scipy'."
        ) from error

    def objective(log_parameters: np.ndarray) -> tuple[float, np.ndarray]:
        lam, mu = np.exp(log_parameters)
        value = log_success_probability(pmf_p, pmf_q, lam, mu)
        gradient = log_success_gradient(pmf_p, pmf_q, lam, mu)
        return -value, -gradient

    result = minimize(
        objective,
        x0=np.log(np.asarray(initial, dtype=float)),
        method="L-BFGS-B",
        jac=True,
        bounds=[(lower, upper), (lower, upper)],
        options={"maxiter": max_iterations},
    )

    lam_opt, mu_opt = np.exp(result.x)
    return {
        "lam": float(lam_opt),
        "mu": float(mu_opt),
        "success_probability": compute_success_probability(
            pmf_p, pmf_q, float(lam_opt), float(mu_opt)
        ),
        "converged": bool(result.success),
        "message": str(result.message),
    }


if __name__ == "__main__":
    # Finite truncation of a geometric distribution for a reproducible demo.
    n_max = 100
    ratio = 0.8
    geometric = (1.0 - ratio) * ratio ** np.arange(n_max + 1)
    geometric /= geometric.sum()

    optimum = optimize_poisson_parameters(geometric, geometric)
    for key, value in optimum.items():
        print(f"{key}: {value}")
