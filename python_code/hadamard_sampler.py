"""Exact Poissonized rejection sampling for Hadamard products.

The size-level algorithm follows the Poissonized black-box construction
described in Nasr-allah Hitar, "Random generation of combinatorial objects:
Hadamard product under Boltzmann distributions" (HAL-05170185, 2025).

For two size distributions p and q, accepted sizes follow the normalized
pointwise product p[n] * q[n]. The object-level interface applies the same
frequency-pattern test to independently generated Boltzmann objects and,
after accepting a size, selects one matching object uniformly from each side.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from numbers import Integral
from typing import TypeVar

import numpy as np
from numpy.random import Generator

T = TypeVar("T")
U = TypeVar("U")

_CANDIDATE_WEIGHTS = {
    (1, 1): 1.0 / 3.0,
    (1, 2): 2.0 / 3.0,
    (2, 1): 2.0 / 3.0,
    (3, 1): 1.0,
    (1, 3): 1.0,
}

_SUPPRESSION_PATTERNS = {
    (0, 0),
    (0, 1),
    (1, 0),
    (0, 2),
    (2, 0),
}


def _get_rng(rng: Generator | None) -> Generator:
    """Return the provided NumPy generator or create a fresh one."""
    return rng if rng is not None else np.random.default_rng()


def _validate_rates(lam: float, mu: float) -> None:
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("lam must be a finite, strictly positive number.")
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("mu must be a finite, strictly positive number.")


def _validate_pmf(values: Sequence[float], name: str) -> np.ndarray:
    pmf = np.asarray(values, dtype=float)
    if pmf.ndim != 1 or pmf.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence.")
    if not np.all(np.isfinite(pmf)):
        raise ValueError(f"{name} must contain only finite values.")
    if np.any(pmf < 0):
        raise ValueError(f"{name} must not contain negative probabilities.")
    if not np.isclose(float(pmf.sum()), 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be normalized (sum to one).")
    return pmf


def _accepted_size(
    frequencies_a: Counter[int],
    frequencies_b: Counter[int],
    rng: Generator,
) -> int | None:
    """Apply the exact candidate and suppression-pattern test to one attempt."""
    support = frequencies_a.keys() | frequencies_b.keys()
    candidates: list[tuple[int, float]] = []

    for size in support:
        pattern = (frequencies_a.get(size, 0), frequencies_b.get(size, 0))
        weight = _CANDIDATE_WEIGHTS.get(pattern)
        if weight is not None:
            candidates.append((size, weight))

    if len(candidates) != 1:
        return None

    candidate_size, acceptance_probability = candidates[0]

    for size in support:
        if size == candidate_size:
            continue
        pattern = (frequencies_a.get(size, 0), frequencies_b.get(size, 0))
        if pattern not in _SUPPRESSION_PATTERNS:
            return None

    if rng.random() >= acceptance_probability:
        return None

    return candidate_size


def sportiello_size_attempt(
    p: Sequence[float],
    q: Sequence[float],
    lam: float,
    mu: float,
    rng: Generator | None = None,
) -> int | None:
    """Perform one Poissonized Sportiello attempt on finite size distributions.

    Args:
        p: Probability mass function for sizes generated on side A.
        q: Probability mass function for sizes generated on side B. The arrays
           may have different lengths; absent entries have zero probability.
        lam: Mean of the Poisson number of draws from p.
        mu: Mean of the Poisson number of draws from q.
        rng: Optional NumPy random generator for reproducibility.

    Returns:
        The unique accepted size, or None when this attempt is rejected.

    Conditional on acceptance, the returned size is distributed in
    proportion to p[n] * q[n]. This routine models finite-support size
    distributions; sportiello_pair_sampler handles recursive object samplers.
    """
    _validate_rates(lam, mu)
    pmf_a = _validate_pmf(p, "p")
    pmf_b = _validate_pmf(q, "q")

    padded_a = np.pad(pmf_a, (0, max(0, pmf_b.size - pmf_a.size)))
    padded_b = np.pad(pmf_b, (0, max(0, pmf_a.size - pmf_b.size)))
    if float(np.dot(padded_a, padded_b)) <= 0:
        raise ValueError("p and q must have at least one size with positive mass on both sides.")

    generator = _get_rng(rng)
    count_a = int(generator.poisson(lam))
    count_b = int(generator.poisson(mu))

    draws_a = generator.choice(pmf_a.size, size=count_a, p=pmf_a)
    draws_b = generator.choice(pmf_b.size, size=count_b, p=pmf_b)

    frequencies_a = Counter(int(size) for size in draws_a)
    frequencies_b = Counter(int(size) for size in draws_b)
    return _accepted_size(frequencies_a, frequencies_b, generator)


def sportiello_size_sampler(
    p: Sequence[float],
    q: Sequence[float],
    lam: float,
    mu: float,
    rng: Generator | None = None,
    max_attempts: int | None = None,
) -> int:
    """Repeat attempts until a Hadamard-product size is accepted.

    max_attempts bounds runtime. If the limit is reached, RuntimeError is
    raised rather than returning an incorrectly distributed fallback value.
    """
    _validate_rates(lam, mu)
    pmf_a = _validate_pmf(p, "p")
    pmf_b = _validate_pmf(q, "q")
    padded_a = np.pad(pmf_a, (0, max(0, pmf_b.size - pmf_a.size)))
    padded_b = np.pad(pmf_b, (0, max(0, pmf_a.size - pmf_b.size)))
    if float(np.dot(padded_a, padded_b)) <= 0:
        raise ValueError("p and q must have overlapping support.")

    if max_attempts is not None and max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer or None.")

    generator = _get_rng(rng)
    attempts = 0
    while max_attempts is None or attempts < max_attempts:
        attempts += 1
        result = sportiello_size_attempt(pmf_a, pmf_b, lam, mu, generator)
        if result is not None:
            return result

    raise RuntimeError(
        f"No accepted size after {max_attempts} attempts. "
        "Increase max_attempts or adjust the Poisson parameters."
    )


def sportiello_pair_sampler(
    draw_a: Callable[[Generator], T],
    size_a: Callable[[T], int],
    draw_b: Callable[[Generator], U],
    size_b: Callable[[U], int],
    lam: float,
    mu: float,
    rng: Generator | None = None,
    max_attempts: int | None = None,
) -> tuple[T, U]:
    """Generate an exact Hadamard-product pair from two Boltzmann samplers.

    draw_a and draw_b must independently draw objects from the desired
    Boltzmann distributions. Their size functions must return non-negative
    integer sizes. For each attempt, Poisson numbers of objects are generated
    on both sides; the Sportiello frequency-pattern test chooses the common
    size. One object of that size is then chosen uniformly from each side.

    This interface does not truncate size distributions and applies directly
    to recursive combinatorial samplers.
    """
    _validate_rates(lam, mu)
    if max_attempts is not None and max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer or None.")

    generator = _get_rng(rng)
    attempts = 0

    while max_attempts is None or attempts < max_attempts:
        attempts += 1
        count_a = int(generator.poisson(lam))
        count_b = int(generator.poisson(mu))

        objects_a: list[tuple[T, int]] = []
        objects_b: list[tuple[U, int]] = []

        for _ in range(count_a):
            obj = draw_a(generator)
            size = size_a(obj)
            if not isinstance(size, Integral) or size < 0:
                raise ValueError("size_a must return non-negative integers.")
            objects_a.append((obj, int(size)))

        for _ in range(count_b):
            obj = draw_b(generator)
            size = size_b(obj)
            if not isinstance(size, Integral) or size < 0:
                raise ValueError("size_b must return non-negative integers.")
            objects_b.append((obj, int(size)))

        frequencies_a = Counter(size for _, size in objects_a)
        frequencies_b = Counter(size for _, size in objects_b)
        accepted_size = _accepted_size(frequencies_a, frequencies_b, generator)

        if accepted_size is None:
            continue

        matching_a = [obj for obj, size in objects_a if size == accepted_size]
        matching_b = [obj for obj, size in objects_b if size == accepted_size]

        # The accepted multiplicity pattern guarantees both lists are non-empty.
        index_a = int(generator.integers(len(matching_a)))
        index_b = int(generator.integers(len(matching_b)))
        return matching_a[index_a], matching_b[index_b]

    raise RuntimeError(
        f"No object pair accepted after {max_attempts} attempts. "
        "Increase max_attempts or adjust the Poisson parameters."
    )
