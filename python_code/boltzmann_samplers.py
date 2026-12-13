"""Boltzmann samplers used in the Hadamard-product experiments."""

from __future__ import annotations

from numpy.random import Generator
import numpy as np


def _get_rng(rng: Generator | None) -> Generator:
    return rng if rng is not None else np.random.default_rng()


def binary_tree(z: float, rng: Generator | None = None):
    """Sample a rooted binary tree with internal-node size from its Boltzmann law.

    The specification is B = 1 + Z * B * B and
    B(z) = (1 - sqrt(1 - 4z)) / (2z), with the continuous value B(0) = 1.
    The empty tree is represented by None; a non-empty tree is a pair
    (left, right) of recursively generated subtrees.
    """
    if not np.isfinite(z) or not 0 <= z < 0.25:
        raise ValueError("z must satisfy 0 <= z < 1/4.")

    generator = _get_rng(rng)
    b_z = 2.0 / (1.0 + np.sqrt(1.0 - 4.0 * z))
    if generator.random() < 1.0 / b_z:
        return None

    return (
        binary_tree(z, generator),
        binary_tree(z, generator),
    )


def binary_tree_size(tree) -> int:
    """Return the number of internal nodes in a binary tree."""
    if tree is None:
        return 0
    return 1 + binary_tree_size(tree[0]) + binary_tree_size(tree[1])


def fibonacci_word(z: float, rng: Generator | None = None) -> str:
    """Sample a word in (b | ab)* (a | epsilon) under its Boltzmann law.

    Its generating function is F(z) = (1 + z) / (1 - z - z^2), and the
    admissible parameter range is 0 <= z < (sqrt(5) - 1) / 2.
    """
    radius = (np.sqrt(5.0) - 1.0) / 2.0
    if not np.isfinite(z) or not 0 <= z < radius:
        raise ValueError("z must satisfy 0 <= z < (sqrt(5) - 1)/2.")

    generator = _get_rng(rng)
    f_z = (1.0 + z) / (1.0 - z - z * z)
    u = generator.random()

    p_empty = 1.0 / f_z
    p_empty_or_a = (1.0 + z) / f_z
    p_empty_a_or_b = p_empty_or_a + z

    if u < p_empty:
        return ""
    if u < p_empty_or_a:
        return "a"
    if u < p_empty_a_or_b:
        return "b" + fibonacci_word(z, generator)
    return "ab" + fibonacci_word(z, generator)


def fibonacci_word_size(word: str) -> int:
    return len(word)


def random_walk(z: float, rng: Generator | None = None) -> str:
    """Sample a finite nearest-neighbour walk on Z^2 under its Boltzmann law.

    The generating function is W(z) = 1 / (1 - 4z), so the walk stops with
    probability 1 - 4z; otherwise, one of the four directions is selected
    uniformly and the process continues.
    """
    if not np.isfinite(z) or not 0 <= z < 0.25:
        raise ValueError("z must satisfy 0 <= z < 1/4.")

    generator = _get_rng(rng)
    directions = ("R", "L", "U", "D")
    walk: list[str] = []

    while generator.random() >= 1.0 - 4.0 * z:
        walk.append(directions[int(generator.integers(4))])

    return "".join(walk)


def random_walk_size(walk: str) -> int:
    return len(walk)


def dyck_word(z: float, rng: Generator | None = None) -> str:
    """Sample a Dyck word with size measured by the number of pairs.

    The grammar is D = epsilon + '(' D ')' D, with generating function
    D(z) = 1 + z D(z)^2 when z marks a matching pair of parentheses.
    The parameter therefore satisfies 0 <= z < 1/4.
    """
    if not np.isfinite(z) or not 0 <= z < 0.25:
        raise ValueError("z must satisfy 0 <= z < 1/4.")

    generator = _get_rng(rng)
    d_z = 2.0 / (1.0 + np.sqrt(1.0 - 4.0 * z))
    if generator.random() < 1.0 / d_z:
        return ""

    return "(" + dyck_word(z, generator) + ")" + dyck_word(z, generator)


def dyck_word_size(word: str) -> int:
    depth = 0
    for symbol in word:
        if symbol == "(":
            depth += 1
        elif symbol == ")":
            depth -= 1
        else:
            raise ValueError("A Dyck word may contain only '(' and ')'.")
        if depth < 0:
            raise ValueError("The input is not a Dyck word.")
    if depth != 0:
        raise ValueError("The input is not a Dyck word.")
    return len(word) // 2
