"""Command-line demonstration of Boltzmann sampling and Sportiello's method.

Run from the repository root, for example:
    python -m python_code.sportiello_algorithm --example tree-walk --seed 2025
"""

from __future__ import annotations

import argparse

import numpy as np

from .boltzmann_samplers import (
    binary_tree,
    binary_tree_size,
    fibonacci_word,
    fibonacci_word_size,
    random_walk,
    random_walk_size,
)
from .hadamard_sampler import sportiello_pair_sampler


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate equal-size combinatorial objects using "
                    "Poissonized Sportiello rejection sampling."
    )
    parser.add_argument(
        "--example",
        choices=("tree-walk", "tree-fibonacci"),
        default="tree-walk",
        help="pair of Boltzmann classes to sample",
    )
    parser.add_argument("--count", type=int, default=1, help="number of pairs to generate")
    parser.add_argument("--seed", type=int, default=2025, help="random generator seed")
    parser.add_argument("--lam", type=float, default=5.0, help="Poisson mean for the first class")
    parser.add_argument("--mu", type=float, default=5.0, help="Poisson mean for the second class")
    parser.add_argument(
        "--z-a",
        type=float,
        default=None,
        help="Boltzmann parameter for the first class (selected automatically if omitted)",
    )
    parser.add_argument(
        "--z-b",
        type=float,
        default=None,
        help="Boltzmann parameter for the second class (selected automatically if omitted)",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=1_000_000,
        help="maximum attempts per accepted pair",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)

    if args.count <= 0:
        raise SystemExit("--count must be positive.")
    if args.max_attempts <= 0:
        raise SystemExit("--max-attempts must be positive.")

    rng = np.random.default_rng(args.seed)

    z_a = args.z_a if args.z_a is not None else 0.2499
    if args.example == "tree-walk":
        z_b = args.z_b if args.z_b is not None else 0.2489
        draw_a = lambda generator: binary_tree(z_a, generator)
        size_a = binary_tree_size
        draw_b = lambda generator: random_walk(z_b, generator)
        size_b = random_walk_size
        names = ("binary tree", "random walk on Z^2")
    else:
        z_b = args.z_b if args.z_b is not None else 0.60
        draw_a = lambda generator: binary_tree(z_a, generator)
        size_a = binary_tree_size
        draw_b = lambda generator: fibonacci_word(z_b, generator)
        size_b = fibonacci_word_size
        names = ("binary tree", "Fibonacci word")

    print("Poissonized Sportiello sampler")
    print(f"Classes: {names[0]} and {names[1]}")
    print(f"lambda={args.lam}, mu={args.mu}, seed={args.seed}")

    for index in range(args.count):
        object_a, object_b = sportiello_pair_sampler(
            draw_a=draw_a,
            size_a=size_a,
            draw_b=draw_b,
            size_b=size_b,
            lam=args.lam,
            mu=args.mu,
            rng=rng,
            max_attempts=args.max_attempts,
        )
        size = size_a(object_a)
        print(f"Pair {index + 1}: common size = {size}")
        if isinstance(object_b, str):
            preview = object_b if len(object_b) <= 80 else object_b[:77] + "..."
            print(f"  {names[1]}: {preview!r}")
        else:
            print(f"  {names[1]} generated successfully")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
