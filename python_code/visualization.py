"""Optional plotting helpers for the combinatorial objects generated here.

Install matplotlib and networkx from requirements-optional.txt before use.
The sampling modules themselves do not depend on either plotting package.
"""

from __future__ import annotations


def plot_binary_tree(tree, title: str = "Boltzmann binary tree") -> None:
    """Display a binary tree returned by boltzmann_samplers.binary_tree."""
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
    except ImportError as error:
        raise ImportError(
            "Tree plotting requires matplotlib and networkx. "
            "Install requirements-optional.txt."
        ) from error

    if tree is None:
        fig, ax = plt.subplots(figsize=(5, 2))
        ax.text(0.5, 0.5, "Empty tree", ha="center", va="center")
        ax.set_title(title)
        ax.axis("off")
        plt.show()
        return

    graph = nx.DiGraph()
    positions: dict[int, tuple[float, float]] = {}
    next_identifier = 0

    def visit(node, x: float, y: float, horizontal_gap: float) -> int | None:
        nonlocal next_identifier
        if node is None:
            return None

        identifier = next_identifier
        next_identifier += 1
        graph.add_node(identifier)
        positions[identifier] = (x, y)

        left, right = node
        left_id = visit(left, x - horizontal_gap, y - 1.0, horizontal_gap / 2.0)
        right_id = visit(right, x + horizontal_gap, y - 1.0, horizontal_gap / 2.0)
        if left_id is not None:
            graph.add_edge(identifier, left_id)
        if right_id is not None:
            graph.add_edge(identifier, right_id)
        return identifier

    visit(tree, 0.0, 0.0, max(1.0, 2.0 ** (binary_tree_height(tree) - 1)))
    fig, ax = plt.subplots(figsize=(10, 7))
    nx.draw(
        graph,
        pos=positions,
        with_labels=False,
        node_size=140,
        arrows=False,
        ax=ax,
    )
    ax.set_title(title)
    ax.axis("off")
    plt.show()


def binary_tree_height(tree) -> int:
    if tree is None:
        return 0
    return 1 + max(binary_tree_height(tree[0]), binary_tree_height(tree[1]))


def plot_random_walk(walk: str, title: str = "Boltzmann random walk on Z^2") -> None:
    """Display a walk encoded with the direction symbols R, L, U, and D."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "Walk plotting requires matplotlib. Install requirements-optional.txt."
        ) from error

    step = {
        "R": (1, 0),
        "L": (-1, 0),
        "U": (0, 1),
        "D": (0, -1),
    }
    x_coordinates = [0]
    y_coordinates = [0]

    for direction in walk:
        if direction not in step:
            raise ValueError(f"Unknown walk direction: {direction!r}")
        dx, dy = step[direction]
        x_coordinates.append(x_coordinates[-1] + dx)
        y_coordinates.append(y_coordinates[-1] + dy)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(x_coordinates, y_coordinates, marker="o", markersize=2, linewidth=1)
    ax.scatter([0], [0], label="Start")
    ax.scatter([x_coordinates[-1]], [y_coordinates[-1]], label="End")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.show()
