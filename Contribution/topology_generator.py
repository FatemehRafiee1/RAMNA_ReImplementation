from __future__ import annotations
import numpy as np
import json

from topology import Topology


DEFAULT_ENERGY_PER_UAV = 266_400.0  # Joules; paper's calibrated battery capacity E_bat (Section V-B, Eq. 13: 266.4 kJ)


def generate_random_topology(
    num_nodes: int,
    seed: int,
    area_size: float = 100.0,
    users_low: int = 5,
    users_high: int = 30,
    energy_per_uav: float = DEFAULT_ENERGY_PER_UAV,
) -> Topology:
    """
    Build one random rooted-tree topology with `num_nodes` vertices.

    seed: int -- makes generation fully reproducible.
    area_size: float -- vertices are scattered uniformly in
        [0, area_size] x [0, area_size] (meters).
    """
    rng = np.random.default_rng(seed)

    positions = rng.uniform(0, area_size, size=(num_nodes, 2))
    users = rng.integers(users_low, users_high + 1, size=num_nodes)

    parent = np.zeros(num_nodes, dtype=int)
    for v in range(1, num_nodes):
        parent[v] = rng.integers(0, v)  # random earlier vertex, guarantees a tree

    initial_energies = np.full(num_nodes, energy_per_uav, dtype=np.float64)

    return Topology(
        num_nodes=num_nodes,
        positions=positions,
        users=users,
        parent=parent,
        initial_energies=initial_energies,
    )


def generate_topology_set(seed_base: int = 1000) -> dict:
    """
    Reproduces the paper's full evaluation set:
      - 16 topologies with 5 UAVs   (keys ('n5', 0..15))
      - 10 topologies each with 6, 7, 8, 9, 10 UAVs (keys ('n6', 0..9), etc.)

    Returns a dict: { (num_nodes, topology_index): Topology }

    Each topology gets its own unique, deterministic seed
    (seed_base + a unique offset per (num_nodes, index) pair), so the
    whole set is reproducible and every topology is distinct.
    """
    topologies = {}
    offset = 0
    for num_nodes in range(5, 11):
        count = 16 if num_nodes == 5 else 10
        for tp_idx in range(count):
            seed = seed_base + offset
            offset += 1
            topologies[(num_nodes, tp_idx)] = generate_random_topology(
                num_nodes=num_nodes, seed=seed
            )
    return topologies


def save_topology(tp: Topology, path: str):
    """Save a Topology to a simple JSON file for later reuse without regenerating."""
    data = {
        "num_nodes": tp.num_nodes,
        "positions": tp.positions.tolist(),
        "users": tp.users.tolist(),
        "parent": tp.parent.tolist(),
        "initial_energies": tp.initial_energies.tolist(),
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_topology(path: str) -> Topology:
    with open(path) as f:
        data = json.load(f)
    return Topology(
        num_nodes=data["num_nodes"],
        positions=np.array(data["positions"]),
        users=np.array(data["users"]),
        parent=np.array(data["parent"]),
        initial_energies=np.array(data["initial_energies"], dtype=np.float64),
    )


if __name__ == "__main__":
    # Quick demo: generate one 8-UAV topology and run all three algorithms.
    from naive import run_naive
    from swap_level import run_swap_level
    from ramna import run_ramna
    from metrics import performance_percent

    tp = generate_random_topology(num_nodes=8, seed=42)
    print(tp)
    print()

    naive_trace = run_naive(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, max_rounds=200_000)
    sl_trace = run_swap_level(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, rho=0.5, max_rounds=200_000)
    ramna_trace = run_ramna(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, max_rounds=200_000)

    print(naive_trace.summary())
    print(sl_trace.summary())
    print(ramna_trace.summary())
    print()

    perf_sl = performance_percent(sl_trace.availability, naive_trace.availability)
    perf_ramna = performance_percent(ramna_trace.availability, naive_trace.availability)
    print(f"SwapLevel vs naive: {perf_sl:.1f}%")
    print(f"RAMNA vs naive:     {perf_ramna:.1f}%")
    print(f"RAMNA vs SwapLevel: {perf_ramna - perf_sl:+.1f} percentage points")

    print()
    print("Generating the full 66-topology set (this just builds them, doesn't run algorithms yet)...")
    full_set = generate_topology_set()
    print(f"Generated {len(full_set)} topologies "
          f"(expected 16 + 10*5 = {16 + 10*5})")