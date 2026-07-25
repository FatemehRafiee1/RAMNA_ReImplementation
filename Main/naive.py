from __future__ import annotations
import numpy as np

from topology import Topology
from energy_model import communication_energy
from metrics import SimulationTrace


def run_naive(
    topology: Topology,
    delta_seconds: float,
    m_tx: float,
    m_rx: float,
    max_rounds: int = 100_000,
) -> SimulationTrace:
    n = topology.num_nodes
    energies = topology.initial_energies.astype(np.float64).copy()
    alive = np.ones(n, dtype=bool)

    trace = SimulationTrace(algorithm="naive", delta_seconds=delta_seconds)

    for round_idx in range(max_rounds):
        # 1) connectivity: a vertex is "connected" iff it and all its
        #    ancestors are alive.
        connected = np.array(
            [alive[v] and topology.has_gateway_access(v, alive) for v in range(n)]
        )

        # 2) a(vi) for every vertex, using only connected vertices' users.
        a_values = np.array(
            [topology.num_descendant_users(v, alive, connected) for v in range(n)]
        )

        # 3) users served this round = a(root)
        users_served = int(a_values[0])

        trace.record_round(users=users_served, flights=0, downtime=0.0)

        if users_served == 0:
            trace.finish_round = round_idx
            break

        # 4) consumption + depletion for every currently-alive vertex
        for v in range(n):
            if not alive[v]:
                continue
            is_gw = (v == 0)
            consumption = communication_energy(
                a_vi_users_load=a_values[v],
                m_tx=m_tx,
                m_rx=m_rx,
                is_gateway=is_gw,
                duration_s=delta_seconds,
            )
            energies[v] -= consumption
            if energies[v] < 0:
                alive[v] = False  # dies at the *start* of next round

        trace.finish_round = round_idx + 1
    else:
        trace.finish_round = max_rounds

    return trace


if __name__ == "__main__":
    from topology import build_fig2_topology

    tp = build_fig2_topology()

    trace = run_naive(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, max_rounds=2000)

    print(trace.summary())
    print(f"First 5 rounds users_served: {trace.users_served[:5]}")
    print(f"Last 5 rounds users_served:  {trace.users_served[-5:]}")
    print(f"Total rounds simulated: {len(trace.users_served)}")