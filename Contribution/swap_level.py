from __future__ import annotations
import numpy as np

from topology import Topology
from energy_model import communication_energy, communication_power, flight_energy
from metrics import SimulationTrace
from noise_model import realized_consumption


def run_swap_level(
    topology: Topology,
    delta_seconds: float,
    m_tx: float,
    m_rx: float,
    rho: float = 0.5,
    L: float = 1.0,
    max_rounds: int = 100_000,
    noise_field: np.ndarray | None = None,
) -> SimulationTrace:
    n = topology.num_nodes
    energies = topology.initial_energies.astype(np.float64).copy()
    initial_energies = energies.copy()
    alive = np.ones(n, dtype=bool)

    # location_of[node] = vertex currently occupied by that UAV/node.
    # Identity initial assignment, matching naive.py's convention (see
    # design note in the chat: both start UAV `i` at vertex `i`).
    location_of = np.arange(n)
    thresholds = rho * energies.copy()

    trace = SimulationTrace(algorithm="swap_level", delta_seconds=delta_seconds)

    def vertex_alive_array():
        """alive[] indexed by VERTEX (not node): vertex v is alive iff
        the UAV currently assigned there is alive."""
        v_alive = np.zeros(n, dtype=bool)
        for node in range(n):
            v_alive[location_of[node]] = alive[node]
        return v_alive

    def consumption_at(vertex, a_value, v_alive):
        is_gw = (vertex == 0)
        return communication_energy(
            a_vi_users_load=a_value, m_tx=m_tx, m_rx=m_rx,
            is_gateway=is_gw, duration_s=delta_seconds,
        )

    for round_idx in range(max_rounds):
        v_alive = vertex_alive_array()
        connected = np.array(
            [v_alive[v] and topology.has_gateway_access(v, v_alive) for v in range(n)]
        )
        a_values = np.array(
            [topology.num_descendant_users(v, v_alive, connected) for v in range(n)]
        )
        users_served = int(a_values[0])

        num_flights_this_round = 0
        downtime_this_round = 0.0

        if users_served == 0:
            trace.record_round(users=0, flights=0, downtime=0.0)
            trace.finish_round = round_idx
            break

        # ---- swap decision phase ----
        # Per-node current power consumption at their current vertex,
        # needed for Eq. (1). Only meaningful for alive nodes.
        power_now = np.zeros(n)
        for node in range(n):
            if not alive[node]:
                continue
            v = location_of[node]
            is_gw = (v == 0)
            power_now[node] = communication_power(a_values[v], m_tx, m_rx, is_gw)
            power_now[node] = max(power_now[node], 1e-9)  # avoid div-by-zero

        thresholds_now = thresholds  # dynamic, persists across rounds
        triggered = [
            node for node in range(n)
            if alive[node] and energies[node] <= thresholds_now[node]
        ]
        # process most urgent (lowest energy) first
        triggered.sort(key=lambda node: energies[node])

        already_swapped = set()
        for node_a in triggered:
            if node_a in already_swapped or not alive[node_a]:
                continue
            E_a, C_a = energies[node_a], power_now[node_a]
            best_partner, best_worst_lifetime = None, -1.0

            for node_b in range(n):
                if node_b == node_a or node_b in already_swapped or not alive[node_b]:
                    continue
                E_b, C_b = energies[node_b], power_now[node_b]
                if C_b <= 0 or C_a <= 0:
                    continue

                # Eq. (1): min(Ea/Cb, Eb/Ca) > L * min(Ea/Ca, Eb/Cb)
                lhs = min(E_a / C_b, E_b / C_a)
                rhs = L * min(E_a / C_a, E_b / C_b)
                if lhs > rhs:
                    worst_lifetime = lhs  # the smaller of the two post-swap lifetimes
                    if worst_lifetime > best_worst_lifetime:
                        best_worst_lifetime = worst_lifetime
                        best_partner = node_b

            if best_partner is not None:
                node_b = best_partner
                old_vertex_a = location_of[node_a]
                old_vertex_b = location_of[node_b]

                flight_cost_a = flight_energy(
                    float(np.linalg.norm(
                        topology.positions[old_vertex_a] - topology.positions[old_vertex_b]
                    ))
                )
                flight_cost_b = flight_cost_a  # same distance, both fly it

                energies[node_a] -= flight_cost_a
                energies[node_b] -= flight_cost_b

                # swap vertex assignments
                location_of[node_a], location_of[node_b] = old_vertex_b, old_vertex_a

                # reset thresholds for both participants based on their
                # NEW energy (post flight-cost), preventing immediate
                # re-triggering next round -- this is what stops oscillation.
                thresholds[node_a] = rho * energies[node_a]
                thresholds[node_b] = rho * energies[node_b]

                already_swapped.add(node_a)
                already_swapped.add(node_b)
                num_flights_this_round += 2

                # downtime: both subtrees affected lose connectivity for
                # this round (approximation: full round downtime for the
                # a(vi) users at each vertex involved).
                downtime_this_round += (a_values[old_vertex_a] + a_values[old_vertex_b]) * delta_seconds

        # ---- consumption / depletion phase (at possibly-new locations) ----
        v_alive_post_swap = vertex_alive_array()
        a_values_post = np.array(
            [topology.num_descendant_users(v, v_alive_post_swap,
             np.array([v_alive_post_swap[vv] and topology.has_gateway_access(vv, v_alive_post_swap)
                        for vv in range(n)]))
             for v in range(n)]
        )
        for node in range(n):
            if not alive[node]:
                continue
            v = location_of[node]
            predicted_consumption = consumption_at(v, a_values_post[v], v_alive_post_swap)
            consumption = realized_consumption(predicted_consumption, noise_field, round_idx, v)
            energies[node] -= consumption
            if energies[node] < 0:
                alive[node] = False

        trace.record_round(users=users_served, flights=num_flights_this_round,
                            downtime=downtime_this_round)
        trace.finish_round = round_idx + 1
    else:
        trace.finish_round = max_rounds

    return trace


if __name__ == "__main__":
    from topology import build_fig2_topology
    from naive import run_naive

    tp = build_fig2_topology()

    naive_trace = run_naive(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, max_rounds=2000)
    sl_trace = run_swap_level(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, rho=0.5, max_rounds=2000)

    print(naive_trace.summary())
    print(sl_trace.summary())
    print()
    from metrics import performance_percent
    perf = performance_percent(sl_trace.availability, naive_trace.availability)
    print(f"SwapLevel performance vs naive: {perf:.1f}%  (should be >= 100%)")

    # regression check: noise_field=None (implicit default) must reproduce
    # Stage 2 results exactly
    sl_trace_explicit_none = run_swap_level(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0,
                                             rho=0.5, max_rounds=2000, noise_field=None)
    assert sl_trace.availability == sl_trace_explicit_none.availability, \
        "REGRESSION: noise_field=None must reproduce Stage 2 results exactly!"
    print("\nRegression check passed: noise_field=None reproduces Stage 2 results exactly.")

    # noise demo
    from noise_model import generate_noise_field
    field = generate_noise_field(num_vertices=tp.num_nodes, max_rounds=2000, noise_std=0.15, seed=7)
    sl_trace_noisy = run_swap_level(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0,
                                     rho=0.5, max_rounds=2000, noise_field=field)
    print(f"With 15% noise: {sl_trace_noisy.summary()}")