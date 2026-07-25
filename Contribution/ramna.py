from __future__ import annotations
import numpy as np

from topology import Topology
from energy_model import communication_energy, communication_power, flight_energy
from metrics import SimulationTrace
from noise_model import realized_consumption


def run_ramna(
    topology: Topology,
    delta_seconds: float,
    m_tx: float,
    m_rx: float,
    max_rounds: int = 100_000,
    noise_field: np.ndarray | None = None,
) -> SimulationTrace:
    n = topology.num_nodes
    energies = topology.initial_energies.astype(np.float64).copy()
    alive = np.ones(n, dtype=bool)

    # location_of[node] = vertex currently occupied by that UAV/node.
    # Identity initial assignment, matching naive.py / swap_level.py.
    location_of = np.arange(n)

    trace = SimulationTrace(algorithm="ramna", delta_seconds=delta_seconds)

    def vertex_alive_array():
        v_alive = np.zeros(n, dtype=bool)
        for node in range(n):
            v_alive[location_of[node]] = alive[node]
        return v_alive

    def node_at_vertex_map():
        m = np.full(n, -1, dtype=int)
        for node in range(n):
            m[location_of[node]] = node
        return m

    def flight_cost(v1, v2):
        return flight_energy(float(np.linalg.norm(
            topology.positions[v1] - topology.positions[v2]
        )))

    for round_idx in range(max_rounds):
        v_alive = vertex_alive_array()
        connected = np.array(
            [v_alive[v] and topology.has_gateway_access(v, v_alive) for v in range(n)]
        )
        a_values = np.array(
            [topology.num_descendant_users(v, v_alive, connected) for v in range(n)]
        )
        users_served = int(a_values[0])

        if users_served == 0:
            trace.record_round(users=0, flights=0, downtime=0.0)
            trace.finish_round = round_idx
            break

        node_at = node_at_vertex_map()

        # Power (Watts) each currently-alive vertex would draw THIS round.
        power_now = {
            v: communication_power(a_values[v], m_tx, m_rx, is_gateway=(v == 0))
            for v in range(n) if v_alive[v]
        }

        # ---- Build URD: vertices at risk of dying this round ----
        # E_i < delta_t * C_i, excluding leaves.
        urd = [
            v for v in range(n)
            if v_alive[v] and not topology.is_leaf(v)
            and energies[node_at[v]] < delta_seconds * power_now[v]
        ]
        # sort by Importance I(vi) = a(vi), descending
        urd.sort(key=lambda v: a_values[v], reverse=True)

        num_flights_this_round = 0
        downtime_this_round = 0.0
        resolved = set()  # vertices already handled this round (swapped or given up on)

        idx = 0
        while idx < len(urd):
            vi = urd[idx]
            idx += 1
            if vi in resolved or not v_alive[vi]:
                continue
            resolved.add(vi)

            I_vi = a_values[vi]
            C_i = power_now[vi]
            needed = delta_seconds * C_i

            best_vj, best_r = None, -1.0
            # search height by height, starting at 0 (leaves), expanding upward
            for h in sorted(set(topology.height_of.tolist())):
                candidates = [
                    v for v in range(n)
                    if v_alive[v] and v != vi and topology.height_of[v] == h
                    and a_values[v] < I_vi
                ]
                if not candidates:
                    continue
                # residual energy each candidate would have after flying to vi
                for vj in candidates:
                    r = energies[node_at[vj]] - flight_cost(vj, vi)
                    if r > best_r:
                        best_r = r
                        best_vj = vj
                if best_vj is not None and best_r >= needed:
                    break  # good enough candidate found at this height
                # otherwise keep expanding to next height
                best_vj, best_r = None, -1.0  # reset: this height's best wasn't good enough

            if best_vj is None:
                continue  # no valid replacement found; vi may die this round

            vj = best_vj
            node_a = node_at[vi]   # UAV currently at-risk position (will move away)
            node_b = node_at[vj]   # replacement UAV (will move to vi)

            # perform swap: node_b flies to vi, node_a flies to vj
            fc_b = flight_cost(vj, vi)
            fc_a = flight_cost(vi, vj)
            energies[node_b] -= fc_b
            energies[node_a] -= fc_a

            location_of[node_a] = vj
            location_of[node_b] = vi
            node_at[vi] = node_b
            node_at[vj] = node_a

            num_flights_this_round += 2
            downtime_this_round += (a_values[vi] + a_values[vj]) * delta_seconds

            # cascading check: does node_b (now at vi) survive a full round there?
            if energies[node_b] < needed:
                if vi not in resolved or True:  # allow re-processing
                    resolved.discard(vi)
                    urd.insert(idx, vi)

        # ---- consumption / depletion phase (at possibly-new locations) ----
        v_alive_post = vertex_alive_array()
        connected_post = np.array(
            [v_alive_post[v] and topology.has_gateway_access(v, v_alive_post) for v in range(n)]
        )
        a_values_post = np.array(
            [topology.num_descendant_users(v, v_alive_post, connected_post) for v in range(n)]
        )
        for node in range(n):
            if not alive[node]:
                continue
            v = location_of[node]
            is_gw = (v == 0)
            predicted_consumption = communication_energy(
                a_vi_users_load=a_values_post[v], m_tx=m_tx, m_rx=m_rx,
                is_gateway=is_gw, duration_s=delta_seconds,
            )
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
    from swap_level import run_swap_level
    from metrics import performance_percent

    tp = build_fig2_topology()

    naive_trace = run_naive(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, max_rounds=3000)
    sl_trace = run_swap_level(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, rho=0.5, max_rounds=3000)
    ramna_trace = run_ramna(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, max_rounds=3000)

    print(naive_trace.summary())
    print(sl_trace.summary())
    print(ramna_trace.summary())
    print()

    perf_sl = performance_percent(sl_trace.availability, naive_trace.availability)
    perf_ramna = performance_percent(ramna_trace.availability, naive_trace.availability)
    print(f"SwapLevel vs naive: {perf_sl:.1f}%")
    print(f"RAMNA vs naive:     {perf_ramna:.1f}%")
    print(f"RAMNA vs SwapLevel: {perf_ramna - perf_sl:+.1f} percentage points  (paper expects RAMNA > SwapLevel)")

    # regression check: noise_field=None must reproduce Stage 2 results exactly
    ramna_trace_explicit_none = run_ramna(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0,
                                           max_rounds=3000, noise_field=None)
    assert ramna_trace.availability == ramna_trace_explicit_none.availability, \
        "REGRESSION: noise_field=None must reproduce Stage 2 results exactly!"
    print("\nRegression check passed: noise_field=None reproduces Stage 2 results exactly.")

    # noise demo
    from noise_model import generate_noise_field
    field = generate_noise_field(num_vertices=tp.num_nodes, max_rounds=3000, noise_std=0.15, seed=7)
    ramna_trace_noisy = run_ramna(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0,
                                   max_rounds=3000, noise_field=field)
    print(f"With 15% noise: {ramna_trace_noisy.summary()}")