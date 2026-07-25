from __future__ import annotations
import os
import csv
import time

from topology_generator import generate_topology_set
from naive import run_naive
from swap_level import run_swap_level
from ramna import run_ramna
from metrics import performance_percent


DELTA_SECONDS = 60.0   # round duration, matches paper's chosen delta_t = 1 minute (Section VI-A)
M_TX = 1.0              # Mbps per user, matches paper's Results section item 2
M_RX = 0.0               # uplink-dominated scenario (user -> UAV -> gateway -> Internet)
MAX_ROUNDS = 200_000     # generous safety cap; real runs finish in a few hundred rounds
SWAP_LEVEL_RHO = 0.5     # SwapLevel's threshold fraction (Section VI comparison baseline)

OUTPUT_DIR = "results"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "all_results.csv")


def run_all_experiments():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Generating the 66-topology evaluation set...")
    topologies = generate_topology_set()
    print(f"  -> {len(topologies)} topologies generated.\n")

    rows = []
    start_time = time.time()

    for i, ((num_nodes, tp_idx), tp) in enumerate(sorted(topologies.items())):
        print(f"[{i+1}/{len(topologies)}] Running nodes={num_nodes}, topology={tp_idx} ...", end=" ", flush=True)

        naive_trace = run_naive(tp, delta_seconds=DELTA_SECONDS, m_tx=M_TX, m_rx=M_RX, max_rounds=MAX_ROUNDS)
        sl_trace = run_swap_level(tp, delta_seconds=DELTA_SECONDS, m_tx=M_TX, m_rx=M_RX,
                                   rho=SWAP_LEVEL_RHO, max_rounds=MAX_ROUNDS)
        ramna_trace = run_ramna(tp, delta_seconds=DELTA_SECONDS, m_tx=M_TX, m_rx=M_RX, max_rounds=MAX_ROUNDS)

        naive_avail = naive_trace.availability

        for trace in (naive_trace, sl_trace, ramna_trace):
            perf = performance_percent(trace.availability, naive_avail)
            rows.append({
                "nodes": num_nodes,
                "tp": tp_idx,
                "algorithm": trace.algorithm,
                "availability": trace.availability,
                "finish_round": trace.finish_round,
                "flights": trace.total_flights,
                "downtime": trace.total_downtime,
                "performance_vs_naive": perf,
            })

        print(f"done. (naive={naive_trace.finish_round}rd, "
              f"sl={sl_trace.finish_round}rd/{performance_percent(sl_trace.availability, naive_avail):.1f}%, "
              f"ramna={ramna_trace.finish_round}rd/{performance_percent(ramna_trace.availability, naive_avail):.1f}%)")

    elapsed = time.time() - start_time
    print(f"\nAll {len(topologies)} topologies completed in {elapsed:.1f}s.")

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "nodes", "tp", "algorithm", "availability", "finish_round",
            "flights", "downtime", "performance_vs_naive",
        ])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Results written to {OUTPUT_CSV} ({len(rows)} rows).")
    return rows


if __name__ == "__main__":
    run_all_experiments()