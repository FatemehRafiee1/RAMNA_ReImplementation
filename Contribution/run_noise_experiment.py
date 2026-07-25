from __future__ import annotations
import os
import csv
import time
import statistics as st

from topology_generator import generate_topology_set
from naive import run_naive
from swap_level import run_swap_level
from ramna import run_ramna
from metrics import performance_percent
from noise_model import generate_noise_field


DELTA_SECONDS = 60.0
M_TX = 1.0
M_RX = 0.0
MAX_ROUNDS = 200_000
SWAP_LEVEL_RHO = 0.5

# Noise levels to sweep. 0.0 reproduces our exact Stage 2 baseline
# (sanity anchor point, no repetition needed -- it's deterministic).
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]
NUM_SEED_REPS = 5

NOISE_FIELD_SEED_BASE = 5000  # separate seed space from topology generation (1000+)

OUTPUT_DIR = "results"
RAW_CSV = os.path.join(OUTPUT_DIR, "noise_sweep_raw.csv")
AGG_CSV = os.path.join(OUTPUT_DIR, "noise_sweep.csv")


def run_noise_sweep():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Generating the 66-topology evaluation set (same as Stage 2)...")
    topologies = generate_topology_set()
    print(f"  -> {len(topologies)} topologies generated.\n")

    raw_rows = []
    start_time = time.time()

    # total work units for progress reporting
    total_conditions = len(topologies) * len(NOISE_LEVELS)
    condition_count = 0

    for noise_std in NOISE_LEVELS:
        reps = 1 if noise_std == 0.0 else NUM_SEED_REPS
        print(f"\n=== Noise level: {noise_std*100:.0f}% ({reps} repetition{'s' if reps > 1 else ''}) ===")

        for (num_nodes, tp_idx), tp in sorted(topologies.items()):
            condition_count += 1

            for rep in range(reps):
                seed = (NOISE_FIELD_SEED_BASE
                        + hash((num_nodes, tp_idx, noise_std, rep)) % 1_000_000)

                if noise_std == 0.0:
                    noise_field = None  # exact Stage 2 behavior
                else:
                    noise_field = generate_noise_field(
                        num_vertices=tp.num_nodes, max_rounds=MAX_ROUNDS,
                        noise_std=noise_std, seed=seed,
                    )

                naive_trace = run_naive(tp, delta_seconds=DELTA_SECONDS, m_tx=M_TX, m_rx=M_RX,
                                         max_rounds=MAX_ROUNDS, noise_field=noise_field)
                sl_trace = run_swap_level(tp, delta_seconds=DELTA_SECONDS, m_tx=M_TX, m_rx=M_RX,
                                           rho=SWAP_LEVEL_RHO, max_rounds=MAX_ROUNDS, noise_field=noise_field)
                ramna_trace = run_ramna(tp, delta_seconds=DELTA_SECONDS, m_tx=M_TX, m_rx=M_RX,
                                         max_rounds=MAX_ROUNDS, noise_field=noise_field)

                naive_avail = naive_trace.availability
                if naive_avail == 0:
                    print(f"  WARNING: naive availability is 0 for nodes={num_nodes} tp={tp_idx} "
                          f"noise={noise_std} rep={rep} -- skipping this repetition")
                    continue

                for trace in (naive_trace, sl_trace, ramna_trace):
                    perf = performance_percent(trace.availability, naive_avail)
                    raw_rows.append({
                        "noise_std": noise_std,
                        "rep": rep,
                        "nodes": num_nodes,
                        "tp": tp_idx,
                        "algorithm": trace.algorithm,
                        "availability": trace.availability,
                        "finish_round": trace.finish_round,
                        "flights": trace.total_flights,
                        "downtime": trace.total_downtime,
                        "performance_vs_naive": perf,
                    })

            if condition_count % 22 == 0:
                elapsed = time.time() - start_time
                print(f"  ... {condition_count}/{total_conditions} topology-conditions done ({elapsed:.1f}s elapsed)")

    elapsed = time.time() - start_time
    print(f"\nAll {total_conditions} topology-conditions across {len(NOISE_LEVELS)} noise levels "
          f"completed in {elapsed:.1f}s ({len(raw_rows)} total algorithm-runs).")

    # ---- write raw (per-repetition) results ----
    with open(RAW_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "noise_std", "rep", "nodes", "tp", "algorithm", "availability",
            "finish_round", "flights", "downtime", "performance_vs_naive",
        ])
        writer.writeheader()
        writer.writerows(raw_rows)
    print(f"Raw results written to {RAW_CSV} ({len(raw_rows)} rows).")

    # ---- aggregate across repetitions: mean + std per (noise, nodes, tp, algorithm) ----
    groups = {}
    for row in raw_rows:
        key = (row["noise_std"], row["nodes"], row["tp"], row["algorithm"])
        groups.setdefault(key, []).append(row)

    agg_rows = []
    for (noise_std, nodes, tp, algorithm), group in sorted(groups.items()):
        perf_values = [g["performance_vs_naive"] for g in group]
        avail_values = [g["availability"] for g in group]
        flights_values = [g["flights"] for g in group]
        downtime_values = [g["downtime"] for g in group]
        agg_rows.append({
            "noise_std": noise_std,
            "nodes": nodes,
            "tp": tp,
            "algorithm": algorithm,
            "num_reps": len(group),
            "performance_vs_naive_mean": st.mean(perf_values),
            "performance_vs_naive_std": st.stdev(perf_values) if len(perf_values) > 1 else 0.0,
            "availability_mean": st.mean(avail_values),
            "flights_mean": st.mean(flights_values),
            "downtime_mean": st.mean(downtime_values),
        })

    with open(AGG_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "noise_std", "nodes", "tp", "algorithm", "num_reps",
            "performance_vs_naive_mean", "performance_vs_naive_std",
            "availability_mean", "flights_mean", "downtime_mean",
        ])
        writer.writeheader()
        writer.writerows(agg_rows)
    print(f"Aggregated results written to {AGG_CSV} ({len(agg_rows)} rows).")

    return raw_rows, agg_rows


if __name__ == "__main__":
    run_noise_sweep()