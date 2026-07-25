from __future__ import annotations
import os
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_CSV = "results/all_results.csv"
FIG_DIR = "results/figures"


def fig9_5uav_bar(df: pd.DataFrame):
    d5 = df[df["nodes"] == 5]
    ramna = d5[d5["algorithm"] == "ramna"].sort_values("tp")
    sl = d5[d5["algorithm"] == "swap_level"].sort_values("tp")

    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.35
    x = ramna["tp"].values
    ax.bar(x - width/2, ramna["performance_vs_naive"], width, label="RAMNA", color="#4C72B0")
    ax.bar(x + width/2, sl["performance_vs_naive"], width, label="Swap Level", color="#DD8452")
    ax.axhline(100, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Topology ID")
    ax.set_ylabel("Performance (%)")
    ax.set_title("RAMNA vs SwapLevel across 5-UAV topologies (cf. paper Fig. 9)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig9_5uav_bar.png"), dpi=150)
    plt.close(fig)


def fig10_scalability_box(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    algos = ["ramna", "swap_level"]
    colors = {"ramna": "#4C72B0", "swap_level": "#DD8452"}
    node_sizes = sorted(df["nodes"].unique())
    positions_base = {n: i for i, n in enumerate(node_sizes)}
    offset = {"ramna": -0.18, "swap_level": 0.18}

    for algo in algos:
        data = [df[(df["nodes"] == n) & (df["algorithm"] == algo)]["performance_vs_naive"].values
                for n in node_sizes]
        pos = [positions_base[n] + offset[algo] for n in node_sizes]
        bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True,
                         boxprops=dict(facecolor=colors[algo], alpha=0.7))

    ax.set_xticks(list(positions_base.values()))
    ax.set_xticklabels(node_sizes)
    ax.set_xlabel("Number of UAVs")
    ax.set_ylabel("Performance (%)")
    ax.set_title("RAMNA and SwapLevel scalability with fleet size (cf. paper Fig. 10)")
    # manual legend
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=colors["ramna"], label="RAMNA"),
                        Patch(facecolor=colors["swap_level"], label="Swap Level")])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig10_scalability_box.png"), dpi=150)
    plt.close(fig)


def fig11_users_over_time(seed_num_nodes=10, seed_tp_idx=2):
    """
    Re-simulates ONE topology (default: the 10-UAV #2 case, which had
    the best RAMNA-vs-naive margin in our run) to get round-by-round
    users_served traces for naive/swap_level/ramna, and plots them
    together -- mirroring paper Fig. 11's "staircase" comparison.
    """
    from topology_generator import generate_topology_set
    from naive import run_naive
    from swap_level import run_swap_level
    from ramna import run_ramna

    topologies = generate_topology_set()
    tp = topologies[(seed_num_nodes, seed_tp_idx)]

    naive_trace = run_naive(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, max_rounds=200_000)
    sl_trace = run_swap_level(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, rho=0.5, max_rounds=200_000)
    ramna_trace = run_ramna(tp, delta_seconds=60.0, m_tx=1.0, m_rx=0.0, max_rounds=200_000)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.step(range(len(naive_trace.users_served)), naive_trace.users_served,
             where="post", label="Naive", color="gray", linewidth=1.5)
    ax.step(range(len(sl_trace.users_served)), sl_trace.users_served,
             where="post", label="Swap Level", color="#DD8452", linewidth=1.5)
    ax.step(range(len(ramna_trace.users_served)), ramna_trace.users_served,
             where="post", label="RAMNA", color="#4C72B0", linewidth=1.5)
    ax.set_xlabel("Round")
    ax.set_ylabel("Users served")
    ax.set_title(f"Users served over time -- {seed_num_nodes}-UAV topology #{seed_tp_idx} (cf. paper Fig. 11)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig11_users_over_time.png"), dpi=150)
    plt.close(fig)

    print(f"Fig. 11 data: naive finished at round {naive_trace.finish_round}, "
          f"swap_level at {sl_trace.finish_round}, ramna at {ramna_trace.finish_round}")


def fig12_downtime_box(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    algos = ["ramna", "swap_level"]
    colors = {"ramna": "#4C72B0", "swap_level": "#DD8452"}
    node_sizes = sorted(df["nodes"].unique())
    positions_base = {n: i for i, n in enumerate(node_sizes)}
    offset = {"ramna": -0.18, "swap_level": 0.18}

    for algo in algos:
        data = [df[(df["nodes"] == n) & (df["algorithm"] == algo)]["downtime"].values
                for n in node_sizes]
        pos = [positions_base[n] + offset[algo] for n in node_sizes]
        ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True,
                   boxprops=dict(facecolor=colors[algo], alpha=0.7))

    ax.set_xticks(list(positions_base.values()))
    ax.set_xticklabels(node_sizes)
    ax.set_xlabel("Number of UAVs")
    ax.set_ylabel("Downtime (seconds)")
    ax.set_title("Downtime comparison (cf. paper Fig. 12)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=colors["ramna"], label="RAMNA"),
                        Patch(facecolor=colors["swap_level"], label="Swap Level")])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig12_downtime_box.png"), dpi=150)
    plt.close(fig)


def fig13_flights_box(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    algos = ["ramna", "swap_level"]
    colors = {"ramna": "#4C72B0", "swap_level": "#DD8452"}
    node_sizes = sorted(df["nodes"].unique())
    positions_base = {n: i for i, n in enumerate(node_sizes)}
    offset = {"ramna": -0.18, "swap_level": 0.18}

    for algo in algos:
        data = [df[(df["nodes"] == n) & (df["algorithm"] == algo)]["flights"].values
                for n in node_sizes]
        pos = [positions_base[n] + offset[algo] for n in node_sizes]
        ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True,
                   boxprops=dict(facecolor=colors[algo], alpha=0.7))

    ax.set_xticks(list(positions_base.values()))
    ax.set_xticklabels(node_sizes)
    ax.set_xlabel("Number of UAVs")
    ax.set_ylabel("Number of flights")
    ax.set_title("Flight count comparison (cf. paper Fig. 13)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=colors["ramna"], label="RAMNA"),
                        Patch(facecolor=colors["swap_level"], label="Swap Level")])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig13_flights_box.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    df = pd.read_csv(RESULTS_CSV)

    print("Generating fig9_5uav_bar.png ...")
    fig9_5uav_bar(df)

    print("Generating fig10_scalability_box.png ...")
    fig10_scalability_box(df)

    print("Generating fig11_users_over_time.png (re-simulating one topology) ...")
    fig11_users_over_time()

    print("Generating fig12_downtime_box.png ...")
    fig12_downtime_box(df)

    print("Generating fig13_flights_box.png ...")
    fig13_flights_box(df)

    print(f"\nAll figures saved to {FIG_DIR}/")