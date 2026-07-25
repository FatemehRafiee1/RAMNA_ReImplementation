from __future__ import annotations
import os
import csv
import statistics as st
import matplotlib.pyplot as plt

NOISE_SWEEP_CSV = "results/noise_sweep.csv"
FIG_DIR = "results/figures"


def load_aggregated():
    rows = list(csv.DictReader(open(NOISE_SWEEP_CSV)))
    for r in rows:
        r["noise_std"] = float(r["noise_std"])
        r["nodes"] = int(r["nodes"])
        r["tp"] = int(r["tp"])
        r["performance_vs_naive_mean"] = float(r["performance_vs_naive_mean"])
        r["performance_vs_naive_std"] = float(r["performance_vs_naive_std"])
        r["num_reps"] = int(r["num_reps"])
    return rows


def compute_summary(rows):
    """
    For each (noise_std, algorithm), average performance_vs_naive_mean
    across all 66 topologies, and compute the standard error of that
    mean (using the across-topology spread, which is the relevant
    uncertainty for "how does the typical topology behave").
    """
    levels = sorted(set(r["noise_std"] for r in rows))
    summary = {}  # (noise_std, algorithm) -> (mean, stderr, n)
    for lvl in levels:
        for algo in ("naive", "swap_level", "ramna"):
            vals = [r["performance_vs_naive_mean"] for r in rows
                    if r["noise_std"] == lvl and r["algorithm"] == algo]
            mean = st.mean(vals)
            stderr = (st.stdev(vals) / len(vals) ** 0.5) if len(vals) > 1 else 0.0
            summary[(lvl, algo)] = (mean, stderr, len(vals))
    return levels, summary


def fig14_noise_sensitivity(rows):
    levels, summary = compute_summary(rows)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"ramna": "#4C72B0", "swap_level": "#DD8452", "naive": "gray"}
    labels = {"ramna": "RAMNA", "swap_level": "Swap Level", "naive": "Naive"}

    for algo in ("ramna", "swap_level", "naive"):
        means = [summary[(lvl, algo)][0] for lvl in levels]
        errs = [summary[(lvl, algo)][1] for lvl in levels]
        ax.errorbar([l * 100 for l in levels], means, yerr=errs,
                    marker="o", capsize=4, label=labels[algo], color=colors[algo])

    ax.set_xlabel("Prediction noise, std(ε) (% of nominal consumption)")
    ax.set_ylabel("Performance vs naive (%)")
    ax.set_title("Availability performance vs. prediction noise\n(error bars: standard error across 66 topologies)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig14_noise_sensitivity.png"), dpi=150)
    plt.close(fig)


def fig15_ramna_vs_sl_gap(rows):
    levels, summary = compute_summary(rows)

    # per-topology RAMNA-vs-SwapLevel gap, to get a proper paired stderr
    gap_means, gap_errs = [], []
    for lvl in levels:
        ramna_vals = {(r["nodes"], r["tp"]): r["performance_vs_naive_mean"]
                      for r in rows if r["noise_std"] == lvl and r["algorithm"] == "ramna"}
        sl_vals = {(r["nodes"], r["tp"]): r["performance_vs_naive_mean"]
                   for r in rows if r["noise_std"] == lvl and r["algorithm"] == "swap_level"}
        diffs = [ramna_vals[k] - sl_vals[k] for k in ramna_vals]
        gap_means.append(st.mean(diffs))
        gap_errs.append(st.stdev(diffs) / len(diffs) ** 0.5)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar([l * 100 for l in levels], gap_means, yerr=gap_errs,
                marker="o", capsize=4, color="#4C72B0", linewidth=2)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Prediction noise, std(ε) (% of nominal consumption)")
    ax.set_ylabel("RAMNA advantage over SwapLevel (percentage points)")
    ax.set_title("RAMNA's edge over SwapLevel shrinks under prediction uncertainty\n"
                  "(error bars: standard error across 66 topologies, paired per-topology)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig15_ramna_vs_sl_gap.png"), dpi=150)
    plt.close(fig)

    print("RAMNA vs SwapLevel gap by noise level:")
    for lvl, mean, err in zip(levels, gap_means, gap_errs):
        print(f"  noise={lvl*100:5.0f}%  gap={mean:6.1f}pp  stderr={err:.2f}")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    rows = load_aggregated()

    print("Generating fig14_noise_sensitivity.png ...")
    fig14_noise_sensitivity(rows)

    print("Generating fig15_ramna_vs_sl_gap.png ...")
    fig15_ramna_vs_sl_gap(rows)

    print(f"\nFigures saved to {FIG_DIR}/")