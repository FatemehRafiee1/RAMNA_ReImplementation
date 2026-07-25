from __future__ import annotations
import pandas as pd

RESULTS_CSV = "results/all_results.csv"


def load_results() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_CSV)
    return df


def summarize(df: pd.DataFrame):
    ramna = df[df["algorithm"] == "ramna"].reset_index(drop=True)
    sl = df[df["algorithm"] == "swap_level"].reset_index(drop=True)

    # sanity: same topology ordering in both slices (needed to subtract row-wise)
    assert list(ramna[["nodes", "tp"]].itertuples(index=False)) == \
           list(sl[["nodes", "tp"]].itertuples(index=False)), \
           "Row order mismatch between ramna/swap_level slices -- check CSV integrity."

    ramna_vs_naive = ramna["performance_vs_naive"] - 100.0       # percent improvement over naive
    ramna_vs_sl_pp = ramna["performance_vs_naive"].values - sl["performance_vs_naive"].values

    print("=" * 70)
    print("OVERALL (all 66 topologies)")
    print("=" * 70)
    print(f"RAMNA improvement over naive (%):")
    print(f"    mean={ramna_vs_naive.mean():6.1f}%  min={ramna_vs_naive.min():6.1f}%  "
          f"max={ramna_vs_naive.max():6.1f}%  median={ramna_vs_naive.median():6.1f}%")
    print(f"RAMNA vs SwapLevel (percentage points):")
    print(f"    mean={ramna_vs_sl_pp.mean():6.1f}pp  min={ramna_vs_sl_pp.min():6.1f}pp  "
          f"max={ramna_vs_sl_pp.max():6.1f}pp  median={pd.Series(ramna_vs_sl_pp).median():6.1f}pp")
    print()
    print("Paper reports: RAMNA vs naive 85.5%-175.9% (10-UAV best case); "
          "RAMNA vs SwapLevel avg 12.8pp, up to 23.8pp")

    print()
    print("=" * 70)
    print("5-UAV SUBSET ONLY (16 topologies)")
    print("=" * 70)
    mask5 = ramna["nodes"] == 5
    r5 = ramna_vs_naive[mask5.values]
    pp5 = pd.Series(ramna_vs_sl_pp)[mask5.values]
    print(f"RAMNA improvement over naive (%): mean={r5.mean():6.1f}%  min={r5.min():6.1f}%  max={r5.max():6.1f}%")
    print(f"RAMNA vs SwapLevel (pp):          mean={pp5.mean():6.1f}pp min={pp5.min():6.1f}pp max={pp5.max():6.1f}pp")
    print()
    print("Paper reports (5-UAV): RAMNA vs naive avg 49.8%; RAMNA vs SwapLevel avg 10.3pp")

    print()
    print("=" * 70)
    print("PERFORMANCE BY FLEET SIZE (mirrors paper's Fig. 10 trend)")
    print("=" * 70)
    ramna_c = ramna.copy()
    ramna_c["vs_naive_pct"] = ramna_vs_naive.values
    ramna_c["vs_sl_pp"] = ramna_vs_sl_pp
    by_size = ramna_c.groupby("nodes")[["vs_naive_pct", "vs_sl_pp", "flights", "downtime"]].mean()
    print(by_size.round(1))

    print()
    print("=" * 70)
    print("FLIGHT COUNT & DOWNTIME COMPARISON (mirrors paper's Fig. 12/13)")
    print("=" * 70)
    flights_cmp = df.groupby(["nodes", "algorithm"])["flights"].mean().unstack()
    downtime_cmp = df.groupby(["nodes", "algorithm"])["downtime"].mean().unstack()
    print("\nMean flights per topology, by algorithm and fleet size:")
    print(flights_cmp.round(1))
    print("\nMean downtime (seconds) per topology, by algorithm and fleet size:")
    print(downtime_cmp.round(1))


if __name__ == "__main__":
    df = load_results()
    summarize(df)