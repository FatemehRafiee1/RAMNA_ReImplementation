import csv, statistics as st
rows = list(csv.DictReader(open('results/all_results.csv')))
ramna = [float(r['performance_vs_naive']) for r in rows if r['algorithm']=='ramna']
sl = [float(r['performance_vs_naive']) for r in rows if r['algorithm']=='swap_level']
diff = [a-b for a,b in zip(ramna, sl)]
print(f"RAMNA vs naive: mean={st.mean(ramna)-100:.1f}%")
print(f"RAMNA vs SwapLevel (pp): mean={st.mean(diff):.1f}, max={max(diff):.1f}")