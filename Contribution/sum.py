import csv, statistics as st
rows = list(csv.DictReader(open('results/noise_sweep.csv')))
levels = sorted(set(float(r['noise_std']) for r in rows))
print(f'{"noise":>7} {"RAMNA vs naive":>16} {"SL vs naive":>13} {"RAMNA vs SL (pp)":>18} {"stderr":>8}')
for lvl in levels:
    ramna = [float(r['performance_vs_naive_mean']) for r in rows if r['algorithm']=='ramna' and float(r['noise_std'])==lvl]
    sl = [float(r['performance_vs_naive_mean']) for r in rows if r['algorithm']=='swap_level' and float(r['noise_std'])==lvl]
    diff = [a-b for a,b in zip(ramna, sl)]
    stderr = st.stdev(diff)/len(diff)**0.5
    print(f'{lvl*100:>6.0f}% {st.mean(ramna)-100:>15.1f}% {st.mean(sl)-100:>12.1f}% {st.mean(diff):>17.1f} {stderr:>7.2f}')