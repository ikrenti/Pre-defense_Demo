"""Revised outputs for the IEEE paper: H1 (MTTD) focus. Reads results_main.csv / table_comparisons.csv."""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

res = pd.read_csv('results_test.csv')
cmp_ = pd.read_csv('table_comparisons.csv')
DEF = ['B0_rule', 'B1_single_RL', 'B2_coevolved']
SH = {'B0_rule': 'B0', 'B1_single_RL': 'B1', 'B2_coevolved': 'B2'}
ATT = ['Loud', 'Quiet', 'Mixed', 'Adaptive']
res['timeout'] = res['timeout'].clip(lower=0)

def pf(p):
    return '$<$0.001' if p < 0.001 else f'{p:.3f}'
def mn(x):
    return x.replace('-', '$-$')

# ---------------- Table: outcomes and MTTD
g = res.groupby(['attacker', 'defender'])
agg = g.agg(mttd_m=('mttd', 'mean'), mttd_s=('mttd', 'std'), mttdd=('mttd_detected', 'mean'),
            det=('det_rate', 'mean'), rw=('red_win', 'mean'), to=('timeout', 'mean')).reset_index()
L = [r'\begin{tabular}{@{}llcccccc@{}}', r'\toprule',
     r'Attacker & Defender & MTTD, censored & MTTD, detected only & Detected & Red wins & Timeout \\',
     r' & & mean (SD) & mean & share & share & share \\', r'\midrule']
for a in ATT:
    for k, dd in enumerate(DEF):
        r = agg[(agg.attacker == a) & (agg.defender == dd)].iloc[0]
        L.append(f'{a if k == 0 else ""} & {SH[dd]} & {r.mttd_m:.2f} ({r.mttd_s:.2f}) & {r.mttdd:.2f} & '
                 f'{r.det:.3f} & {r.rw:.3f} & {r.to:.3f} \\\\')
    if a != ATT[-1]:
        L.append(r'\addlinespace')
L += [r'\bottomrule', r'\end{tabular}']
open('tab_main.tex', 'w').write('\n'.join(L))

# ---------------- Table: paired comparisons, MTTD only
L = [r'\begin{tabular}{@{}llccc@{}}', r'\toprule',
     r'Attacker & Comparison & $\Delta$MTTD, steps [95\% CI] & $d_z$ & $p_\mathrm{Holm}$ \\', r'\midrule']
for a in ATT:
    for k, (x, y, lab) in enumerate([('B2_coevolved', 'B0_rule', 'B2 $-$ B0'), ('B2_coevolved', 'B1_single_RL', 'B2 $-$ B1')]):
        r = cmp_[(cmp_.attacker == a) & (cmp_.metric == 'mttd') & (cmp_.comparison == f'{x} - {y}')].iloc[0]
        ci = mn(f'{r.mean_diff:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]')
        L.append(f'{a if k == 0 else ""} & {lab} & {ci} & {mn(f"{r.dz:+.2f}")} & {pf(r.p_holm)} \\\\')
    if a != ATT[-1]:
        L.append(r'\addlinespace')
L += [r'\bottomrule', r'\end{tabular}']
open('tab_compare.tex', 'w').write('\n'.join(L))

# ---------------- Figure: outcome composition + MTTD
colors = {'B0_rule': '#7f7f7f', 'B1_single_RL': '#1f77b4', 'B2_coevolved': '#d62728'}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=220)
ax = axes[0]
w = 0.26
for k, d in enumerate(DEF):
    for i, a in enumerate(ATT):
        r = agg[(agg.attacker == a) & (agg.defender == d)].iloc[0]
        x = i + (k - 1) * w
        ax.bar(x, r.det, w * 0.92, color='#2ca02c', label='Detected' if (i == 0 and k == 0) else None)
        ax.bar(x, r.rw, w * 0.92, bottom=r.det, color='#d62728', label='Red wins' if (i == 0 and k == 0) else None)
        ax.bar(x, r.to, w * 0.92, bottom=r.det + r.rw, color='#bbbbbb', label='Timeout' if (i == 0 and k == 0) else None)
        ax.text(x, -0.07, SH[d], ha='center', va='top', fontsize=5.5)
ax.set_xticks(range(4)); ax.set_xticklabels(ATT, fontsize=7); ax.tick_params(axis='x', pad=11)
ax.set_ylabel('Share of episodes', fontsize=7); ax.tick_params(axis='y', labelsize=7)
ax.legend(fontsize=6, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.13), frameon=False)
ax.set_ylim(0, 1)
ax = axes[1]
for k, d in enumerate(DEF):
    means, errs = [], []
    for a in ATT:
        v = res[(res.attacker == a) & (res.defender == d)]['mttd'].values
        means.append(v.mean()); errs.append(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    ax.bar(np.arange(4) + (k - 1) * w, means, w * 0.92, yerr=errs, color=colors[d], capsize=2, error_kw=dict(lw=0.7),
           label={'B0_rule': 'B0 rule-based', 'B1_single_RL': 'B1 single-agent RL', 'B2_coevolved': 'B2 co-evolved'}[d])
ax.set_yscale('log'); ax.set_yticks([2, 3, 5, 10, 20])
ax.yaxis.set_major_formatter(mt.ScalarFormatter()); ax.yaxis.set_minor_formatter(mt.NullFormatter())
ax.set_xticks(range(4)); ax.set_xticklabels(ATT, fontsize=7); ax.tick_params(axis='y', labelsize=7)
ax.set_ylabel('MTTD, censored (steps, log scale)', fontsize=7)
ax.legend(fontsize=6, loc='upper left', frameon=False)
ax.grid(axis='y', alpha=0.25)
fig.tight_layout()
fig.savefig('fig_main.pdf'); fig.savefig('fig_main.png')
print(open('tab_main.tex').read()); print(open('tab_compare.tex').read())
