import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

res = pd.read_csv('results_main.csv')
tr = pd.read_csv('trace_main.csv')
DEF = ['B0_rule', 'B1_single_RL', 'B2_coevolved']
ATT = ['Loud', 'Quiet', 'Mixed', 'Adaptive']
LAB = {'B0_rule': 'B0 rule-based', 'B1_single_RL': 'B1 single-agent RL', 'B2_coevolved': 'B2 co-evolved'}
n = res.seed.nunique()
print('seeds:', n)

# ------------------------------------------------ descriptive table
desc = (res.groupby(['attacker', 'defender'])
        .agg(mttd_m=('mttd', 'mean'), mttd_s=('mttd', 'std'),
             mttdd_m=('mttd_detected', 'mean'),
             det_m=('det_rate', 'mean'), det_s=('det_rate', 'std'),
             rw_m=('red_win', 'mean'), to_m=('timeout', 'mean')).reset_index())
desc.to_csv('table_descriptive.csv', index=False)
print(desc.round(3).to_string())

# ------------------------------------------------ paired comparisons
pairs = [('B2_coevolved', 'B0_rule'), ('B2_coevolved', 'B1_single_RL'), ('B1_single_RL', 'B0_rule')]
metrics = ['mttd', 'det_rate']
rows = []
for att in ATT:
    sub = res[res.attacker == att].pivot(index='seed', columns='defender')
    for m in metrics:
        for a, b in pairs:
            d = (sub[(m, a)] - sub[(m, b)]).values
            t, p = stats.ttest_1samp(d, 0.0)
            try:
                w = stats.wilcoxon(d).pvalue
            except ValueError:
                w = np.nan
            se = d.std(ddof=1) / np.sqrt(len(d))
            tcrit = stats.t.ppf(0.975, len(d) - 1)
            sw = stats.shapiro(d).pvalue if d.std() > 0 else np.nan
            rows.append(dict(attacker=att, metric=m, comparison=f'{a} - {b}',
                             mean_diff=d.mean(), ci_lo=d.mean() - tcrit * se, ci_hi=d.mean() + tcrit * se,
                             dz=d.mean() / d.std(ddof=1), p_t=p, p_wilcoxon=w, shapiro_p=sw))
cmp_ = pd.DataFrame(rows)
cmp_['p_holm'] = multipletests(cmp_.p_t, method='holm')[1]
cmp_['p_wilcoxon_holm'] = multipletests(cmp_.p_wilcoxon.fillna(1.0), method='holm')[1]
cmp_.to_csv('table_comparisons.csv', index=False)
pd.set_option('display.width', 250)
print(cmp_.round(4).to_string())

# ------------------------------------------------ H3: stability of co-evolution
g = tr.groupby('round').agg(det_new=('det_vs_new_red', 'mean'), det_new_sd=('det_vs_new_red', 'std'),
                            det_prev=('det_vs_prev_red', 'mean'), det_prev_sd=('det_vs_prev_red', 'std'))
print(g.round(3))
early = tr[tr['round'] <= 4].groupby('seed').det_vs_new_red.std(ddof=1)
late = tr[tr['round'] >= 5].groupby('seed').det_vs_new_red.std(ddof=1)
t_h3, p_h3 = stats.ttest_rel(late.values, early.values)
w_h3 = stats.wilcoxon(late.values - early.values).pvalue
print(f'H3 within-seed SD of det_vs_new_red: early {early.mean():.4f}, late {late.mean():.4f}, '
      f'paired t p={p_h3:.4f}, wilcoxon p={w_h3:.4f}')
slope = tr.groupby('seed').apply(lambda d: stats.linregress(d['round'], d.det_vs_new_red).slope)
print('mean within-seed slope of det_vs_new_red over rounds:', slope.mean(),
      stats.ttest_1samp(slope, 0).pvalue)
slope_prev = tr.groupby('seed').apply(lambda d: stats.linregress(d['round'], d.det_vs_prev_red).slope)
print('mean within-seed slope of det_vs_prev_red over rounds:', slope_prev.mean(),
      stats.ttest_1samp(slope_prev, 0).pvalue)
pd.DataFrame(dict(stat=['early_sd', 'late_sd', 'p_t', 'p_w', 'slope_new', 'slope_new_p', 'slope_prev', 'slope_prev_p'],
                  value=[early.mean(), late.mean(), p_h3, w_h3, slope.mean(), stats.ttest_1samp(slope, 0).pvalue,
                         slope_prev.mean(), stats.ttest_1samp(slope_prev, 0).pvalue])).to_csv('table_h3.csv', index=False)

# ------------------------------------------------ figures
colors = {'B0_rule': '#7f7f7f', 'B1_single_RL': '#1f77b4', 'B2_coevolved': '#d62728'}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=200)
for ax, m, yl in [(axes[0], 'det_rate', 'Detection rate (before crown-jewel loss)'),
                  (axes[1], 'mttd', 'MTTD (steps, censored)')]:
    w = 0.26
    for k, d in enumerate(DEF):
        means, errs = [], []
        for att in ATT:
            v = res[(res.attacker == att) & (res.defender == d)][m].values
            means.append(v.mean())
            errs.append(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
        ax.bar(np.arange(4) + (k - 1) * w, means, w, yerr=errs, color=colors[d], label=LAB[d], capsize=2,
               error_kw=dict(lw=0.8))
    ax.set_xticks(range(4))
    ax.set_xticklabels(ATT, fontsize=8)
    ax.set_ylabel(yl, fontsize=8)
    ax.tick_params(axis='y', labelsize=8)
    ax.grid(axis='y', alpha=0.25)
axes[1].set_yscale('log')
import matplotlib.ticker as mt
axes[1].set_yticks([2, 3, 5, 10, 20])
axes[1].yaxis.set_major_formatter(mt.ScalarFormatter())
axes[1].yaxis.set_minor_formatter(mt.NullFormatter())
axes[0].legend(fontsize=6.5, loc='lower left')
fig.tight_layout()
fig.savefig('fig_main.pdf')
fig.savefig('fig_main.png')

fig2, ax2 = plt.subplots(figsize=(3.4, 2.5), dpi=200)
x = g.index.values
ax2.plot(x, g.det_prev, '-o', ms=3, color='#1f77b4', label='vs. previous red $\\pi^R_{r-1}$')
ax2.fill_between(x, g.det_prev - g.det_prev_sd, g.det_prev + g.det_prev_sd, color='#1f77b4', alpha=0.15)
ax2.plot(x, g.det_new, '-s', ms=3, color='#d62728', label='vs. updated red $\\pi^R_{r}$')
ax2.fill_between(x, g.det_new - g.det_new_sd, g.det_new + g.det_new_sd, color='#d62728', alpha=0.15)
ax2.set_xlabel('Co-evolution round $r$', fontsize=8)
ax2.set_ylabel('Blue detection rate', fontsize=8)
ax2.tick_params(labelsize=8)
ax2.set_ylim(0, 1)
ax2.grid(alpha=0.25)
ax2.legend(fontsize=6.5, loc='lower left')
fig2.tight_layout()
fig2.savefig('fig_coevo_main.pdf')
fig2.savefig('fig_coevo_main.png')
print('figures saved')
