#!/usr/bin/env python
"""
Sweep Se from 0.05 to 0.97, observe predicted bin and confidence.
Plot the result to show bimodal confidence pattern.
"""
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt

import builtins
_print = builtins.print
def print(*a, **k):
    k['flush'] = True
    _print(*a, **k)

FEATURE_COLS = [
    'Q05', 'Q10', 'Q25', 'Q75', 'mean', 'std', 'range', 'CV', 'skewness',
    'autocorr_lag1', 'n_wetting', 'drydown_slope',
    'raw_mean_theta', 'dryness_ratio',
    'precip_total', 'precip_days', 'precip_mean', 'et_mean',
    'max_dry_spell', 'mean_dry_spell', 'net_flux', 'qsurf_std',
    'tp_mean', 'tp_std', 'tp_max', 'aridity_index',
    'theta_s', 'theta_r', 'alpha', 'n_vg', 'Ks'
]

print("Loading model...")
model = pickle.load(open('/path/to/project/wtd_pipeline/output/model/model.pkl', 'rb'))
print("Loaded.")

# Use the same bad pixel as baseline (keep non-SM features fixed)
df = pd.read_csv('/path/to/project/wtd_pipeline/output/wtd/wtd_oct_2024.csv')
conf_deep = df[(df['confidence'] >= 0.6) & (df['zb_pred'] == 10.0)]
bad = conf_deep.iloc[0]

X_base = bad[FEATURE_COLS].values.astype(np.float32).reshape(1, -1).copy()
for feat in ['precip_total', 'precip_days', 'net_flux']:
    X_base[0, FEATURE_COLS.index(feat)] /= 31
for feat in ['max_dry_spell', 'mean_dry_spell']:
    X_base[0, FEATURE_COLS.index(feat)] /= 92
X_base[0, FEATURE_COLS.index('n_wetting')] /= 31

# Training Se statistics by bin (from earlier analysis)
# bin 0 (0.1m): Se=0.971, bin 5 (0.6m): Se=0.833, bin 10 (1.1m): Se=0.733
# bin 30 (3.1m): Se=0.567, bin 50 (5.1m): Se=0.556, bin 99 (10.0m): Se=0.555
# Approximate quantile ratios relative to mean Se:
# Q05/mean ~ 0.67, Q10/mean ~ 0.72, Q25/mean ~ 0.83, Q75/mean ~ 1.15

# Sweep Se from 0.05 to 0.97
se_values = np.arange(0.03, 0.98, 0.02)
results = []

for se_val in se_values:
    X_sweep = X_base.copy()
    X_sweep[0, FEATURE_COLS.index('mean')] = se_val
    X_sweep[0, FEATURE_COLS.index('Q05')] = se_val * 0.67
    X_sweep[0, FEATURE_COLS.index('Q10')] = se_val * 0.72
    X_sweep[0, FEATURE_COLS.index('Q25')] = se_val * 0.83
    X_sweep[0, FEATURE_COLS.index('Q75')] = min(1.0, se_val * 1.15)
    X_sweep[0, FEATURE_COLS.index('std')] = se_val * 0.22
    X_sweep[0, FEATURE_COLS.index('range')] = se_val * 0.72
    X_sweep[0, FEATURE_COLS.index('CV')] = 0.22  # roughly constant
    X_sweep[0, FEATURE_COLS.index('raw_mean_theta')] = se_val * 0.54  # approx
    X_sweep[0, FEATURE_COLS.index('dryness_ratio')] = se_val

    proba = model.predict_proba(X_sweep)[0]
    pred_bin = np.argmax(proba)
    lo, hi = max(0, pred_bin - 2), min(99, pred_bin + 2)
    conf = proba[lo:hi+1].sum()
    zb = pred_bin * 0.1 + 0.1

    results.append({
        'se': se_val, 'pred_bin': pred_bin, 'zb': zb, 'conf': conf,
        'p_0_9': proba[:10].sum(), 'p_10_29': proba[10:30].sum(),
        'p_30_69': proba[30:70].sum(), 'p_70_99': proba[70:].sum(),
    })

results = pd.DataFrame(results)

print(f"\n{'Se':>6s}  {'bin':>4s}  {'zb(m)':>6s}  {'conf':>6s}  {'P(0-1m)':>7s}  {'P(1-3m)':>7s}  {'P(3-7m)':>7s}  {'P(7-10m)':>8s}")
for _, r in results.iterrows():
    print(f"{r['se']:6.2f}  {int(r['pred_bin']):4d}  {r['zb']:6.1f}  {r['conf']:6.3f}  {r['p_0_9']:7.3f}  {r['p_10_29']:7.3f}  {r['p_30_69']:7.3f}  {r['p_70_99']:8.3f}")

fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# (a) Predicted WTD vs Se
ax = axes[0]
ax.scatter(results['se'], results['zb'], c=results['conf'], cmap='RdYlGn',
           vmin=0, vmax=1, s=40, edgecolors='black', linewidths=0.5, zorder=3)
ax.set_ylabel('Predicted WTD (m)', fontsize=12)
ax.set_title('(a) Predicted WTD vs Se', fontsize=12, fontweight='bold', loc='left')
ax.invert_yaxis()
ax.axhline(3.0, color='gray', ls='--', lw=0.8, alpha=0.5)
ax.text(0.02, 3.2, 'Se indistinguishable beyond ~3m', fontsize=8, color='gray')

sm = plt.cm.ScalarMappable(cmap='RdYlGn', norm=plt.Normalize(0, 1))
cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
cbar.set_label('Confidence', fontsize=10)

# Shade training Se range for deep bins
ax.axvspan(0.37, 0.75, alpha=0.1, color='blue', label='Training Se range (deep bins)')
ax.legend(fontsize=8, loc='lower left')

# (b) Confidence vs Se
ax = axes[1]
ax.plot(results['se'], results['conf'], 'k-o', ms=4, lw=1.5)
ax.axhline(0.6, color='red', ls='--', lw=1, label='Confidence threshold (0.6)')
ax.set_xlabel('Effective Saturation (Se)', fontsize=12)
ax.set_ylabel('Confidence', fontsize=12)
ax.set_title('(b) Confidence vs Se', fontsize=12, fontweight='bold', loc='left')
ax.set_ylim(0, 1)

ax.axvspan(0.37, 0.75, alpha=0.1, color='blue', label='Training Se range (deep bins)')
ax.axvspan(0, 0.37, alpha=0.1, color='red', label='OOD low Se (frozen/dry)')
ax.legend(fontsize=8, loc='upper left')

plt.tight_layout()
out_path = '/path/to/project/wtd_pipeline/figures/se_sweep_confidence.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {out_path}")
print("Done!")
