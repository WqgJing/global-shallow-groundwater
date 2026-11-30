#!/usr/bin/env python
"""
Trace XGBoost decision for a specific bad pixel (confident+deep) vs
a training sample at similar and different Se levels.

Goal: confirm or refute the hypothesis that low Se → monotonic extrapolation → bin 99.
"""
import numpy as np
import pickle
import pandas as pd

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
booster = model.get_booster()
print(f"  Trees: {booster.num_boosted_rounds()}, Classes: 100")

# 1. Pick one bad pixel from Oct confident+deep
df = pd.read_csv('/path/to/project/wtd_pipeline/output/wtd/wtd_oct_2024.csv')
conf_deep = df[(df['confidence'] >= 0.6) & (df['zb_pred'] == 10.0)]
bad = conf_deep.iloc[0]  # pick first one

print(f"\n{'='*70}")
print(f"BAD PIXEL: lat={bad['lat']:.2f}, lon={bad['lon']:.2f}")
print(f"  zb_pred={bad['zb_pred']:.1f}m, confidence={bad['confidence']:.3f}")
print(f"{'='*70}")

X_bad = bad[FEATURE_COLS].values.astype(np.float32).reshape(1, -1).copy()
for feat in ['precip_total', 'precip_days', 'net_flux']:
    X_bad[0, FEATURE_COLS.index(feat)] /= 31
for feat in ['max_dry_spell', 'mean_dry_spell']:
    X_bad[0, FEATURE_COLS.index(feat)] /= 92
X_bad[0, FEATURE_COLS.index('n_wetting')] /= 31

print("\nNormalized features:")
for i, f in enumerate(FEATURE_COLS):
    print(f"  {f:>20s} = {X_bad[0, i]:.6f}")

# 2. Get predict_proba for bad pixel
proba_bad = model.predict_proba(X_bad)[0]
pred_bin = np.argmax(proba_bad)
lo, hi = max(0, pred_bin - 2), min(99, pred_bin + 2)
conf = proba_bad[lo:hi+1].sum()

print(f"\nPredict_proba for bad pixel:")
print(f"  Predicted bin: {pred_bin} (zb={pred_bin*0.1+0.1:.1f}m)")
print(f"  Window conf: {conf:.4f}")
print(f"  Prob distribution:")
print(f"    bins  0-9  (0.1-1.0m):  {proba_bad[:10].sum():.4f}")
print(f"    bins 10-19 (1.1-2.0m):  {proba_bad[10:20].sum():.4f}")
print(f"    bins 20-29 (2.1-3.0m):  {proba_bad[20:30].sum():.4f}")
print(f"    bins 30-49 (3.1-5.0m):  {proba_bad[30:50].sum():.4f}")
print(f"    bins 50-69 (5.1-7.0m):  {proba_bad[50:70].sum():.4f}")
print(f"    bins 70-89 (7.1-9.0m):  {proba_bad[70:90].sum():.4f}")
print(f"    bins 90-94 (9.1-9.5m):  {proba_bad[90:95].sum():.4f}")
print(f"    bins 95-99 (9.6-10.0m): {proba_bad[95:].sum():.4f}")
print(f"  Top 10 bins: {np.argsort(proba_bad)[-10:][::-1]}")
print(f"  Top 10 probs: {proba_bad[np.argsort(proba_bad)[-10:][::-1]]}")

# 3. Experiment: What if we replace Se features with training-like values?
print(f"\n{'='*70}")
print("EXPERIMENT: Replace SM features with training deep-bin values")
print(f"{'='*70}")

# Training deep bins have: mean Se ~ 0.555, Q05~0.37, Q10~0.40, Q25~0.46, Q75~0.64, std~0.12
X_fixed = X_bad.copy()
X_fixed[0, FEATURE_COLS.index('Q05')] = 0.37
X_fixed[0, FEATURE_COLS.index('Q10')] = 0.40
X_fixed[0, FEATURE_COLS.index('Q25')] = 0.46
X_fixed[0, FEATURE_COLS.index('Q75')] = 0.64
X_fixed[0, FEATURE_COLS.index('mean')] = 0.555
X_fixed[0, FEATURE_COLS.index('std')] = 0.12
X_fixed[0, FEATURE_COLS.index('range')] = 0.40
X_fixed[0, FEATURE_COLS.index('CV')] = 0.22
X_fixed[0, FEATURE_COLS.index('raw_mean_theta')] = 0.30
X_fixed[0, FEATURE_COLS.index('dryness_ratio')] = 0.55

proba_fixed = model.predict_proba(X_fixed)[0]
pred_bin_fixed = np.argmax(proba_fixed)
lo2, hi2 = max(0, pred_bin_fixed - 2), min(99, pred_bin_fixed + 2)
conf_fixed = proba_fixed[lo2:hi2+1].sum()

print(f"\n  After fixing SM features to training deep-bin values:")
print(f"  Predicted bin: {pred_bin_fixed} (zb={pred_bin_fixed*0.1+0.1:.1f}m)")
print(f"  Window conf: {conf_fixed:.4f}")
print(f"  Prob distribution:")
print(f"    bins  0-9  (0.1-1.0m):  {proba_fixed[:10].sum():.4f}")
print(f"    bins 10-19 (1.1-2.0m):  {proba_fixed[10:20].sum():.4f}")
print(f"    bins 20-29 (2.1-3.0m):  {proba_fixed[20:30].sum():.4f}")
print(f"    bins 30-49 (3.1-5.0m):  {proba_fixed[30:50].sum():.4f}")
print(f"    bins 50-69 (5.1-7.0m):  {proba_fixed[50:70].sum():.4f}")
print(f"    bins 70-89 (7.1-9.0m):  {proba_fixed[70:90].sum():.4f}")
print(f"    bins 90-94 (9.1-9.5m):  {proba_fixed[90:95].sum():.4f}")
print(f"    bins 95-99 (9.6-10.0m): {proba_fixed[95:].sum():.4f}")
print(f"  Top 10 bins: {np.argsort(proba_fixed)[-10:][::-1]}")
print(f"  Top 10 probs: {proba_fixed[np.argsort(proba_fixed)[-10:][::-1]]}")

# 4. Sweep: gradually decrease Se from training range to OOD
print(f"\n{'='*70}")
print("SWEEP: Vary mean Se from 0.6 down to 0.05, observe prediction")
print(f"{'='*70}")

print(f"{'Se':>6s}  {'pred_bin':>8s}  {'zb(m)':>6s}  {'conf':>6s}  {'P(95-99)':>8s}  {'P(50-69)':>8s}  {'P(0-9)':>7s}")
for se_val in [0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05]:
    X_sweep = X_bad.copy()
    # Scale all SM quantile features proportionally
    scale = se_val / 0.555  # relative to training deep mean
    for f in ['Q05', 'Q10', 'Q25', 'Q75', 'mean']:
        X_sweep[0, FEATURE_COLS.index(f)] = X_fixed[0, FEATURE_COLS.index(f)] * scale
    X_sweep[0, FEATURE_COLS.index('raw_mean_theta')] = 0.30 * scale
    X_sweep[0, FEATURE_COLS.index('dryness_ratio')] = 0.55 * scale

    proba_s = model.predict_proba(X_sweep)[0]
    pb = np.argmax(proba_s)
    lo_s, hi_s = max(0, pb - 2), min(99, pb + 2)
    c = proba_s[lo_s:hi_s+1].sum()
    print(f"{se_val:6.2f}  {pb:8d}  {pb*0.1+0.1:6.1f}  {c:6.3f}  {proba_s[95:].sum():8.4f}  {proba_s[50:70].sum():8.4f}  {proba_s[:10].sum():7.4f}")

print("\nDone!")
