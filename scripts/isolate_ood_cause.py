#!/usr/bin/env python
"""
Isolate: is the confident-deep issue caused by OOD alpha, low Se, or both?

Test matrix (bad pixel as baseline):
  1. Original bad pixel (alpha=0.59, Se=0.17) → expect: bin 99, high conf
  2. Fix alpha only (alpha=1.5, Se=0.17) → if conf drops: alpha is the cause
  3. Fix Se only (alpha=0.59, Se=0.55) → if conf drops: Se is the cause
  4. Fix both (alpha=1.5, Se=0.55) → expect: spread, low conf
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
print("Loaded.")

df = pd.read_csv('/path/to/project/wtd_pipeline/output/wtd/wtd_oct_2024.csv')
conf_deep = df[(df['confidence'] >= 0.6) & (df['zb_pred'] == 10.0)]
bad = conf_deep.iloc[0]

X_base = bad[FEATURE_COLS].values.astype(np.float32).reshape(1, -1).copy()
for feat in ['precip_total', 'precip_days', 'net_flux']:
    X_base[0, FEATURE_COLS.index(feat)] /= 31
for feat in ['max_dry_spell', 'mean_dry_spell']:
    X_base[0, FEATURE_COLS.index(feat)] /= 92
X_base[0, FEATURE_COLS.index('n_wetting')] /= 31

alpha_idx = FEATURE_COLS.index('alpha')
se_feats = ['Q05', 'Q10', 'Q25', 'Q75', 'mean', 'std', 'range', 'CV',
            'raw_mean_theta', 'dryness_ratio']

def predict_summary(X, label):
    proba = model.predict_proba(X)[0]
    pred_bin = np.argmax(proba)
    lo, hi = max(0, pred_bin - 2), min(99, pred_bin + 2)
    conf = proba[lo:hi+1].sum()
    zb = pred_bin * 0.1 + 0.1
    print(f"\n  {label}:")
    print(f"    alpha={X[0, alpha_idx]:.2f}, Se(mean)={X[0, FEATURE_COLS.index('mean')]:.3f}")
    print(f"    Predicted: bin {pred_bin} (zb={zb:.1f}m), conf={conf:.4f}")
    print(f"    P(0-3m)={proba[:30].sum():.4f}, P(3-7m)={proba[30:70].sum():.4f}, "
          f"P(7-10m)={proba[70:].sum():.4f}")
    return pred_bin, conf

def set_se(X, se_val):
    """Set SM features to training-typical values for given Se."""
    X[0, FEATURE_COLS.index('mean')] = se_val
    X[0, FEATURE_COLS.index('Q05')] = se_val * 0.67
    X[0, FEATURE_COLS.index('Q10')] = se_val * 0.72
    X[0, FEATURE_COLS.index('Q25')] = se_val * 0.83
    X[0, FEATURE_COLS.index('Q75')] = min(1.0, se_val * 1.15)
    X[0, FEATURE_COLS.index('std')] = se_val * 0.22
    X[0, FEATURE_COLS.index('range')] = se_val * 0.72
    X[0, FEATURE_COLS.index('CV')] = 0.22
    X[0, FEATURE_COLS.index('raw_mean_theta')] = se_val * 0.54
    X[0, FEATURE_COLS.index('dryness_ratio')] = se_val

print(f"\n{'='*70}")
print("TEST 1: ISOLATE alpha vs Se")
print(f"{'='*70}")

# 1. Original (alpha=0.59, Se=0.17)
predict_summary(X_base, "Original (alpha=0.59, Se=0.17)")

# 2. Fix alpha only (alpha=1.5, keep Se=0.17)
X2 = X_base.copy()
X2[0, alpha_idx] = 1.5
predict_summary(X2, "Fix alpha=1.5, keep Se=0.17")

# 3. Fix Se only (keep alpha=0.59, Se=0.55)
X3 = X_base.copy()
set_se(X3, 0.55)
predict_summary(X3, "Keep alpha=0.59, fix Se=0.55")

# 4. Fix both (alpha=1.5, Se=0.55)
X4 = X_base.copy()
X4[0, alpha_idx] = 1.5
set_se(X4, 0.55)
predict_summary(X4, "Fix both: alpha=1.5, Se=0.55")

# TEST 2: Alpha sweep at fixed low Se (0.17)
print(f"\n{'='*70}")
print("TEST 2: Alpha sweep at fixed Se=0.17")
print(f"{'='*70}")
print(f"{'alpha':>6s}  {'bin':>4s}  {'zb':>5s}  {'conf':>6s}  {'P(95-99)':>8s}")
for alpha_val in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5]:
    X_s = X_base.copy()
    X_s[0, alpha_idx] = alpha_val
    proba = model.predict_proba(X_s)[0]
    pb = np.argmax(proba)
    lo, hi = max(0, pb - 2), min(99, pb + 2)
    c = proba[lo:hi+1].sum()
    print(f"{alpha_val:6.1f}  {pb:4d}  {pb*0.1+0.1:5.1f}  {c:6.3f}  {proba[95:].sum():8.4f}")

# TEST 3: Alpha sweep at fixed training-typical Se (0.55)
print(f"\n{'='*70}")
print("TEST 3: Alpha sweep at fixed Se=0.55 (training deep-bin mean)")
print(f"{'='*70}")
print(f"{'alpha':>6s}  {'bin':>4s}  {'zb':>5s}  {'conf':>6s}  {'P(95-99)':>8s}")
for alpha_val in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5]:
    X_s = X_base.copy()
    X_s[0, alpha_idx] = alpha_val
    set_se(X_s, 0.55)
    proba = model.predict_proba(X_s)[0]
    pb = np.argmax(proba)
    lo, hi = max(0, pb - 2), min(99, pb + 2)
    c = proba[lo:hi+1].sum()
    print(f"{alpha_val:6.1f}  {pb:4d}  {pb*0.1+0.1:5.1f}  {c:6.3f}  {proba[95:].sum():8.4f}")

print("\nDone!")
