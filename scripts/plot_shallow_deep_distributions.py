#!/usr/bin/env python3
"""
Plot aggregated WTD probability distributions for shallow vs deep pixels.
Shows that shallow predictions are peaky (confident) while deep are flat (uncertain).
All 12 months, 4x3 grid.
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

print("=" * 70)
print("SHALLOW vs DEEP PROBABILITY DISTRIBUTIONS")
print("All 12 Months - 2024")
print("=" * 70)

BASE = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE / "output/xgboost_model_global_montzka"
PRED_DIR = BASE / "output/global_predictions_monthly_2024/csv"
OUTPUT_DIR = BASE / "output/global_predictions_monthly_2024"

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

CONF_THRESH = 0.6
SHALLOW_MIN = 0.5     # m - shallow = 0.5 <= zb <= 1.5m
SHALLOW_MAX = 1.5
DEEP_THRESH = 5.0     # m - deep = zb >= 5.0m
N_SAMPLE = 500        # Sample size per category per month

print("\nLoading Montzka model...")
with open(MODEL_DIR / 'model.pkl', 'rb') as f:
    model = pickle.load(f)
meta = np.load(MODEL_DIR / 'metadata.npz', allow_pickle=True)
feature_names = list(meta['feature_names'])
print(f"  Features: {len(feature_names)}")

# zb bins (100 bins: 0.1 to 10.0m)
n_classes = 100
zb_bins = np.arange(0.1, 10.1, 0.1)[:n_classes]

np.random.seed(42)

all_proba_shallow = []
all_proba_deep = []
total_shallow = 0
total_deep = 0

for month, month_name in zip(MONTHS, MONTH_NAMES):
    print(f"\n{month_name} 2024...")

    csv_path = PRED_DIR / f"wtd_{month}_2024.csv"
    if not csv_path.exists():
        print(f"  Missing: {csv_path}")
        continue

    df = pd.read_csv(csv_path)
    print(f"  Total: {len(df)}")

    # NO confidence filter - use all pixels
    df_all = df.copy().reset_index(drop=True)

    # Split shallow and deep based on predicted zb
    zb = df_all['zb_pred'].values
    shallow_idx = np.where((zb >= SHALLOW_MIN) & (zb <= SHALLOW_MAX))[0]
    deep_idx = np.where(zb >= DEEP_THRESH)[0]

    print(f"  Shallow ({SHALLOW_MIN}-{SHALLOW_MAX}m): {len(shallow_idx)}")
    print(f"  Deep (≥{DEEP_THRESH}m): {len(deep_idx)}")

    if len(shallow_idx) == 0 or len(deep_idx) == 0:
        print("  Skipping - insufficient data")
        continue

    if len(shallow_idx) > N_SAMPLE:
        shallow_idx = np.random.choice(shallow_idx, N_SAMPLE, replace=False)
    if len(deep_idx) > N_SAMPLE:
        deep_idx = np.random.choice(deep_idx, N_SAMPLE, replace=False)

    # Run predict_proba for shallow
    X_shallow = df_all.loc[shallow_idx, feature_names].values
    proba_shallow = model.predict_proba(X_shallow)
    all_proba_shallow.append(proba_shallow)
    total_shallow += len(shallow_idx)

    # Run predict_proba for deep
    X_deep = df_all.loc[deep_idx, feature_names].values
    proba_deep = model.predict_proba(X_deep)
    all_proba_deep.append(proba_deep)
    total_deep += len(deep_idx)

    print(f"  Collected {len(shallow_idx)} shallow, {len(deep_idx)} deep")

print(f"\nAggregating all months...")
all_proba_shallow = np.vstack(all_proba_shallow)
all_proba_deep = np.vstack(all_proba_deep)
print(f"  Total shallow samples: {all_proba_shallow.shape[0]}")
print(f"  Total deep samples: {all_proba_deep.shape[0]}")

mean_proba_shallow = all_proba_shallow.mean(axis=0)
mean_proba_deep = all_proba_deep.mean(axis=0)

fig, ax = plt.subplots(figsize=(12, 6))

# Convert to density (divide by bin width)
width = 0.1
density_shallow = mean_proba_shallow / width
density_deep = mean_proba_deep / width

ax.bar(zb_bins, density_shallow, width=width, color='blue', alpha=0.7,
       label='Shallow')
ax.bar(zb_bins, density_deep, width=width, color='red', alpha=0.7,
       label='Deep')

ax.set_xlabel('WTD (m)', fontsize=12)
ax.set_ylabel('Density', fontsize=12)
ax.set_xlim(0, 10)
ax.set_ylim(0, max(density_shallow.max(), density_deep.max()) * 1.2)
ax.grid(True, alpha=0.3)
# ax.legend(loc='upper right', fontsize=11)  # Removed

peak_shallow = mean_proba_shallow.max()
peak_deep = mean_proba_deep.max()
peak_idx_shallow = np.argmax(mean_proba_shallow)
peak_idx_deep = np.argmax(mean_proba_deep)

print(f"\nShallow peak prob: {peak_shallow:.3f} at bin {zb_bins[peak_idx_shallow]:.1f}m")
print(f"Deep peak prob: {peak_deep:.3f} at bin {zb_bins[peak_idx_deep]:.1f}m")
print(f"Ratio: {peak_shallow/peak_deep:.1f}x")

# Calculate cumulative probability within ±0.1m, ±0.2m of peak
for name, proba, peak_idx in [('Shallow', mean_proba_shallow, peak_idx_shallow),
                               ('Deep', mean_proba_deep, peak_idx_deep)]:
    print(f"\n{name} cumulative probability:")
    for delta in [1, 2, 3, 5]:  # ±0.1m, ±0.2m, ±0.3m, ±0.5m
        lo = max(0, peak_idx - delta)
        hi = min(len(proba), peak_idx + delta + 1)
        cum_prob = proba[lo:hi].sum()
        print(f"  ±{delta*0.1:.1f}m ({zb_bins[lo]:.1f}-{zb_bins[hi-1]:.1f}m): {cum_prob:.1%}")


out_path = OUTPUT_DIR / "wtd_shallow_vs_deep_proba_aggregated.png"
plt.tight_layout()
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {out_path}")
plt.close()

print("\nDone!")
