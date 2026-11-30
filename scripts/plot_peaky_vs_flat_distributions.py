#!/usr/bin/env python3
"""
Plot probability distributions for peaky vs flat predictions.
Peaky = ±1 bin (±0.1m) probability > 0.7
Flat = rest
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
print("PEAKY vs FLAT PROBABILITY DISTRIBUTIONS")
print("Peaky = ±0.1m (±1 bin) > 0.7")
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

PEAKY_THRESH = 0.7  # ±1 bin sum > 0.7 = peaky
N_SAMPLE = 500      # Sample size per category per month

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

all_proba_peaky = []
all_proba_flat = []
all_zb_peaky = []
all_zb_flat = []
total_peaky = 0
total_flat = 0

for month, month_name in zip(MONTHS, MONTH_NAMES):
    print(f"\n{month_name} 2024...")

    csv_path = PRED_DIR / f"wtd_{month}_2024.csv"
    if not csv_path.exists():
        print(f"  Missing: {csv_path}")
        continue

    df = pd.read_csv(csv_path)
    print(f"  Total: {len(df)}")

    if len(df) > N_SAMPLE * 10:
        df = df.sample(n=N_SAMPLE * 10, random_state=42).reset_index(drop=True)
        print(f"  Sampled to: {len(df)}")

    # Run predict_proba on all
    X = df[feature_names].values
    proba = model.predict_proba(X)

    # Calculate ±1 bin confidence for each pixel
    pred_bins = proba.argmax(axis=1)
    conf_pm1 = np.zeros(len(df))
    for i in range(len(df)):
        lo = max(0, pred_bins[i] - 1)
        hi = min(n_classes, pred_bins[i] + 2)  # +2 because slice is exclusive
        conf_pm1[i] = proba[i, lo:hi].sum()

    peaky_mask = conf_pm1 > PEAKY_THRESH
    flat_mask = ~peaky_mask

    peaky_idx = np.where(peaky_mask)[0]
    flat_idx = np.where(flat_mask)[0]

    print(f"  Peaky (±0.1m > {PEAKY_THRESH}): {len(peaky_idx)}")
    print(f"  Flat (rest): {len(flat_idx)}")

    if len(peaky_idx) == 0 or len(flat_idx) == 0:
        print("  Skipping - insufficient data")
        continue

    if len(peaky_idx) > N_SAMPLE:
        peaky_idx = np.random.choice(peaky_idx, N_SAMPLE, replace=False)
    if len(flat_idx) > N_SAMPLE:
        flat_idx = np.random.choice(flat_idx, N_SAMPLE, replace=False)

    all_proba_peaky.append(proba[peaky_idx])
    all_proba_flat.append(proba[flat_idx])
    all_zb_peaky.extend(df.loc[peaky_idx, 'zb_pred'].values)
    all_zb_flat.extend(df.loc[flat_idx, 'zb_pred'].values)
    total_peaky += len(peaky_idx)
    total_flat += len(flat_idx)

    print(f"  Collected {len(peaky_idx)} peaky, {len(flat_idx)} flat")

print(f"\nAggregating all months...")
all_proba_peaky = np.vstack(all_proba_peaky)
all_proba_flat = np.vstack(all_proba_flat)
all_zb_peaky = np.array(all_zb_peaky)
all_zb_flat = np.array(all_zb_flat)

print(f"  Total peaky samples: {all_proba_peaky.shape[0]}")
print(f"  Total flat samples: {all_proba_flat.shape[0]}")

mean_proba_peaky = all_proba_peaky.mean(axis=0)
mean_proba_flat = all_proba_flat.mean(axis=0)

# Create figure with 2 panels
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Panel 1: Probability distributions
ax = axes[0]
width = 0.1
ax.bar(zb_bins, mean_proba_peaky, width=width, color='blue', alpha=0.7,
       label=f'Peaky (±0.1m > {PEAKY_THRESH}), n={total_peaky}')
ax.bar(zb_bins, mean_proba_flat, width=width, color='red', alpha=0.7,
       label=f'Flat (rest), n={total_flat}')

ax.set_xlabel('WTD (m)', fontsize=12)
ax.set_ylabel('Mean Probability', fontsize=12)
ax.set_xlim(0, 10)
ax.set_ylim(0, max(mean_proba_peaky.max(), mean_proba_flat.max()) * 1.2)
ax.grid(True, alpha=0.3)
ax.legend(loc='upper right', fontsize=11)
ax.set_title('(a) Mean Probability Distribution', fontsize=12, fontweight='bold')

# Panel 2: Histogram of predicted WTD
ax2 = axes[1]
bins_hist = np.arange(0, 10.5, 0.5)
ax2.hist(all_zb_peaky, bins=bins_hist, alpha=0.7, color='blue',
         label=f'Peaky: mean={all_zb_peaky.mean():.2f}m', density=True)
ax2.hist(all_zb_flat, bins=bins_hist, alpha=0.7, color='red',
         label=f'Flat: mean={all_zb_flat.mean():.2f}m', density=True)
ax2.set_xlabel('Predicted WTD (m)', fontsize=12)
ax2.set_ylabel('Density', fontsize=12)
ax2.set_xlim(0, 10)
ax2.grid(True, alpha=0.3)
ax2.legend(loc='upper right', fontsize=11)
ax2.set_title('(b) Distribution of Predicted WTD', fontsize=12, fontweight='bold')

peak_peaky = mean_proba_peaky.max()
peak_flat = mean_proba_flat.max()
peak_idx_peaky = np.argmax(mean_proba_peaky)
peak_idx_flat = np.argmax(mean_proba_flat)

print(f"\nPeaky peak prob: {peak_peaky:.3f} at bin {zb_bins[peak_idx_peaky]:.1f}m")
print(f"Flat peak prob: {peak_flat:.3f} at bin {zb_bins[peak_idx_flat]:.1f}m")
print(f"Ratio: {peak_peaky/peak_flat:.1f}x")

print(f"\nPeaky predicted WTD: mean={all_zb_peaky.mean():.2f}m, median={np.median(all_zb_peaky):.2f}m")
print(f"Flat predicted WTD: mean={all_zb_flat.mean():.2f}m, median={np.median(all_zb_flat):.2f}m")

for name, proba, peak_idx in [('Peaky', mean_proba_peaky, peak_idx_peaky),
                               ('Flat', mean_proba_flat, peak_idx_flat)]:
    print(f"\n{name} cumulative probability:")
    for delta in [1, 2, 3, 5]:
        lo = max(0, peak_idx - delta)
        hi = min(len(proba), peak_idx + delta + 1)
        cum_prob = proba[lo:hi].sum()
        print(f"  ±{delta*0.1:.1f}m ({zb_bins[lo]:.1f}-{zb_bins[hi-1]:.1f}m): {cum_prob:.1%}")

plt.suptitle(f'Peaky vs Flat Predictions (All 12 Months)\nPeaky = ±0.1m > {PEAKY_THRESH}, Flat = rest',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()

out_path = OUTPUT_DIR / "wtd_peaky_vs_flat_distributions.png"
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {out_path}")
plt.close()

print("\nDone!")
