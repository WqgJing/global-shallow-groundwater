#!/usr/bin/env python3
"""
Visualize WTD prediction distributions for Montzka model.
Creates:
1. Overall WTD histogram (all months combined)
2. Monthly WTD histograms (4x3 panel)
3. Shallow vs Deep sample probability distributions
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
print("WTD PREDICTION DISTRIBUTION VISUALIZATION")
print("Montzka Model - 2024")
print("=" * 70)

BASE = Path(__file__).resolve().parent.parent
PRED_DIR = BASE / "output/global_predictions_monthly_2024/csv"
MODEL_DIR = BASE / "output/xgboost_model_global_montzka"
OUTPUT_DIR = BASE / "output/global_predictions_monthly_2024"

CONF_THRESH = 0.6

MONTHS = [
    ('feb', 'Feb'), ('mar', 'Mar'), ('apr', 'Apr'),
    ('may', 'May'), ('jun', 'Jun'), ('jul', 'Jul'),
    ('aug', 'Aug'), ('sep', 'Sep'), ('oct', 'Oct'),
    ('nov', 'Nov'), ('dec', 'Dec'),
]

# zb bins for the model (100 bins from 0.1 to 10.0m)
ZB_BINS = np.arange(0.1, 10.1, 0.1)

# Load and combine all monthly data
print("\nLoading monthly predictions...")
all_data = []

for month_code, month_label in MONTHS:
    csv_path = PRED_DIR / f"wtd_{month_code}_2024.csv"
    if not csv_path.exists():
        print(f"  {month_code.upper()}: not found")
        continue

    df = pd.read_csv(csv_path)
    conf = df[df['confidence'] >= CONF_THRESH].copy()

    conf['saturated'] = conf['raw_mean_theta'] > conf['theta_s']
    normal = conf[~conf['saturated']].copy()
    normal['month'] = month_code

    all_data.append(normal)
    print(f"  {month_code.upper()}: {len(normal):,} confident pixels")

combined = pd.concat(all_data, ignore_index=True)
print(f"\nTotal confident pixels: {len(combined):,}")

# Figure 1: Overall WTD histogram
print("\nCreating overall WTD histogram...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Histogram
ax = axes[0]
zb_values = combined['zb_pred'].values
ax.hist(zb_values, bins=50, range=(0, 5), color='steelblue', alpha=0.7, edgecolor='black', linewidth=0.5)
ax.axvline(np.median(zb_values), color='red', linestyle='--', linewidth=2, label=f'Median: {np.median(zb_values):.2f}m')
ax.axvline(np.mean(zb_values), color='orange', linestyle='--', linewidth=2, label=f'Mean: {np.mean(zb_values):.2f}m')
ax.set_xlabel('Predicted Water Table Depth (m)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title('WTD Distribution (All Months Combined)', fontsize=14)
ax.legend(fontsize=10)
ax.set_xlim(0, 5)

# Right: Cumulative distribution
ax = axes[1]
sorted_zb = np.sort(zb_values)
cdf = np.arange(1, len(sorted_zb) + 1) / len(sorted_zb)
ax.plot(sorted_zb, cdf * 100, color='steelblue', linewidth=2)
ax.axhline(50, color='gray', linestyle=':', alpha=0.5)
ax.axvline(np.median(zb_values), color='red', linestyle='--', linewidth=1.5, alpha=0.7)

for thresh in [0.5, 1.0, 2.0, 3.0]:
    pct = (zb_values <= thresh).sum() / len(zb_values) * 100
    ax.plot(thresh, pct, 'o', markersize=8, label=f'≤{thresh}m: {pct:.1f}%')

ax.set_xlabel('Predicted Water Table Depth (m)', fontsize=12)
ax.set_ylabel('Cumulative Percentage (%)', fontsize=12)
ax.set_title('Cumulative Distribution', fontsize=14)
ax.legend(fontsize=9, loc='lower right')
ax.set_xlim(0, 5)
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3)

plt.tight_layout()
out_path = OUTPUT_DIR / 'wtd_distribution.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {out_path}")
plt.close()

# Figure 2: Monthly histograms (4x3 panel, skip last)
print("\nCreating monthly WTD histograms...")

fig, axes = plt.subplots(4, 3, figsize=(15, 12))
plt.subplots_adjust(hspace=0.3, wspace=0.25)

for idx, (month_code, month_label) in enumerate(MONTHS):
    row = idx // 3
    col = idx % 3
    ax = axes[row, col]

    month_data = combined[combined['month'] == month_code]['zb_pred'].values

    if len(month_data) > 0:
        ax.hist(month_data, bins=40, range=(0, 4), color='steelblue', alpha=0.7, edgecolor='black', linewidth=0.3)
        median_val = np.median(month_data)
        ax.axvline(median_val, color='red', linestyle='--', linewidth=1.5)

        shallow_pct = (month_data < 1.0).sum() / len(month_data) * 100
        deep_pct = (month_data > 2.0).sum() / len(month_data) * 100
        ax.text(0.97, 0.95, f'n={len(month_data):,}\nmed={median_val:.2f}m\n<1m: {shallow_pct:.0f}%\n>2m: {deep_pct:.0f}%',
                transform=ax.transAxes, fontsize=8, va='top', ha='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    ax.set_title(f'({chr(97 + idx)}) {month_label} 2024', fontsize=11, fontweight='bold')
    ax.set_xlim(0, 4)

    if row == 3:
        ax.set_xlabel('WTD (m)', fontsize=10)
    if col == 0:
        ax.set_ylabel('Count', fontsize=10)

axes[3, 2].set_visible(False)

plt.suptitle('Monthly Water Table Depth Distributions (Confident Pixels Only)', fontsize=14, y=1.01)
out_path = OUTPUT_DIR / 'wtd_distribution_monthly.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {out_path}")
plt.close()

# Figure 3: Shallow vs Deep comparison
print("\nCreating shallow vs deep comparison...")

shallow = combined[combined['zb_pred'] < 1.0]['zb_pred'].values
deep = combined[combined['zb_pred'] > 2.0]['zb_pred'].values

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# Left: Shallow histogram
ax = axes[0]
ax.hist(shallow, bins=30, range=(0, 1), color='blue', alpha=0.7, edgecolor='black', linewidth=0.5)
ax.set_xlabel('WTD (m)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title(f'Shallow (WTD < 1m)\nn = {len(shallow):,} ({100*len(shallow)/len(combined):.1f}%)', fontsize=12)
ax.set_xlim(0, 1)

# Middle: Deep histogram
ax = axes[1]
ax.hist(deep, bins=30, range=(2, 5), color='red', alpha=0.7, edgecolor='black', linewidth=0.5)
ax.set_xlabel('WTD (m)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title(f'Deep (WTD > 2m)\nn = {len(deep):,} ({100*len(deep)/len(combined):.1f}%)', fontsize=12)
ax.set_xlim(2, 5)

# Right: Combined overlay
ax = axes[2]
bins_all = np.linspace(0, 5, 51)
ax.hist(combined['zb_pred'].values, bins=bins_all, color='gray', alpha=0.5, label='All', edgecolor='none')
ax.hist(shallow, bins=bins_all, color='blue', alpha=0.7, label=f'Shallow <1m ({100*len(shallow)/len(combined):.1f}%)')
ax.hist(deep, bins=bins_all, color='red', alpha=0.7, label=f'Deep >2m ({100*len(deep)/len(combined):.1f}%)')
ax.set_xlabel('WTD (m)', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title('Shallow vs Deep Distribution', fontsize=12)
ax.legend(fontsize=9)
ax.set_xlim(0, 5)

plt.tight_layout()
out_path = OUTPUT_DIR / 'wtd_shallow_vs_deep.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"Saved: {out_path}")
plt.close()

print("\n" + "=" * 70)
print("SUMMARY STATISTICS")
print("=" * 70)

print(f"\nOverall (all months, confident only):")
print(f"  Total pixels: {len(combined):,}")
print(f"  Mean WTD: {combined['zb_pred'].mean():.2f} m")
print(f"  Median WTD: {combined['zb_pred'].median():.2f} m")
print(f"  Std WTD: {combined['zb_pred'].std():.2f} m")

print(f"\nWTD Distribution:")
for thresh in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
    count = (combined['zb_pred'] <= thresh).sum()
    pct = 100 * count / len(combined)
    print(f"  ≤ {thresh}m: {count:,} ({pct:.1f}%)")

print(f"\nShallow vs Deep:")
print(f"  Shallow (<1m): {len(shallow):,} ({100*len(shallow)/len(combined):.1f}%)")
print(f"  Medium (1-2m): {len(combined) - len(shallow) - len(deep):,} ({100*(len(combined)-len(shallow)-len(deep))/len(combined):.1f}%)")
print(f"  Deep (>2m): {len(deep):,} ({100*len(deep)/len(combined):.1f}%)")

print("\n" + "=" * 70)
print("DONE!")
print("=" * 70)
