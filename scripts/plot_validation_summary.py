#!/usr/bin/env python3
"""
Create summary visualizations for WTD validation analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path

BASE = Path("/path/to/project/Recharge_Xgboost_montzka")
OUT_DIR = BASE / "output/validation_analysis"

df_amazon = pd.read_csv(OUT_DIR / "amazon_monthly_stats.csv")
df_florida = pd.read_csv(OUT_DIR / "florida_monthly_stats.csv")
df_sahel = pd.read_csv(OUT_DIR / "sahel_monthly_stats.csv")
df_coverage = pd.read_csv(OUT_DIR / "global_coverage_monthly.csv")

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# Figure 1: Regional WTD Seasonal Cycles

fig, axes = plt.subplots(3, 1, figsize=(14, 12), facecolor='white')

ax = axes[0]
ax.plot(MONTHS, df_amazon['mean_wtd'], 'o-', linewidth=2, markersize=8, color='darkgreen', label='Mean WTD')
ax.fill_between(range(12), 0.5, 2, alpha=0.2, color='green', label='Floodplain range (lit)')
ax.fill_between(range(12), 2, 10, alpha=0.1, color='brown', label='Terra firme range (lit)')
ax.axhline(2.24, linestyle='--', color='darkgreen', alpha=0.7, label='Annual mean (2.24m)')
ax.set_ylabel('Water Table Depth (m)', fontsize=12, fontweight='bold')
ax.set_title('(a) Amazon Basin - Seasonal Cycle', fontsize=13, fontweight='bold', loc='left')
ax.legend(loc='upper right', frameon=True, fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 5)
ax.invert_yaxis()
ax.axvspan(-0.5, 4.5, alpha=0.15, color='blue', label='Wet season')
ax.axvspan(5.5, 10.5, alpha=0.15, color='red', label='Dry season')
ax.text(2, 4.5, 'WET SEASON\n(Dec-May)', ha='center', fontsize=10, fontweight='bold', color='blue')
ax.text(8, 4.5, 'DRY SEASON\n(Jun-Nov)', ha='center', fontsize=10, fontweight='bold', color='red')

ax2 = ax.twinx()
ax2.bar(range(12), df_amazon['mean_precip'], alpha=0.3, color='blue', width=0.8)
ax2.set_ylabel('Precipitation (mm/month)', fontsize=11, color='blue')
ax2.tick_params(axis='y', labelcolor='blue')
ax2.set_ylim(0, 250)

ax = axes[1]
ax.plot(MONTHS, df_florida['mean_wtd'], 'o-', linewidth=2, markersize=8, color='darkorange', label='Mean WTD')
ax.fill_between(range(12), 0, 2, alpha=0.2, color='cyan', label='Coastal/Everglades (lit)')
ax.fill_between(range(12), 2, 5, alpha=0.1, color='brown', label='Inland range (lit)')
ax.axhline(0.89, linestyle='--', color='darkorange', alpha=0.7, label='Annual mean (0.89m)')
ax.set_ylabel('Water Table Depth (m)', fontsize=12, fontweight='bold')
ax.set_title('(b) Florida/SE US - PROBLEM: Inverse Seasonal Cycle', fontsize=13, fontweight='bold', loc='left', color='red')
ax.legend(loc='upper left', frameon=True, fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 2.5)
ax.invert_yaxis()
ax.axvspan(5.5, 8.5, alpha=0.15, color='blue')
ax.text(7, 2.2, 'WET\n(Jun-Sep)', ha='center', fontsize=10, fontweight='bold', color='blue')
ax.text(2, 2.2, 'DRY', ha='center', fontsize=10, fontweight='bold', color='gray')

ax2 = ax.twinx()
ax2.bar(range(12), df_florida['mean_precip'], alpha=0.3, color='blue', width=0.8)
ax2.set_ylabel('Precipitation (mm/month)', fontsize=11, color='blue')
ax2.tick_params(axis='y', labelcolor='blue')
ax2.set_ylim(0, 250)

ax.annotate('', xy=(4, 2.06), xytext=(6, 1.41),
            arrowprops=dict(arrowstyle='->', color='red', lw=3),
            fontsize=12, color='red', fontweight='bold')
ax.text(5, 1.7, 'INVERSE!\nMore rain\n→ Deeper WT?', ha='center', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', edgecolor='red', linewidth=2))

ax = axes[2]
ax.plot(MONTHS, df_sahel['mean_wtd'], 'o-', linewidth=2, markersize=8, color='brown', label='Mean WTD')
ax.fill_between(range(12), 25, 50, alpha=0.2, color='orange', label='Typical range (lit: 25-50m)')
ax.axhline(3.62, linestyle='--', color='brown', alpha=0.7, label='Annual mean (3.62m)')
ax.axhline(25, linestyle=':', color='red', alpha=0.7, linewidth=2, label='Literature minimum (25m)')
ax.set_ylabel('Water Table Depth (m)', fontsize=12, fontweight='bold')
ax.set_xlabel('Month', fontsize=12, fontweight='bold')
ax.set_title('(c) Sahel - Too Shallow (7-28× vs literature)', fontsize=13, fontweight='bold', loc='left', color='red')
ax.legend(loc='upper right', frameon=True, fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 60)
ax.invert_yaxis()
ax.axvspan(5.5, 8.5, alpha=0.15, color='blue')
ax.text(7, 55, 'MONSOON\n(Jun-Sep)', ha='center', fontsize=10, fontweight='bold', color='blue')

ax2 = ax.twinx()
ax2.bar(range(12), df_sahel['mean_precip'], alpha=0.3, color='blue', width=0.8)
ax2.set_ylabel('Precipitation (mm/month)', fontsize=11, color='blue')
ax2.tick_params(axis='y', labelcolor='blue')
ax2.set_ylim(0, 200)

ax.text(6, 10, 'MISSING DEEP WT\n(Only capturing shallow alluvial zones)',
        ha='center', fontsize=11, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.7', facecolor='red', edgecolor='darkred',
                  linewidth=3, alpha=0.8), color='white')

plt.tight_layout()
plt.savefig(OUT_DIR / 'regional_wtd_seasonal_cycles.png', dpi=200, bbox_inches='tight', facecolor='white')
print(f"Saved: {OUT_DIR / 'regional_wtd_seasonal_cycles.png'}")
plt.close()

# Figure 2: Global Coverage Patterns

fig, axes = plt.subplots(2, 1, figsize=(14, 10), facecolor='white')

ax = axes[0]
ax.plot(MONTHS, df_coverage['total_pixels']/1000, 'o-', linewidth=3,
        markersize=10, color='darkblue', label='Total pixels')
ax.axhline(df_coverage['total_pixels'].mean()/1000, linestyle='--',
           color='gray', alpha=0.7, label=f"Annual mean ({df_coverage['total_pixels'].mean()/1000:.0f}k)")
ax.fill_between(range(12), 134, 218, alpha=0.1, color='blue')
ax.set_ylabel('Pixel Count (thousands)', fontsize=12, fontweight='bold')
ax.set_title('(a) Global Pixel Coverage - 58% Increase (Winter → Summer)',
             fontsize=13, fontweight='bold', loc='left')
ax.legend(loc='upper left', frameon=True, fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_ylim(100, 240)
ax.axvspan(-0.5, 1.5, alpha=0.15, color='cyan', label='NH Winter')
ax.axvspan(5.5, 7.5, alpha=0.15, color='red', label='NH Summer')
ax.text(1, 230, 'NH WINTER\n(DJF)', ha='center', fontsize=11, fontweight='bold', color='blue')
ax.text(6.5, 230, 'NH SUMMER\n(JJA)', ha='center', fontsize=11, fontweight='bold', color='red')

ax = axes[1]
ax.plot(MONTHS, df_coverage['High Northern (>60N)']/1000, 'o-', linewidth=2,
        markersize=8, color='navy', label='>60°N (High Northern)')
ax.plot(MONTHS, df_coverage['Mid Northern (30-60N)']/1000, 'o-', linewidth=2,
        markersize=8, color='steelblue', label='30-60°N (Mid Northern)')
ax.plot(MONTHS, df_coverage['Tropical (30S-30N)']/1000, 'o-', linewidth=2,
        markersize=8, color='green', label='30°S-30°N (Tropical)')
ax.plot(MONTHS, df_coverage['Mid Southern (30-60S)']/1000, 'o-', linewidth=2,
        markersize=8, color='orange', label='30-60°S (Mid Southern)')
ax.set_ylabel('Pixel Count (thousands)', fontsize=12, fontweight='bold')
ax.set_xlabel('Month', fontsize=12, fontweight='bold')
ax.set_title('(b) Coverage by Latitude Band - Frozen Ground Effect at >60°N',
             fontsize=13, fontweight='bold', loc='left')
ax.legend(loc='upper left', frameon=True, fontsize=10, ncol=2)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 90)

# Annotate 22× increase
high_lat_winter = df_coverage[df_coverage['month'].isin(['Dec', 'Jan', 'Feb'])]['High Northern (>60N)'].mean()
high_lat_summer = df_coverage[df_coverage['month'].isin(['Jun', 'Jul', 'Aug'])]['High Northern (>60N)'].mean()
ratio = high_lat_summer / high_lat_winter
ax.annotate(f'22× increase\n(frozen ground)', xy=(6.5, high_lat_summer/1000), xytext=(9, 50),
            arrowprops=dict(arrowstyle='->', color='navy', lw=2),
            fontsize=11, fontweight='bold', color='navy',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', edgecolor='navy', linewidth=2))

plt.tight_layout()
plt.savefig(OUT_DIR / 'global_coverage_patterns.png', dpi=200, bbox_inches='tight', facecolor='white')
print(f"Saved: {OUT_DIR / 'global_coverage_patterns.png'}")
plt.close()

# Figure 3: Magnitude Comparison (Observed vs Literature)

fig, ax = plt.subplots(1, 1, figsize=(10, 8), facecolor='white')

regions = ['Amazon\nBasin', 'Florida/\nSE US', 'Sahel', 'SE Asia\nMonsoon']
our_means = [2.24, 0.89, 3.62, 3.14]
lit_mins = [2, 1, 25, 10]
lit_maxs = [10, 5, 50, 30]
lit_typical = [5, 2.5, 37.5, 20]

x = np.arange(len(regions))
width = 0.35

# Literature ranges (error bars)
ax.errorbar(x - width/2, lit_typical, yerr=[np.array(lit_typical) - np.array(lit_mins),
                                               np.array(lit_maxs) - np.array(lit_typical)],
            fmt='o', markersize=12, linewidth=3, capsize=8, capthick=3,
            color='darkgreen', label='Literature (typical ± range)', zorder=3)

ax.bar(x + width/2, our_means, width, color='red', alpha=0.7,
       edgecolor='darkred', linewidth=2, label='Our predictions', zorder=2)

for i in range(len(regions)):
    ratio = lit_typical[i] / our_means[i]
    ax.text(i + width/2, our_means[i] + 1, f'{ratio:.1f}× too\nshallow',
            ha='center', fontsize=10, fontweight='bold', color='red')

ax.set_ylabel('Water Table Depth (m)', fontsize=13, fontweight='bold')
ax.set_xlabel('Region', fontsize=13, fontweight='bold')
ax.set_title('Regional WTD: Our Predictions vs Literature Values',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(regions, fontsize=11, fontweight='bold')
ax.legend(loc='upper left', frameon=True, fontsize=12)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim(0, 55)
ax.invert_yaxis()

# Add horizontal line at 3m (rough SMAP detection limit)
ax.axhline(3, linestyle=':', color='blue', linewidth=3, alpha=0.7, label='~SMAP detection limit')
ax.text(3.5, 2.5, 'SMAP detection limit (~3m)', fontsize=11, color='blue',
        fontweight='bold', ha='right')

# Add shaded region for "missing" deep WT
ax.fill_between([-0.5, 3.5], 3, 55, alpha=0.15, color='gray', zorder=1)
ax.text(2, 30, 'MISSING DEEP\nGROUNDWATER\n(no surface signal)',
        ha='center', fontsize=12, fontweight='bold', color='darkgray')

plt.tight_layout()
plt.savefig(OUT_DIR / 'magnitude_comparison.png', dpi=200, bbox_inches='tight', facecolor='white')
print(f"Saved: {OUT_DIR / 'magnitude_comparison.png'}")
plt.close()

print("\nAll validation plots created successfully!")
