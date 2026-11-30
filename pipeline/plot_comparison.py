#!/usr/bin/env python
"""
Side-by-side comparison: original vs retrained WTD maps.
4 months × 2 rows (original on top, retrained on bottom) = 8 panels.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    WTD_CSV_DIR, CONF_THRESH, WTD_VMIN, WTD_VMAX,
    QUARTERLY_MONTHS, BASE, FIGURES_DIR,
)

ORIG_DIR = WTD_CSV_DIR
RETRAINED_DIR = BASE / "output/wtd_retrained"
FIGURES_DIR.mkdir(exist_ok=True)


def load_wtd(csv_dir, month_code):
    csv_path = csv_dir / f"wtd_{month_code}_2024.csv"
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    conf = df[df['confidence'] >= CONF_THRESH].copy()
    if len(conf) == 0:
        return None
    conf['saturated'] = conf['raw_mean_theta'] > conf['theta_s']
    return conf[~conf['saturated']]


def setup_ax(ax):
    ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
    ax.set_aspect('auto')
    ax.set_facecolor('white')
    ax.add_feature(cfeature.LAND, facecolor='lightgrey', zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)


fig, axes = plt.subplots(2, 4, figsize=(24, 8),
                          subplot_kw={'projection': ccrs.PlateCarree()},
                          facecolor='white')
plt.subplots_adjust(left=0.02, right=0.92, top=0.93, bottom=0.05,
                    wspace=0.02, hspace=0.08)

sm = None
labels = ['Original', 'Retrained']

for col, (month_code, month_label) in enumerate(QUARTERLY_MONTHS):
    for row, (label, csv_dir) in enumerate([(labels[0], ORIG_DIR), (labels[1], RETRAINED_DIR)]):
        ax = axes[row, col]
        data = load_wtd(csv_dir, month_code)
        setup_ax(ax)

        n_pix = 0
        if data is not None and len(data) > 0:
            n_pix = len(data)
            sc = ax.scatter(data['lon'].values, data['lat'].values,
                            c=data['zb_pred'].values,
                            cmap='RdYlBu', vmin=WTD_VMIN, vmax=WTD_VMAX, s=4,
                            edgecolors='none', alpha=0.9, marker='s',
                            transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
            if sm is None:
                sm = sc

        panel_idx = row * 4 + col
        ax.text(0.02, 0.05, f'({chr(97 + panel_idx)}) {month_label} — {label}\nn={n_pix:,}',
                transform=ax.transAxes, fontsize=9, fontweight='bold',
                color='black', ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='none', alpha=0.85))

        # Y-axis label on left column only
        if col == 0:
            ax.set_yticks([-30, 0, 30, 60], crs=ccrs.PlateCarree())
            ax.set_yticklabels(['-30°', '0°', '30°', '60°'], fontsize=7)
        else:
            ax.set_yticks([])

        if row == 1:
            ax.set_xticks([-90, 0, 90], crs=ccrs.PlateCarree())
            ax.set_xticklabels(['-90°', '0°', '90°'], fontsize=7)
        else:
            ax.set_xticks([])

if sm is not None:
    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.70])
    cbar = plt.colorbar(sm, cax=cbar_ax, orientation='vertical')
    cbar.set_label('Water Table Depth (m)', fontsize=12)
    cbar.ax.tick_params(labelsize=9)

out_path = FIGURES_DIR / "wtd_2024_comparison_orig_vs_retrained.png"
plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
plt.close()
print(f"Saved: {out_path}")
