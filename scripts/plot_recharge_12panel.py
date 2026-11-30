#!/usr/bin/env python
"""
Create 4x3 panel plot of all 12 monthly recharge maps with a shared colorbar at the bottom.
Style matching wtd_2024_12panel.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

BASE = Path(__file__).resolve().parent.parent
PRED_DIR = BASE / "output/global_recharge_monthly_2024"
OUT_DIR = BASE / "output/global_recharge_monthly_2024"

CONF_THRESH = 0.6

# Fixed colorbar range for consistent visualization
# Symmetric around 0: blue = recharge (positive), red = exfiltration (negative)
FIXED_VMIN = -5.0
FIXED_VMAX = 5.0  # mm/day (symmetric so 0 is centered)

MONTHS = [
    ('feb', 'Feb'), ('mar', 'Mar'), ('apr', 'Apr'),
    ('may', 'May'), ('jun', 'Jun'), ('jul', 'Jul'),
    ('aug', 'Aug'), ('sep', 'Sep'), ('oct', 'Oct'),
    ('nov', 'Nov'), ('dec', 'Dec'),
]


def main():
    print("=" * 70)
    print("CREATE 4x3 PANEL RECHARGE MAP (12 months)")
    print("=" * 70)

    # Create figure - wide subplots like gpm_figure8 (roughly 3:1 aspect ratio)
    # 4 rows x 3 cols, each subplot ~3:1 → figure ratio ~9:4
    fig, axes = plt.subplots(4, 3, figsize=(18, 12),
                              subplot_kw={'projection': ccrs.PlateCarree()},
                              facecolor='white')
    plt.subplots_adjust(left=0.03, right=0.97, top=0.96, bottom=0.10,
                        hspace=0.05, wspace=0.02)

    # Marker size for 0.25 degree grid visualization
    marker_size = 3

    # For ScalarMappable to create shared colorbar
    sm = None

    for idx, (month_code, month_label) in enumerate(MONTHS):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]

        print(f"\n[{month_code.upper()}] Processing...")

        csv_path = PRED_DIR / f"recharge_{month_code}_2024.csv"
        if not csv_path.exists():
            print(f"  CSV not found: {csv_path}")
            ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
            ax.set_aspect('auto')
            ax.set_facecolor('white')
            ax.add_feature(cfeature.LAND, facecolor='lightgrey', zorder=1)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)
            ax.text(0.5, 0.5, 'No Data', transform=ax.transAxes, fontsize=10,
                    ha='center', va='center', color='gray')
            ax.text(0.02, 0.05, f'({chr(97 + idx)}) {month_label}',
                    transform=ax.transAxes, fontsize=8, fontweight='bold',
                    color='black', ha='left', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor='none', alpha=0.8))
            continue

        df = pd.read_csv(csv_path)
        conf = df[df['confidence'] >= CONF_THRESH].copy()

        if len(conf) == 0:
            print(f"  No confident pixels")
            continue

        # Remove saturated pixels (theta_exceeds_porosity)
        if 'theta_exceeds_porosity' in conf.columns:
            normal = conf[~conf['theta_exceeds_porosity']].copy()
        else:
            # Fallback: use raw_mean_theta > theta_s
            conf['saturated'] = conf['raw_mean_theta'] > conf['theta_s']
            normal = conf[~conf['saturated']].copy()

        # Filter extreme outliers (keep reasonable recharge values)
        # Typical groundwater recharge is -5 to +15 mm/day
        normal = normal[(normal['recharge_mm_day'] >= -10) & (normal['recharge_mm_day'] <= 20)]

        print(f"  Pixels: {len(normal)} confident, filtered")

        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.set_aspect('auto')  # Allow map to stretch to fill space
        ax.set_facecolor('white')
        ax.add_feature(cfeature.LAND, facecolor='lightgrey', zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)

        # Plot recharge with 0.25 degree square markers
        if len(normal) > 0:
            # Clip values to colorbar range for visualization
            values = np.clip(normal['recharge_mm_day'].values, FIXED_VMIN, FIXED_VMAX)

            sc = ax.scatter(normal['lon'].values, normal['lat'].values,
                            c=values,
                            cmap='RdYlBu', vmin=FIXED_VMIN, vmax=FIXED_VMAX, s=marker_size,
                            edgecolors='none', alpha=0.9, marker='s',
                            transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
            if sm is None:
                sm = sc

        # Month label INSIDE subplot (bottom-left) - small font like gpm_figure8
        ax.text(0.02, 0.05, f'({chr(97 + idx)}) {month_label}',
                transform=ax.transAxes, fontsize=8, fontweight='bold',
                color='black', ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='none', alpha=0.8))

        # Lat/lon labels only on outer edges
        if col == 0:  # Left column - show lat labels
            ax.set_yticks([-30, 0, 30, 60], crs=ccrs.PlateCarree())
            ax.set_yticklabels(['-30°', '0°', '30°', '60°'], fontsize=6)
        else:
            ax.set_yticks([])

        if row == 3:  # Bottom row - show lon labels
            ax.set_xticks([-120, -60, 0, 60, 120], crs=ccrs.PlateCarree())
            ax.set_xticklabels(['-120°', '-60°', '0°', '60°', '120°'], fontsize=6)
        else:
            ax.set_xticks([])

    # Hide the empty last panel (only 11 months: Feb-Dec)
    axes[3, 2].set_visible(False)

    if sm is not None:
        cbar_ax = fig.add_axes([0.25, 0.05, 0.50, 0.02])
        cbar = plt.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Groundwater Recharge (mm/day)', fontsize=10)
        cbar.ax.tick_params(labelsize=8)

    out_path = OUT_DIR / "recharge_2024_12panel.png"
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()

    print(f"\n{'='*70}")
    print(f"DONE - Saved: {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
