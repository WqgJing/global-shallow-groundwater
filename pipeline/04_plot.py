#!/usr/bin/env python
"""
Create 4-panel figures for SMAP Highlights slide / annual report.
- 4-panel WTD figure (1 row × 4 cols)
- 4-panel recharge figure (1 row × 4 cols)
- Combined 2×4 figure (WTD on top, recharge on bottom)

Selected months: March, June, September, December (quarterly for seasonal cycle)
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

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

from config import (
    WTD_CSV_DIR, RECHARGE_DIR, FIGURES_DIR, CONF_THRESH,
    WTD_VMIN, WTD_VMAX, RECHARGE_VMIN, RECHARGE_VMAX,
    QUARTERLY_MONTHS,
)

WTD_DIR = WTD_CSV_DIR
OUT_DIR = FIGURES_DIR
OUT_DIR.mkdir(exist_ok=True)

MONTHS = QUARTERLY_MONTHS


def load_wtd_data(month_code):
    """Load and filter WTD data for a month."""
    csv_path = WTD_DIR / f"wtd_{month_code}_2024.csv"
    if not csv_path.exists():
        print(f"  WTD CSV not found: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    conf = df[df['confidence'] >= CONF_THRESH].copy()

    if len(conf) == 0:
        return None

    conf['saturated'] = conf['raw_mean_theta'] > conf['theta_s']
    normal = conf[~conf['saturated']]

    return normal


def load_recharge_data(month_code):
    """Load and filter recharge data for a month."""
    csv_path = RECHARGE_DIR / f"recharge_{month_code}_2024.csv"
    if not csv_path.exists():
        print(f"  Recharge CSV not found: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    conf = df[df['confidence'] >= CONF_THRESH].copy()

    if len(conf) == 0:
        return None

    if 'theta_exceeds_porosity' in conf.columns:
        normal = conf[~conf['theta_exceeds_porosity']].copy()
    else:
        conf['saturated'] = conf['raw_mean_theta'] > conf['theta_s']
        normal = conf[~conf['saturated']].copy()

    normal = normal[(normal['recharge_mm_day'] >= -10) & (normal['recharge_mm_day'] <= 20)]

    return normal


def setup_map_axes(ax):
    """Setup map axes with consistent styling."""
    ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
    ax.set_aspect('auto')
    ax.set_facecolor('white')
    ax.add_feature(cfeature.LAND, facecolor='lightgrey', zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)


def plot_wtd_4panel():
    """Create 4-panel WTD figure (1 row × 4 cols)."""
    print("\n" + "=" * 70)
    print("CREATING 4-PANEL WTD FIGURE")
    print("=" * 70)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5),
                              subplot_kw={'projection': ccrs.PlateCarree()},
                              facecolor='white')
    plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.15,
                        wspace=0.02)

    marker_size = 4
    sm = None

    for idx, (month_code, month_label) in enumerate(MONTHS):
        ax = axes[idx]
        print(f"\n[{month_code.upper()}] Processing WTD...")

        data = load_wtd_data(month_code)
        setup_map_axes(ax)

        if data is not None and len(data) > 0:
            print(f"  Pixels: {len(data)}")
            sc = ax.scatter(data['lon'].values, data['lat'].values,
                            c=data['zb_pred'].values,
                            cmap='RdYlBu', vmin=WTD_VMIN, vmax=WTD_VMAX, s=marker_size,
                            edgecolors='none', alpha=0.9, marker='s',
                            transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
            if sm is None:
                sm = sc

        ax.text(0.02, 0.05, f'({chr(97 + idx)}) {month_label}',
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                color='black', ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='none', alpha=0.8))

        if idx == 0:
            ax.set_yticks([-30, 0, 30, 60], crs=ccrs.PlateCarree())
            ax.set_yticklabels(['-30°', '0°', '30°', '60°'], fontsize=7)
        else:
            ax.set_yticks([])

        ax.set_xticks([-90, 0, 90], crs=ccrs.PlateCarree())
        ax.set_xticklabels(['-90°', '0°', '90°'], fontsize=7)

    if sm is not None:
        cbar_ax = fig.add_axes([0.30, 0.08, 0.40, 0.03])
        cbar = plt.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Water Table Depth (m)', fontsize=11)
        cbar.ax.tick_params(labelsize=9)

    out_path = OUT_DIR / "wtd_2024_4panel.png"
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {out_path}")
    return out_path


def plot_recharge_4panel():
    """Create 4-panel recharge figure (1 row × 4 cols)."""
    print("\n" + "=" * 70)
    print("CREATING 4-PANEL RECHARGE FIGURE")
    print("=" * 70)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5),
                              subplot_kw={'projection': ccrs.PlateCarree()},
                              facecolor='white')
    plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.15,
                        wspace=0.02)

    marker_size = 4
    sm = None

    for idx, (month_code, month_label) in enumerate(MONTHS):
        ax = axes[idx]
        print(f"\n[{month_code.upper()}] Processing recharge...")

        data = load_recharge_data(month_code)
        setup_map_axes(ax)

        if data is not None and len(data) > 0:
            print(f"  Pixels: {len(data)}")
            values = np.clip(data['recharge_mm_day'].values, RECHARGE_VMIN, RECHARGE_VMAX)
            sc = ax.scatter(data['lon'].values, data['lat'].values,
                            c=values,
                            cmap='RdYlBu', vmin=RECHARGE_VMIN, vmax=RECHARGE_VMAX, s=marker_size,
                            edgecolors='none', alpha=0.9, marker='s',
                            transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
            if sm is None:
                sm = sc

        ax.text(0.02, 0.05, f'({chr(97 + idx)}) {month_label}',
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                color='black', ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='none', alpha=0.8))

        if idx == 0:
            ax.set_yticks([-30, 0, 30, 60], crs=ccrs.PlateCarree())
            ax.set_yticklabels(['-30°', '0°', '30°', '60°'], fontsize=7)
        else:
            ax.set_yticks([])

        ax.set_xticks([-90, 0, 90], crs=ccrs.PlateCarree())
        ax.set_xticklabels(['-90°', '0°', '90°'], fontsize=7)

    if sm is not None:
        cbar_ax = fig.add_axes([0.30, 0.08, 0.40, 0.03])
        cbar = plt.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Groundwater Recharge (mm/day)', fontsize=11)
        cbar.ax.tick_params(labelsize=9)

    out_path = OUT_DIR / "recharge_2024_4panel.png"
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {out_path}")
    return out_path


def plot_combined_2x4():
    """Create combined 4×2 figure - top 4 WTD (a-d), bottom 4 recharge (e-h) - 3:2 aspect."""
    print("\n" + "=" * 70)
    print("CREATING COMBINED 4×2 FIGURE (WTD + RECHARGE) - 3:2 ASPECT")
    print("=" * 70)

    # 4 rows × 2 columns, aspect ratio ~3:2 (4.70" × 3.10" target)
    # Scale up 3x for quality: 14.1" × 9.3"
    fig, axes = plt.subplots(4, 2, figsize=(14.1, 9.3),
                              subplot_kw={'projection': ccrs.PlateCarree()},
                              facecolor='white')
    plt.subplots_adjust(left=0.01, right=0.89, top=0.98, bottom=0.02,
                        hspace=0.03, wspace=0.01)

    marker_size = 2
    sm_wtd = None
    sm_recharge = None

    # Top 4 panels: WTD (a, b, c, d)
    for idx, (month_code, month_label) in enumerate(MONTHS):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]
        print(f"\n[{month_code.upper()}] Processing WTD...")

        data = load_wtd_data(month_code)
        setup_map_axes(ax)

        if data is not None and len(data) > 0:
            print(f"  WTD pixels: {len(data)}")
            sc = ax.scatter(data['lon'].values, data['lat'].values,
                            c=data['zb_pred'].values,
                            cmap='RdYlBu', vmin=WTD_VMIN, vmax=WTD_VMAX, s=marker_size,
                            edgecolors='none', alpha=0.9, marker='s',
                            transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
            if sm_wtd is None:
                sm_wtd = sc

        # Panel label: (a) Mar, (b) Jun, (c) Sep, (d) Dec
        ax.text(0.02, 0.06, f'({chr(97 + idx)}) {month_label}',
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                color='black', ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.1', facecolor='white',
                          edgecolor='none', alpha=0.85))

        ax.set_yticks([])
        ax.set_xticks([])

    # Bottom 4 panels: Recharge (e, f, g, h)
    for idx, (month_code, month_label) in enumerate(MONTHS):
        row = 2 + idx // 2
        col = idx % 2
        ax = axes[row, col]
        print(f"\n[{month_code.upper()}] Processing recharge...")

        data = load_recharge_data(month_code)
        setup_map_axes(ax)

        if data is not None and len(data) > 0:
            print(f"  Recharge pixels: {len(data)}")
            values = np.clip(data['recharge_mm_day'].values, RECHARGE_VMIN, RECHARGE_VMAX)
            sc = ax.scatter(data['lon'].values, data['lat'].values,
                            c=values,
                            cmap='RdYlBu', vmin=RECHARGE_VMIN, vmax=RECHARGE_VMAX, s=marker_size,
                            edgecolors='none', alpha=0.9, marker='s',
                            transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
            if sm_recharge is None:
                sm_recharge = sc

        # Panel label: (e) Mar, (f) Jun, (g) Sep, (h) Dec
        ax.text(0.02, 0.06, f'({chr(101 + idx)}) {month_label}',
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                color='black', ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.1', facecolor='white',
                          edgecolor='none', alpha=0.85))

        ax.set_yticks([])
        ax.set_xticks([])

    # Colorbars on the right side
    # WTD colorbar (top half)
    cbar_ax1 = fig.add_axes([0.91, 0.52, 0.015, 0.44])
    cbar1 = plt.colorbar(sm_wtd, cax=cbar_ax1, orientation='vertical')
    cbar1.set_label('Water Table Depth (m)', fontsize=11, fontweight='bold')
    cbar1.ax.tick_params(labelsize=9)

    # Recharge colorbar (bottom half)
    cbar_ax2 = fig.add_axes([0.91, 0.02, 0.015, 0.44])
    cbar2 = plt.colorbar(sm_recharge, cax=cbar_ax2, orientation='vertical')
    cbar2.set_label('Recharge (mm/day)', fontsize=11, fontweight='bold')
    cbar2.ax.tick_params(labelsize=9)

    out_path = OUT_DIR / "wtd_recharge_2024_combined.png"
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {out_path}")
    return out_path


def main():
    print("=" * 70)
    print("GENERATE 4-PANEL FIGURES FOR SMAP HIGHLIGHTS")
    print("Selected months: March, June, September, December")
    print("=" * 70)

    wtd_path = plot_wtd_4panel()
    recharge_path = plot_recharge_4panel()
    combined_path = plot_combined_2x4()

    print("\n" + "=" * 70)
    print("ALL FIGURES GENERATED:")
    print(f"  1. {wtd_path}")
    print(f"  2. {recharge_path}")
    print(f"  3. {combined_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
