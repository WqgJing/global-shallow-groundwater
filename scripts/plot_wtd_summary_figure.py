#!/usr/bin/env python
"""
Create a publication-quality summary figure for global WTD predictions.

Layout:
  - Panel (a): Annual mean WTD (large map)
  - Panel (b): Seasonal amplitude (max - min WTD)
  - Panel (c): Zonal mean profile (latitude vs WTD)

Style inspired by Fan et al. (2013) Science and similar global hydrology papers.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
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
PRED_DIR = BASE / "output/global_predictions_monthly_2024/csv"
OUT_DIR = BASE / "output/global_predictions_monthly_2024"

CONF_THRESH = 0.6

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']


def load_all_months():
    """Load all monthly data and compute statistics per pixel."""
    print("Loading all monthly data...")

    all_data = {}

    for month in MONTHS:
        csv_path = PRED_DIR / f"wtd_{month}_2024.csv"
        if not csv_path.exists():
            print(f"  Warning: {csv_path} not found")
            continue

        df = pd.read_csv(csv_path)
        conf = df[df['confidence'] >= CONF_THRESH].copy()

        conf['saturated'] = conf['raw_mean_theta'] > conf['theta_s']
        conf = conf[~conf['saturated']]

        # Use grid_id as key
        for _, row in conf.iterrows():
            gid = row['grid_id']
            if gid not in all_data:
                all_data[gid] = {
                    'lat': row['lat'],
                    'lon': row['lon'],
                    'zb_values': []
                }
            all_data[gid]['zb_values'].append(row['zb_pred'])

        print(f"  {month}: {len(conf)} pixels")

    # Compute statistics for pixels with enough months
    print("\nComputing annual statistics...")
    results = []
    for gid, data in all_data.items():
        if len(data['zb_values']) >= 6:  # At least 6 months of data
            zb_arr = np.array(data['zb_values'])
            results.append({
                'lat': data['lat'],
                'lon': data['lon'],
                'mean_zb': np.mean(zb_arr),
                'amplitude': np.max(zb_arr) - np.min(zb_arr),
                'std_zb': np.std(zb_arr),
                'n_months': len(zb_arr)
            })

    df_stats = pd.DataFrame(results)
    print(f"Pixels with >= 6 months: {len(df_stats)}")

    return df_stats


def main():
    print("=" * 70)
    print("CREATE WTD SUMMARY FIGURE")
    print("Annual Mean + Seasonal Amplitude + Zonal Profile")
    print("=" * 70)

    df = load_all_months()

    if len(df) == 0:
        print("ERROR: No data to plot")
        return

    print(f"\nAnnual Mean WTD: {df['mean_zb'].mean():.2f} ± {df['mean_zb'].std():.2f} m")
    print(f"Seasonal Amplitude: {df['amplitude'].mean():.2f} ± {df['amplitude'].std():.2f} m")

    fig = plt.figure(figsize=(14, 10), facecolor='white')

    # GridSpec: 2 rows, 2 cols
    # Top row: Annual mean map (spans both columns partially) + zonal profile
    # Bottom row: Seasonal amplitude map
    gs = gridspec.GridSpec(2, 5, figure=fig,
                           height_ratios=[1, 1],
                           width_ratios=[1, 1, 1, 1, 0.4],
                           hspace=0.15, wspace=0.05,
                           left=0.05, right=0.95, top=0.95, bottom=0.08)

    cmap_wtd = 'RdYlBu'
    cmap_amp = 'YlOrRd'

    # ===== Panel (a): Annual Mean WTD =====
    ax1 = fig.add_subplot(gs[0, 0:4], projection=ccrs.PlateCarree())
    ax1.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
    ax1.set_facecolor('white')
    ax1.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor='black')
    ax1.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor='gray', alpha=0.5)

    vmin1, vmax1 = 0, 2.5
    sc1 = ax1.scatter(df['lon'], df['lat'], c=df['mean_zb'],
                      cmap=cmap_wtd, vmin=vmin1, vmax=vmax1, s=3,
                      edgecolors='none', alpha=0.9, marker='s',
                      transform=ccrs.PlateCarree(), rasterized=True)

    cbar1_ax = fig.add_axes([0.05, 0.52, 0.55, 0.015])
    cbar1 = plt.colorbar(sc1, cax=cbar1_ax, orientation='horizontal')
    cbar1.set_label('Annual Mean Water Table Depth (m)', fontsize=10)
    cbar1.ax.tick_params(labelsize=8)

    ax1.text(0.02, 0.95, '(a) Annual Mean WTD',
             transform=ax1.transAxes, fontsize=11, fontweight='bold',
             ha='left', va='top')

    # ===== Panel (c): Zonal Mean Profile =====
    ax3 = fig.add_subplot(gs[0, 4])

    lat_bins = np.arange(-60, 80, 5)
    zonal_means = []
    zonal_stds = []
    lat_centers = []

    for i in range(len(lat_bins) - 1):
        mask = (df['lat'] >= lat_bins[i]) & (df['lat'] < lat_bins[i+1])
        if mask.sum() > 10:
            zonal_means.append(df.loc[mask, 'mean_zb'].mean())
            zonal_stds.append(df.loc[mask, 'mean_zb'].std())
            lat_centers.append((lat_bins[i] + lat_bins[i+1]) / 2)

    zonal_means = np.array(zonal_means)
    zonal_stds = np.array(zonal_stds)
    lat_centers = np.array(lat_centers)

    # Plot zonal profile (horizontal bars)
    ax3.fill_betweenx(lat_centers, zonal_means - zonal_stds, zonal_means + zonal_stds,
                      alpha=0.3, color='steelblue')
    ax3.plot(zonal_means, lat_centers, 'o-', color='steelblue', markersize=4, linewidth=1.5)

    ax3.set_ylim(-60, 75)
    ax3.set_xlim(0, 2.5)
    ax3.set_xlabel('WTD (m)', fontsize=9)
    ax3.set_ylabel('Latitude (°)', fontsize=9)
    ax3.tick_params(labelsize=8)
    ax3.grid(True, alpha=0.3)
    ax3.text(0.05, 0.95, '(c)', transform=ax3.transAxes, fontsize=11, fontweight='bold',
             ha='left', va='top')

    # ===== Panel (b): Seasonal Amplitude =====
    ax2 = fig.add_subplot(gs[1, 0:4], projection=ccrs.PlateCarree())
    ax2.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
    ax2.set_facecolor('white')
    ax2.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor='black')
    ax2.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor='gray', alpha=0.5)

    vmin2, vmax2 = 0, 1.5
    sc2 = ax2.scatter(df['lon'], df['lat'], c=df['amplitude'],
                      cmap=cmap_amp, vmin=vmin2, vmax=vmax2, s=3,
                      edgecolors='none', alpha=0.9, marker='s',
                      transform=ccrs.PlateCarree(), rasterized=True)

    cbar2_ax = fig.add_axes([0.05, 0.06, 0.55, 0.015])
    cbar2 = plt.colorbar(sc2, cax=cbar2_ax, orientation='horizontal')
    cbar2.set_label('Seasonal Amplitude (max - min WTD, m)', fontsize=10)
    cbar2.ax.tick_params(labelsize=8)

    ax2.text(0.02, 0.95, '(b) Seasonal Amplitude',
             transform=ax2.transAxes, fontsize=11, fontweight='bold',
             ha='left', va='top')

    # ===== Panel (d): Histogram inset =====
    ax4 = fig.add_subplot(gs[1, 4])

    ax4.hist(df['mean_zb'], bins=30, orientation='horizontal',
             color='steelblue', alpha=0.7, edgecolor='white', linewidth=0.5)
    ax4.set_ylim(0, 2.5)
    ax4.set_xlabel('Count', fontsize=9)
    ax4.set_ylabel('Mean WTD (m)', fontsize=9)
    ax4.tick_params(labelsize=8)
    ax4.text(0.05, 0.95, '(d)', transform=ax4.transAxes, fontsize=11, fontweight='bold',
             ha='left', va='top')

    stats_text = (f"n = {len(df):,}\n"
                  f"Mean = {df['mean_zb'].mean():.2f} m\n"
                  f"Median = {df['mean_zb'].median():.2f} m")
    ax4.text(0.95, 0.05, stats_text, transform=ax4.transAxes, fontsize=8,
             ha='right', va='bottom', family='monospace',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    out_path = OUT_DIR / "wtd_2024_summary_figure.png"
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()

    print(f"\n{'='*70}")
    print(f"DONE - Saved: {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
