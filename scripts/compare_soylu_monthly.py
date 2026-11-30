#!/usr/bin/env python3
"""
Compare monthly WTD predictions with Soylu ShallowGW2021 — side by side satellite view.
Generates 12 monthly comparison maps.
"""

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
import os

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

print("=" * 70)
print("COMPARE MONTHLY WTD vs SOYLU SHALLOWGW")
print("=" * 70)

BASE_DIR = Path('/path/to/project/Recharge_Xgboost_montzka')
INPUT_DIR = BASE_DIR / 'output/global_predictions_monthly_2024/csv'
OUTPUT_DIR = BASE_DIR / 'output/global_predictions_monthly_2024/comparison_maps'
SOYLU_FILE = Path('/path/to/project/forward_sensitivity_lib/data/conus/ShallowGW2021.nc')

OUTPUT_DIR.mkdir(exist_ok=True)

CONF_THRESH = 0.6

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
MONTH_NAMES = {'jan': 'January', 'feb': 'February', 'mar': 'March',
               'apr': 'April', 'may': 'May', 'jun': 'June',
               'jul': 'July', 'aug': 'August', 'sep': 'September',
               'oct': 'October', 'nov': 'November', 'dec': 'December'}

# Day-of-year ranges for each month (0-indexed, non-leap year)
MONTH_DOY = {
    'jan': (0, 31),
    'feb': (31, 59),
    'mar': (59, 90),
    'apr': (90, 120),
    'may': (120, 151),
    'jun': (151, 181),
    'jul': (181, 212),
    'aug': (212, 243),
    'sep': (243, 273),
    'oct': (273, 304),
    'nov': (304, 334),
    'dec': (334, 365)
}

print("\nLoading Soylu ShallowGW...")
ds_soylu = xr.open_dataset(SOYLU_FILE)
soylu_lats = ds_soylu['latitude'].values
soylu_lons = ds_soylu['longitude'].values
print(f"  Soylu grid: {len(soylu_lats)} x {len(soylu_lons)}")

soylu_lon_grid, soylu_lat_grid = np.meshgrid(soylu_lons, soylu_lats)

print("\nSetting up visualization...")
try:
    from cartopy.io.img_tiles import GoogleTiles
    class ESRIWorldImagery(GoogleTiles):
        def _image_url(self, tile):
            x, y, z = tile
            return f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
    tile_source = ESRIWorldImagery()
    use_tiles = True
    print("  Using ESRI satellite tiles")
except:
    use_tiles = False
    print("  Using stock image (no satellite tiles)")

print("\n" + "=" * 70)
print("GENERATING MONTHLY COMPARISON MAPS")
print("=" * 70)

for month in MONTHS:
    print(f"\n[{month.upper()}] Processing...")

    csv_file = INPUT_DIR / f'wtd_{month}_2024.csv'
    if not csv_file.exists():
        print(f"  Skipping - file not found: {csv_file}")
        continue

    df = pd.read_csv(csv_file)
    confident = df['confidence'] >= CONF_THRESH
    n_conf = confident.sum()
    print(f"  Loaded {len(df)} pixels, {n_conf:,} confident")

    doy_start, doy_end = MONTH_DOY[month]
    soylu_month = ds_soylu['ShallowGW'].isel(time=slice(doy_start, doy_end)).mean(dim='time')
    soylu_data = soylu_month.values
    if soylu_data.shape != soylu_lat_grid.shape:
        soylu_data = soylu_data.T

    # Extract valid (non-NaN) points for scatter plot
    valid_mask = ~np.isnan(soylu_data)
    soylu_valid_lons = soylu_lon_grid[valid_mask]
    soylu_valid_lats = soylu_lat_grid[valid_mask]
    soylu_valid_vals = soylu_data[valid_mask]
    soylu_shallow = np.sum(soylu_valid_vals > 0.5)

    # Create figure with 2x1 layout (stacked vertically)
    fig = plt.figure(figsize=(20, 16), facecolor='none')

    # Top: Our predictions (a)
    if use_tiles:
        ax1 = fig.add_subplot(2, 1, 1, projection=tile_source.crs)
        ax1.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax1.add_image(tile_source, 3)
    else:
        ax1 = fig.add_subplot(2, 1, 1, projection=ccrs.PlateCarree())
        ax1.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax1.stock_img()

    ax1.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)

    if n_conf > 0:
        sc = ax1.scatter(df.loc[confident, 'lon'], df.loc[confident, 'lat'],
                         c=df.loc[confident, 'zb_pred'], cmap='RdYlBu', vmin=0, vmax=2, s=3,
                         edgecolors='none', alpha=0.9, transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
        cbar = plt.colorbar(sc, ax=ax1, orientation='vertical', shrink=0.8, pad=0.02)
        cbar.set_label('WTD (m)', fontsize=11, color='black')
        cbar.ax.tick_params(colors='black')

    ax1.set_title('(a)', fontsize=14, fontweight='bold', color='black', loc='left')

    # Bottom: Soylu (b)
    if use_tiles:
        ax2 = fig.add_subplot(2, 1, 2, projection=tile_source.crs)
        ax2.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax2.add_image(tile_source, 3)
    else:
        ax2 = fig.add_subplot(2, 1, 2, projection=ccrs.PlateCarree())
        ax2.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax2.stock_img()

    ax2.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)

    # Plot Soylu as scatter with single color (binary data - all values are 1.0)
    sc2 = ax2.scatter(soylu_valid_lons, soylu_valid_lats, c='#d62728', s=3,
                      edgecolors='none', alpha=0.9,
                      transform=ccrs.PlateCarree(), zorder=3, rasterized=True)

    # Add invisible colorbar to match spacing with (a)
    cbar2 = plt.colorbar(sc2, ax=ax2, orientation='vertical', shrink=0.8, pad=0.02)
    cbar2.ax.set_visible(False)

    ax2.set_title('(b)', fontsize=14, fontweight='bold', color='black', loc='left')

    plt.tight_layout()
    out_path = OUTPUT_DIR / f'soylu_vs_ours_{month}_2024.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight', transparent=True)
    print(f"  Saved: {out_path}")
    plt.close()

ds_soylu.close()

print("\n" + "=" * 70)
print("DONE - Generated 12 monthly comparison maps")
print("=" * 70)
