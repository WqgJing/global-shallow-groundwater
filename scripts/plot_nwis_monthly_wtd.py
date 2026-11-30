#!/usr/bin/env python3
"""
Plot monthly mean WTD from USGS NWIS wells for 2024.
Generates 12 satellite maps (one per month).
PARALLEL version for speed.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.img_tiles import GoogleTiles
from multiprocessing import Pool, cpu_count
import warnings
import sys
warnings.filterwarnings('ignore')

METADATA_PATH = Path('/path/to/project/ML_map/data/all_gw_sites_metadata.csv')
TIMESERIES_DIR = Path('/path/to/project/ML_map/data/gw_2022_2024')
OUTPUT_DIR = Path('/path/to/project/Recharge_Xgboost_montzka/output/nwis_monthly_wtd_2024')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FT_TO_M = 0.3048
MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

LON_MIN, LON_MAX = -125, -66
LAT_MIN, LAT_MAX = 24, 50


class ESRIWorldImagery(GoogleTiles):
    def _image_url(self, tile):
        x, y, z = tile
        return (f'https://server.arcgisonline.com/ArcGIS/rest/services/'
                f'World_Imagery/MapServer/tile/{z}/{y}/{x}')


def load_metadata():
    """Load well metadata with locations."""
    print("Loading metadata...")
    sys.stdout.flush()
    df = pd.read_csv(METADATA_PATH)
    df['site_no'] = df['site_no'].astype(str)

    df = df[(df['dec_long_va'] >= LON_MIN) & (df['dec_long_va'] <= LON_MAX) &
            (df['dec_lat_va'] >= LAT_MIN) & (df['dec_lat_va'] <= LAT_MAX)]

    print(f"  CONUS wells: {len(df):,}")
    sys.stdout.flush()
    return df


def process_single_file(f):
    """Process a single CSV file - extract 2024 data."""
    try:
        df = pd.read_csv(f, dtype={'dateTime': str, 'value_ft': float, 'param': str})

        # Filter to param 72019 (depth to water level) ONLY
        # param 62610 is elevation above datum (NOT depth!)
        df = df[df['param'] == '72019']

        df = df[df['dateTime'].str.startswith('2024')]

        if len(df) > 0:
            # Extract month from string (faster than datetime parsing)
            df['month'] = df['dateTime'].str[5:7].astype(int)
            # param 72019 = depth below surface (positive = deeper)
            df['wtd_m'] = df['value_ft'].abs() * FT_TO_M

            # Filter unrealistic values (WTD > 200m is very rare, > 1000m is error)
            df = df[(df['wtd_m'] >= 0) & (df['wtd_m'] <= 200)]

            if len(df) > 0:
                df['site_no'] = f.stem
                return df[['site_no', 'month', 'wtd_m']]
    except:
        pass
    return None


def load_all_timeseries_parallel(n_workers=4):
    """Load all time series data for 2024 - PARALLEL version."""
    print(f"\nLoading time series data (parallel, {n_workers} workers)...")
    sys.stdout.flush()

    files = list(TIMESERIES_DIR.glob('*.csv'))
    n_files = len(files)
    print(f"  Found {n_files:,} files")
    sys.stdout.flush()

    with Pool(n_workers) as pool:
        results = pool.map(process_single_file, files)

    valid_results = [r for r in results if r is not None]

    if valid_results:
        combined = pd.concat(valid_results, ignore_index=True)
        print(f"  Total 2024 observations: {len(combined):,}")
        print(f"  Wells with 2024 data: {combined['site_no'].nunique():,}")
        sys.stdout.flush()
        return combined
    return pd.DataFrame()


def compute_monthly_means(ts_data):
    """Compute monthly mean WTD per well."""
    print("\nComputing monthly means...")
    sys.stdout.flush()

    monthly = ts_data.groupby(['site_no', 'month']).agg({
        'wtd_m': ['mean', 'count']
    }).reset_index()
    monthly.columns = ['site_no', 'month', 'wtd_mean', 'n_obs']

    print(f"  Monthly means computed: {len(monthly):,} well-months")
    sys.stdout.flush()

    for m in range(1, 13):
        n = len(monthly[monthly['month'] == m])
        print(f"    {MONTHS[m-1].upper()}: {n:,} wells")
    sys.stdout.flush()

    return monthly


def plot_monthly_map(monthly_data, metadata, month_num, month_name):
    """Plot satellite map for one month."""

    month_df = monthly_data[monthly_data['month'] == month_num].copy()
    month_df = month_df.merge(
        metadata[['site_no', 'dec_lat_va', 'dec_long_va']],
        on='site_no', how='left'
    )
    month_df = month_df.dropna(subset=['dec_lat_va', 'dec_long_va'])

    if len(month_df) == 0:
        print(f"  {month_name.upper()}: No data")
        sys.stdout.flush()
        return None

    lats = month_df['dec_lat_va'].values
    lons = month_df['dec_long_va'].values
    wtd = month_df['wtd_mean'].values

    # Fixed colorbar 0-3m
    vmin = 0
    vmax = 3

    tile_source = ESRIWorldImagery()

    fig = plt.figure(figsize=(16, 10), facecolor='black')
    ax = fig.add_subplot(1, 1, 1, projection=tile_source.crs)
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.add_image(tile_source, 5)
    ax.add_feature(cfeature.STATES, linewidth=0.3, edgecolor='white', zorder=2)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='white', zorder=2)

    sc = ax.scatter(lons, lats, c=wtd,
                    cmap='RdYlBu', vmin=vmin, vmax=vmax, s=10,
                    edgecolors='none', alpha=0.9,
                    transform=ccrs.PlateCarree(), zorder=3)

    cbar = plt.colorbar(sc, ax=ax, orientation='vertical', shrink=0.7, pad=0.02)
    cbar.set_label('Water Table Depth (m)', fontsize=12, color='white')
    cbar.ax.tick_params(colors='white')

    ax.set_title(f'USGS NWIS Wells - {month_name.upper()} 2024\n'
                 f'{len(month_df):,} wells',
                 fontsize=14, fontweight='bold', color='white',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

    out_path = OUTPUT_DIR / f'nwis_wtd_{month_name}_2024.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='black')
    plt.close()

    print(f"  {month_name.upper()}: {len(month_df):,} wells, WTD {wtd.mean():.2f}m mean -> {out_path.name}")
    sys.stdout.flush()

    return month_df


def main():
    print("=" * 70)
    print("USGS NWIS Monthly WTD Maps - 2024 (PARALLEL)")
    print("=" * 70)
    print(f"Start: {datetime.now()}")
    print(f"CPUs available: {cpu_count()}")
    sys.stdout.flush()

    metadata = load_metadata()

    # Use 8 workers (match SLURM cpus-per-task)
    ts_data = load_all_timeseries_parallel(n_workers=8)

    if len(ts_data) == 0:
        print("ERROR: No 2024 time series data found!")
        sys.stdout.flush()
        return

    monthly = compute_monthly_means(ts_data)

    print("\nGenerating maps...")
    sys.stdout.flush()
    all_monthly_data = []

    for m in range(1, 13):
        month_df = plot_monthly_map(monthly, metadata, m, MONTHS[m-1])
        if month_df is not None:
            month_df['month_name'] = MONTHS[m-1]
            all_monthly_data.append(month_df)

    if all_monthly_data:
        combined = pd.concat(all_monthly_data, ignore_index=True)
        csv_path = OUTPUT_DIR / 'nwis_monthly_wtd_2024.csv'
        combined.to_csv(csv_path, index=False)
        print(f"\nSaved: {csv_path}")
        sys.stdout.flush()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total wells with 2024 data: {monthly['site_no'].nunique():,}")
    print(f"Total well-month observations: {len(monthly):,}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"\nEnd: {datetime.now()}")
    sys.stdout.flush()


if __name__ == '__main__':
    main()
