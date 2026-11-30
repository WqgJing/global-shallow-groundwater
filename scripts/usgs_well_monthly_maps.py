#!/usr/bin/env python3
"""
Create monthly WTD maps from USGS well observations for 2024.
Compare spatial patterns with XGBoost predictions.
"""

import os
import pandas as pd
import numpy as np
from glob import glob
from tqdm import tqdm
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.img_tiles import GoogleTiles
import warnings
warnings.filterwarnings('ignore')


WELL_DATA_DIR = '/path/to/project/ML_map/data/gw_2022_2024'
METADATA_FILE = f'{WELL_DATA_DIR}/all_wells_metadata_2022_2024.csv'
OUTPUT_DIR = '/path/to/project/Recharge_Xgboost_montzka/output/usgs_wells_monthly_2024'
PREDICTIONS_DIR = '/path/to/project/Recharge_Xgboost_montzka/output/global_predictions_monthly_2024'

MAX_WTD_M = 10.0  # Max WTD to include (match XGBoost range)
MIN_OBS_PER_MONTH = 10  # Minimum observations per month per well

# USGS param code for depth to water below land surface
DEPTH_PARAM = '62610'

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']


class ESRIWorldImagery(GoogleTiles):
    def _image_url(self, tile):
        x, y, z = tile
        return (f'https://server.arcgisonline.com/ArcGIS/rest/services/'
                f'World_Imagery/MapServer/tile/{z}/{y}/{x}')


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading well metadata...")
    meta = pd.read_csv(METADATA_FILE)
    print(f"  Total wells in metadata: {len(meta)}")

    # Create site_no to lat/lon mapping
    site_coords = dict(zip(meta['site_no'].astype(str),
                           zip(meta['lat'], meta['lon'])))

    print("\nFinding well data files...")
    # Use os.listdir to avoid glob memory issues with many files
    all_files = [f for f in os.listdir(WELL_DATA_DIR) if f.endswith('.csv') and f != 'all_wells_metadata_2022_2024.csv']
    print(f"  Found {len(all_files)} well data files")

    monthly_data = {m: [] for m in range(1, 13)}

    print("\nProcessing well files for 2024...")
    for fname in tqdm(all_files, desc="Processing wells"):
        site_no = fname.replace('.csv', '')

        if site_no not in site_coords:
            continue

        lat, lon = site_coords[site_no]

        # Skip wells outside CONUS (rough bounds)
        if lat < 24 or lat > 50 or lon < -125 or lon > -66:
            continue

        fpath = os.path.join(WELL_DATA_DIR, fname)

        try:
            df = pd.read_csv(fpath, parse_dates=['dateTime'])

            # Filter for 2024 and depth param
            df = df[df['param'].astype(str) == DEPTH_PARAM]
            df = df[df['dateTime'].dt.year == 2024]

            if len(df) == 0:
                continue

            df['wtd_m'] = df['value_ft'] * 0.3048

            df = df[(df['wtd_m'] > 0) & (df['wtd_m'] <= MAX_WTD_M)]

            if len(df) == 0:
                continue

            df['month'] = df['dateTime'].dt.month
            monthly_means = df.groupby('month').agg({
                'wtd_m': ['mean', 'std', 'count']
            }).reset_index()
            monthly_means.columns = ['month', 'wtd_mean', 'wtd_std', 'n_obs']

            for _, row in monthly_means.iterrows():
                if row['n_obs'] >= MIN_OBS_PER_MONTH:
                    monthly_data[int(row['month'])].append({
                        'site_no': site_no,
                        'lat': lat,
                        'lon': lon,
                        'wtd_m': row['wtd_mean'],
                        'wtd_std': row['wtd_std'],
                        'n_obs': row['n_obs']
                    })

        except Exception as e:
            continue

    print("\nSaving monthly data...")
    for month in range(1, 13):
        if len(monthly_data[month]) > 0:
            df = pd.DataFrame(monthly_data[month])
            out_path = os.path.join(OUTPUT_DIR, f'usgs_wells_{MONTHS[month-1]}_2024.csv')
            df.to_csv(out_path, index=False)
            print(f"  {MONTHS[month-1]}: {len(df)} wells")

    print("\nGenerating monthly maps...")
    create_monthly_maps(monthly_data)

    create_summary_stats(monthly_data)

    print("\nDone!")

def create_monthly_maps(monthly_data):
    """Create satellite-style maps for each month."""

    tile_source = ESRIWorldImagery()

    for month in range(1, 13):
        data = monthly_data[month]
        if len(data) == 0:
            print(f"  {MONTHS[month-1]}: No data, skipping")
            continue

        df = pd.DataFrame(data)

        fig = plt.figure(figsize=(16, 10), facecolor='black')
        ax = fig.add_subplot(1, 1, 1, projection=tile_source.crs)

        ax.set_extent([-125, -66, 24, 50], crs=ccrs.PlateCarree())

        ax.add_image(tile_source, 5)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='white', zorder=2)
        ax.add_feature(cfeature.STATES, linewidth=0.3, edgecolor='white', alpha=0.5, zorder=2)

        vmin = np.percentile(df['wtd_m'], 2)
        vmax = np.percentile(df['wtd_m'], 98)
        vmin = max(0, np.floor(vmin * 10) / 10)
        vmax = np.ceil(vmax * 10) / 10
        if vmax - vmin < 0.5:
            vmax = vmin + 0.5

        sc = ax.scatter(df['lon'], df['lat'], c=df['wtd_m'],
                        cmap='RdYlBu', vmin=vmin, vmax=vmax, s=15,
                        edgecolors='none', alpha=0.9,
                        transform=ccrs.PlateCarree(), zorder=3)

        cbar = plt.colorbar(sc, ax=ax, orientation='vertical', shrink=0.6, pad=0.02)
        cbar.set_label('Water Table Depth (m)', fontsize=12, color='white')
        cbar.ax.tick_params(colors='white')

        ax.set_title(f'USGS Well Observations - {MONTHS[month-1]} 2024 (n={len(df)})',
                     fontsize=14, fontweight='bold', color='white',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

        out_path = os.path.join(OUTPUT_DIR, f'usgs_wells_{MONTHS[month-1]}_2024_map.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='black')
        plt.close()

        print(f"  {MONTHS[month-1]}: Saved map with {len(df)} wells")

def create_summary_stats(monthly_data):
    """Create summary statistics across all months."""

    stats = []
    for month in range(1, 13):
        data = monthly_data[month]
        if len(data) == 0:
            continue
        df = pd.DataFrame(data)
        stats.append({
            'month': MONTHS[month-1],
            'n_wells': len(df),
            'mean_wtd': df['wtd_m'].mean(),
            'median_wtd': df['wtd_m'].median(),
            'std_wtd': df['wtd_m'].std(),
            'min_wtd': df['wtd_m'].min(),
            'max_wtd': df['wtd_m'].max(),
            'lat_min': df['lat'].min(),
            'lat_max': df['lat'].max(),
            'lon_min': df['lon'].min(),
            'lon_max': df['lon'].max()
        })

    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(os.path.join(OUTPUT_DIR, 'usgs_wells_2024_summary.csv'), index=False)

    print("\nSummary Statistics:")
    print(stats_df[['month', 'n_wells', 'mean_wtd', 'median_wtd']].to_string(index=False))

if __name__ == '__main__':
    main()
