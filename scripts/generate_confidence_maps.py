#!/usr/bin/env python3
"""
Generate confidence maps for global WTD predictions.

Shows the spatial distribution of prediction confidence (0-1),
which reflects the ill-posedness of the inverse problem.

High confidence (blue) = well-posed, reliable prediction
Low confidence (red) = ill-posed, unreliable prediction
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.img_tiles import GoogleTiles
import os
from glob import glob

class ESRIWorldImagery(GoogleTiles):
    def _image_url(self, tile):
        x, y, z = tile
        return (f'https://server.arcgisonline.com/ArcGIS/rest/services/'
                f'World_Imagery/MapServer/tile/{z}/{y}/{x}')

INPUT_DIR = '/path/to/project/Recharge_Xgboost_montzka/output/global_predictions_monthly_2024'
OUTPUT_DIR = INPUT_DIR  # Save in same directory

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']


def plot_confidence_map(df, month, output_path):
    """Generate confidence map with satellite background."""

    # Filter confident predictions only (conf >= 0.6)
    df_conf = df[df['confidence'] >= 0.6].copy()

    if len(df_conf) == 0:
        print(f"  No confident predictions for {month}")
        return

    lats = df_conf['lat'].values
    lons = df_conf['lon'].values
    conf = df_conf['confidence'].values

    mean_conf = conf.mean()
    median_conf = np.median(conf)
    std_conf = conf.std()

    print(f"  {month.upper()}: {len(df_conf):,} pixels, "
          f"mean conf={mean_conf:.3f}, median={median_conf:.3f}")

    tile_source = ESRIWorldImagery()

    fig = plt.figure(figsize=(20, 10), facecolor='black')
    ax = fig.add_subplot(1, 1, 1, projection=tile_source.crs)
    ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())

    ax.add_image(tile_source, 3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='white', zorder=2)

    # Plot confidence - use RdYlBu reversed (blue=high confidence, red=low)
    sc = ax.scatter(lons, lats, c=conf,
                    cmap='RdYlBu', vmin=0.6, vmax=1.0, s=3,
                    edgecolors='none', alpha=0.9,
                    transform=ccrs.PlateCarree(), zorder=3, rasterized=True)

    cbar = plt.colorbar(sc, ax=ax, orientation='vertical', shrink=0.6, pad=0.02)
    cbar.set_label('Prediction Confidence', fontsize=12, color='white')
    cbar.ax.tick_params(colors='white')

    month_names = {'jan': 'January', 'feb': 'February', 'mar': 'March',
                   'apr': 'April', 'may': 'May', 'jun': 'June',
                   'jul': 'July', 'aug': 'August', 'sep': 'September',
                   'oct': 'October', 'nov': 'November', 'dec': 'December'}

    ax.set_title(f'WTD Prediction Confidence - {month_names[month]} 2024\n'
                 f'n={len(df_conf):,} pixels, mean={mean_conf:.2f}, median={median_conf:.2f}',
                 fontsize=14, fontweight='bold', color='white',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='black')
    plt.close()


def main():
    print("=" * 60)
    print("Generating Confidence Maps for 2024 WTD Predictions")
    print("=" * 60)

    for month in MONTHS:
        input_file = os.path.join(INPUT_DIR, f'wtd_{month}_2024.csv')
        output_file = os.path.join(OUTPUT_DIR, f'confidence_{month}_2024_satellite.png')

        if not os.path.exists(input_file):
            print(f"  Skipping {month} - file not found")
            continue

        print(f"\nProcessing {month}...")
        df = pd.read_csv(input_file)
        plot_confidence_map(df, month, output_file)
        print(f"  Saved: {output_file}")

    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)

    all_conf = []
    for month in MONTHS:
        input_file = os.path.join(INPUT_DIR, f'wtd_{month}_2024.csv')
        if os.path.exists(input_file):
            df = pd.read_csv(input_file)
            df_conf = df[df['confidence'] >= 0.6]
            all_conf.extend(df_conf['confidence'].tolist())

    all_conf = np.array(all_conf)
    print(f"\nAll months combined:")
    print(f"  Total confident pixels: {len(all_conf):,}")
    print(f"  Mean confidence: {all_conf.mean():.3f}")
    print(f"  Median confidence: {np.median(all_conf):.3f}")
    print(f"  Std confidence: {all_conf.std():.3f}")
    print(f"  Min confidence: {all_conf.min():.3f}")
    print(f"  Max confidence: {all_conf.max():.3f}")

    print(f"\nConfidence distribution:")
    bins = [0.6, 0.7, 0.8, 0.9, 1.0]
    for i in range(len(bins)-1):
        mask = (all_conf >= bins[i]) & (all_conf < bins[i+1])
        pct = mask.sum() / len(all_conf) * 100
        print(f"  {bins[i]:.1f}-{bins[i+1]:.1f}: {mask.sum():,} ({pct:.1f}%)")

    print("\nDone!")


if __name__ == '__main__':
    main()
