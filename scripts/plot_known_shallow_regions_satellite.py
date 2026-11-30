#!/usr/bin/env python3
"""
Create satellite basemap with known shallow GW regions labeled.
Style matches known_shallow_regions.png but filtering matches wtd_jul_2024_single.png:
  - Confidence >= 0.6
  - Remove saturated pixels (raw_mean_theta > theta_s)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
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
PRED_FILE = BASE / "output/global_predictions_monthly_2024/csv/wtd_jul_2024.csv"
OUTPUT_DIR = BASE / "output"

# Same filtering as wtd_jul_2024_single.png
CONF_THRESH = 0.6

# Same colorbar range as wtd_jul_2024_single.png (12-panel style)
FIXED_VMIN = 0.0
FIXED_VMAX = 2.0

# Known shallow GW regions with lat/lon boxes and colors
REGIONS = {
    'Florida Everglades': {'lat': (25, 28), 'lon': (-82, -80), 'color': 'lime'},
    'Louisiana Gulf': {'lat': (29, 31), 'lon': (-93, -89), 'color': 'lime'},
    'Amazon Basin': {'lat': (-10, 5), 'lon': (-70, -50), 'color': 'lime'},
    'Pantanal': {'lat': (-22, -16), 'lon': (-58, -54), 'color': 'lime'},
    'Ganges Delta': {'lat': (21, 25), 'lon': (88, 92), 'color': 'cyan'},
    'Mekong Delta': {'lat': (9, 12), 'lon': (105, 107), 'color': 'cyan'},
    'Niger Delta': {'lat': (4, 6), 'lon': (5, 8), 'color': 'yellow'},
    'Congo Basin': {'lat': (-5, 5), 'lon': (15, 25), 'color': 'yellow'},
    'Netherlands': {'lat': (51, 54), 'lon': (3, 7), 'color': 'magenta'},
    'UK Fens': {'lat': (52, 53), 'lon': (-0.5, 0.5), 'color': 'magenta'},
    'Siberia West': {'lat': (55, 65), 'lon': (65, 85), 'color': 'orange'},
    'Hudson Bay Lowlands': {'lat': (50, 60), 'lon': (-95, -80), 'color': 'orange'},
    'Alaska/Yukon': {'lat': (60, 70), 'lon': (-165, -140), 'color': 'orange'},
    'Okavango Delta': {'lat': (-20, -18), 'lon': (22, 24), 'color': 'yellow'},
    'Sudd (South Sudan)': {'lat': (6, 10), 'lon': (29, 32), 'color': 'yellow'},
    'Bangladesh': {'lat': (22, 26), 'lon': (88, 92), 'color': 'cyan'},
    'Scandinavia Wetlands': {'lat': (60, 70), 'lon': (15, 30), 'color': 'magenta'},
}


def main():
    print("=" * 70)
    print("KNOWN SHALLOW GW REGIONS - SATELLITE MAP")
    print("July 2024 (Montzka Model)")
    print("Same filtering as wtd_jul_2024_single.png")
    print("=" * 70)

    print("\nLoading predictions...")
    df = pd.read_csv(PRED_FILE)
    print(f"  Total pixels: {len(df)}")

    # Filter confident (same as wtd_jul_2024_single.png)
    conf_df = df[df['confidence'] >= CONF_THRESH].copy()
    print(f"  Confident pixels (>={CONF_THRESH}): {len(conf_df)}")

    # Remove saturated pixels (same as wtd_jul_2024_single.png)
    conf_df['saturated'] = conf_df['raw_mean_theta'] > conf_df['theta_s']
    plot_df = conf_df[~conf_df['saturated']].copy()
    print(f"  After removing saturated: {len(plot_df)} (removed {conf_df['saturated'].sum()})")

    try:
        from cartopy.io.img_tiles import GoogleTiles

        class ESRIWorldImagery(GoogleTiles):
            def _image_url(self, tile):
                x, y, z = tile
                return (f'https://server.arcgisonline.com/ArcGIS/rest/services/'
                        f'World_Imagery/MapServer/tile/{z}/{y}/{x}')
        tile_source = ESRIWorldImagery()
        use_tiles = True
        print("  Using ESRI satellite tiles")
    except Exception as e:
        use_tiles = False
        print(f"  Satellite tiles not available: {e}")

    # Create figure (white background)
    print("\nCreating plot...")
    if use_tiles:
        fig = plt.figure(figsize=(20, 10), facecolor='white')
        ax = fig.add_subplot(1, 1, 1, projection=tile_source.crs)
        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.add_image(tile_source, 3)
    else:
        fig = plt.figure(figsize=(20, 10), facecolor='white')
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.stock_img()

    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='white', zorder=2)

    # Plot predictions (same colorbar as wtd_jul_2024_single.png: 0-2m)
    sc = ax.scatter(plot_df['lon'].values, plot_df['lat'].values,
                    c=plot_df['zb_pred'].values,
                    cmap='RdYlBu', vmin=FIXED_VMIN, vmax=FIXED_VMAX, s=3,
                    edgecolors='none', alpha=0.9,
                    transform=ccrs.PlateCarree(), zorder=3, rasterized=True)

    print("\nRegion statistics:")
    print("-" * 80)
    print(f"{'Region':<25} {'N_pixels':<10} {'Mean WTD(m)':<12} {'<1m':<10}")
    print("-" * 80)

    region_stats = []

    for name, bounds in REGIONS.items():
        lat_min, lat_max = bounds['lat']
        lon_min, lon_max = bounds['lon']
        color = bounds['color']

        # Count pixels in region (using filtered data)
        mask = ((plot_df['lat'] >= lat_min) & (plot_df['lat'] <= lat_max) &
                (plot_df['lon'] >= lon_min) & (plot_df['lon'] <= lon_max))
        region_df = plot_df[mask]
        n_pixels = len(region_df)

        if n_pixels > 0:
            mean_zb = region_df['zb_pred'].mean()
            pct_shallow = (region_df['zb_pred'] < 1.0).sum() / n_pixels * 100
            print(f'{name:<25} {n_pixels:<10} {mean_zb:<12.2f} {pct_shallow:<10.1f}%')
            region_stats.append({'Region': name, 'N_pixels': n_pixels, 'Mean_WTD_m': round(mean_zb, 2), 'Pct_below_1m': round(pct_shallow, 1)})
        else:
            print(f'{name:<25} {0:<10} {"N/A":<12} {"N/A":<10}')
            region_stats.append({'Region': name, 'N_pixels': 0, 'Mean_WTD_m': np.nan, 'Pct_below_1m': np.nan})

        rect = Rectangle((lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
                         linewidth=2, edgecolor=color, facecolor='none',
                         transform=ccrs.PlateCarree(), zorder=4)
        ax.add_patch(rect)

        label_lat = lat_max + 2
        label_lon = (lon_min + lon_max) / 2

        # Adjust label position for regions near top
        if label_lat > 72:
            label_lat = lat_min - 3

        ax.text(label_lon, label_lat, f'{name}\n({n_pixels})',
                fontsize=7, fontweight='bold', color=color,
                ha='center', va='bottom',
                transform=ccrs.PlateCarree(),
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7),
                zorder=5)

    print("-" * 80)

    stats_df = pd.DataFrame(region_stats)
    stats_csv = OUTPUT_DIR / 'known_shallow_regions_stats.csv'
    stats_df.to_csv(stats_csv, index=False)
    print(f"\nSaved stats table: {stats_csv}")

    cbar = plt.colorbar(sc, ax=ax, orientation='vertical', shrink=0.6, pad=0.02)
    cbar.set_label('Predicted WTD (m)', fontsize=12, color='white')
    cbar.ax.tick_params(colors='white')

    ax.set_title(f'Known Shallow GW Regions - July 2024 (Montzka Model)\n'
                 f'Confidence >= {CONF_THRESH} | Saturated removed | {len(plot_df)} pixels',
                 fontsize=14, fontweight='bold', color='white',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

    out_path = OUTPUT_DIR / 'known_shallow_regions.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"\nSaved: {out_path}")
    print("=" * 70)


if __name__ == '__main__':
    main()
