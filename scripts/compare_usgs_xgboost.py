#!/usr/bin/env python3
"""
Compare USGS well observations with XGBoost WTD predictions.
Creates side-by-side maps and computes spatial correlation statistics.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.img_tiles import GoogleTiles
from scipy.spatial import cKDTree
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


USGS_DIR = '/path/to/project/Recharge_Xgboost_montzka/output/usgs_wells_monthly_2024'
XGBOOST_DIR = '/path/to/project/Recharge_Xgboost_montzka/output/global_predictions_monthly_2024_v4'
OUTPUT_DIR = '/path/to/project/Recharge_Xgboost_montzka/output/usgs_xgboost_comparison'

# USGS uses capitalized, XGBoost uses lowercase
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
MONTHS_LOWER = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
                'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

# Spatial matching threshold (degrees) - approximately 25km
MATCH_THRESHOLD = 0.25


class ESRIWorldImagery(GoogleTiles):
    def _image_url(self, tile):
        x, y, z = tile
        return (f'https://server.arcgisonline.com/ArcGIS/rest/services/'
                f'World_Imagery/MapServer/tile/{z}/{y}/{x}')


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_comparisons = []

    print("Comparing USGS wells with XGBoost predictions...")
    print("=" * 60)

    for month in range(1, 13):
        month_name = MONTHS[month - 1]
        month_lower = MONTHS_LOWER[month - 1]

        usgs_file = os.path.join(USGS_DIR, f'usgs_wells_{month_name}_2024.csv')
        if not os.path.exists(usgs_file):
            print(f"{month_name}: No USGS data")
            continue

        usgs_df = pd.read_csv(usgs_file)

        # Load XGBoost predictions (lowercase month name)
        xgb_file = os.path.join(XGBOOST_DIR, f'wtd_{month_lower}_2024.csv')
        if not os.path.exists(xgb_file):
            print(f"{month_name}: No XGBoost predictions")
            continue

        xgb_df = pd.read_csv(xgb_file)

        xgb_df = xgb_df[(xgb_df['lat'] >= 24) & (xgb_df['lat'] <= 50) &
                        (xgb_df['lon'] >= -125) & (xgb_df['lon'] <= -66)]

        if len(xgb_df) == 0:
            print(f"{month_name}: No XGBoost predictions in CONUS")
            continue

        xgb_tree = cKDTree(xgb_df[['lat', 'lon']].values)

        matched_pairs = []
        for _, well in usgs_df.iterrows():
            dist, idx = xgb_tree.query([well['lat'], well['lon']])
            if dist <= MATCH_THRESHOLD:
                matched_pairs.append({
                    'site_no': well['site_no'],
                    'lat': well['lat'],
                    'lon': well['lon'],
                    'usgs_wtd': well['wtd_m'],
                    'xgb_wtd': xgb_df.iloc[idx]['zb_pred'],
                    'distance': dist,
                    'month': month_name
                })

        if len(matched_pairs) < 10:
            print(f"{month_name}: Only {len(matched_pairs)} matched pairs, skipping")
            continue

        match_df = pd.DataFrame(matched_pairs)

        r, p = stats.pearsonr(match_df['usgs_wtd'], match_df['xgb_wtd'])
        rmse = np.sqrt(np.mean((match_df['usgs_wtd'] - match_df['xgb_wtd'])**2))
        bias = np.mean(match_df['xgb_wtd'] - match_df['usgs_wtd'])
        mae = np.mean(np.abs(match_df['usgs_wtd'] - match_df['xgb_wtd']))

        print(f"{month_name}: n={len(match_df)}, r={r:.3f}, RMSE={rmse:.2f}m, Bias={bias:.2f}m, MAE={mae:.2f}m")

        match_df.to_csv(os.path.join(OUTPUT_DIR, f'matched_pairs_{month_name}_2024.csv'), index=False)

        all_comparisons.append({
            'month': month_name,
            'n_usgs': len(usgs_df),
            'n_xgb_conus': len(xgb_df),
            'n_matched': len(match_df),
            'match_rate': len(match_df) / len(usgs_df) * 100,
            'r': r,
            'p_value': p,
            'rmse': rmse,
            'bias': bias,
            'mae': mae,
            'usgs_mean': match_df['usgs_wtd'].mean(),
            'xgb_mean': match_df['xgb_wtd'].mean(),
            'usgs_std': match_df['usgs_wtd'].std(),
            'xgb_std': match_df['xgb_wtd'].std()
        })

        create_comparison_plot(usgs_df, xgb_df, match_df, month_name, r, rmse, bias)

    if len(all_comparisons) > 0:
        summary_df = pd.DataFrame(all_comparisons)
        summary_df.to_csv(os.path.join(OUTPUT_DIR, 'comparison_summary.csv'), index=False)

        print("\n" + "=" * 60)
        print("SUMMARY STATISTICS")
        print("=" * 60)
        print(summary_df[['month', 'n_matched', 'r', 'rmse', 'bias']].to_string(index=False))

        # Create scatter plot across all months
        create_scatter_summary(all_comparisons)

    print("\nDone!")

def create_comparison_plot(usgs_df, xgb_df, match_df, month_name, r, rmse, bias):
    """Create side-by-side comparison maps."""

    tile_source = ESRIWorldImagery()

    fig = plt.figure(figsize=(20, 10), facecolor='black')

    all_wtd = np.concatenate([usgs_df['wtd_m'].values, xgb_df['zb_pred'].values])
    vmin = max(0, np.percentile(all_wtd, 2))
    vmax = np.percentile(all_wtd, 98)
    vmin = np.floor(vmin * 10) / 10
    vmax = np.ceil(vmax * 10) / 10
    if vmax - vmin < 0.5:
        vmax = vmin + 0.5

    # Panel 1: USGS Wells
    ax1 = fig.add_subplot(1, 2, 1, projection=tile_source.crs)
    ax1.set_extent([-125, -66, 24, 50], crs=ccrs.PlateCarree())
    ax1.add_image(tile_source, 5)
    ax1.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='white', zorder=2)
    ax1.add_feature(cfeature.STATES, linewidth=0.3, edgecolor='white', alpha=0.5, zorder=2)

    sc1 = ax1.scatter(usgs_df['lon'], usgs_df['lat'], c=usgs_df['wtd_m'],
                      cmap='RdYlBu', vmin=vmin, vmax=vmax, s=15,
                      edgecolors='none', alpha=0.9,
                      transform=ccrs.PlateCarree(), zorder=3)

    cbar1 = plt.colorbar(sc1, ax=ax1, orientation='vertical', shrink=0.6, pad=0.02)
    cbar1.set_label('WTD (m)', fontsize=11, color='white')
    cbar1.ax.tick_params(colors='white')

    ax1.set_title(f'(a) USGS Wells (n={len(usgs_df)})',
                  fontsize=12, fontweight='bold', color='white', loc='left')

    # Panel 2: XGBoost Predictions
    ax2 = fig.add_subplot(1, 2, 2, projection=tile_source.crs)
    ax2.set_extent([-125, -66, 24, 50], crs=ccrs.PlateCarree())
    ax2.add_image(tile_source, 5)
    ax2.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='white', zorder=2)
    ax2.add_feature(cfeature.STATES, linewidth=0.3, edgecolor='white', alpha=0.5, zorder=2)

    sc2 = ax2.scatter(xgb_df['lon'], xgb_df['lat'], c=xgb_df['zb_pred'],
                      cmap='RdYlBu', vmin=vmin, vmax=vmax, s=8,
                      edgecolors='none', alpha=0.9,
                      transform=ccrs.PlateCarree(), zorder=3)

    cbar2 = plt.colorbar(sc2, ax=ax2, orientation='vertical', shrink=0.6, pad=0.02)
    cbar2.set_label('WTD (m)', fontsize=11, color='white')
    cbar2.ax.tick_params(colors='white')

    ax2.set_title(f'(b) XGBoost Predictions (n={len(xgb_df)})',
                  fontsize=12, fontweight='bold', color='white', loc='left')

    fig.suptitle(f'{month_name} 2024 | Matched: n={len(match_df)}, r={r:.3f}, RMSE={rmse:.2f}m, Bias={bias:+.2f}m',
                 fontsize=14, fontweight='bold', color='white', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = os.path.join(OUTPUT_DIR, f'comparison_{month_name}_2024.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='black')
    plt.close()

def create_scatter_summary(all_comparisons):
    """Create scatter plots showing USGS vs XGBoost for all matched pairs."""

    all_pairs = []
    for comp in all_comparisons:
        month = comp['month']
        fpath = os.path.join(OUTPUT_DIR, f'matched_pairs_{month}_2024.csv')
        if os.path.exists(fpath):
            df = pd.read_csv(fpath)
            all_pairs.append(df)

    if len(all_pairs) == 0:
        return

    all_df = pd.concat(all_pairs, ignore_index=True)

    r, _ = stats.pearsonr(all_df['usgs_wtd'], all_df['xgb_wtd'])
    rmse = np.sqrt(np.mean((all_df['usgs_wtd'] - all_df['xgb_wtd'])**2))
    bias = np.mean(all_df['xgb_wtd'] - all_df['usgs_wtd'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='white')

    # Panel 1: Scatter plot
    ax1 = axes[0]
    ax1.scatter(all_df['usgs_wtd'], all_df['xgb_wtd'], alpha=0.3, s=10, c='steelblue')
    ax1.plot([0, 10], [0, 10], 'k--', lw=1, label='1:1 line')
    ax1.set_xlabel('USGS Well WTD (m)', fontsize=12)
    ax1.set_ylabel('XGBoost Predicted WTD (m)', fontsize=12)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.set_aspect('equal')
    ax1.set_title(f'All Months 2024 (n={len(all_df)})\nr={r:.3f}, RMSE={rmse:.2f}m, Bias={bias:+.2f}m',
                  fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Panel 2: Monthly r values
    ax2 = axes[1]
    months = [c['month'] for c in all_comparisons]
    r_values = [c['r'] for c in all_comparisons]
    n_matched = [c['n_matched'] for c in all_comparisons]

    bars = ax2.bar(months, r_values, color='steelblue', alpha=0.7)
    ax2.axhline(y=0, color='k', linestyle='-', lw=0.5)
    ax2.set_xlabel('Month', fontsize=12)
    ax2.set_ylabel('Pearson r', fontsize=12)
    ax2.set_ylim(-0.5, 1.0)
    ax2.set_title('Monthly Correlation (USGS vs XGBoost)', fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y')

    for bar, n in zip(bars, n_matched):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'n={n}', ha='center', va='bottom', fontsize=8, rotation=90)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'scatter_summary_2024.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nOverall: n={len(all_df)}, r={r:.3f}, RMSE={rmse:.2f}m, Bias={bias:+.2f}m")

if __name__ == '__main__':
    main()
