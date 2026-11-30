#!/usr/bin/env python3
"""
CONUS WTD Validation Against USGS NWIS Wells (v2)
==================================================

Validates XGBoost-predicted monthly WTD (2024) against USGS NWIS
groundwater monitoring well observations.

v2 Changes:
- Uses ALL wells with 2024 data (not just tier1 unconfined)
- Scans gw_2022_2024 folder directly for data availability
- Reports aquifer type distribution where available

Steps:
1. Scan gw_2022_2024 folder for wells with 2024 data
2. Extract 2024 monthly mean WTD from well time series
3. Match wells to 0.25° prediction grid
4. Aggregate multiple wells per pixel (mean)
5. Compute validation statistics
6. Generate plots

Author: GW-SMAP Project
Date: February 2026
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Try to import cartopy for maps
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.io.img_tiles import GoogleTiles
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print("Warning: cartopy not available, skipping map generation")


ML_MAP_DIR = Path('/path/to/project/ML_map/data')
PRED_DIR = Path('/path/to/project/Recharge_Xgboost_montzka/output/global_predictions_monthly_2024_v4')
OUTPUT_DIR = Path('/path/to/project/Recharge_Xgboost_montzka/output/validation_conus_2024_v2')

ALL_WELLS_META = ML_MAP_DIR / 'all_gw_sites_metadata.csv'
TIER1_WELLS = ML_MAP_DIR / 'tier1_filtered_wells.csv'  # For aquifer type info
GW_2024_DIR = ML_MAP_DIR / 'gw_2022_2024'
GW_DIR = ML_MAP_DIR / 'gw'

CONUS_BOUNDS = {
    'lat_min': 24.0,
    'lat_max': 50.0,
    'lon_min': -125.0,
    'lon_max': -66.0
}

MIN_OBS_PER_MONTH = 3
GRID_SIZE = 0.25  # degrees
FT_TO_M = 0.3048  # feet to meters

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']


def load_all_wells():
    """Load ALL wells with available data files and merge with metadata."""
    print("\n" + "="*70)
    print("Step 1: Loading ALL Wells with Data Files")
    print("="*70)

    meta_df = pd.read_csv(ALL_WELLS_META)
    print(f"  Total wells in metadata: {len(meta_df)}")

    # Load tier1 for aquifer type info (optional enrichment)
    tier1_df = pd.read_csv(TIER1_WELLS)[['site_no', 'aqfr_type_cd', 'well_depth_va']]
    tier1_df['site_no'] = tier1_df['site_no'].astype(str)

    # Find all CSV files in gw_2022_2024
    gw_files = list(GW_2024_DIR.glob('*.csv'))
    print(f"  Total files in gw_2022_2024/: {len(gw_files)}")

    # Extract site_no from filenames
    site_nos = [f.stem for f in gw_files]

    wells_df = pd.DataFrame({'site_no': site_nos})
    wells_df['site_no_str'] = wells_df['site_no'].astype(str)
    meta_df['site_no_str'] = meta_df['site_no'].astype(str)

    wells_df = wells_df.merge(
        meta_df[['site_no_str', 'dec_lat_va', 'dec_long_va', 'state_cd']],
        on='site_no_str',
        how='left'
    )

    # Merge with tier1 for aquifer type (optional)
    wells_df = wells_df.merge(
        tier1_df,
        left_on='site_no_str',
        right_on='site_no',
        how='left',
        suffixes=('', '_tier1')
    )

    n_with_coords = wells_df['dec_lat_va'].notna().sum()
    n_with_aqfr = wells_df['aqfr_type_cd'].notna().sum()
    print(f"  Wells with coordinates: {n_with_coords}")
    print(f"  Wells with aquifer type info: {n_with_aqfr}")

    if n_with_aqfr > 0:
        print(f"  Aquifer type distribution:")
        aqfr_dist = wells_df['aqfr_type_cd'].value_counts(dropna=False)
        for aqfr, count in aqfr_dist.head(5).items():
            print(f"    {aqfr}: {count}")

    wells_df = wells_df[wells_df['dec_lat_va'].notna()].copy()

    conus_mask = (
        (wells_df['dec_lat_va'] >= CONUS_BOUNDS['lat_min']) &
        (wells_df['dec_lat_va'] <= CONUS_BOUNDS['lat_max']) &
        (wells_df['dec_long_va'] >= CONUS_BOUNDS['lon_min']) &
        (wells_df['dec_long_va'] <= CONUS_BOUNDS['lon_max'])
    )
    wells_df = wells_df[conus_mask].copy()

    print(f"  Wells in CONUS with coordinates: {len(wells_df)}")

    wells_df['grid_lat'] = (wells_df['dec_lat_va'] / GRID_SIZE).round() * GRID_SIZE
    wells_df['grid_lon'] = (wells_df['dec_long_va'] / GRID_SIZE).round() * GRID_SIZE
    wells_df['grid_id'] = wells_df.apply(
        lambda r: f"{r['grid_lat']:.2f}_{r['grid_lon']:.2f}", axis=1
    )

    return wells_df


def load_well_timeseries(site_no):
    """Load time series for a well from 2024 data."""
    # Try gw_2022_2024 first (has more recent data)
    ts_file = GW_2024_DIR / f'{site_no}.csv'
    if not ts_file.exists():
        ts_file = GW_DIR / f'{site_no}.csv'

    if not ts_file.exists():
        return None

    try:
        df = pd.read_csv(ts_file)

        if 'dateTime' in df.columns:
            df['dateTime'] = pd.to_datetime(df['dateTime'], errors='coerce')
        elif 'datetime' in df.columns:
            df['dateTime'] = pd.to_datetime(df['datetime'], errors='coerce')
        else:
            return None

        if 'value_ft' in df.columns:
            df['wtd_ft'] = df['value_ft']
        elif 'water_level_ft_bls' in df.columns:
            df['wtd_ft'] = df['water_level_ft_bls']
        else:
            return None

        # Filter to 2024
        df = df[df['dateTime'].dt.year == 2024].copy()

        if len(df) == 0:
            return None

        df = df[df['wtd_ft'].notna() & (df['wtd_ft'] > -100) & (df['wtd_ft'] < 500)]

        return df

    except Exception as e:
        return None


def compute_monthly_wtd(wells_df):
    """Compute monthly mean WTD for each well."""
    print("\n" + "="*70)
    print("Step 2: Computing Monthly Well WTD")
    print("="*70)

    monthly_records = []
    wells_with_data = 0

    for _, well in tqdm(wells_df.iterrows(), total=len(wells_df), desc="Processing wells"):
        site_no = str(well['site_no_str']) if 'site_no_str' in well else str(well['site_no'])
        ts = load_well_timeseries(site_no)

        if ts is None or len(ts) == 0:
            continue

        wells_with_data += 1

        ts['month'] = ts['dateTime'].dt.month

        for month_num in range(1, 13):
            month_data = ts[ts['month'] == month_num]

            if len(month_data) >= MIN_OBS_PER_MONTH:
                monthly_records.append({
                    'site_no': site_no,
                    'month': month_num,
                    'month_name': MONTHS[month_num - 1],
                    'wtd_obs_ft': month_data['wtd_ft'].mean(),
                    'wtd_obs_m': month_data['wtd_ft'].mean() * FT_TO_M,
                    'n_obs': len(month_data),
                    'lat': well['dec_lat_va'],
                    'lon': well['dec_long_va'],
                    'grid_lat': well['grid_lat'],
                    'grid_lon': well['grid_lon'],
                    'grid_id': well['grid_id'],
                    'aqfr_type_cd': well.get('aqfr_type_cd', None) if hasattr(well, 'get') else well['aqfr_type_cd'] if 'aqfr_type_cd' in wells_df.columns else None,
                    'well_depth_va': well.get('well_depth_va', None) if hasattr(well, 'get') else well['well_depth_va'] if 'well_depth_va' in wells_df.columns else None,
                    'state_cd': well.get('state_cd', None) if hasattr(well, 'get') else well['state_cd'] if 'state_cd' in wells_df.columns else None
                })

    monthly_df = pd.DataFrame(monthly_records)

    print(f"  Wells with 2024 data: {wells_with_data}")
    print(f"  Total monthly records: {len(monthly_df)}")
    print(f"  Wells × months combinations: {monthly_df.groupby('site_no').ngroups} wells")

    return monthly_df


def load_predictions():
    """Load all monthly WTD predictions."""
    print("\n" + "="*70)
    print("Step 3: Loading Predictions")
    print("="*70)

    all_preds = []

    for month_idx, month_name in enumerate(MONTHS):
        pred_file = PRED_DIR / f'wtd_{month_name}_2024.csv'

        if not pred_file.exists():
            print(f"  Warning: {pred_file.name} not found")
            continue

        df = pd.read_csv(pred_file)

        conus_mask = (
            (df['lat'] >= CONUS_BOUNDS['lat_min']) &
            (df['lat'] <= CONUS_BOUNDS['lat_max']) &
            (df['lon'] >= CONUS_BOUNDS['lon_min']) &
            (df['lon'] <= CONUS_BOUNDS['lon_max'])
        )
        df = df[conus_mask].copy()

        df['month'] = month_idx + 1
        df['month_name'] = month_name

        # Create grid_id matching format
        df['grid_id'] = df.apply(
            lambda r: f"{r['lat']:.2f}_{r['lon']:.2f}", axis=1
        )

        all_preds.append(df)
        print(f"  {month_name}: {len(df)} CONUS pixels")

    pred_df = pd.concat(all_preds, ignore_index=True)
    print(f"  Total prediction records: {len(pred_df)}")

    return pred_df


def match_and_aggregate(monthly_wells, predictions):
    """Match wells to predictions and aggregate multiple wells per pixel."""
    print("\n" + "="*70)
    print("Step 4: Matching & Aggregating")
    print("="*70)

    # Aggregate wells by grid cell and month
    agg_dict = {
        'wtd_obs_m': 'mean',
        'site_no': 'count',  # Number of wells in pixel
        'lat': 'mean',
        'lon': 'mean',
        'grid_lat': 'first',
        'grid_lon': 'first',
        'month_name': 'first'
    }
    if 'aqfr_type_cd' in monthly_wells.columns:
        agg_dict['aqfr_type_cd'] = lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None
    if 'well_depth_va' in monthly_wells.columns:
        agg_dict['well_depth_va'] = 'mean'
    if 'state_cd' in monthly_wells.columns:
        agg_dict['state_cd'] = 'first'

    agg_wells = monthly_wells.groupby(['grid_id', 'month']).agg(agg_dict).reset_index()
    agg_wells.rename(columns={'site_no': 'n_wells'}, inplace=True)

    print(f"  Unique pixel-month combinations (wells): {len(agg_wells)}")

    matched = agg_wells.merge(
        predictions[['grid_id', 'month', 'zb_pred', 'confidence', 'raw_mean_theta', 'theta_s']],
        on=['grid_id', 'month'],
        how='inner'
    )

    print(f"  Matched pixel-month pairs: {len(matched)}")
    print(f"  Unique pixels with both obs and pred: {matched['grid_id'].nunique()}")

    matched['error'] = matched['zb_pred'] - matched['wtd_obs_m']
    matched['abs_error'] = matched['error'].abs()

    return matched


def compute_statistics(matched):
    """Compute validation statistics."""
    print("\n" + "="*70)
    print("Step 5: Computing Statistics")
    print("="*70)

    stats_dict = {}

    if len(matched) > 0:
        r, p = stats.pearsonr(matched['zb_pred'], matched['wtd_obs_m'])
        rmse = np.sqrt(((matched['zb_pred'] - matched['wtd_obs_m'])**2).mean())
        mae = matched['abs_error'].mean()
        bias = matched['error'].mean()

        stats_dict['overall'] = {
            'n_samples': len(matched),
            'n_pixels': matched['grid_id'].nunique(),
            'r': r,
            'r_squared': r**2,
            'p_value': p,
            'rmse': rmse,
            'mae': mae,
            'bias': bias,
            'obs_mean': matched['wtd_obs_m'].mean(),
            'pred_mean': matched['zb_pred'].mean()
        }

        print("\n  OVERALL STATISTICS:")
        print(f"    Samples: {len(matched)}")
        print(f"    Unique pixels: {matched['grid_id'].nunique()}")
        print(f"    Correlation (r): {r:.3f}")
        print(f"    R-squared: {r**2:.3f}")
        print(f"    RMSE: {rmse:.3f} m")
        print(f"    MAE: {mae:.3f} m")
        print(f"    Bias: {bias:.3f} m (pred - obs)")
        print(f"    Mean observed WTD: {matched['wtd_obs_m'].mean():.2f} m")
        print(f"    Mean predicted WTD: {matched['zb_pred'].mean():.2f} m")

    print("\n  PER-MONTH STATISTICS:")
    monthly_stats = []
    for month in range(1, 13):
        m_df = matched[matched['month'] == month]
        if len(m_df) >= 10:
            r, _ = stats.pearsonr(m_df['zb_pred'], m_df['wtd_obs_m'])
            rmse = np.sqrt(((m_df['zb_pred'] - m_df['wtd_obs_m'])**2).mean())
            bias = (m_df['zb_pred'] - m_df['wtd_obs_m']).mean()

            monthly_stats.append({
                'month': month,
                'month_name': MONTHS[month-1],
                'n': len(m_df),
                'r': r,
                'rmse': rmse,
                'bias': bias
            })

            print(f"    {MONTHS[month-1].upper():>3}: n={len(m_df):>4}, r={r:.3f}, RMSE={rmse:.2f}m, bias={bias:+.2f}m")

    stats_dict['monthly'] = monthly_stats

    # Stratify by aquifer type if available
    if 'aqfr_type_cd' in matched.columns and matched['aqfr_type_cd'].notna().sum() > 0:
        print("\n  BY AQUIFER TYPE:")
        aqfr_stats = []
        for aqfr_type in matched['aqfr_type_cd'].dropna().unique():
            a_df = matched[matched['aqfr_type_cd'] == aqfr_type]
            if len(a_df) >= 10:
                r, _ = stats.pearsonr(a_df['zb_pred'], a_df['wtd_obs_m'])
                rmse = np.sqrt(((a_df['zb_pred'] - a_df['wtd_obs_m'])**2).mean())
                bias = (a_df['zb_pred'] - a_df['wtd_obs_m']).mean()
                aqfr_stats.append({
                    'aqfr_type': aqfr_type,
                    'n': len(a_df),
                    'r': r,
                    'rmse': rmse,
                    'bias': bias
                })
                aqfr_label = 'Unconfined' if aqfr_type == 'U' else 'Confined' if aqfr_type == 'C' else aqfr_type
                print(f"    {aqfr_label:>12}: n={len(a_df):>4}, r={r:.3f}, RMSE={rmse:.2f}m, bias={bias:+.2f}m")

        unknown = matched[matched['aqfr_type_cd'].isna()]
        if len(unknown) >= 10:
            r, _ = stats.pearsonr(unknown['zb_pred'], unknown['wtd_obs_m'])
            rmse = np.sqrt(((unknown['zb_pred'] - unknown['wtd_obs_m'])**2).mean())
            bias = (unknown['zb_pred'] - unknown['wtd_obs_m']).mean()
            print(f"    {'Unknown':>12}: n={len(unknown):>4}, r={r:.3f}, RMSE={rmse:.2f}m, bias={bias:+.2f}m")

        stats_dict['by_aquifer'] = aqfr_stats

    print("\n  BY OBSERVED WTD RANGE:")
    depth_ranges = [(0, 3, 'Shallow (0-3m)'), (3, 10, 'Medium (3-10m)'), (10, 100, 'Deep (>10m)')]
    depth_stats = []
    for dmin, dmax, label in depth_ranges:
        d_df = matched[(matched['wtd_obs_m'] >= dmin) & (matched['wtd_obs_m'] < dmax)]
        if len(d_df) >= 10:
            r, _ = stats.pearsonr(d_df['zb_pred'], d_df['wtd_obs_m'])
            rmse = np.sqrt(((d_df['zb_pred'] - d_df['wtd_obs_m'])**2).mean())
            bias = (d_df['zb_pred'] - d_df['wtd_obs_m']).mean()
            depth_stats.append({
                'range': label,
                'n': len(d_df),
                'r': r,
                'rmse': rmse,
                'bias': bias
            })
            print(f"    {label:>18}: n={len(d_df):>4}, r={r:.3f}, RMSE={rmse:.2f}m, bias={bias:+.2f}m")
    stats_dict['by_depth'] = depth_stats

    return stats_dict


def generate_plots(matched, stats_dict, output_dir):
    """Generate validation plots."""
    print("\n" + "="*70)
    print("Step 6: Generating Plots")
    print("="*70)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Scatter plot: Predicted vs Observed
    fig, ax = plt.subplots(figsize=(10, 10))

    scatter = ax.scatter(
        matched['wtd_obs_m'],
        matched['zb_pred'],
        c=matched['confidence'],
        cmap='viridis',
        alpha=0.6,
        s=20,
        edgecolors='none'
    )

    # 1:1 line
    max_val = max(matched['wtd_obs_m'].max(), matched['zb_pred'].max())
    ax.plot([0, max_val], [0, max_val], 'k--', lw=2, label='1:1 line')

    slope, intercept, r, p, se = stats.linregress(matched['wtd_obs_m'], matched['zb_pred'])
    x_line = np.linspace(0, max_val, 100)
    ax.plot(x_line, slope * x_line + intercept, 'r-', lw=2,
            label=f'Regression (r={r:.3f})')

    ax.set_xlabel('Observed WTD (m)', fontsize=14)
    ax.set_ylabel('Predicted WTD (m)', fontsize=14)
    ax.set_title('CONUS WTD Validation: XGBoost vs USGS NWIS Wells (2024)', fontsize=14)
    ax.legend(loc='upper left')

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Confidence', fontsize=12)

    textstr = '\n'.join([
        f"n = {len(matched)}",
        f"r = {stats_dict['overall']['r']:.3f}",
        f"RMSE = {stats_dict['overall']['rmse']:.2f} m",
        f"Bias = {stats_dict['overall']['bias']:+.2f} m"
    ])
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax.text(0.95, 0.05, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='bottom', horizontalalignment='right', bbox=props)

    ax.set_xlim(0, max(20, max_val * 1.05))
    ax.set_ylim(0, max(20, max_val * 1.05))
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'scatter_pred_vs_obs.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: scatter_pred_vs_obs.png")

    # 2. Error histogram
    fig, ax = plt.subplots(figsize=(10, 6))

    errors = matched['error']
    ax.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(0, color='r', linestyle='--', lw=2, label='Zero error')
    ax.axvline(errors.mean(), color='g', linestyle='-', lw=2,
               label=f'Mean bias: {errors.mean():.2f} m')

    ax.set_xlabel('Error (Predicted - Observed) [m]', fontsize=14)
    ax.set_ylabel('Count', fontsize=14)
    ax.set_title('WTD Prediction Error Distribution', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'error_histogram.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: error_histogram.png")

    # 3. Monthly comparison boxplot
    fig, ax = plt.subplots(figsize=(14, 6))

    months_present = matched['month'].unique()
    months_present = sorted(months_present)

    obs_data = [matched[matched['month'] == m]['wtd_obs_m'].values for m in months_present]
    pred_data = [matched[matched['month'] == m]['zb_pred'].values for m in months_present]

    positions_obs = np.arange(len(months_present)) * 2 - 0.3
    positions_pred = np.arange(len(months_present)) * 2 + 0.3

    bp1 = ax.boxplot(obs_data, positions=positions_obs, widths=0.5, patch_artist=True)
    bp2 = ax.boxplot(pred_data, positions=positions_pred, widths=0.5, patch_artist=True)

    for patch in bp1['boxes']:
        patch.set_facecolor('steelblue')
    for patch in bp2['boxes']:
        patch.set_facecolor('coral')

    ax.set_xticks(np.arange(len(months_present)) * 2)
    ax.set_xticklabels([MONTHS[m-1].upper() for m in months_present])
    ax.set_xlabel('Month', fontsize=14)
    ax.set_ylabel('WTD (m)', fontsize=14)
    ax.set_title('Monthly WTD: Observed (blue) vs Predicted (coral)', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_dir / 'monthly_boxplot.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: monthly_boxplot.png")

    # 4. Map of validation points (if cartopy available)
    if HAS_CARTOPY:
        pixel_stats = matched.groupby('grid_id').agg({
            'error': 'mean',
            'abs_error': 'mean',
            'grid_lat': 'first',
            'grid_lon': 'first',
            'n_wells': 'mean'
        }).reset_index()

        class ESRIWorldImagery(GoogleTiles):
            def _image_url(self, tile):
                x, y, z = tile
                return (f'https://server.arcgisonline.com/ArcGIS/rest/services/'
                        f'World_Imagery/MapServer/tile/{z}/{y}/{x}')

        tile_source = ESRIWorldImagery()

        fig = plt.figure(figsize=(16, 10), facecolor='white')
        ax = fig.add_subplot(1, 1, 1, projection=tile_source.crs)
        ax.set_extent([CONUS_BOUNDS['lon_min'], CONUS_BOUNDS['lon_max'],
                       CONUS_BOUNDS['lat_min'], CONUS_BOUNDS['lat_max']],
                      crs=ccrs.PlateCarree())

        try:
            ax.add_image(tile_source, 5)
        except:
            ax.add_feature(cfeature.LAND, facecolor='lightgray')
            ax.add_feature(cfeature.OCEAN, facecolor='lightblue')

        ax.add_feature(cfeature.STATES, edgecolor='white', linewidth=0.5)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='white')

        vmax = min(5, pixel_stats['error'].abs().quantile(0.95))

        sc = ax.scatter(
            pixel_stats['grid_lon'],
            pixel_stats['grid_lat'],
            c=pixel_stats['error'],
            cmap='RdBu_r',
            vmin=-vmax,
            vmax=vmax,
            s=30,
            alpha=0.8,
            edgecolors='black',
            linewidth=0.3,
            transform=ccrs.PlateCarree()
        )

        cbar = plt.colorbar(sc, ax=ax, orientation='vertical', shrink=0.7, pad=0.02)
        cbar.set_label('Error: Pred - Obs (m)', fontsize=12)

        ax.set_title(f'CONUS WTD Validation: {len(pixel_stats)} Pixels\n'
                     f'r={stats_dict["overall"]["r"]:.3f}, RMSE={stats_dict["overall"]["rmse"]:.2f}m',
                     fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.savefig(output_dir / 'map_validation_errors.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: map_validation_errors.png")


def save_results(wells_monthly, matched, stats_dict, output_dir):
    """Save results to CSV files."""
    print("\n" + "="*70)
    print("Step 7: Saving Results")
    print("="*70)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wells_monthly.to_csv(output_dir / 'validation_wells_2024.csv', index=False)
    print(f"  Saved: validation_wells_2024.csv ({len(wells_monthly)} records)")

    matched.to_csv(output_dir / 'matched_wtd_2024.csv', index=False)
    print(f"  Saved: matched_wtd_2024.csv ({len(matched)} records)")

    summary_lines = [
        "CONUS WTD Validation Summary",
        "=" * 50,
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "OVERALL STATISTICS:",
        "-" * 30,
        f"Number of matched pixel-months: {stats_dict['overall']['n_samples']}",
        f"Number of unique pixels: {stats_dict['overall']['n_pixels']}",
        f"Correlation (r): {stats_dict['overall']['r']:.4f}",
        f"R-squared: {stats_dict['overall']['r_squared']:.4f}",
        f"RMSE: {stats_dict['overall']['rmse']:.4f} m",
        f"MAE: {stats_dict['overall']['mae']:.4f} m",
        f"Bias (pred-obs): {stats_dict['overall']['bias']:.4f} m",
        f"Mean observed WTD: {stats_dict['overall']['obs_mean']:.2f} m",
        f"Mean predicted WTD: {stats_dict['overall']['pred_mean']:.2f} m",
        "",
        "MONTHLY STATISTICS:",
        "-" * 30,
    ]

    for m_stats in stats_dict['monthly']:
        summary_lines.append(
            f"{m_stats['month_name'].upper():>3}: n={m_stats['n']:>4}, "
            f"r={m_stats['r']:.3f}, RMSE={m_stats['rmse']:.2f}m, "
            f"bias={m_stats['bias']:+.2f}m"
        )

    if 'by_aquifer' in stats_dict and len(stats_dict['by_aquifer']) > 0:
        summary_lines.extend(["", "BY AQUIFER TYPE:", "-" * 30])
        for a_stats in stats_dict['by_aquifer']:
            label = 'Unconfined' if a_stats['aqfr_type'] == 'U' else 'Confined' if a_stats['aqfr_type'] == 'C' else a_stats['aqfr_type']
            summary_lines.append(
                f"{label:>12}: n={a_stats['n']:>4}, r={a_stats['r']:.3f}, "
                f"RMSE={a_stats['rmse']:.2f}m, bias={a_stats['bias']:+.2f}m"
            )

    if 'by_depth' in stats_dict and len(stats_dict['by_depth']) > 0:
        summary_lines.extend(["", "BY OBSERVED WTD RANGE:", "-" * 30])
        for d_stats in stats_dict['by_depth']:
            summary_lines.append(
                f"{d_stats['range']:>18}: n={d_stats['n']:>4}, r={d_stats['r']:.3f}, "
                f"RMSE={d_stats['rmse']:.2f}m, bias={d_stats['bias']:+.2f}m"
            )

    with open(output_dir / 'validation_summary.txt', 'w') as f:
        f.write('\n'.join(summary_lines))
    print("  Saved: validation_summary.txt")

    pd.DataFrame(stats_dict['monthly']).to_csv(
        output_dir / 'monthly_statistics.csv', index=False
    )
    print("  Saved: monthly_statistics.csv")


def main():
    print("\n" + "="*70)
    print("CONUS WTD VALIDATION AGAINST USGS NWIS WELLS")
    print("="*70)
    print(f"Prediction dir: {PRED_DIR}")
    print(f"Well data dir: {ML_MAP_DIR}")
    print(f"Output dir: {OUTPUT_DIR}")
    print("="*70)

    wells = load_all_wells()

    monthly_wells = compute_monthly_wtd(wells)

    if len(monthly_wells) == 0:
        print("\nERROR: No wells with 2024 data found!")
        return

    predictions = load_predictions()

    matched = match_and_aggregate(monthly_wells, predictions)

    if len(matched) == 0:
        print("\nERROR: No matched pixels found!")
        return

    stats_dict = compute_statistics(matched)

    generate_plots(matched, stats_dict, OUTPUT_DIR)

    save_results(monthly_wells, matched, stats_dict, OUTPUT_DIR)

    print("\n" + "="*70)
    print("VALIDATION COMPLETE")
    print("="*70)
    print(f"Results saved to: {OUTPUT_DIR}")
    print("="*70)


if __name__ == '__main__':
    main()
