#!/usr/bin/env python3
"""
Compare NWIS observed WTD vs XGBoost predicted WTD for 2024.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
from scipy import stats
import sys

NWIS_PATH = Path('/path/to/project/Recharge_Xgboost_montzka/output/nwis_monthly_wtd_2024/nwis_monthly_wtd_2024.csv')
PRED_DIR = Path('/path/to/project/Recharge_Xgboost_montzka/output/global_predictions_monthly_2024_v4')
OUTPUT_DIR = Path('/path/to/project/Recharge_Xgboost_montzka/output/validation_nwis_vs_xgboost')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

GRID_SIZE = 0.25  # XGBoost prediction grid resolution


def assign_grid_cell(lat, lon):
    """Assign lat/lon to nearest 0.25° grid cell center."""
    grid_lat = np.round(lat / GRID_SIZE) * GRID_SIZE
    grid_lon = np.round(lon / GRID_SIZE) * GRID_SIZE
    return grid_lat, grid_lon


def load_nwis_data():
    """Load NWIS observed WTD."""
    print("Loading NWIS data...")
    sys.stdout.flush()

    df = pd.read_csv(NWIS_PATH)
    print(f"  Total rows: {len(df):,}")
    print(f"  Unique wells: {df['site_no'].nunique():,}")

    df['grid_lat'], df['grid_lon'] = zip(*df.apply(
        lambda r: assign_grid_cell(r['dec_lat_va'], r['dec_long_va']), axis=1))

    # Create grid_id
    df['grid_id'] = df.apply(lambda r: f"{r['grid_lat']:.2f}_{r['grid_lon']:.2f}", axis=1)

    month_map = {m: i+1 for i, m in enumerate(MONTHS)}
    df['month_num'] = df['month_name'].map(month_map)

    return df


def load_predictions():
    """Load XGBoost predictions for all months."""
    print("\nLoading XGBoost predictions...")
    sys.stdout.flush()

    all_preds = []
    for i, month in enumerate(MONTHS):
        pred_file = PRED_DIR / f'wtd_{month}_2024.csv'
        if pred_file.exists():
            df = pd.read_csv(pred_file)
            df['month_num'] = i + 1
            df['month_name'] = month
            # Create grid_id
            df['grid_id'] = df.apply(lambda r: f"{r['lat']:.2f}_{r['lon']:.2f}", axis=1)
            all_preds.append(df)
            print(f"  {month.upper()}: {len(df):,} predictions")

    combined = pd.concat(all_preds, ignore_index=True)
    print(f"  Total predictions: {len(combined):,}")
    sys.stdout.flush()
    return combined


def match_and_compare(nwis_df, pred_df):
    """Match NWIS observations to predictions and compare."""
    print("\nMatching observations to predictions...")
    sys.stdout.flush()

    # Aggregate NWIS by grid cell and month (mean of all wells in cell)
    nwis_agg = nwis_df.groupby(['grid_id', 'month_num']).agg({
        'wtd_mean': 'mean',
        'site_no': 'count',
        'grid_lat': 'first',
        'grid_lon': 'first'
    }).reset_index()
    nwis_agg.columns = ['grid_id', 'month_num', 'obs_wtd', 'n_wells', 'grid_lat', 'grid_lon']

    print(f"  NWIS grid-months: {len(nwis_agg):,}")
    print(f"  Unique NWIS grids: {nwis_agg['grid_id'].nunique():,}")

    merged = nwis_agg.merge(
        pred_df[['grid_id', 'month_num', 'zb_pred', 'confidence']],
        on=['grid_id', 'month_num'],
        how='inner'
    )

    print(f"  Matched pairs: {len(merged):,}")
    print(f"  Unique matched grids: {merged['grid_id'].nunique():,}")
    sys.stdout.flush()

    return merged


def compute_statistics(matched_df):
    """Compute validation statistics."""
    print("\nComputing statistics...")
    sys.stdout.flush()

    obs = matched_df['obs_wtd'].values
    pred = matched_df['zb_pred'].values

    r, p_value = stats.pearsonr(obs, pred)
    rmse = np.sqrt(np.mean((obs - pred) ** 2))
    mae = np.mean(np.abs(obs - pred))
    bias = np.mean(pred - obs)

    print(f"\n{'='*60}")
    print("OVERALL STATISTICS")
    print(f"{'='*60}")
    print(f"  Matched pairs: {len(matched_df):,}")
    print(f"  Unique pixels: {matched_df['grid_id'].nunique():,}")
    print(f"  Pearson r: {r:.3f} (p={p_value:.2e})")
    print(f"  RMSE: {rmse:.2f} m")
    print(f"  MAE: {mae:.2f} m")
    print(f"  Bias (pred-obs): {bias:.2f} m")
    print(f"  Obs WTD range: {obs.min():.2f} - {obs.max():.2f} m")
    print(f"  Pred WTD range: {pred.min():.2f} - {pred.max():.2f} m")

    print(f"\n{'='*60}")
    print("STATISTICS BY MONTH")
    print(f"{'='*60}")
    print(f"{'Month':<6} {'N':>6} {'r':>8} {'RMSE':>8} {'Bias':>8}")
    print("-" * 40)

    monthly_stats = []
    for m in range(1, 13):
        month_df = matched_df[matched_df['month_num'] == m]
        if len(month_df) >= 10:
            m_obs = month_df['obs_wtd'].values
            m_pred = month_df['zb_pred'].values
            m_r, _ = stats.pearsonr(m_obs, m_pred)
            m_rmse = np.sqrt(np.mean((m_obs - m_pred) ** 2))
            m_bias = np.mean(m_pred - m_obs)
            print(f"{MONTHS[m-1].upper():<6} {len(month_df):>6} {m_r:>8.3f} {m_rmse:>8.2f} {m_bias:>8.2f}")
            monthly_stats.append({
                'month': MONTHS[m-1], 'n': len(month_df),
                'r': m_r, 'rmse': m_rmse, 'bias': m_bias
            })

    sys.stdout.flush()

    return {
        'r': r, 'rmse': rmse, 'mae': mae, 'bias': bias,
        'n_pairs': len(matched_df), 'n_pixels': matched_df['grid_id'].nunique(),
        'monthly': monthly_stats
    }


def plot_scatter(matched_df, stats_dict, output_path):
    """Create scatter plot of observed vs predicted WTD."""
    print("\nGenerating scatter plot...")
    sys.stdout.flush()

    obs = matched_df['obs_wtd'].values
    pred = matched_df['zb_pred'].values

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.scatter(obs, pred, alpha=0.3, s=10, c='blue', edgecolors='none')

    # 1:1 line
    max_val = max(obs.max(), pred.max())
    ax.plot([0, max_val], [0, max_val], 'k--', linewidth=2, label='1:1 line')

    slope, intercept, _, _, _ = stats.linregress(obs, pred)
    x_line = np.array([0, max_val])
    ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2,
            label=f'Fit: y = {slope:.2f}x + {intercept:.2f}')

    ax.set_xlabel('Observed WTD (m)', fontsize=14)
    ax.set_ylabel('Predicted WTD (m)', fontsize=14)
    ax.set_title(f"NWIS vs XGBoost WTD - 2024\n"
                 f"r = {stats_dict['r']:.3f}, RMSE = {stats_dict['rmse']:.2f} m, "
                 f"n = {stats_dict['n_pairs']:,}", fontsize=14)
    ax.legend(loc='upper left', fontsize=12)
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_path}")
    sys.stdout.flush()


def plot_scatter_shallow(matched_df, output_path):
    """Scatter plot for shallow wells only (obs < 10m)."""
    print("\nGenerating shallow wells scatter plot...")
    sys.stdout.flush()

    shallow = matched_df[matched_df['obs_wtd'] <= 10].copy()

    if len(shallow) < 10:
        print("  Not enough shallow wells for plot")
        return

    obs = shallow['obs_wtd'].values
    pred = shallow['zb_pred'].values

    r, _ = stats.pearsonr(obs, pred)
    rmse = np.sqrt(np.mean((obs - pred) ** 2))

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.scatter(obs, pred, alpha=0.4, s=15, c='green', edgecolors='none')

    # 1:1 line
    ax.plot([0, 10], [0, 10], 'k--', linewidth=2, label='1:1 line')

    ax.set_xlabel('Observed WTD (m)', fontsize=14)
    ax.set_ylabel('Predicted WTD (m)', fontsize=14)
    ax.set_title(f"Shallow Wells (obs ≤ 10m) - 2024\n"
                 f"r = {r:.3f}, RMSE = {rmse:.2f} m, n = {len(shallow):,}", fontsize=14)
    ax.legend(loc='upper left', fontsize=12)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_path}")
    print(f"  Shallow wells: {len(shallow):,}, r = {r:.3f}, RMSE = {rmse:.2f} m")
    sys.stdout.flush()


def main():
    print("=" * 60)
    print("NWIS vs XGBoost WTD Comparison - 2024")
    print("=" * 60)
    print(f"Start: {datetime.now()}")
    sys.stdout.flush()

    nwis_df = load_nwis_data()
    pred_df = load_predictions()

    matched = match_and_compare(nwis_df, pred_df)

    if len(matched) == 0:
        print("ERROR: No matching pairs found!")
        return

    matched_path = OUTPUT_DIR / 'matched_nwis_xgboost_2024.csv'
    matched.to_csv(matched_path, index=False)
    print(f"\nSaved: {matched_path}")

    stats_dict = compute_statistics(matched)

    plot_scatter(matched, stats_dict, OUTPUT_DIR / 'scatter_nwis_vs_xgboost.png')
    plot_scatter_shallow(matched, OUTPUT_DIR / 'scatter_shallow_wells.png')

    print(f"\n{'='*60}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"End: {datetime.now()}")
    sys.stdout.flush()


if __name__ == '__main__':
    main()
