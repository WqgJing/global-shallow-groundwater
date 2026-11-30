#!/usr/bin/env python
"""
Compute groundwater recharge with 1-month spin-up.

Method:
- For each target month (Feb-Dec), use ONLY the previous month as spin-up
- Pixels need to be present in both previous month AND target month
- This maximizes pixel coverage (~15-20k per month)

Example:
- Feb: spin-up with Jan WTD, compute Feb recharge
- Mar: spin-up with Feb WTD, compute Mar recharge
- Dec: spin-up with Nov WTD, compute Dec recharge

January is skipped (no previous month for spin-up).
"""

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
import time
import gc
import sys

_PIPELINE_DIR = str(Path(__file__).resolve().parent)
_PROJECT_DIR = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _PIPELINE_DIR)
sys.path.insert(0, _PROJECT_DIR)

from fem.recharge import compute_recharge

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)


# Configuration (from centralized config)
from config import (
    PREDICTIONS_DIR, GLDAS_PARQUET, RECHARGE_DIR, CONF_THRESH, MONTHS,
    FEM_L, FEM_N_NODES, FEM_MAX_ITER, FEM_TOL, FEM_OMEGA, FEM_BATCH_SIZE,
)

PRED_DIR = PREDICTIONS_DIR / "csv"
OUT_DIR = RECHARGE_DIR
BATCH_SIZE = FEM_BATCH_SIZE
MAX_ITER = FEM_MAX_ITER
TOL = FEM_TOL
OMEGA = FEM_OMEGA

# Build month lookup from config.MONTHS: (prefix, name, days, start, end)
MONTHS_INFO = [(name, days, start, end) for _, name, days, start, end in MONTHS]
MONTH_NAMES = [m[0] for m in MONTHS_INFO]
MONTH_DAYS = {m[0]: m[1] for m in MONTHS_INFO}


def plot_recharge_map(df, month_label, out_path):
    """Plot satellite-style recharge map."""
    try:
        from cartopy.io.img_tiles import GoogleTiles
        class ESRIWorldImagery(GoogleTiles):
            def _image_url(self, tile):
                x, y, z = tile
                return (f'https://server.arcgisonline.com/ArcGIS/rest/services/'
                        f'World_Imagery/MapServer/tile/{z}/{y}/{x}')
        tile_source = ESRIWorldImagery()
        use_tiles = True
    except:
        use_tiles = False

    r_vals = df['recharge_mm_day'].values
    vmin = np.percentile(r_vals, 2)
    vmax = np.percentile(r_vals, 98)
    if vmin < 0 and vmax > 0:
        vlim = max(abs(vmin), abs(vmax))
        vmin, vmax = -vlim, vlim
    vmin = np.floor(vmin * 10) / 10
    vmax = np.ceil(vmax * 10) / 10
    if vmax - vmin < 0.2:
        vmax = vmin + 0.2

    if use_tiles:
        fig = plt.figure(figsize=(20, 10), facecolor='black')
        ax = fig.add_subplot(1, 1, 1, projection=tile_source.crs)
        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.add_image(tile_source, 3)
    else:
        fig = plt.figure(figsize=(20, 10), facecolor='black')
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.stock_img()

    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='white', zorder=2)

    sc = ax.scatter(df['lon'], df['lat'], c=df['recharge_mm_day'],
                    cmap='RdYlBu', vmin=vmin, vmax=vmax, s=3,
                    edgecolors='none', alpha=0.9,
                    transform=ccrs.PlateCarree(), zorder=3, rasterized=True)

    cbar = plt.colorbar(sc, ax=ax, orientation='vertical', shrink=0.6, pad=0.02)
    cbar.set_label('Recharge (mm/day)', fontsize=12, color='white')
    cbar.ax.tick_params(colors='white')

    ax.text(0.02, 0.95, month_label,
            transform=ax.transAxes, fontsize=16, fontweight='bold', color='white',
            ha='left', va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='black')
    plt.close()


def load_monthly_predictions():
    """Load all monthly prediction CSVs and return dict keyed by month."""
    predictions = {}
    for month_name in MONTH_NAMES:
        csv_path = PRED_DIR / f"wtd_{month_name}_2024.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df = df[df['confidence'] >= CONF_THRESH].copy()
            if 'grid_id' in df.columns:
                df['grid_id'] = df['grid_id'].astype(int)
                predictions[month_name] = df
                print(f"  {month_name}: {len(df):,} confident pixels")
            else:
                print(f"  {month_name}: No grid_id column, skipping")
        else:
            print(f"  {month_name}: Not found")
    return predictions


def process_month(target_month, predictions, gldas_full, device):
    """Process one target month with 1-month spin-up (previous month only)."""
    target_idx = MONTH_NAMES.index(target_month)
    month_label = target_month.capitalize()

    print(f"\n{'='*70}")
    print(f"TARGET MONTH: {month_label} 2024")
    print(f"{'='*70}")

    if target_idx == 0:
        print("  January - no previous month for spin-up, skipping")
        return None

    prev_month = MONTH_NAMES[target_idx - 1]

    if target_month not in predictions:
        print(f"  No predictions for {target_month}, skipping")
        return None
    if prev_month not in predictions:
        print(f"  No predictions for spin-up month {prev_month}, skipping")
        return None

    target_df = predictions[target_month]
    prev_df = predictions[prev_month]

    # Find pixels present in BOTH months
    target_gids = set(target_df['grid_id'].values)
    prev_gids = set(prev_df['grid_id'].values)
    common_gids = target_gids.intersection(prev_gids)

    print(f"  {target_month}: {len(target_gids):,} pixels")
    print(f"  {prev_month} (spin-up): {len(prev_gids):,} pixels")
    print(f"  Common: {len(common_gids):,} pixels")

    if len(common_gids) == 0:
        print("  No common pixels, skipping")
        return None

    # SATURATION FILTER: Exclude pixels where SMAP θ > θs in either month
    target_sat = target_df[target_df['grid_id'].isin(common_gids)].copy()
    target_sat['saturated'] = target_sat['raw_mean_theta'] > target_sat['theta_s']
    target_saturated_gids = set(target_sat[target_sat['saturated']]['grid_id'].values)

    # Check saturation in previous (spin-up) month
    prev_sat = prev_df[prev_df['grid_id'].isin(common_gids)].copy()
    prev_sat['saturated'] = prev_sat['raw_mean_theta'] > prev_sat['theta_s']
    prev_saturated_gids = set(prev_sat[prev_sat['saturated']]['grid_id'].values)

    # Exclude pixels saturated in EITHER month
    all_saturated_gids = target_saturated_gids.union(prev_saturated_gids)
    unsaturated_gids = common_gids - all_saturated_gids

    n_sat_target = len(target_saturated_gids)
    n_sat_prev = len(prev_saturated_gids)
    n_sat_both = len(target_saturated_gids.intersection(prev_saturated_gids))
    n_sat_total = len(all_saturated_gids)

    print(f"  Saturation filter (θ > θs):")
    print(f"    {target_month} saturated: {n_sat_target:,}")
    print(f"    {prev_month} saturated: {n_sat_prev:,}")
    print(f"    Both months: {n_sat_both:,}")
    print(f"    Total excluded: {n_sat_total:,}")
    print(f"    Remaining unsaturated: {len(unsaturated_gids):,}")

    if len(unsaturated_gids) == 0:
        print("  No unsaturated pixels, skipping")
        return None

    work_df = target_df[target_df['grid_id'].isin(unsaturated_gids)].copy()
    work_df = work_df.reset_index(drop=True)

    prev_days = MONTH_DAYS[prev_month]
    target_days = MONTH_DAYS[target_month]
    total_days = prev_days + target_days

    prev_start = MONTHS_INFO[target_idx - 1][2]
    target_end = MONTHS_INFO[target_idx][3]

    print(f"  Simulation: {prev_month}({prev_days}d) + {target_month}({target_days}d) = {total_days}d")

    # Build zb time series: prev_month WTD for spinup, target_month WTD for target
    n_pixels = len(work_df)
    ordered_gids = work_df['grid_id'].values

    prev_gid_to_zb = dict(zip(prev_df['grid_id'], prev_df['zb_pred']))
    target_gid_to_zb = dict(zip(target_df['grid_id'], target_df['zb_pred']))

    zb_series = np.zeros((n_pixels, total_days), dtype=np.float64)
    for i, gid in enumerate(ordered_gids):
        zb_prev = prev_gid_to_zb.get(gid, work_df.iloc[i]['zb_pred'])
        zb_target = target_gid_to_zb.get(gid, work_df.iloc[i]['zb_pred'])
        zb_series[i, :prev_days] = zb_prev
        zb_series[i, prev_days:] = zb_target

    gid_set = set(ordered_gids)
    gldas = gldas_full[gldas_full['grid_id'].isin(gid_set)]
    gldas = gldas[(gldas['date'] >= prev_start) & (gldas['date'] <= target_end)]
    gldas = gldas[['date', 'grid_id', 'qsurf_mm', 'Tp_mm']].copy()
    gldas.sort_values(['grid_id', 'date'], inplace=True)

    qsurf_piv = gldas.pivot_table(index='grid_id', columns='date', values='qsurf_mm', aggfunc='first')
    tp_piv = gldas.pivot_table(index='grid_id', columns='date', values='Tp_mm', aggfunc='first')

    # Filter to pixels with complete GLDAS
    valid_gids = qsurf_piv.dropna().index.intersection(tp_piv.dropna().index)
    valid_gids = valid_gids.intersection(ordered_gids)

    if len(valid_gids) == 0:
        print("  No pixels with complete GLDAS data")
        return None

    work_df = work_df[work_df['grid_id'].isin(valid_gids)].reset_index(drop=True)
    n_pixels = len(work_df)
    ordered_gids = work_df['grid_id'].values

    print(f"  After GLDAS filter: {n_pixels:,} pixels")

    # Rebuild zb_series
    zb_series = np.zeros((n_pixels, total_days), dtype=np.float64)
    for i, gid in enumerate(ordered_gids):
        zb_prev = prev_gid_to_zb.get(gid, work_df.iloc[i]['zb_pred'])
        zb_target = target_gid_to_zb.get(gid, work_df.iloc[i]['zb_pred'])
        zb_series[i, :prev_days] = zb_prev
        zb_series[i, prev_days:] = zb_target

    qsurf_mm = qsurf_piv.loc[ordered_gids].values.astype(np.float64)
    tp_mm = tp_piv.loc[ordered_gids].values.astype(np.float64)
    qsurf_mm = np.nan_to_num(qsurf_mm, nan=0.0)
    tp_mm = np.nan_to_num(tp_mm, nan=0.0)

    if qsurf_mm.shape[1] != total_days:
        print(f"  GLDAS days mismatch: expected {total_days}, got {qsurf_mm.shape[1]}")
        if qsurf_mm.shape[1] > total_days:
            qsurf_mm = qsurf_mm[:, :total_days]
            tp_mm = tp_mm[:, :total_days]
        else:
            pad = total_days - qsurf_mm.shape[1]
            qsurf_mm = np.pad(qsurf_mm, ((0,0), (0,pad)), mode='edge')
            tp_mm = np.pad(tp_mm, ((0,0), (0,pad)), mode='edge')

    n_batches = (n_pixels + BATCH_SIZE - 1) // BATCH_SIZE

    recharge_target = np.full(n_pixels, np.nan)
    theta_target = np.full(n_pixels, np.nan)
    converge_target = np.full(n_pixels, np.nan)

    print(f"  Running FEM ({n_pixels:,} pixels, {n_batches} batches)...")
    t0 = time.time()

    for bi in range(n_batches):
        i0 = bi * BATCH_SIZE
        i1 = min(i0 + BATCH_SIZE, n_pixels)

        soil_params = {
            'theta_s': work_df['theta_s'].values[i0:i1].astype(np.float64),
            'theta_r': work_df['theta_r'].values[i0:i1].astype(np.float64),
            'alpha':   work_df['alpha'].values[i0:i1].astype(np.float64),
            'n':       work_df['n_vg'].values[i0:i1].astype(np.float64),
            'Ks':      work_df['Ks'].values[i0:i1].astype(np.float64),
        }

        zb_batch = zb_series[i0:i1]
        qsurf_batch = qsurf_mm[i0:i1] / 1000.0 / 86400.0  # mm -> m/s
        tp_batch = tp_mm[i0:i1]

        try:
            result = compute_recharge(
                zb_batch, qsurf_batch, tp_batch, soil_params,
                L=FEM_L, n_nodes=FEM_N_NODES, device=device,
                max_iter=MAX_ITER, tol=TOL, omega=OMEGA,
            )

            # Extract only target month (after spinup)
            q_wt = result['recharge'][:, prev_days:]
            ts = result['theta_surf'][:, prev_days:]
            conv = result['converged'][:, prev_days:]

            # Convert to mm/day (positive = into aquifer)
            R_mm_day = -q_wt * 1000.0 * 86400.0

            recharge_target[i0:i1] = np.nanmean(R_mm_day, axis=1)
            theta_target[i0:i1] = np.nanmean(ts, axis=1)
            converge_target[i0:i1] = np.mean(conv, axis=1)

        except Exception as e:
            print(f"    Batch {bi+1}/{n_batches} FAILED: {e}")
            continue

        if (bi + 1) % 5 == 0 or bi == n_batches - 1:
            elapsed = time.time() - t0
            R_mean = np.nanmean(recharge_target[i0:i1])
            print(f"    Batch {bi+1}/{n_batches} | R={R_mean:+.3f} mm/d | {elapsed:.1f}s")

    total_time = time.time() - t0
    print(f"  Compute time: {total_time/60:.1f} min")

    TOLERANCE = 0.05
    theta_exceeds = work_df['raw_mean_theta'].values > (work_df['theta_s'].values + TOLERANCE)

    out_df = pd.DataFrame({
        'grid_id': work_df['grid_id'].values,
        'lat': work_df['lat'].values,
        'lon': work_df['lon'].values,
        'zb_pred': work_df['zb_pred'].values,
        'confidence': work_df['confidence'].values,
        'recharge_mm_day': recharge_target,
        'theta_surf_mean': theta_target,
        'converge_frac': converge_target,
        'raw_mean_theta': work_df['raw_mean_theta'].values,
        'theta_s': work_df['theta_s'].values,
        'theta_exceeds_porosity': theta_exceeds,
    })

    csv_path = OUT_DIR / f"recharge_{target_month}_2024.csv"
    out_df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    valid = out_df[
        (~out_df['theta_exceeds_porosity']) &
        (out_df['recharge_mm_day'] >= -10) &
        (out_df['recharge_mm_day'] <= 10) &
        (~out_df['recharge_mm_day'].isna())
    ].copy()

    print(f"  Total: {len(out_df):,}, Reliable: {len(valid):,}")
    if len(valid) > 0:
        print(f"  Mean recharge: {valid['recharge_mm_day'].mean():+.3f} mm/day")

        png_path = OUT_DIR / f"recharge_{target_month}_2024_satellite.png"
        plot_recharge_map(valid, month_label, png_path)
        print(f"  Saved: {png_path}")

    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()

    return {
        'month': target_month,
        'common_pixels': len(common_gids),
        'saturated_excluded': n_sat_total,
        'unsaturated_pixels': len(unsaturated_gids),
        'computed_pixels': len(out_df),
        'reliable_pixels': len(valid),
        'mean_recharge': valid['recharge_mm_day'].mean() if len(valid) > 0 else np.nan,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    print("\nLoading monthly predictions...")
    predictions = load_monthly_predictions()

    if not predictions:
        print("No predictions found!")
        return

    print("\nLoading GLDAS...")
    t0 = time.time()
    gldas_full = pd.read_parquet(GLDAS_PARQUET)
    gldas_full['grid_id'] = gldas_full['grid_id'].astype(int)
    gldas_full['date'] = pd.to_datetime(gldas_full['date']).dt.strftime('%Y-%m-%d')
    print(f"  Loaded {len(gldas_full):,} rows in {time.time()-t0:.1f}s")

    # Process months (Feb-Dec, skip Jan)
    summary = []
    for target_month in MONTH_NAMES[1:]:
        result = process_month(target_month, predictions, gldas_full, device)
        if result:
            summary.append(result)

    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    if summary:
        summary_df = pd.DataFrame(summary)
        print(summary_df.to_string(index=False))
        summary_df.to_csv(OUT_DIR / "recharge_summary.csv", index=False)

    print("\nDone!")


if __name__ == "__main__":
    main()
