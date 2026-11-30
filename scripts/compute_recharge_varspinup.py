#!/usr/bin/env python
"""
Compute groundwater recharge with variable-length spin-up.

Method:
- For each target month (Feb-Dec), find pixels with consecutive previous months
- Use all available previous months as spin-up (variable length)
- Run FEM with time-varying WTD boundary condition
- Extract recharge only for the target month (after spin-up)

Example for June:
- If pixel has Jan-Jun predictions: 5-month spin-up (Jan-May), compute Jun
- If pixel has Mar-Jun predictions: 3-month spin-up (Mar-May), compute Jun
- If pixel only has Jun: skip (no spin-up available)

January is abandoned (no previous month for spin-up).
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
from collections import defaultdict
import time
import gc
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fem.recharge import compute_recharge

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)


BASE = Path(__file__).resolve().parent.parent
PRED_DIR = BASE / "output/global_predictions_monthly_2024"
GLDAS_PARQUET = BASE / "data/global/gldas_2024_full.parquet"
OUT_DIR = BASE / "output/global_recharge_monthly_2024"

CONF_THRESH = 0.6
BATCH_SIZE = 2000  # Smaller batches for longer time series
FEM_L = 12.0
FEM_N_NODES = 101
MAX_ITER = 50
TOL = 1e-5
OMEGA = 0.5

# Month info: (name, days_in_month, start_date, end_date)
MONTHS_INFO = [
    ('jan', 31, '2024-01-01', '2024-01-31'),
    ('feb', 29, '2024-02-01', '2024-02-29'),  # 2024 is leap year
    ('mar', 31, '2024-03-01', '2024-03-31'),
    ('apr', 30, '2024-04-01', '2024-04-30'),
    ('may', 31, '2024-05-01', '2024-05-31'),
    ('jun', 30, '2024-06-01', '2024-06-30'),
    ('jul', 31, '2024-07-01', '2024-07-31'),
    ('aug', 31, '2024-08-01', '2024-08-31'),
    ('sep', 30, '2024-09-01', '2024-09-30'),
    ('oct', 31, '2024-10-01', '2024-10-31'),
    ('nov', 30, '2024-11-01', '2024-11-30'),
    ('dec', 31, '2024-12-01', '2024-12-31'),
]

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
                    cmap='BrBG', vmin=vmin, vmax=vmax, s=3,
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


def find_spinup_months(target_idx, predictions):
    """
    Find consecutive previous months available for spin-up.

    Returns list of month names from earliest available to target (exclusive).
    E.g., for target='jun' with jan,feb,mar,jun available: returns ['mar']
          for target='jun' with jan,feb,mar,apr,may,jun available: returns ['jan','feb','mar','apr','may']
    """
    spinup_months = []
    for i in range(target_idx - 1, -1, -1):
        month_name = MONTH_NAMES[i]
        if month_name in predictions:
            spinup_months.insert(0, month_name)
        else:
            break  # Chain broken
    return spinup_months


def get_pixel_spinup_info(target_month, predictions):
    """
    For each pixel in target month, determine available spin-up length.

    Returns dict: spinup_length -> list of grid_ids
    """
    target_idx = MONTH_NAMES.index(target_month)
    target_df = predictions[target_month]
    target_gids = set(target_df['grid_id'].values)

    # Find consecutive previous months with predictions
    spinup_months = find_spinup_months(target_idx, predictions)

    if not spinup_months:
        return {}, []

    # For each spinup length, find pixels present in all required months
    spinup_groups = defaultdict(list)

    for gid in target_gids:
        # Check how many consecutive spinup months this pixel has
        available_spinup = 0
        for i, sm in enumerate(reversed(spinup_months)):
            sm_df = predictions[sm]
            if gid in sm_df['grid_id'].values:
                available_spinup = len(spinup_months) - i
                break

        # Actually need to verify consecutive chain from available_spinup back
        if available_spinup > 0:
            start_idx = len(spinup_months) - available_spinup
            consecutive = True
            for sm in spinup_months[start_idx:]:
                if gid not in predictions[sm]['grid_id'].values:
                    consecutive = False
                    break
            if consecutive:
                spinup_groups[available_spinup].append(gid)

    return spinup_groups, spinup_months


def process_month(target_month, predictions, gldas_full, device):
    """Process one target month with variable spin-up."""
    target_idx = MONTH_NAMES.index(target_month)
    month_label = target_month.capitalize()

    print(f"\n{'='*70}")
    print(f"TARGET MONTH: {month_label} 2024")
    print(f"{'='*70}")

    if target_month not in predictions:
        print("  No predictions available, skipping")
        return None

    # Get spin-up info for each pixel
    spinup_groups, spinup_months = get_pixel_spinup_info(target_month, predictions)

    if not spinup_groups:
        print("  No pixels with spin-up available, skipping")
        return None

    print(f"  Available spinup months: {spinup_months}")
    print(f"  Pixel groups by spinup length:")
    for length in sorted(spinup_groups.keys(), reverse=True):
        print(f"    {length}-month spinup: {len(spinup_groups[length]):,} pixels")

    target_df = predictions[target_month]
    target_days = MONTH_DAYS[target_month]

    all_results = []

    for spinup_len in sorted(spinup_groups.keys(), reverse=True):
        gids = spinup_groups[spinup_len]
        if len(gids) == 0:
            continue

        # Determine months to include: spinup months + target month
        start_spinup_idx = len(spinup_months) - spinup_len
        active_spinup_months = spinup_months[start_spinup_idx:]
        all_months = active_spinup_months + [target_month]

        spinup_days = sum(MONTH_DAYS[m] for m in active_spinup_months)
        total_days = spinup_days + target_days

        print(f"\n  Processing {spinup_len}-month spinup ({len(gids):,} pixels)...")
        print(f"    Months: {' -> '.join(all_months)}")
        print(f"    Days: {spinup_days} spinup + {target_days} target = {total_days} total")

        # Get pixel data for this group
        gid_set = set(gids)
        group_df = target_df[target_df['grid_id'].isin(gid_set)].copy()
        group_df = group_df.reset_index(drop=True)

        # Build zb time series for each pixel
        # Shape: [n_pixels, total_days]
        n_pixels = len(group_df)
        zb_series = np.zeros((n_pixels, total_days), dtype=np.float64)

        day_offset = 0
        for month in all_months:
            month_days = MONTH_DAYS[month]
            month_df = predictions[month]

            # Get zb for each pixel in this month
            month_gid_to_zb = dict(zip(month_df['grid_id'], month_df['zb_pred']))

            for i, gid in enumerate(group_df['grid_id'].values):
                zb_val = month_gid_to_zb.get(gid, group_df.iloc[i]['zb_pred'])
                zb_series[i, day_offset:day_offset + month_days] = zb_val

            day_offset += month_days

        start_date = MONTHS_INFO[MONTH_NAMES.index(all_months[0])][2]
        end_date = MONTHS_INFO[MONTH_NAMES.index(target_month)][3]

        gldas = gldas_full[gldas_full['grid_id'].isin(gid_set)]
        gldas = gldas[(gldas['date'] >= start_date) & (gldas['date'] <= end_date)]
        gldas = gldas[['date', 'grid_id', 'qsurf_mm', 'Tp_mm']].copy()
        gldas.sort_values(['grid_id', 'date'], inplace=True)

        # Pivot GLDAS to [grid_id x date]
        qsurf_piv = gldas.pivot_table(index='grid_id', columns='date', values='qsurf_mm', aggfunc='first')
        tp_piv = gldas.pivot_table(index='grid_id', columns='date', values='Tp_mm', aggfunc='first')

        # Filter to pixels with complete GLDAS data
        valid_gids = qsurf_piv.dropna().index.intersection(tp_piv.dropna().index)
        valid_gids = valid_gids.intersection(group_df['grid_id'].values)

        if len(valid_gids) == 0:
            print(f"    No pixels with complete GLDAS data")
            continue

        # Re-filter group_df
        group_df = group_df[group_df['grid_id'].isin(valid_gids)].reset_index(drop=True)
        n_pixels = len(group_df)

        print(f"    After GLDAS filter: {n_pixels} pixels")

        if n_pixels == 0:
            continue

        # Rebuild zb_series for filtered pixels
        ordered_gids = group_df['grid_id'].values
        zb_series = np.zeros((n_pixels, total_days), dtype=np.float64)

        day_offset = 0
        for month in all_months:
            month_days = MONTH_DAYS[month]
            month_df = predictions[month]
            month_gid_to_zb = dict(zip(month_df['grid_id'], month_df['zb_pred']))

            for i, gid in enumerate(ordered_gids):
                zb_val = month_gid_to_zb.get(gid, group_df.iloc[i]['zb_pred'])
                zb_series[i, day_offset:day_offset + month_days] = zb_val

            day_offset += month_days

        qsurf_mm = qsurf_piv.loc[ordered_gids].values.astype(np.float64)
        tp_mm = tp_piv.loc[ordered_gids].values.astype(np.float64)

        qsurf_mm = np.nan_to_num(qsurf_mm, nan=0.0)
        tp_mm = np.nan_to_num(tp_mm, nan=0.0)

        if qsurf_mm.shape[1] != total_days:
            print(f"    GLDAS days mismatch: expected {total_days}, got {qsurf_mm.shape[1]}")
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

        t0 = time.time()

        for bi in range(n_batches):
            i0 = bi * BATCH_SIZE
            i1 = min(i0 + BATCH_SIZE, n_pixels)

            soil_params = {
                'theta_s': group_df['theta_s'].values[i0:i1].astype(np.float64),
                'theta_r': group_df['theta_r'].values[i0:i1].astype(np.float64),
                'alpha':   group_df['alpha'].values[i0:i1].astype(np.float64),
                'n':       group_df['n_vg'].values[i0:i1].astype(np.float64),
                'Ks':      group_df['Ks'].values[i0:i1].astype(np.float64),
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
                q_wt = result['recharge'][:, spinup_days:]
                ts = result['theta_surf'][:, spinup_days:]
                conv = result['converged'][:, spinup_days:]

                # Convert to mm/day (positive = into aquifer)
                R_mm_day = -q_wt * 1000.0 * 86400.0

                recharge_target[i0:i1] = np.nanmean(R_mm_day, axis=1)
                theta_target[i0:i1] = np.nanmean(ts, axis=1)
                converge_target[i0:i1] = np.mean(conv, axis=1)

            except Exception as e:
                print(f"    Batch {bi+1}/{n_batches} FAILED: {e}")
                continue

            if (bi + 1) % 10 == 0 or bi == n_batches - 1:
                elapsed = time.time() - t0
                R_mean = np.nanmean(recharge_target[i0:i1])
                print(f"    Batch {bi+1}/{n_batches} | R={R_mean:+.3f} mm/d | {elapsed:.1f}s")

        for i in range(n_pixels):
            all_results.append({
                'grid_id': group_df.iloc[i]['grid_id'],
                'lat': group_df.iloc[i]['lat'],
                'lon': group_df.iloc[i]['lon'],
                'zb_pred': group_df.iloc[i]['zb_pred'],
                'confidence': group_df.iloc[i]['confidence'],
                'spinup_months': spinup_len,
                'recharge_mm_day': recharge_target[i],
                'theta_surf_mean': theta_target[i],
                'converge_frac': converge_target[i],
                'raw_mean_theta': group_df.iloc[i]['raw_mean_theta'],
                'theta_s': group_df.iloc[i]['theta_s'],
            })

        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()

    if not all_results:
        print("  No results computed")
        return None

    out_df = pd.DataFrame(all_results)

    TOLERANCE = 0.05
    out_df['theta_exceeds_porosity'] = out_df['raw_mean_theta'] > (out_df['theta_s'] + TOLERANCE)

    csv_path = OUT_DIR / f"recharge_{target_month}_2024.csv"
    out_df.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    valid = out_df[
        (~out_df['theta_exceeds_porosity']) &
        (out_df['recharge_mm_day'] >= -10) &
        (out_df['recharge_mm_day'] <= 10) &
        (~out_df['recharge_mm_day'].isna())
    ].copy()

    print(f"  Total: {len(out_df)}, Reliable: {len(valid)}")
    if len(valid) > 0:
        print(f"  Mean recharge: {valid['recharge_mm_day'].mean():+.3f} mm/day")
        print(f"  Spinup distribution: {valid['spinup_months'].value_counts().to_dict()}")

        png_path = OUT_DIR / f"recharge_{target_month}_2024_satellite.png"
        plot_recharge_map(valid, month_label, png_path)
        print(f"  Saved: {png_path}")

    return {
        'month': target_month,
        'total_pixels': len(out_df),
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

    # Process months (Feb-Dec, skip Jan - no spinup)
    summary = []
    for target_month in MONTH_NAMES[1:]:  # Skip January
        result = process_month(target_month, predictions, gldas_full, device)
        if result:
            summary.append(result)
        gc.collect()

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
