#!/usr/bin/env python
"""
Compute groundwater recharge for Jan-Apr 2024 using monthly predictions.
Uses 1-month spin-up where available.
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
BATCH_SIZE = 5000
FEM_L = 12.0
FEM_N_NODES = 101
MAX_ITER = 50
TOL = 1e-5
OMEGA = 0.5

# Month configurations: (month_name, date_start, date_end, spinup_days)
# Use previous month as spin-up where available
MONTHS = [
    ('jan', '2024-01-01', '2024-01-31', 0),   # No spin-up (no Dec 2023 data)
    ('feb', '2024-01-01', '2024-02-29', 31),  # Jan spin-up
    ('mar', '2024-02-01', '2024-03-31', 29),  # Feb spin-up
    ('apr', '2024-03-01', '2024-04-30', 31),  # Mar spin-up
]


def plot_recharge_map(df, month_str, out_path):
    """Plot satellite map with adaptive colorbar."""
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
    # Symmetric around 0 if range includes both positive and negative
    if vmin < 0 and vmax > 0:
        vlim = max(abs(vmin), abs(vmax))
        vmin, vmax = -vlim, vlim
    vmin = np.floor(vmin * 10) / 10
    vmax = np.ceil(vmax * 10) / 10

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

    ax.set_title(f'Groundwater Recharge ({month_str}) — Montzka Soil\n'
                 f'{len(df)} reliable pixels | range: {vmin:.1f} to {vmax:.1f} mm/day',
                 fontsize=14, fontweight='bold', color='white',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='black')
    plt.close()
    print(f"  Saved: {out_path}")


def process_month(month_name, date_start, date_end, spinup_days, gldas_full, device):
    """Process one month."""
    print(f"\n{'='*70}")
    print(f"MONTH: {month_name.upper()}")
    print(f"{'='*70}")

    pred_csv = PRED_DIR / f"wtd_{month_name}_2024.csv"
    if not pred_csv.exists():
        print(f"  Predictions not found: {pred_csv}")
        return None

    pred = pd.read_csv(pred_csv)
    conf = pred[pred['confidence'] >= CONF_THRESH].copy()

    # Ensure grid_id exists
    if 'grid_id' not in conf.columns:
        print(f"  No grid_id column, skipping")
        return None

    conf['grid_id'] = conf['grid_id'].astype(int)
    print(f"  Confident pixels: {len(conf)}")

    if len(conf) == 0:
        return None

    conf_gids = set(conf['grid_id'].values)

    gldas = gldas_full[gldas_full['grid_id'].isin(conf_gids)]
    gldas = gldas[(gldas['date'] >= date_start) & (gldas['date'] <= date_end)]
    gldas = gldas[['date', 'grid_id', 'qsurf_mm', 'Tp_mm']].copy()
    gldas.sort_values(['grid_id', 'date'], inplace=True)
    print(f"  GLDAS: {len(gldas)} rows, {date_start} to {date_end}")

    qsurf_piv = gldas.pivot_table(index='grid_id', columns='date', values='qsurf_mm', aggfunc='first')
    tp_piv = gldas.pivot_table(index='grid_id', columns='date', values='Tp_mm', aggfunc='first')

    n_dates = qsurf_piv.shape[1]
    valid_gids = qsurf_piv.dropna().index.intersection(tp_piv.dropna().index)
    conf = conf[conf['grid_id'].isin(valid_gids)].reset_index(drop=True)
    print(f"  Working set: {len(conf)} pixels x {n_dates} days (spinup={spinup_days})")

    if len(conf) == 0:
        return None

    ordered_gids = conf['grid_id'].values
    qsurf_mm = np.nan_to_num(qsurf_piv.loc[ordered_gids].values.astype(np.float64), nan=0.0)
    tp_mm = np.nan_to_num(tp_piv.loc[ordered_gids].values.astype(np.float64), nan=0.0)

    n_pixels = len(conf)
    n_times = qsurf_mm.shape[1]

    print(f"  Running FEM ({n_pixels} pixels)...")
    n_batches = (n_pixels + BATCH_SIZE - 1) // BATCH_SIZE

    recharge_all = np.full(n_pixels, np.nan)
    theta_all = np.full(n_pixels, np.nan)
    converge_all = np.full(n_pixels, np.nan)

    wall_t0 = time.time()

    for bi in range(n_batches):
        i0 = bi * BATCH_SIZE
        i1 = min(i0 + BATCH_SIZE, n_pixels)
        bs = i1 - i0

        soil_params = {
            'theta_s': conf['theta_s'].values[i0:i1].astype(np.float64),
            'theta_r': conf['theta_r'].values[i0:i1].astype(np.float64),
            'alpha':   conf['alpha'].values[i0:i1].astype(np.float64),
            'n':       conf['n_vg'].values[i0:i1].astype(np.float64),
            'Ks':      conf['Ks'].values[i0:i1].astype(np.float64),
        }

        zb_pred = conf['zb_pred'].values[i0:i1].astype(np.float64)
        zb_batch = np.tile(zb_pred[:, np.newaxis], (1, n_times))
        qsurf_batch = qsurf_mm[i0:i1] / 1000.0 / 86400.0
        tp_batch = tp_mm[i0:i1]

        try:
            result = compute_recharge(
                zb_batch, qsurf_batch, tp_batch, soil_params,
                L=FEM_L, n_nodes=FEM_N_NODES, device=device,
                max_iter=MAX_ITER, tol=TOL, omega=OMEGA,
            )

            q_wt = result['recharge'][:, spinup_days:]
            ts = result['theta_surf'][:, spinup_days:]
            conv = result['converged'][:, spinup_days:]

            R_mm_day = -q_wt * 1000.0 * 86400.0

            recharge_all[i0:i1] = np.nanmean(R_mm_day, axis=1)
            theta_all[i0:i1] = np.nanmean(ts, axis=1)
            converge_all[i0:i1] = np.mean(conv, axis=1)

        except Exception as e:
            print(f"    Batch {bi+1}/{n_batches} FAILED: {e}")
            continue

        if (bi + 1) % 5 == 0 or bi == n_batches - 1:
            elapsed = time.time() - wall_t0
            R_mean = np.nanmean(recharge_all[i0:i1])
            print(f"    Batch {bi+1}/{n_batches} | R={R_mean:+.3f} mm/d | {elapsed:.1f}s")

    total_time = time.time() - wall_t0
    print(f"  Compute time: {total_time/60:.1f} min")

    TOLERANCE = 0.05
    theta_exceeds = conf['raw_mean_theta'].values > (conf['theta_s'].values + TOLERANCE)

    out_df = pd.DataFrame({
        'grid_id': conf['grid_id'].values,
        'lat': conf['lat'].values,
        'lon': conf['lon'].values,
        'zb_pred': conf['zb_pred'].values,
        'confidence': conf['confidence'].values,
        'recharge_mm_day': recharge_all,
        'theta_surf_mean': theta_all,
        'converge_frac': converge_all,
        'raw_mean_theta': conf['raw_mean_theta'].values,
        'theta_s': conf['theta_s'].values,
        'theta_exceeds_porosity': theta_exceeds,
    })

    csv_path = OUT_DIR / f"recharge_{month_name}_2024.csv"
    out_df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    valid = out_df[(~out_df['theta_exceeds_porosity']) &
                   (out_df['recharge_mm_day'] >= -10) &
                   (out_df['recharge_mm_day'] <= 10)]
    print(f"  Reliable: {len(valid)} / {len(out_df)}")
    print(f"  Mean recharge: {valid['recharge_mm_day'].mean():+.3f} mm/day")

    if len(valid) > 0:
        png_path = OUT_DIR / f"recharge_{month_name}_2024_satellite.png"
        plot_recharge_map(valid, f"{month_name.upper()} 2024", png_path)

    return {
        'month': month_name,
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

    print("\nLoading GLDAS...")
    t0 = time.time()
    gldas_full = pd.read_parquet(GLDAS_PARQUET)
    gldas_full['grid_id'] = gldas_full['grid_id'].astype(int)
    gldas_full['date'] = pd.to_datetime(gldas_full['date']).dt.strftime('%Y-%m-%d')
    print(f"  Loaded {len(gldas_full)} rows in {time.time()-t0:.1f}s")

    summary = []
    for month_name, date_start, date_end, spinup_days in MONTHS:
        result = process_month(month_name, date_start, date_end, spinup_days, gldas_full, device)
        if result:
            summary.append(result)

    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    summary_df = pd.DataFrame(summary)
    print(summary_df.to_string(index=False))
    summary_df.to_csv(OUT_DIR / "recharge_summary.csv", index=False)

    print("\nDone!")


if __name__ == "__main__":
    main()
