#!/usr/bin/env python
"""
Combined profile plot for 3 sites: Florida, China, Senegal
Row 1: Pressure head h profiles with water table
Row 2: SMAP θ vs FEM θ time series
"""

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fem.fem_pytorch import ForwardSensitivitySolverPyTorch
from fem.root_water_uptake import RootWaterUptakeTorch

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

BASE = Path(__file__).resolve().parent.parent
PRED_DIR = BASE / "output/global_predictions_monthly_2024"
GLDAS_PARQUET = BASE / "data/global/gldas_2024_full.parquet"
SMAP_PARQUET = BASE / "data/global/smap_2024_full.parquet"
OUT_DIR = BASE / "output"

FEM_L = 12.0
FEM_N_NODES = 101
MAX_ITER = 50
TOL = 1e-5
OMEGA = 0.5

# 3 selected sites (large WTD range >1m)
SELECTED_PIXELS = [
    (42440, "Amazon", "(a)", "(d)"),       # Brazil -4°, -58.25°W, wtd=0.3-1.6m (Δ1.3)
    (10051, "S Brazil", "(b)", "(e)"),     # Brazil -28.75°, -49.75°W, wtd=0.2-1.7m (Δ1.5)
    (64547, "Chad", "(c)", "(f)"),         # Chad 12.75°N, 14°E, wtd=0.2-1.5m (Δ1.3)
]

MONTHS_INFO = [
    ('jan', 31), ('feb', 29), ('mar', 31), ('apr', 30),
    ('may', 31), ('jun', 30), ('jul', 31), ('aug', 31),
    ('sep', 30), ('oct', 31), ('nov', 30), ('dec', 31),
]


def run_fem_full_profile(zb_daily, qsurf_ms, tp, soil_params, device='cpu'):
    zb = np.atleast_2d(zb_daily)
    qsurf = np.atleast_2d(qsurf_ms)
    tp = np.atleast_2d(tp)

    n_times = zb.shape[1]
    times = np.arange(n_times) * 86400.0

    solver = ForwardSensitivitySolverPyTorch(
        soil_params, L=FEM_L, n_nodes=FEM_N_NODES, device=device)
    root_uptake = RootWaterUptakeTorch(tp, device=device, Tp_units='mm/day')

    result = solver.solve(
        times, zb, qsurf,
        sink_func=root_uptake,
        max_iter=MAX_ITER, tol=TOL, omega=OMEGA,
        return_full=True, verbose=False,
    )

    h = result['h']
    Se = result['Se']

    if isinstance(h, torch.Tensor):
        h = h.cpu().numpy()
    if isinstance(Se, torch.Tensor):
        Se = Se.cpu().numpy()

    theta_s = np.atleast_1d(soil_params['theta_s'])
    theta_r = np.atleast_1d(soil_params['theta_r'])
    theta = theta_r[:, None, None] + Se * (theta_s[:, None, None] - theta_r[:, None, None])

    return {'h': h[0], 'theta': theta[0], 'zb': zb[0]}


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("\nLoading GLDAS...")
    gldas = pd.read_parquet(GLDAS_PARQUET)
    gldas['grid_id'] = gldas['grid_id'].astype(int)
    gldas['date'] = pd.to_datetime(gldas['date'])

    print("Loading SMAP...")
    smap = pd.read_parquet(SMAP_PARQUET)
    smap['grid_id'] = smap['grid_id'].astype(int)
    smap['date'] = pd.to_datetime(smap['date'])

    print("Loading monthly predictions...")
    monthly_data = {}
    for month, days in MONTHS_INFO:
        csv_path = PRED_DIR / 'csv' / f'wtd_{month}_2024.csv'
        if not csv_path.exists():
            csv_path = PRED_DIR / f'wtd_{month}_2024.csv'
        df = pd.read_csv(csv_path)
        df['grid_id'] = df['grid_id'].astype(int)
        monthly_data[month] = df

    site_results = []

    for grid_id, name, label_h, label_ts in SELECTED_PIXELS:
        print(f"\n{'='*60}")
        print(f"Processing: {name} (grid_id={grid_id})")

        pixel_info = None
        for month, days in MONTHS_INFO:
            match = monthly_data[month][monthly_data[month]['grid_id'] == grid_id]
            if len(match) > 0:
                pixel_info = match.iloc[0]
                break

        if pixel_info is None:
            print(f"  ERROR: Pixel not found!")
            continue

        lat, lon = pixel_info['lat'], pixel_info['lon']
        print(f"  Location: ({lat:.2f}°, {lon:.2f}°)")

        soil_params = {
            'theta_s': np.array([pixel_info['theta_s']]),
            'theta_r': np.array([pixel_info['theta_r']]),
            'alpha': np.array([pixel_info['alpha']]),
            'n': np.array([pixel_info['n_vg']]),
            'Ks': np.array([pixel_info['Ks']]),
        }
        print(f"  Soil: θs={soil_params['theta_s'][0]:.3f}, θr={soil_params['theta_r'][0]:.3f}")

        zb_daily = []
        for month, days in MONTHS_INFO:
            pixel_month = monthly_data[month][monthly_data[month]['grid_id'] == grid_id]
            zb = pixel_month.iloc[0]['zb_pred'] if len(pixel_month) > 0 else pixel_info['zb_pred']
            zb_daily.extend([zb] * days)

        zb_daily = np.array(zb_daily).reshape(1, -1)
        n_days = zb_daily.shape[1]
        print(f"  WTD range: {zb_daily.min():.2f} - {zb_daily.max():.2f} m")

        pixel_gldas = gldas[gldas['grid_id'] == grid_id].copy()
        pixel_gldas = pixel_gldas[(pixel_gldas['date'] >= '2024-01-01') &
                                   (pixel_gldas['date'] <= '2024-12-31')].sort_values('date')

        while len(pixel_gldas) < n_days:
            pixel_gldas = pd.concat([pixel_gldas, pixel_gldas.iloc[[-1]]])

        qsurf_ms = pixel_gldas['qsurf_mm'].values[:n_days].reshape(1, -1) / 1000.0 / 86400.0
        tp = pixel_gldas['Tp_mm'].values[:n_days].reshape(1, -1)

        print(f"  Running FEM...")
        result = run_fem_full_profile(zb_daily, qsurf_ms, tp, soil_params, device)

        SPINUP = 31
        h = result['h'][SPINUP:]
        theta = result['theta'][SPINUP:]
        zb = result['zb'][SPINUP:]

        pixel_smap = smap[smap['grid_id'] == grid_id].copy()
        pixel_smap = pixel_smap[(pixel_smap['date'] >= '2024-02-01') &
                                 (pixel_smap['date'] <= '2024-12-31')].sort_values('date')

        site_results.append({
            'name': name,
            'label_h': label_h,
            'label_ts': label_ts,
            'lat': lat,
            'lon': lon,
            'h': h,
            'theta': theta,
            'zb': zb,
            'soil_params': soil_params,
            'smap': pixel_smap,
        })

    # Create combined figure: 2 rows x 3 cols
    print("\n" + "="*60)
    print("Creating combined figure...")

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), facecolor='white')
    plt.subplots_adjust(left=0.06, right=0.94, top=0.95, bottom=0.08, wspace=0.25, hspace=0.3)

    month_starts = [0, 29, 60, 91, 121, 152, 183, 213, 244, 274, 305]
    month_labels = ['Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    for col, site in enumerate(site_results):
        n_times = len(site['zb'])
        n_nodes = site['h'].shape[1]
        max_zb = site['zb'].max()
        depth_grid = np.linspace(0, max_zb, 50)

        # Interpolate h onto fixed depth grid (full column, no NaN)
        h_physical = np.zeros((len(depth_grid), n_times))
        for t in range(n_times):
            z_physical = np.linspace(0, site['zb'][t], n_nodes)
            h_physical[:, t] = np.interp(depth_grid, z_physical, site['h'][t, ::-1])

        # Row 1: h profile with zb
        ax1 = axes[0, col]
        h_clipped = np.clip(h_physical, -3, 0)
        im = ax1.imshow(h_clipped, aspect='auto', cmap='RdYlBu',
                        extent=[0, n_times, max_zb, 0], vmin=-3, vmax=0, zorder=1)

        # Grey fill below WTD (saturated zone)
        from matplotlib.patches import Polygon as MplPolygon
        # Create polygon vertices: along zb line, then along bottom
        poly_verts = []
        poly_verts.append((0, site['zb'][0]))
        for t in range(1, n_times):
            poly_verts.append((t, site['zb'][t]))
        poly_verts.append((n_times - 1, max_zb + 0.1))
        poly_verts.append((0, max_zb + 0.1))

        grey_poly = MplPolygon(poly_verts, facecolor='grey', edgecolor='none', zorder=2)
        ax1.add_patch(grey_poly)

        ax1.plot(range(n_times), site['zb'], 'k-', lw=2, label='Water table', zorder=3)

        ax1.set_ylim(max_zb, 0)  # Clip y-axis to remove white fringe
        ax1.set_ylabel('Depth (m)', fontsize=10)
        ax1.set_title(f"{site['label_h']}", fontsize=11, fontweight='bold', loc='left')
        ax1.set_xticks(month_starts)
        ax1.set_xticklabels(month_labels, fontsize=8)

        # Store im for colorbar (will add after loop)
        if col == 2:
            im_for_cbar = im

        # Row 2: SMAP vs FEM theta
        ax2 = axes[1, col]
        theta_surf = site['theta'][:, -1]
        theta_s = site['soil_params']['theta_s'][0]

        ax2.plot(range(n_times), theta_surf, 'b-', lw=1.2, label='FEM')

        if len(site['smap']) > 0:
            smap_theta = site['smap']['soil_moisture_am'].values
            smap_pm = site['smap']['soil_moisture_pm'].values
            smap_theta = np.where(np.isnan(smap_theta), smap_pm, smap_theta)
            smap_dates = site['smap']['date'].values
            smap_day_idx = (pd.to_datetime(smap_dates) - pd.Timestamp('2024-02-01')).days
            valid = (smap_day_idx >= 0) & (smap_day_idx < n_times) & (~np.isnan(smap_theta))
            ax2.scatter(smap_day_idx[valid], smap_theta[valid], c='green', s=10, alpha=0.6, label='SMAP')

        all_theta = [theta_surf.max()]
        if len(site['smap']) > 0:
            smap_theta = site['smap']['soil_moisture_am'].values
            smap_pm = site['smap']['soil_moisture_pm'].values
            smap_theta = np.where(np.isnan(smap_theta), smap_pm, smap_theta)
            all_theta.append(np.nanmax(smap_theta))
        actual_max = max(all_theta)
        y_max = max(theta_s, actual_max) * 1.1

        ax2.set_ylim(0.1, y_max)
        ax2.set_ylabel('θ (m³/m³)', fontsize=10)
        ax2.set_title(f"{site['label_ts']}", fontsize=11, fontweight='bold', loc='left')
        ax2.set_xticks(month_starts)
        ax2.set_xticklabels(month_labels, fontsize=8)
        ax2.grid(True, alpha=0.3)

        if col == 0:
            ax2.legend(loc='lower left', fontsize=8)

    # Add colorbar for top row (outside plots, on the right)
    cbar_ax = fig.add_axes([0.95, 0.55, 0.015, 0.35])  # [left, bottom, width, height]
    cbar = plt.colorbar(im_for_cbar, cax=cbar_ax)
    cbar.set_label('h (m)', fontsize=9)

    out_path = OUT_DIR / 'profile_combined_3sites.png'
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    print(f"\nSaved: {out_path}")
    plt.close()

    print("\nDone!")


if __name__ == "__main__":
    main()
