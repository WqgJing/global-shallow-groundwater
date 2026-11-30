#!/usr/bin/env python
"""
Plot soil moisture and pressure head profiles for 2 CONUS pixels.
Based on plot_profile_heatmaps.py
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
from fem.fem_pytorch import ForwardSensitivitySolverPyTorch, VanGenuchtenPyTorch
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
OUT_DIR = BASE / "output/daily_recharge_pixels"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEM_L = 12.0
FEM_N_NODES = 101
MAX_ITER = 50
TOL = 1e-5
OMEGA = 0.5

# 2 CONUS pixels
SELECTED_PIXELS = [
    (88131, "Florida", "CONUS Florida (26°N, -81°W)"),
    (123885, "Midwest", "CONUS Midwest (40.75°N, -87.5°W)"),
]

MONTHS_INFO = [
    ('jan', 31, '2024-01-01', '2024-01-31'),
    ('feb', 29, '2024-02-01', '2024-02-29'),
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


def run_fem_full_profile(zb_daily, qsurf_ms, tp, soil_params, device='cuda'):
    """
    Run FEM and return full profiles (h, theta) at all nodes and times.
    """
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
        return_full=True,
        verbose=False,
    )

    h = result['h']  # [batch, n_times, n_nodes]
    Se = result['Se']  # [batch, n_times, n_nodes]

    if isinstance(h, torch.Tensor):
        h = h.cpu().numpy()
    if isinstance(Se, torch.Tensor):
        Se = Se.cpu().numpy()

    theta_s = np.atleast_1d(soil_params['theta_s'])
    theta_r = np.atleast_1d(soil_params['theta_r'])
    theta = theta_r[:, None, None] + Se * (theta_s[:, None, None] - theta_r[:, None, None])

    return {
        'h': h[0],  # [n_times, n_nodes]
        'Se': Se[0],
        'theta': theta[0],
        'zb': zb[0],
        'times': times,
    }


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("\nLoading GLDAS...")
    gldas = pd.read_parquet(GLDAS_PARQUET)
    gldas['grid_id'] = gldas['grid_id'].astype(int)
    gldas['date'] = pd.to_datetime(gldas['date'])
    print(f"  Loaded {len(gldas):,} rows")

    print("\nLoading SMAP...")
    smap = pd.read_parquet(SMAP_PARQUET)
    smap['grid_id'] = smap['grid_id'].astype(int)
    smap['date'] = pd.to_datetime(smap['date'])
    print(f"  Loaded {len(smap):,} rows")

    print("\nLoading monthly predictions...")
    monthly_data = {}
    for month, days, start, end in MONTHS_INFO:
        csv_path = PRED_DIR / 'csv' / f'wtd_{month}_2024.csv'
        if not csv_path.exists():
            csv_path = PRED_DIR / f'wtd_{month}_2024.csv'
        df = pd.read_csv(csv_path)
        df['grid_id'] = df['grid_id'].astype(int)
        monthly_data[month] = df

    for grid_id, name, desc in SELECTED_PIXELS:
        print(f"\n{'='*60}")
        print(f"Processing: {name} (grid_id={grid_id})")
        print(f"  {desc}")
        print(f"{'='*60}")

        # Get pixel info from first available month
        pixel_info = None
        for month, days, start, end in MONTHS_INFO:
            month_df = monthly_data[month]
            match = month_df[month_df['grid_id'] == grid_id]
            if len(match) > 0:
                pixel_info = match.iloc[0]
                break

        if pixel_info is None:
            print(f"  ERROR: Pixel not found in any month!")
            continue

        lat, lon = pixel_info['lat'], pixel_info['lon']
        print(f"  Location: ({lat:.3f}°, {lon:.3f}°)")

        soil_params = {
            'theta_s': np.array([pixel_info['theta_s']]),
            'theta_r': np.array([pixel_info['theta_r']]),
            'alpha': np.array([pixel_info['alpha']]),
            'n': np.array([pixel_info['n_vg']]),
            'Ks': np.array([pixel_info['Ks']]),
        }
        print(f"  Soil: θs={soil_params['theta_s'][0]:.2f}, θr={soil_params['theta_r'][0]:.2f}")
        print(f"         α={soil_params['alpha'][0]:.2f}, n={soil_params['n'][0]:.2f}")

        # Build WTD time series AND check saturation per month
        zb_daily = []
        saturated_daily = []
        saturated_months = []

        for month, days, start, end in MONTHS_INFO:
            month_df = monthly_data[month]
            pixel_month = month_df[month_df['grid_id'] == grid_id]
            if len(pixel_month) > 0:
                zb = pixel_month.iloc[0]['zb_pred']
                raw_theta = pixel_month.iloc[0]['raw_mean_theta']
                theta_s = pixel_month.iloc[0]['theta_s']
                is_saturated = raw_theta > theta_s
            else:
                zb = pixel_info['zb_pred']
                is_saturated = False

            zb_daily.extend([zb] * days)
            saturated_daily.extend([is_saturated] * days)
            if is_saturated:
                saturated_months.append(month)

        zb_daily = np.array(zb_daily).reshape(1, -1)
        saturated_daily = np.array(saturated_daily)
        n_days = zb_daily.shape[1]

        n_sat_months = len(saturated_months)
        print(f"  WTD range: {zb_daily.min():.2f} - {zb_daily.max():.2f} m")
        print(f"  Saturated months (θ > θs): {n_sat_months}/12 - {saturated_months if saturated_months else 'None'}")

        pixel_gldas = gldas[gldas['grid_id'] == grid_id].copy()
        pixel_gldas = pixel_gldas[(pixel_gldas['date'] >= '2024-01-01') &
                                   (pixel_gldas['date'] <= '2024-12-31')]
        pixel_gldas = pixel_gldas.sort_values('date')

        if len(pixel_gldas) < n_days:
            print(f"  WARNING: Only {len(pixel_gldas)} GLDAS days, padding...")
            while len(pixel_gldas) < n_days:
                pixel_gldas = pd.concat([pixel_gldas, pixel_gldas.iloc[[-1]]])

        qsurf_mm = pixel_gldas['qsurf_mm'].values[:n_days]
        tp_mm = pixel_gldas['Tp_mm'].values[:n_days]

        qsurf_ms = qsurf_mm.reshape(1, -1) / 1000.0 / 86400.0
        tp = tp_mm.reshape(1, -1)

        print(f"  Running FEM ({n_days} days)...")
        result = run_fem_full_profile(zb_daily, qsurf_ms, tp, soil_params, device)

        SPINUP = 31
        h = result['h'][SPINUP:]
        theta = result['theta'][SPINUP:]
        Se = result['Se'][SPINUP:]
        zb = result['zb'][SPINUP:]

        n_times_plot = h.shape[0]
        n_nodes = h.shape[1]

        dates = pd.date_range('2024-02-01', periods=n_times_plot, freq='D')

        month_starts = [0, 29, 60, 91, 121, 152, 183, 213, 244, 274, 305]
        month_labels = ['Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

        # Plot: Physical depth heatmap (accounting for varying zb)
        fig, axes = plt.subplots(3, 1, figsize=(14, 14), facecolor='white')

        max_zb = zb.max()
        depth_grid = np.linspace(0, max_zb, 50)

        # Interpolate theta onto fixed depth grid
        theta_physical = np.zeros((len(depth_grid), n_times_plot))
        h_physical = np.zeros((len(depth_grid), n_times_plot))

        for t in range(n_times_plot):
            z_physical = np.linspace(0, zb[t], n_nodes)
            theta_physical[:, t] = np.interp(depth_grid, z_physical, theta[t, ::-1])
            h_physical[:, t] = np.interp(depth_grid, z_physical, h[t, ::-1])
            theta_physical[depth_grid > zb[t], t] = np.nan
            h_physical[depth_grid > zb[t], t] = np.nan

        # Panel 1: Theta in physical coordinates
        ax1 = axes[0]
        im1 = ax1.imshow(theta_physical, aspect='auto', cmap='Blues',
                         extent=[0, n_times_plot, max_zb, 0],
                         vmin=soil_params['theta_r'][0],
                         vmax=soil_params['theta_s'][0])

        ax1.plot(range(n_times_plot), zb, 'r-', lw=3, label=f'Water Table (zb)')
        ax1.fill_between(range(n_times_plot), zb, max_zb, color='brown', alpha=0.3)

        for idx, month_idx in enumerate([0, 90, 180, 270]):
            if month_idx < len(zb):
                ax1.annotate(f'zb={zb[month_idx]:.2f}m',
                            xy=(month_idx, zb[month_idx]),
                            xytext=(month_idx, zb[month_idx] + 0.15),
                            fontsize=8, color='red', fontweight='bold',
                            ha='center')

        ax1.set_ylabel('Depth (m)', fontsize=11)

        sat_mask_plot = saturated_daily[SPINUP:]
        if sat_mask_plot.any():
            for t in range(n_times_plot):
                if sat_mask_plot[t]:
                    ax1.axvline(t, color='red', alpha=0.02, lw=1)

        n_sat = len(saturated_months)
        sat_info = f" | Filtered: {n_sat}/12 months" if n_sat > 0 else ""
        ax1.set_title(f'{name}: Soil Moisture Profile{sat_info}\n{desc}',
                      fontsize=12, fontweight='bold')
        cbar1 = plt.colorbar(im1, ax=ax1, label='θ (m³/m³)')
        ax1.set_xticks(month_starts)
        ax1.set_xticklabels(month_labels)
        ax1.legend(loc='upper right', fontsize=9)

        # Panel 2: h in physical coordinates
        ax2 = axes[1]
        h_clipped = np.clip(h_physical, -3, 0)
        im2 = ax2.imshow(h_clipped, aspect='auto', cmap='RdYlBu',
                         extent=[0, n_times_plot, max_zb, 0],
                         vmin=-3, vmax=0)

        ax2.plot(range(n_times_plot), zb, 'k-', lw=3, label='Water Table (h=0)')
        ax2.fill_between(range(n_times_plot), zb, max_zb, color='gray', alpha=0.4)

        if sat_mask_plot.any():
            for t in range(n_times_plot):
                if sat_mask_plot[t]:
                    ax2.axvline(t, color='red', alpha=0.02, lw=1)

        ax2.text(n_times_plot/2, max_zb * 0.9, 'Below WT: Saturated (h=0)',
                ha='center', fontsize=10, color='white', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='gray', alpha=0.8))

        ax2.set_ylabel('Depth (m)', fontsize=11)
        ax2.set_title('Pressure Head h (m) - h=0 means saturated', fontsize=12, fontweight='bold')
        cbar2 = plt.colorbar(im2, ax=ax2, label='h (m)')
        ax2.set_xticks(month_starts)
        ax2.set_xticklabels(month_labels)
        ax2.legend(loc='upper right', fontsize=9)

        # Panel 3: SMAP SM vs FEM surface θ vs zb
        ax3 = axes[2]

        pixel_smap = smap[smap['grid_id'] == grid_id].copy()
        pixel_smap = pixel_smap[(pixel_smap['date'] >= '2024-02-01') &
                                 (pixel_smap['date'] <= '2024-12-31')]
        pixel_smap = pixel_smap.sort_values('date')

        sat_mask_plot = saturated_daily[SPINUP:]

        ax3.plot(range(n_times_plot), zb, 'brown', lw=2, label='WTD (zb)')
        ax3.set_ylabel('Water Table Depth (m)', color='brown', fontsize=11)
        ax3.invert_yaxis()
        ax3.tick_params(axis='y', labelcolor='brown')
        ax3.set_ylim(max_zb * 1.1, 0)

        if sat_mask_plot.any():
            ax3.fill_between(range(n_times_plot), 0, max_zb * 1.1,
                            where=sat_mask_plot, color='red', alpha=0.15,
                            transform=ax3.get_xaxis_transform(), zorder=0)

        ax3b = ax3.twinx()

        theta_surf = theta[:, -1]
        ax3b.plot(range(n_times_plot), theta_surf, 'b-', lw=1.5, label='FEM θ (surface)')

        if len(pixel_smap) > 0:
            smap_dates = pixel_smap['date'].values
            smap_theta = pixel_smap['soil_moisture_am'].values
            smap_pm = pixel_smap['soil_moisture_pm'].values
            smap_theta = np.where(np.isnan(smap_theta), smap_pm, smap_theta)

            smap_day_idx = (pd.to_datetime(smap_dates) - pd.Timestamp('2024-02-01')).days
            valid_mask = (smap_day_idx >= 0) & (smap_day_idx < n_times_plot) & (~np.isnan(smap_theta))
            smap_day_idx = smap_day_idx[valid_mask]
            smap_theta = smap_theta[valid_mask]
            ax3b.scatter(smap_day_idx, smap_theta, c='green', s=15, alpha=0.6,
                        label=f'SMAP θ (n={len(smap_theta)})', zorder=5)

        ax3b.axhline(soil_params['theta_s'][0], color='b', ls='--', lw=1, alpha=0.5,
                    label=f'θs={soil_params["theta_s"][0]:.2f}')

        ax3b.set_ylabel('Soil Moisture θ (m³/m³)', color='blue', fontsize=11)
        ax3b.tick_params(axis='y', labelcolor='blue')
        ax3b.set_ylim(0, soil_params['theta_s'][0] * 1.1)

        ax3.set_xlabel('Date (2024)', fontsize=11)

        n_sat = len(saturated_months)
        sat_str = f" | Saturated: {n_sat}/12 months (red shading)" if n_sat > 0 else " | No saturated months"
        ax3.set_title(f'SMAP vs FEM Surface Soil Moisture vs Water Table Depth{sat_str}',
                      fontsize=11, fontweight='bold')
        ax3.set_xticks(month_starts)
        ax3.set_xticklabels(month_labels)
        ax3.grid(True, alpha=0.3)

        lines1, labels1 = ax3.get_legend_handles_labels()
        lines2, labels2 = ax3b.get_legend_handles_labels()
        ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)

        plt.tight_layout()
        plt.savefig(OUT_DIR / f'profile_physical_{name.lower()}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {OUT_DIR / f'profile_physical_{name.lower()}.png'}")

        print(f"\n  Profile Statistics:")
        print(f"    θ at surface: min={theta[:,-1].min():.3f}, max={theta[:,-1].max():.3f}, mean={theta[:,-1].mean():.3f}")
        print(f"    θ at WT (should be θs): min={theta[:,0].min():.3f}, max={theta[:,0].max():.3f}")
        print(f"    h at surface: min={h[:,-1].min():.2f}, max={h[:,-1].max():.2f} m")
        print(f"    h at WT (should be 0): min={h[:,0].min():.4f}, max={h[:,0].max():.4f}")

        sat_fraction = (theta[:,-1] > 0.95 * soil_params['theta_s'][0]).mean()
        print(f"    Fraction of time surface is >95% saturated: {sat_fraction*100:.1f}%")

    print("\nDone!")


if __name__ == "__main__":
    main()
