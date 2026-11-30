#!/usr/bin/env python
"""
Plot soil moisture and pressure head profiles as heatmaps for selected pixels.
Shows depth vs time with color indicating θ or h.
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

SELECTED_PIXELS = [
    (47560, "Amazon", "Tropical Amazon (-0.25°, -63.25°)"),
    (47654, "Congo", "Tropical Congo (-0.25°, 18.25°)"),
    (98034, "China", "Mid-lat China (30°, 113.5°)"),
    (177500, "Scotland", "High-lat Scotland (58.25°, -6.5°)"),
    (64426, "Senegal", "Tropical Senegal (12.75°, -16.25°)"),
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
        df = pd.read_csv(PRED_DIR / f'wtd_{month}_2024.csv')
        df['grid_id'] = df['grid_id'].astype(int)
        monthly_data[month] = df

    for grid_id, name, desc in SELECTED_PIXELS:
        print(f"\n{'='*60}")
        print(f"Processing: {name} (grid_id={grid_id})")
        print(f"  {desc}")
        print(f"{'='*60}")

        jan_df = monthly_data['jan']
        pixel_info = jan_df[jan_df['grid_id'] == grid_id].iloc[0]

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
        saturated_daily = []  # True if month is saturated (θ > θs)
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
            while len(pixel_gldas) < n_days:
                pixel_gldas = pd.concat([pixel_gldas, pixel_gldas.iloc[[-1]]])

        qsurf_mm = pixel_gldas['qsurf_mm'].values[:n_days]
        tp_mm = pixel_gldas['Tp_mm'].values[:n_days]

        qsurf_ms = qsurf_mm.reshape(1, -1) / 1000.0 / 86400.0
        tp = tp_mm.reshape(1, -1)

        print(f"  Running FEM ({n_days} days)...")
        result = run_fem_full_profile(zb_daily, qsurf_ms, tp, soil_params, device)

        SPINUP = 31
        h = result['h'][SPINUP:]  # [n_times, n_nodes]
        theta = result['theta'][SPINUP:]
        Se = result['Se'][SPINUP:]
        zb = result['zb'][SPINUP:]

        n_times_plot = h.shape[0]
        n_nodes = h.shape[1]

        # Create depth array (physical coordinates)
        # Node 0 is at water table (z = -zb), node n-1 is at surface (z = 0)
        # But zb varies with time, so we use normalized coordinates
        xi = np.linspace(-1, 0, n_nodes)  # Normalized: -1 = WT, 0 = surface

        dates = pd.date_range('2024-02-01', periods=n_times_plot, freq='D')

        # Plot 1: Theta heatmap (depth vs time)
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), facecolor='white')

        # Panel 1: Soil moisture theta
        ax1 = axes[0]
        # Transpose so x=time, y=depth (node index)
        # Flip vertically so surface is at top
        theta_plot = theta.T[::-1, :]  # [n_nodes, n_times], surface at top

        im1 = ax1.imshow(theta_plot, aspect='auto', cmap='Blues',
                         extent=[0, n_times_plot, -1, 0],
                         vmin=soil_params['theta_r'][0],
                         vmax=soil_params['theta_s'][0])

        zb_normalized = -zb / FEM_L  # Normalize by domain length
        # But actually zb is the WT depth, and our domain maps zb to xi=-1
        # So WT is always at xi = -1 in normalized coords
        # Let's plot in physical depth instead

        ax1.set_ylabel('ξ (normalized depth)\n0=surface, -1=WT', fontsize=10)
        ax1.set_title(f'{name}: Soil Moisture θ Profile (Feb-Dec 2024)\nθs={soil_params["theta_s"][0]:.2f}, θr={soil_params["theta_r"][0]:.2f}',
                      fontsize=12, fontweight='bold')

        cbar1 = plt.colorbar(im1, ax=ax1, label='θ (m³/m³)')

        month_starts = [0, 29, 60, 91, 121, 152, 183, 213, 244, 274, 305]
        month_labels = ['Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        ax1.set_xticks(month_starts)
        ax1.set_xticklabels(month_labels)

        # Panel 2: Pressure head h
        ax2 = axes[1]
        h_plot = h.T[::-1, :]  # [n_nodes, n_times]

        # Clip h for visualization (very negative values)
        h_clipped = np.clip(h_plot, -5, 0)

        im2 = ax2.imshow(h_clipped, aspect='auto', cmap='RdYlBu',
                         extent=[0, n_times_plot, -1, 0],
                         vmin=-5, vmax=0)

        ax2.set_ylabel('ξ (normalized depth)', fontsize=10)
        ax2.set_title('Pressure Head h (m)', fontsize=12, fontweight='bold')
        cbar2 = plt.colorbar(im2, ax=ax2, label='h (m)')
        ax2.set_xticks(month_starts)
        ax2.set_xticklabels(month_labels)

        # Panel 3: Water table depth and saturation at surface
        ax3 = axes[2]
        ax3.plot(range(n_times_plot), zb, 'brown', lw=1.5, label='WTD (m)')
        ax3.set_ylabel('WTD (m)', color='brown', fontsize=10)
        ax3.invert_yaxis()
        ax3.tick_params(axis='y', labelcolor='brown')

        ax3b = ax3.twinx()
        theta_surf = theta[:, -1]  # Surface node
        ax3b.plot(range(n_times_plot), theta_surf, 'b-', lw=1, alpha=0.7, label='θ surface')
        ax3b.axhline(soil_params['theta_s'][0], color='b', ls='--', lw=0.5, alpha=0.5)
        ax3b.set_ylabel('θ surface', color='blue', fontsize=10)
        ax3b.tick_params(axis='y', labelcolor='blue')

        ax3.set_xlabel('Date (2024)', fontsize=11)
        ax3.set_title('Water Table Depth and Surface Soil Moisture', fontsize=12, fontweight='bold')
        ax3.set_xticks(month_starts)
        ax3.set_xticklabels(month_labels)
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(OUT_DIR / f'profile_heatmap_{name.lower()}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {OUT_DIR / f'profile_heatmap_{name.lower()}.png'}")

        # Plot 2: Physical depth heatmap (accounting for varying zb)
        fig, axes = plt.subplots(3, 1, figsize=(14, 14), facecolor='white')

        # Create physical depth grid
        # For each time, depth goes from 0 (surface) to zb (water table)
        max_zb = zb.max()
        depth_grid = np.linspace(0, max_zb, 50)  # Fixed physical depth grid

        # Interpolate theta onto fixed depth grid
        theta_physical = np.zeros((len(depth_grid), n_times_plot))
        h_physical = np.zeros((len(depth_grid), n_times_plot))

        for t in range(n_times_plot):
            # Physical depth at each node for this timestep
            z_physical = np.linspace(0, zb[t], n_nodes)  # 0=surface, zb=WT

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

        # Overlay water table line - make it very prominent
        ax1.plot(range(n_times_plot), zb, 'r-', lw=3, label=f'Water Table (zb)')
        ax1.fill_between(range(n_times_plot), zb, max_zb, color='brown', alpha=0.3)

        # Add zb annotations at key points
        for idx, month_idx in enumerate([0, 90, 180, 270]):
            if month_idx < len(zb):
                ax1.annotate(f'zb={zb[month_idx]:.2f}m',
                            xy=(month_idx, zb[month_idx]),
                            xytext=(month_idx, zb[month_idx] + 0.15),
                            fontsize=8, color='red', fontweight='bold',
                            ha='center')

        ax1.set_ylabel('Depth (m)', fontsize=11)

        # Add red shading for saturated months on panel 1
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

        # Add red shading for saturated months on panel 2
        if sat_mask_plot.any():
            for t in range(n_times_plot):
                if sat_mask_plot[t]:
                    ax2.axvline(t, color='red', alpha=0.02, lw=1)

        # Add text showing h=0 at WT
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

        # Get SMAP data for this pixel
        pixel_smap = smap[smap['grid_id'] == grid_id].copy()
        pixel_smap = pixel_smap[(pixel_smap['date'] >= '2024-02-01') &
                                 (pixel_smap['date'] <= '2024-12-31')]
        pixel_smap = pixel_smap.sort_values('date')

        # Saturated mask for plotting (skip Jan spinup)
        sat_mask_plot = saturated_daily[SPINUP:]

        ax3.plot(range(n_times_plot), zb, 'brown', lw=2, label='WTD (zb)')
        ax3.set_ylabel('Water Table Depth (m)', color='brown', fontsize=11)
        ax3.invert_yaxis()
        ax3.tick_params(axis='y', labelcolor='brown')
        ax3.set_ylim(max_zb * 1.1, 0)

        # Add red shading for saturated periods (θ > θs)
        if sat_mask_plot.any():
            ax3.fill_between(range(n_times_plot), 0, max_zb * 1.1,
                            where=sat_mask_plot, color='red', alpha=0.15,
                            transform=ax3.get_xaxis_transform(), zorder=0)

        ax3b = ax3.twinx()

        theta_surf = theta[:, -1]  # Surface node
        ax3b.plot(range(n_times_plot), theta_surf, 'b-', lw=1.5, label='FEM θ (surface)')

        # SMAP observations (use AM retrievals, fallback to PM if AM missing)
        if len(pixel_smap) > 0:
            # Map SMAP dates to day indices
            smap_dates = pixel_smap['date'].values
            # Use AM soil moisture, fill with PM if AM is NaN
            smap_theta = pixel_smap['soil_moisture_am'].values
            smap_pm = pixel_smap['soil_moisture_pm'].values
            smap_theta = np.where(np.isnan(smap_theta), smap_pm, smap_theta)

            smap_day_idx = (pd.to_datetime(smap_dates) - pd.Timestamp('2024-02-01')).days
            # Filter to valid range and non-NaN
            valid_mask = (smap_day_idx >= 0) & (smap_day_idx < n_times_plot) & (~np.isnan(smap_theta))
            smap_day_idx = smap_day_idx[valid_mask]
            smap_theta = smap_theta[valid_mask]
            ax3b.scatter(smap_day_idx, smap_theta, c='green', s=15, alpha=0.6,
                        label=f'SMAP θ (n={len(smap_theta)})', zorder=5)

        # Add theta_s reference line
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
