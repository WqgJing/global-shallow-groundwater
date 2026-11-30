#!/usr/bin/env python
"""
4×2 comparison: Our WTD predictions (left) vs Soylu binary shallow GW (right).
Months: Mar, Jun, Sep, Dec.
Our data: 2024, confident <=3m. Soylu: 2021 binary (1=shallow), regridded to 0.25°.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import netCDF4 as nc

import builtins
_print = builtins.print
def print(*a, **k):
    k['flush'] = True
    _print(*a, **k)

WTD_DIR = '/path/to/project/wtd_pipeline/output/wtd'
SOYLU_NC = '/path/to/project/forward_sensitivity_lib/data/conus/ShallowGW2021.nc'
OUT_PATH = '/path/to/project/wtd_pipeline/figures/wtd_vs_soylu_4x2.png'

MONTHS = [
    ('mar', 'Mar', (59, 89)),
    ('jun', 'Jun', (151, 180)),
    ('sep', 'Sep', (243, 272)),
    ('dec', 'Dec', (334, 364)),
]
CONF_THRESH = 0.6

LAND_COLOR = '#e0e0e0'
OCEAN_COLOR = 'white'
COAST_COLOR = '#999999'

print("Loading Soylu data...")
ds = nc.Dataset(SOYLU_NC)
sgw_var = ds.variables['ShallowGW']
soylu_lat = ds.variables['latitude'][:]
soylu_lon = ds.variables['longitude'][:]

soylu_monthly = {}
for month_key, month_label, (d0, d1) in MONTHS:
    monthly_sum = np.zeros((len(soylu_lon), len(soylu_lat)), dtype=np.float32)
    n_days = 0
    for d in range(d0, d1 + 1):
        data = np.array(sgw_var[d, :, :], dtype=np.float32)
        data[data == -9999] = 0
        monthly_sum += data
        n_days += 1
    monthly_frac = monthly_sum / n_days
    soylu_monthly[month_key] = monthly_frac
    n_shallow = (monthly_frac > 0.5).sum()
    print(f"  {month_key}: {n_shallow} pixels with >50% shallow days")
ds.close()

lat_edges = np.arange(-55.375, 72.25, 0.25)
lon_edges = np.arange(-179.875, 179.50, 0.25)
lon_mesh, lat_mesh = np.meshgrid(lon_edges, lat_edges)

# Custom colormap for our WTD: all values vivid, no white
# Dark blue (deep ~3m) → teal → green → yellow → orange → red (shallow ~0m)
wtd_colors = ['#d73027', '#f46d43', '#fdae61', '#fee08b',
              '#a6d96a', '#66bd63', '#1a9850', '#006837']
wtd_cmap = mcolors.LinearSegmentedColormap.from_list('wtd_vivid', wtd_colors, N=256)

# Soylu: orange-red, all vivid
soylu_colors = ['#fed976', '#feb24c', '#fd8d3c', '#fc4e2a', '#e31a1c', '#b10026']
soylu_cmap = mcolors.LinearSegmentedColormap.from_list('soylu_vivid', soylu_colors, N=256)

# Plot 4×2
print("Plotting...")
fig, axes = plt.subplots(4, 2, figsize=(30, 30),
                         subplot_kw={'projection': ccrs.PlateCarree()},
                         facecolor='white')

for row, (month_key, month_label, _) in enumerate(MONTHS):
    # --- Left: Our WTD ---
    ax = axes[row, 0]
    ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor=LAND_COLOR, zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor=OCEAN_COLOR, zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor=COAST_COLOR, zorder=2)

    df = pd.read_csv(f'{WTD_DIR}/wtd_{month_key}_2024.csv')
    conf = df[(df['confidence'] >= CONF_THRESH) & (df['zb_pred'] <= 3.0)]

    grid = np.full((len(lat_edges) - 1, len(lon_edges) - 1), np.nan)
    lat_idx = np.searchsorted(lat_edges, conf['lat'].values) - 1
    lon_idx = np.searchsorted(lon_edges, conf['lon'].values) - 1
    valid = (lat_idx >= 0) & (lat_idx < grid.shape[0]) & \
            (lon_idx >= 0) & (lon_idx < grid.shape[1])
    grid[lat_idx[valid], lon_idx[valid]] = conf['zb_pred'].values[valid]
    grid_masked = np.ma.masked_invalid(grid)

    pc = ax.pcolormesh(lon_mesh, lat_mesh, grid_masked,
                       cmap=wtd_cmap, vmin=0, vmax=3.0,
                       transform=ccrs.PlateCarree(), zorder=3, rasterized=True)

    ax.set_title(f'({chr(97 + row*2)})',
                 fontsize=14, fontweight='bold', loc='left')

    if row == 0:
        cbar = plt.colorbar(pc, ax=ax, orientation='vertical', shrink=0.7, pad=0.02)
        cbar.set_label('Predicted WTD (m)', fontsize=11)

    # --- Right: Soylu ---
    ax2 = axes[row, 1]
    ax2.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
    ax2.add_feature(cfeature.LAND, facecolor=LAND_COLOR, zorder=0)
    ax2.add_feature(cfeature.OCEAN, facecolor=OCEAN_COLOR, zorder=0)
    ax2.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor=COAST_COLOR, zorder=2)

    frac = soylu_monthly[month_key]
    lons_2d, lats_2d = np.meshgrid(soylu_lon, soylu_lat, indexing='ij')

    soylu_grid = np.full((len(lat_edges) - 1, len(lon_edges) - 1), np.nan)
    soylu_count = np.zeros_like(soylu_grid)

    shallow_mask = frac > 0
    s_lons = lons_2d[shallow_mask]
    s_lats = lats_2d[shallow_mask]
    s_vals = frac[shallow_mask]

    s_lat_idx = np.searchsorted(lat_edges, s_lats) - 1
    s_lon_idx = np.searchsorted(lon_edges, s_lons) - 1
    s_valid = (s_lat_idx >= 0) & (s_lat_idx < soylu_grid.shape[0]) & \
              (s_lon_idx >= 0) & (s_lon_idx < soylu_grid.shape[1])

    for i in np.where(s_valid)[0]:
        li, lo = s_lat_idx[i], s_lon_idx[i]
        if np.isnan(soylu_grid[li, lo]):
            soylu_grid[li, lo] = 0
            soylu_count[li, lo] = 0
        soylu_grid[li, lo] += s_vals[i]
        soylu_count[li, lo] += 1

    has_data = soylu_count > 0
    soylu_grid[has_data] /= soylu_count[has_data]
    soylu_grid[~has_data] = np.nan
    # Binary: shallow (>=0.9) = solid red, else masked
    soylu_binary = np.where(soylu_grid >= 0.9, 1.0, np.nan)
    soylu_masked = np.ma.masked_invalid(soylu_binary)

    sc = ax2.pcolormesh(lon_mesh, lat_mesh, soylu_masked,
                        cmap=mcolors.ListedColormap(['#e31a1c']),
                        vmin=0.5, vmax=1.5,
                        transform=ccrs.PlateCarree(), zorder=3, rasterized=True)

    n_soylu = int(np.nansum(soylu_binary == 1))
    ax2.set_title(f'({chr(98 + row*2)})',
                  fontsize=14, fontweight='bold', loc='left')

    print(f"  {month_label}: ours={len(conf)}, soylu={n_soylu}")

plt.tight_layout(h_pad=1.5)
plt.savefig(OUT_PATH, dpi=200, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {OUT_PATH}")
print("Done!")
