#!/usr/bin/env python3
"""
Heatmap showing XGBoost model performance across VG parameter space (alpha, n).
Investigates well-posedness: which soil parameter regimes give accurate predictions.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

print("="*70)
print("VG PARAMETER SPACE PERFORMANCE HEATMAP")
print("="*70)

MODEL_PATH = Path('/path/to/project/forward_sensitivity_lib/output/xgboost_model_global_montzka_monthly_29feat/model.pkl')
DATA_DIR = Path('/path/to/project/forward_sensitivity_lib/output/training_data_global_montzka_monthly')
OUT_DIR = Path('output/xgboost_model_global_montzka/paper_figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDE_FEATURES = ['skewness', 'autocorr_lag1']
EXCLUDE_YEARS = [2024]

print("\nLoading model...")
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

print("Loading test data...")
site_dirs = sorted([d for d in DATA_DIR.iterdir() if d.is_dir() and (d / 'training_data.npz').exists()])

X_list, zb_list, zb_bin_list, site_id_list = [], [], [], []

for i, site_dir in enumerate(site_dirs):
    data_file = site_dir / 'training_data.npz'
    if not data_file.exists():
        continue
    data = np.load(data_file, allow_pickle=True)
    year = data['year']
    mask = ~np.isin(year, EXCLUDE_YEARS)
    if mask.sum() == 0:
        continue
    X_list.append(data['X'][mask])
    zb_list.append(data['zb'][mask])
    zb_bin_list.append(data['zb_bin'][mask])
    site_id_list.append(np.full(mask.sum(), i))

X = np.vstack(X_list)
zb = np.concatenate(zb_list)
zb_bin = np.concatenate(zb_bin_list)
site_id = np.concatenate(site_id_list)

feature_names_orig = list(np.load(site_dirs[0] / 'training_data.npz', allow_pickle=True)['feature_names'])
exclude_indices = [feature_names_orig.index(f) for f in EXCLUDE_FEATURES]
keep_indices = [i for i in range(len(feature_names_orig)) if i not in exclude_indices]
X = X[:, keep_indices]
feature_names = [feature_names_orig[i] for i in keep_indices]

valid_mask = ~np.isnan(X).any(axis=1) & ~np.isinf(X).any(axis=1)
X, zb_bin, zb, site_id = X[valid_mask], zb_bin[valid_mask], zb[valid_mask], site_id[valid_mask]

alpha_idx = feature_names.index('alpha')
n_idx = feature_names.index('n_vg')

print(f"  Total samples: {len(X):,}")
print(f"  Alpha range: {X[:, alpha_idx].min():.2f} - {X[:, alpha_idx].max():.2f}")
print(f"  n range: {X[:, n_idx].min():.2f} - {X[:, n_idx].max():.2f}")

unique_sites = np.unique(site_id)
np.random.seed(42)
np.random.shuffle(unique_sites)
test_sites = unique_sites[int(0.8 * len(unique_sites)):]
test_mask = np.isin(site_id, test_sites)
X_test, y_test, zb_test = X[test_mask], zb_bin[test_mask], zb[test_mask]

print(f"  Test samples: {len(X_test):,}")

SAMPLE_SIZE = 10000
if len(X_test) > SAMPLE_SIZE:
    np.random.seed(42)
    idx = np.random.choice(len(X_test), SAMPLE_SIZE, replace=False)
    X_test, y_test, zb_test = X_test[idx], y_test[idx], zb_test[idx]
    print(f"  Subsampled to: {len(X_test):,}")

print("  Making predictions...")
y_pred = model.predict(X_test)
zb_pred = (y_pred + 1) * 0.1

# Get alpha and n for test samples
alpha_test = X_test[:, alpha_idx]
n_test = X_test[:, n_idx]

error = zb_pred - zb_test
abs_error = np.abs(error)

# Define bins for alpha and n
ALPHA_BINS = np.linspace(0.3, 4.5, 22)  # 21 bins
N_BINS = np.linspace(1.1, 4.0, 16)       # 15 bins

alpha_bin_idx = np.digitize(alpha_test, ALPHA_BINS) - 1
n_bin_idx = np.digitize(n_test, N_BINS) - 1

alpha_bin_idx = np.clip(alpha_bin_idx, 0, len(ALPHA_BINS) - 2)
n_bin_idx = np.clip(n_bin_idx, 0, len(N_BINS) - 2)

n_alpha_bins = len(ALPHA_BINS) - 1
n_n_bins = len(N_BINS) - 1

rmse_grid = np.full((n_n_bins, n_alpha_bins), np.nan)
mae_grid = np.full((n_n_bins, n_alpha_bins), np.nan)
r_grid = np.full((n_n_bins, n_alpha_bins), np.nan)
count_grid = np.zeros((n_n_bins, n_alpha_bins))
bias_grid = np.full((n_n_bins, n_alpha_bins), np.nan)

print("\nComputing metrics for each (alpha, n) bin...")
for i in range(n_alpha_bins):
    for j in range(n_n_bins):
        mask = (alpha_bin_idx == i) & (n_bin_idx == j)
        count = mask.sum()
        count_grid[j, i] = count

        if count >= 10:  # Need enough samples for reliable metrics
            zb_true_bin = zb_test[mask]
            zb_pred_bin = zb_pred[mask]

            rmse_grid[j, i] = np.sqrt(np.mean((zb_pred_bin - zb_true_bin)**2))
            mae_grid[j, i] = np.mean(np.abs(zb_pred_bin - zb_true_bin))
            bias_grid[j, i] = np.mean(zb_pred_bin - zb_true_bin)

            if np.std(zb_true_bin) > 0 and np.std(zb_pred_bin) > 0:
                r_grid[j, i], _ = stats.pearsonr(zb_true_bin, zb_pred_bin)

valid_bins = ~np.isnan(rmse_grid)
print(f"  Valid bins: {valid_bins.sum()} / {n_alpha_bins * n_n_bins}")
print(f"  RMSE range: {np.nanmin(rmse_grid):.2f} - {np.nanmax(rmse_grid):.2f} m")
print(f"  r range: {np.nanmin(r_grid):.3f} - {np.nanmax(r_grid):.3f}")

print("\nGenerating heatmaps...")
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

alpha_centers = (ALPHA_BINS[:-1] + ALPHA_BINS[1:]) / 2
n_centers = (N_BINS[:-1] + N_BINS[1:]) / 2

# Panel 1: Correlation (r)
ax1 = axes[0, 0]
im1 = ax1.imshow(r_grid, origin='lower', aspect='auto', cmap='RdYlGn', vmin=0, vmax=1,
                  extent=[ALPHA_BINS[0], ALPHA_BINS[-1], N_BINS[0], N_BINS[-1]])
ax1.set_xlabel(r'$\alpha$ (1/m)', fontsize=12)
ax1.set_ylabel('n (-)', fontsize=12)
ax1.set_title('(a) Correlation (r)', fontsize=12, fontweight='bold')
cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
cbar1.set_label('r', fontsize=10)

# Panel 2: RMSE
ax2 = axes[0, 1]
im2 = ax2.imshow(rmse_grid, origin='lower', aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=5,
                  extent=[ALPHA_BINS[0], ALPHA_BINS[-1], N_BINS[0], N_BINS[-1]])
ax2.set_xlabel(r'$\alpha$ (1/m)', fontsize=12)
ax2.set_ylabel('n (-)', fontsize=12)
ax2.set_title('(b) RMSE (m)', fontsize=12, fontweight='bold')
cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
cbar2.set_label('RMSE (m)', fontsize=10)

# Panel 3: Bias
ax3 = axes[1, 0]
im3 = ax3.imshow(bias_grid, origin='lower', aspect='auto', cmap='RdBu_r', vmin=-3, vmax=3,
                  extent=[ALPHA_BINS[0], ALPHA_BINS[-1], N_BINS[0], N_BINS[-1]])
ax3.set_xlabel(r'$\alpha$ (1/m)', fontsize=12)
ax3.set_ylabel('n (-)', fontsize=12)
ax3.set_title('(c) Bias (m)', fontsize=12, fontweight='bold')
cbar3 = plt.colorbar(im3, ax=ax3, shrink=0.8)
cbar3.set_label('Bias (m)', fontsize=10)

# Panel 4: Sample count (log scale)
ax4 = axes[1, 1]
count_plot = np.where(count_grid > 0, count_grid, np.nan)
im4 = ax4.imshow(np.log10(count_plot), origin='lower', aspect='auto', cmap='viridis',
                  extent=[ALPHA_BINS[0], ALPHA_BINS[-1], N_BINS[0], N_BINS[-1]])
ax4.set_xlabel(r'$\alpha$ (1/m)', fontsize=12)
ax4.set_ylabel('n (-)', fontsize=12)
ax4.set_title('(d) Sample Count (log10)', fontsize=12, fontweight='bold')
cbar4 = plt.colorbar(im4, ax=ax4, shrink=0.8)
cbar4.set_label('log10(count)', fontsize=10)

# Add soil texture labels as reference points
soil_refs = {
    'Clay-like': (0.5, 1.25),
    'Silt': (1.6, 1.50),
    'Loam': (2.0, 1.55),
    'Sand-like': (4.0, 3.0),
}

for ax in axes.flat:
    for name, (a, n) in soil_refs.items():
        if ALPHA_BINS[0] <= a <= ALPHA_BINS[-1] and N_BINS[0] <= n <= N_BINS[-1]:
            ax.plot(a, n, 'k*', markersize=10)
            ax.annotate(name, (a, n), xytext=(5, 5), textcoords='offset points',
                       fontsize=8, color='black', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

plt.tight_layout()

out_path = OUT_DIR / 'fig_vg_performance_heatmap.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"\nSaved: {out_path}")

# Also create a single focused plot: r vs (alpha, n) with contours
print("\nGenerating focused correlation heatmap...")
fig, ax = plt.subplots(figsize=(10, 8))

# Use filled contours for smoother appearance
im = ax.imshow(r_grid, origin='lower', aspect='auto', cmap='RdYlGn', vmin=0, vmax=1,
               extent=[ALPHA_BINS[0], ALPHA_BINS[-1], N_BINS[0], N_BINS[-1]],
               interpolation='bilinear')

contour_levels = [0.3, 0.5, 0.7, 0.9]
# Need to create meshgrid for contour
alpha_mesh, n_mesh = np.meshgrid(alpha_centers, n_centers)
cs = ax.contour(alpha_mesh, n_mesh, r_grid, levels=contour_levels, colors='black', linewidths=1)
ax.clabel(cs, inline=True, fontsize=9, fmt='%.1f')

ax.set_xlabel(r'$\alpha$ (1/m)', fontsize=14)
ax.set_ylabel('n (-)', fontsize=14)
ax.set_title('Model Performance (r) across VG Parameter Space', fontsize=14, fontweight='bold')

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Correlation (r)', fontsize=12)

for name, (a, n) in soil_refs.items():
    if ALPHA_BINS[0] <= a <= ALPHA_BINS[-1] and N_BINS[0] <= n <= N_BINS[-1]:
        ax.plot(a, n, 'k*', markersize=15)
        ax.annotate(name, (a, n), xytext=(8, 8), textcoords='offset points',
                   fontsize=10, color='black', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

textstr = 'Green = Well-posed (high r)\nRed = Ill-posed (low r)'
props = dict(boxstyle='round', facecolor='white', alpha=0.8)
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', bbox=props)

plt.tight_layout()

out_path2 = OUT_DIR / 'fig_vg_wellposedness.png'
plt.savefig(out_path2, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"Saved: {out_path2}")
print("\nDone!")
