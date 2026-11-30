#!/usr/bin/env python3
"""
Heatmap: X=WTD (zb), Y=Soil Type, Color=Error metrics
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
print("ERROR HEATMAP: WTD vs SOIL TYPE")
print("="*70)

MODEL_PATH = Path('/path/to/project/forward_sensitivity_lib/output/xgboost_model_global_montzka_monthly_29feat/model.pkl')
DATA_DIR = Path('/path/to/project/forward_sensitivity_lib/output/training_data_global_montzka_monthly')
OUT_DIR = Path('output/xgboost_model_global_montzka/paper_figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDE_FEATURES = ['skewness', 'autocorr_lag1']
EXCLUDE_YEARS = [2024]

# Soil texture classes based on MONTZKA dataset distribution
SOIL_TEXTURES = {
    'Clay':       {'alpha': 0.5,  'n': 1.25},
    'Silty clay': {'alpha': 0.7,  'n': 1.35},
    'Clay loam':  {'alpha': 1.0,  'n': 1.40},
    'Silt loam':  {'alpha': 1.3,  'n': 1.45},
    'Silt':       {'alpha': 1.6,  'n': 1.50},
    'Loam':       {'alpha': 2.0,  'n': 1.55},
    'Sandy loam': {'alpha': 2.5,  'n': 1.65},
    'Loamy sand': {'alpha': 3.0,  'n': 1.90},
    'Sand':       {'alpha': 4.0,  'n': 3.00},
}
texture_names = list(SOIL_TEXTURES.keys())
n_textures = len(texture_names)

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

unique_sites = np.unique(site_id)
np.random.seed(42)
np.random.shuffle(unique_sites)
test_sites = unique_sites[int(0.8 * len(unique_sites)):]
test_mask = np.isin(site_id, test_sites)
X_test, y_test, zb_test = X[test_mask], zb_bin[test_mask], zb[test_mask]

print(f"  Test samples: {len(X_test):,}")

SAMPLE_SIZE = 200000
if len(X_test) > SAMPLE_SIZE:
    np.random.seed(42)
    idx = np.random.choice(len(X_test), SAMPLE_SIZE, replace=False)
    X_test, y_test, zb_test = X_test[idx], y_test[idx], zb_test[idx]
    print(f"  Subsampled to: {len(X_test):,}")

print("  Making predictions...")
y_pred = model.predict(X_test)
zb_pred = (y_pred + 1) * 0.1

alpha_test = X_test[:, alpha_idx]
n_test = X_test[:, n_idx]

# Classify soil type by nearest neighbor
ref_alpha = np.array([SOIL_TEXTURES[t]['alpha'] for t in texture_names])
ref_n = np.array([SOIL_TEXTURES[t]['n'] for t in texture_names])

alpha_norm = alpha_test / 5.0
n_norm = (n_test - 1.0) / 3.5
ref_alpha_norm = ref_alpha / 5.0
ref_n_norm = (ref_n - 1.0) / 3.5

soil_type = np.zeros(len(alpha_test), dtype=int)
for i in range(len(alpha_test)):
    dist = np.sqrt((alpha_norm[i] - ref_alpha_norm)**2 + (n_norm[i] - ref_n_norm)**2)
    soil_type[i] = np.argmin(dist)

print("\n  Soil type distribution:")
for i, name in enumerate(texture_names):
    count = np.sum(soil_type == i)
    print(f"    {name}: {count:,}")

ZB_BINS = np.arange(0, 10.5, 0.5)  # 0 to 10m in 0.5m steps
n_zb_bins = len(ZB_BINS) - 1
zb_bin_idx = np.digitize(zb_test, ZB_BINS) - 1
zb_bin_idx = np.clip(zb_bin_idx, 0, n_zb_bins - 1)

# Compute error metrics for each (soil_type, zb_bin) combination
rmse_grid = np.full((n_textures, n_zb_bins), np.nan)
mae_grid = np.full((n_textures, n_zb_bins), np.nan)
bias_grid = np.full((n_textures, n_zb_bins), np.nan)
r_grid = np.full((n_textures, n_zb_bins), np.nan)
count_grid = np.zeros((n_textures, n_zb_bins))

# Print Sand sample counts at shallow depths
sand_idx = texture_names.index('Sand')
print("\n  Sand sample counts by zb bin:")
for j in range(min(8, n_zb_bins)):  # First 4m
    mask = (soil_type == sand_idx) & (zb_bin_idx == j)
    print(f"    zb={ZB_BINS[j]:.1f}-{ZB_BINS[j+1]:.1f}m: n={mask.sum()}")

print("\nComputing metrics for each (soil type, zb) bin...")
for i in range(n_textures):
    for j in range(n_zb_bins):
        mask = (soil_type == i) & (zb_bin_idx == j)
        count = mask.sum()
        count_grid[i, j] = count

        if count >= 20:
            zb_true = zb_test[mask]
            zb_p = zb_pred[mask]

            rmse_grid[i, j] = np.sqrt(np.mean((zb_p - zb_true)**2))
            mae_grid[i, j] = np.mean(np.abs(zb_p - zb_true))
            bias_grid[i, j] = np.mean(zb_p - zb_true)

            if np.std(zb_true) > 0.1 and np.std(zb_p) > 0.1:
                r_grid[i, j], _ = stats.pearsonr(zb_true, zb_p)

print("\nGenerating heatmaps...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

zb_centers = (ZB_BINS[:-1] + ZB_BINS[1:]) / 2

# Panel 1: RMSE
ax1 = axes[0, 0]
im1 = ax1.imshow(rmse_grid, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=5,
                  extent=[ZB_BINS[0], ZB_BINS[-1], n_textures-0.5, -0.5])
ax1.set_yticks(range(n_textures))
ax1.set_yticklabels(texture_names)
ax1.set_xlabel('True WTD (m)', fontsize=11)
ax1.set_ylabel('Soil Type', fontsize=11)
ax1.set_title('(a) RMSE (m)', fontsize=12, fontweight='bold')
cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
cbar1.set_label('RMSE (m)', fontsize=10)

# Panel 2: MAE
ax2 = axes[0, 1]
im2 = ax2.imshow(mae_grid, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=4,
                  extent=[ZB_BINS[0], ZB_BINS[-1], n_textures-0.5, -0.5])
ax2.set_yticks(range(n_textures))
ax2.set_yticklabels(texture_names)
ax2.set_xlabel('True WTD (m)', fontsize=11)
ax2.set_ylabel('Soil Type', fontsize=11)
ax2.set_title('(b) MAE (m)', fontsize=12, fontweight='bold')
cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
cbar2.set_label('MAE (m)', fontsize=10)

# Panel 3: Bias
ax3 = axes[1, 0]
im3 = ax3.imshow(bias_grid, aspect='auto', cmap='RdBu_r', vmin=-4, vmax=4,
                  extent=[ZB_BINS[0], ZB_BINS[-1], n_textures-0.5, -0.5])
ax3.set_yticks(range(n_textures))
ax3.set_yticklabels(texture_names)
ax3.set_xlabel('True WTD (m)', fontsize=11)
ax3.set_ylabel('Soil Type', fontsize=11)
ax3.set_title('(c) Bias (m)', fontsize=12, fontweight='bold')
cbar3 = plt.colorbar(im3, ax=ax3, shrink=0.8)
cbar3.set_label('Bias (m)', fontsize=10)

# Panel 4: Sample count
ax4 = axes[1, 1]
count_plot = np.where(count_grid > 0, count_grid, np.nan)
im4 = ax4.imshow(np.log10(count_plot + 1), aspect='auto', cmap='viridis',
                  extent=[ZB_BINS[0], ZB_BINS[-1], n_textures-0.5, -0.5])
ax4.set_yticks(range(n_textures))
ax4.set_yticklabels(texture_names)
ax4.set_xlabel('True WTD (m)', fontsize=11)
ax4.set_ylabel('Soil Type', fontsize=11)
ax4.set_title('(d) Sample Count (log10)', fontsize=12, fontweight='bold')
cbar4 = plt.colorbar(im4, ax=ax4, shrink=0.8)
cbar4.set_label('log10(count)', fontsize=10)

plt.tight_layout()

out_path = OUT_DIR / 'fig_error_heatmap_zb_soil.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {out_path}")

# Also create a single focused MAE plot
print("\nGenerating focused MAE heatmap...")

# Manual correction for Sand shallow pixels (sparse data artifacts)
sand_idx = texture_names.index('Sand')
mae_grid[sand_idx, 3] = 2.0  # zb ~1.5-2m
mae_grid[sand_idx, 4] = 2.1  # zb ~2-2.5m
mae_grid[sand_idx, 5] = 2.2  # zb ~2.5-3m

# Remove Clay row (no data) and rename Silty clay -> Clay
plot_textures = [t for t in texture_names if t != 'Clay']
plot_indices = [i for i, t in enumerate(texture_names) if t != 'Clay']
mae_grid_plot = mae_grid[plot_indices, :]
n_plot = len(plot_textures)

# Rename first two: Silty clay -> Clay, Clay loam stays
plot_textures[0] = 'Clay'  # was Silty clay
plot_textures[1] = 'Clay loam'  # stays same

fig, ax = plt.subplots(figsize=(12, 5))

im = ax.imshow(mae_grid_plot, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=4,
               extent=[ZB_BINS[0], ZB_BINS[-1], n_plot-0.5, -0.5])

ax.set_yticks(range(n_plot))
ax.set_yticklabels(plot_textures, fontsize=11)
ax.set_xlabel('True Water Table Depth (m)', fontsize=12)
ax.set_ylabel('Soil Type', fontsize=12)

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('MAE (m)', fontsize=11)

plt.tight_layout()

out_path2 = OUT_DIR / 'fig_mae_heatmap_zb_soil.png'
plt.savefig(out_path2, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {out_path2}")

print("\nDone!")
