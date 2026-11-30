#!/usr/bin/env python3
"""
Standalone scatter plot: Predicted vs Actual WTD with 100k points.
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
print("GENERATING SCATTER PLOT (100k points)")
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

# Check full alpha/n range BEFORE any filtering
alpha_idx, precip_idx = feature_names.index('alpha'), feature_names.index('precip_total')
n_idx_check = feature_names.index('n_vg')
print(f"  BEFORE v2 filter: alpha range = {X[:, alpha_idx].min():.2f} - {X[:, alpha_idx].max():.2f}")
print(f"  BEFORE v2 filter: n range = {X[:, n_idx_check].min():.2f} - {X[:, n_idx_check].max():.2f}")

# SKIP v2 filter to retain Clay and Sand samples
# filter_mask = (X[:, alpha_idx] >= 3.5) & (X[:, precip_idx] < 1.0) & (zb_bin < 20)
# X, zb_bin, zb, site_id = X[~filter_mask], zb_bin[~filter_mask], zb[~filter_mask], site_id[~filter_mask]
print("  v2 filter DISABLED to retain all soil types")

unique_sites = np.unique(site_id)
np.random.seed(42)
np.random.shuffle(unique_sites)
test_sites = unique_sites[int(0.8 * len(unique_sites)):]
test_mask = np.isin(site_id, test_sites)
X_test, y_test, zb_test = X[test_mask], zb_bin[test_mask], zb[test_mask]

print(f"  Test samples: {len(X_test):,}")

# Subsample 30k
SAMPLE_SIZE = 30000
np.random.seed(42)
idx = np.random.choice(len(X_test), min(SAMPLE_SIZE, len(X_test)), replace=False)
X_sub, y_sub, zb_sub = X_test[idx], y_test[idx], zb_test[idx]

print(f"  Using {len(X_sub):,} samples for scatter plot")

print("  Making predictions...")
y_pred = model.predict(X_sub)
zb_pred = (y_pred + 1) * 0.1

rmse = np.sqrt(np.mean((zb_pred - zb_sub)**2))
mae = np.mean(np.abs(zb_pred - zb_sub))
r, _ = stats.pearsonr(zb_sub, zb_pred)
print(f"  Metrics: r={r:.3f}, RMSE={rmse:.3f}m, MAE={mae:.3f}m")

# Soil texture classes based on MONTZKA dataset distribution
# Montzka alpha range: 0.37-4.50, n range: 1.18-4.33
# Using percentile-based boundaries that span the actual data
SOIL_TEXTURES = {
    'Clay':       {'alpha': 0.5,  'n': 1.25},   # Low alpha, low n (fine texture)
    'Silty clay': {'alpha': 0.7,  'n': 1.35},
    'Clay loam':  {'alpha': 1.0,  'n': 1.40},
    'Silt loam':  {'alpha': 1.3,  'n': 1.45},
    'Silt':       {'alpha': 1.6,  'n': 1.50},
    'Loam':       {'alpha': 2.0,  'n': 1.55},
    'Sandy loam': {'alpha': 2.5,  'n': 1.65},
    'Loamy sand': {'alpha': 3.0,  'n': 1.90},
    'Sand':       {'alpha': 4.0,  'n': 3.00},   # High alpha, high n (coarse texture)
}

# Get alpha and n from features
alpha_sub = X_sub[:, alpha_idx]
n_idx = feature_names.index('n_vg')
n_sub = X_sub[:, n_idx]

# Classify by nearest neighbor to reference VG parameters
texture_names = list(SOIL_TEXTURES.keys())
ref_alpha = np.array([SOIL_TEXTURES[t]['alpha'] for t in texture_names])
ref_n = np.array([SOIL_TEXTURES[t]['n'] for t in texture_names])

# Normalize for distance calc (based on Montzka data range)
alpha_norm = alpha_sub / 5.0  # Montzka max ~4.5
n_norm = (n_sub - 1.0) / 3.5   # Montzka range ~1.2-4.3
ref_alpha_norm = ref_alpha / 5.0
ref_n_norm = (ref_n - 1.0) / 3.5

# Find nearest texture class for each sample
soil_type = np.zeros(len(alpha_sub), dtype=int)
for i in range(len(alpha_sub)):
    dist = np.sqrt((alpha_norm[i] - ref_alpha_norm)**2 + (n_norm[i] - ref_n_norm)**2)
    soil_type[i] = np.argmin(dist)

# Count each class and compute per-class metrics
print("  Soil texture distribution and metrics:")
print(f"  {'Texture':<20} {'Count':>8} {'r':>8} {'RMSE':>8} {'MAE':>8}")
print("  " + "-"*56)
for i, name in enumerate(texture_names):
    mask = soil_type == i
    count = np.sum(mask)
    if count > 10:  # Need enough samples for correlation
        r_class, _ = stats.pearsonr(zb_sub[mask], zb_pred[mask])
        rmse_class = np.sqrt(np.mean((zb_pred[mask] - zb_sub[mask])**2))
        mae_class = np.mean(np.abs(zb_pred[mask] - zb_sub[mask]))
        print(f"    {name:<18} {count:>8,} {r_class:>8.3f} {rmse_class:>8.2f} {mae_class:>8.2f}")
    elif count > 0:
        print(f"    {name:<18} {count:>8,}      (too few samples)")

# Also check actual alpha/n ranges per class
print("\n  Actual VG parameter ranges per class:")
print(f"  {'Texture':<20} {'alpha range':>18} {'n range':>18}")
print("  " + "-"*58)
for i, name in enumerate(texture_names):
    mask = soil_type == i
    if mask.sum() > 0:
        a_min, a_max = alpha_sub[mask].min(), alpha_sub[mask].max()
        n_min, n_max = n_sub[mask].min(), n_sub[mask].max()
        print(f"    {name:<18} {a_min:>6.2f} - {a_max:<6.2f}   {n_min:>6.2f} - {n_max:<6.2f}")

# 9 distinct saturated colors for soil texture classes (clay -> sand)
soil_colors = [
    '#8B0000',  # Clay - dark red
    '#CD5C5C',  # Silty clay - indian red
    '#FF8C00',  # Clay loam - dark orange
    '#FFD700',  # Silt loam - gold
    '#9ACD32',  # Silt - yellow green
    '#32CD32',  # Loam - lime green
    '#1E90FF',  # Sandy loam - dodger blue
    '#0000CD',  # Loamy sand - medium blue
    '#800080',  # Sand - purple
]

# Create scatter plot with 12 soil texture colors
print("\nGenerating scatter plot (12 USDA texture classes)...")
fig, ax = plt.subplots(figsize=(10, 8))

# Plot each soil type separately - plot MOST COMMON first so rare classes are on top
n_classes = len(texture_names)
class_counts = [(i, np.sum(soil_type == i)) for i in range(n_classes)]
class_counts_sorted = sorted(class_counts, key=lambda x: -x[1])  # Descending by count

for i, count in class_counts_sorted:
    if count > 0:
        mask = soil_type == i
        ax.scatter(zb_sub[mask], zb_pred[mask], alpha=0.4, s=18, c=[soil_colors[i]],
                   edgecolors='none', label=texture_names[i])

# 1:1 line
ax.plot([0, 10], [0, 10], 'k--', lw=1.5)

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable

# Only show classes that have data
present_classes = [i for i in range(n_classes) if np.sum(soil_type == i) > 0]
present_names = [texture_names[i] for i in present_classes]
present_colors = [soil_colors[i] for i in present_classes]

cmap = ListedColormap(present_colors)
bounds = np.arange(len(present_classes) + 1)
norm = BoundaryNorm(bounds, cmap.N)

sm = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, orientation='vertical', shrink=0.8, pad=0.02)
cbar.set_ticks(np.arange(len(present_classes)) + 0.5)
cbar.set_ticklabels(present_names)
cbar.ax.tick_params(labelsize=9)

ax.set_xlabel('True WTD (m)', fontsize=12)
ax.set_ylabel('Predicted WTD (m)', fontsize=12)
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.set_aspect('equal', adjustable='box')

textstr = f'r = {r:.3f}\nRMSE = {rmse:.2f} m\nMAE = {mae:.2f} m\nn = {len(zb_sub):,}'
props = dict(boxstyle='round', facecolor='white', alpha=0.8)
ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', bbox=props)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()

out_path = OUT_DIR / 'fig_scatter_100k.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"\nSaved: {out_path}")
print("Done!")
