#!/usr/bin/env python3
"""
VG parameter space performance analysis:
1. 3D heatmap: (alpha, n) sliced by Ks bins
2. Single metric: combine parameters into capillary length scale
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
print("VG PARAMETER SPACE PERFORMANCE - 3D + COMBINED METRIC")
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
ks_idx = feature_names.index('Ks')
theta_s_idx = feature_names.index('theta_s')
theta_r_idx = feature_names.index('theta_r')

print(f"  Total samples: {len(X):,}")
print(f"  Alpha range: {X[:, alpha_idx].min():.2f} - {X[:, alpha_idx].max():.2f}")
print(f"  n range: {X[:, n_idx].min():.2f} - {X[:, n_idx].max():.2f}")
print(f"  Ks range: {X[:, ks_idx].min():.2e} - {X[:, ks_idx].max():.2e}")
print(f"  theta_s range: {X[:, theta_s_idx].min():.2f} - {X[:, theta_s_idx].max():.2f}")
print(f"  theta_r range: {X[:, theta_r_idx].min():.2f} - {X[:, theta_r_idx].max():.2f}")

unique_sites = np.unique(site_id)
np.random.seed(42)
np.random.shuffle(unique_sites)
test_sites = unique_sites[int(0.8 * len(unique_sites)):]
test_mask = np.isin(site_id, test_sites)
X_test, y_test, zb_test = X[test_mask], zb_bin[test_mask], zb[test_mask]

print(f"  Test samples: {len(X_test):,}")

SAMPLE_SIZE = 100000
if len(X_test) > SAMPLE_SIZE:
    np.random.seed(42)
    idx = np.random.choice(len(X_test), SAMPLE_SIZE, replace=False)
    X_test, y_test, zb_test = X_test[idx], y_test[idx], zb_test[idx]
    print(f"  Subsampled to: {len(X_test):,}")

print("  Making predictions...")
y_pred = model.predict(X_test)
zb_pred = (y_pred + 1) * 0.1

# Get VG parameters for test samples
alpha_test = X_test[:, alpha_idx]
n_test = X_test[:, n_idx]
ks_test = X_test[:, ks_idx]
theta_s_test = X_test[:, theta_s_idx]
theta_r_test = X_test[:, theta_r_idx]

abs_error = np.abs(zb_pred - zb_test)

print(f"\n  Overall metrics: r={stats.pearsonr(zb_test, zb_pred)[0]:.3f}, RMSE={np.sqrt(np.mean((zb_pred-zb_test)**2)):.2f}m")

# APPROACH 1: 3D Heatmap - (alpha, n) sliced by Ks
print("\n" + "="*50)
print("APPROACH 1: 3D Heatmap (alpha, n) by Ks bins")
print("="*50)

# Define Ks bins (log scale)
ks_log = np.log10(ks_test)
KS_BINS = np.array([1e-7, 5e-7, 1e-6, 5e-6, 1e-5, 5e-5])  # 5 bins
ks_bin_labels = ['1e-7 to 5e-7', '5e-7 to 1e-6', '1e-6 to 5e-6', '5e-6 to 1e-5', '1e-5 to 5e-5']

# Define alpha and n bins (coarser for better coverage)
ALPHA_BINS = np.linspace(0.3, 4.5, 12)  # 11 bins
N_BINS = np.linspace(1.1, 4.0, 10)       # 9 bins

fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for k in range(len(KS_BINS) - 1):
    ks_mask = (ks_test >= KS_BINS[k]) & (ks_test < KS_BINS[k+1])

    if ks_mask.sum() < 100:
        axes[k].text(0.5, 0.5, f'n={ks_mask.sum()}\n(too few)',
                     ha='center', va='center', transform=axes[k].transAxes)
        axes[k].set_title(f'Ks: {ks_bin_labels[k]}', fontsize=10)
        continue

    alpha_k = alpha_test[ks_mask]
    n_k = n_test[ks_mask]
    zb_true_k = zb_test[ks_mask]
    zb_pred_k = zb_pred[ks_mask]

    alpha_bin_idx = np.digitize(alpha_k, ALPHA_BINS) - 1
    n_bin_idx = np.digitize(n_k, N_BINS) - 1
    alpha_bin_idx = np.clip(alpha_bin_idx, 0, len(ALPHA_BINS) - 2)
    n_bin_idx = np.clip(n_bin_idx, 0, len(N_BINS) - 2)

    r_grid = np.full((len(N_BINS)-1, len(ALPHA_BINS)-1), np.nan)

    for i in range(len(ALPHA_BINS) - 1):
        for j in range(len(N_BINS) - 1):
            mask = (alpha_bin_idx == i) & (n_bin_idx == j)
            if mask.sum() >= 20:
                zb_t = zb_true_k[mask]
                zb_p = zb_pred_k[mask]
                if np.std(zb_t) > 0 and np.std(zb_p) > 0:
                    r_grid[j, i], _ = stats.pearsonr(zb_t, zb_p)

    im = axes[k].imshow(r_grid, origin='lower', aspect='auto', cmap='RdYlGn', vmin=0, vmax=1,
                        extent=[ALPHA_BINS[0], ALPHA_BINS[-1], N_BINS[0], N_BINS[-1]])
    axes[k].set_xlabel(r'$\alpha$ (1/m)', fontsize=10)
    if k == 0:
        axes[k].set_ylabel('n (-)', fontsize=10)
    axes[k].set_title(f'Ks: {ks_bin_labels[k]}\n(n={ks_mask.sum():,})', fontsize=9)

cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label('Correlation (r)', fontsize=10)

plt.suptitle('Model Performance (r) across VG Parameter Space - Sliced by Ks', fontsize=12, fontweight='bold')
plt.tight_layout(rect=[0, 0, 0.91, 0.95])

out_path1 = OUT_DIR / 'fig_vg_performance_by_Ks.png'
plt.savefig(out_path1, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {out_path1}")

# APPROACH 4: Combined metric - Capillary Length Scale
print("\n" + "="*50)
print("APPROACH 4: Combined Metric Analysis")
print("="*50)

# Define multiple combined metrics
# 1. Capillary length: Lc = 1/alpha (meters) - height of capillary rise
# 2. Effective porosity: theta_s - theta_r
# 3. Capillary number: combines Ks and alpha
# 4. Soil hydraulic index: sqrt(Ks) * (1/alpha) * (n-1)

Lc = 1.0 / alpha_test  # Capillary length (m)
eff_porosity = theta_s_test - theta_r_test
capillary_number = np.sqrt(ks_test) / alpha_test  # m^1.5/s^0.5
soil_index = np.sqrt(ks_test) * (1.0/alpha_test) * (n_test - 1)  # Combined

print(f"  Capillary length (1/α): {Lc.min():.2f} - {Lc.max():.2f} m")
print(f"  Effective porosity: {eff_porosity.min():.2f} - {eff_porosity.max():.2f}")
print(f"  Soil hydraulic index: {soil_index.min():.2e} - {soil_index.max():.2e}")

# Create figure with 4 panels
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

metrics = [
    (Lc, 'Capillary Length (1/α) [m]', 'linear'),
    (eff_porosity, 'Effective Porosity (θs - θr)', 'linear'),
    (ks_test, 'Saturated Hydraulic Conductivity Ks [m/s]', 'log'),
    (soil_index, 'Soil Hydraulic Index √Ks·(1/α)·(n-1)', 'log'),
]

for ax, (metric, label, scale) in zip(axes.flat, metrics):
    if scale == 'log':
        metric_log = np.log10(metric + 1e-10)
        bins = np.linspace(np.percentile(metric_log, 1), np.percentile(metric_log, 99), 21)
        bin_idx = np.digitize(metric_log, bins) - 1
    else:
        bins = np.linspace(np.percentile(metric, 1), np.percentile(metric, 99), 21)
        bin_idx = np.digitize(metric, bins) - 1

    bin_idx = np.clip(bin_idx, 0, len(bins) - 2)

    bin_centers = []
    r_values = []
    rmse_values = []
    counts = []

    for i in range(len(bins) - 1):
        mask = bin_idx == i
        if mask.sum() >= 50:
            zb_t = zb_test[mask]
            zb_p = zb_pred[mask]

            if scale == 'log':
                bin_centers.append(10**((bins[i] + bins[i+1])/2))
            else:
                bin_centers.append((bins[i] + bins[i+1])/2)

            if np.std(zb_t) > 0 and np.std(zb_p) > 0:
                r, _ = stats.pearsonr(zb_t, zb_p)
                r_values.append(r)
            else:
                r_values.append(np.nan)

            rmse_values.append(np.sqrt(np.mean((zb_p - zb_t)**2)))
            counts.append(mask.sum())

    bin_centers = np.array(bin_centers)
    r_values = np.array(r_values)
    rmse_values = np.array(rmse_values)
    counts = np.array(counts)

    ax2 = ax.twinx()

    l1 = ax.scatter(bin_centers, r_values, c='green', s=60, label='r', zorder=3)
    ax.plot(bin_centers, r_values, 'g-', alpha=0.5)

    l2 = ax2.scatter(bin_centers, rmse_values, c='red', s=60, marker='s', label='RMSE', zorder=3)
    ax2.plot(bin_centers, rmse_values, 'r-', alpha=0.5)

    ax.set_xlabel(label, fontsize=10)
    ax.set_ylabel('Correlation (r)', color='green', fontsize=10)
    ax2.set_ylabel('RMSE (m)', color='red', fontsize=10)

    ax.set_ylim(0, 1)
    ax2.set_ylim(0, 5)

    ax.tick_params(axis='y', labelcolor='green')
    ax2.tick_params(axis='y', labelcolor='red')

    if scale == 'log':
        ax.set_xscale('log')

    ax.axhline(0.5, color='green', linestyle='--', alpha=0.3)
    ax2.axhline(2.0, color='red', linestyle='--', alpha=0.3)

    ax.legend([l1, l2], ['r', 'RMSE'], loc='upper right', fontsize=8)

plt.suptitle('Model Performance vs Combined Soil Metrics', fontsize=12, fontweight='bold')
plt.tight_layout()

out_path2 = OUT_DIR / 'fig_vg_combined_metrics.png'
plt.savefig(out_path2, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {out_path2}")

# BONUS: 2D heatmap with Capillary Length + Effective Porosity
print("\n" + "="*50)
print("BONUS: Heatmap of Lc vs Effective Porosity")
print("="*50)

fig, ax = plt.subplots(figsize=(10, 8))

LC_BINS = np.linspace(0.2, 2.5, 15)
EP_BINS = np.linspace(0.3, 0.6, 15)

lc_bin_idx = np.digitize(Lc, LC_BINS) - 1
ep_bin_idx = np.digitize(eff_porosity, EP_BINS) - 1
lc_bin_idx = np.clip(lc_bin_idx, 0, len(LC_BINS) - 2)
ep_bin_idx = np.clip(ep_bin_idx, 0, len(EP_BINS) - 2)

r_grid = np.full((len(EP_BINS)-1, len(LC_BINS)-1), np.nan)

for i in range(len(LC_BINS) - 1):
    for j in range(len(EP_BINS) - 1):
        mask = (lc_bin_idx == i) & (ep_bin_idx == j)
        if mask.sum() >= 20:
            zb_t = zb_test[mask]
            zb_p = zb_pred[mask]
            if np.std(zb_t) > 0 and np.std(zb_p) > 0:
                r_grid[j, i], _ = stats.pearsonr(zb_t, zb_p)

im = ax.imshow(r_grid, origin='lower', aspect='auto', cmap='RdYlGn', vmin=0, vmax=1,
               extent=[LC_BINS[0], LC_BINS[-1], EP_BINS[0], EP_BINS[-1]],
               interpolation='bilinear')

ax.set_xlabel('Capillary Length 1/α (m)', fontsize=12)
ax.set_ylabel('Effective Porosity (θs - θr)', fontsize=12)
ax.set_title('Model Performance (r) vs Physical Soil Properties', fontsize=12, fontweight='bold')

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Correlation (r)', fontsize=11)

lc_centers = (LC_BINS[:-1] + LC_BINS[1:]) / 2
ep_centers = (EP_BINS[:-1] + EP_BINS[1:]) / 2
lc_mesh, ep_mesh = np.meshgrid(lc_centers, ep_centers)
cs = ax.contour(lc_mesh, ep_mesh, r_grid, levels=[0.3, 0.5, 0.7], colors='black', linewidths=1)
ax.clabel(cs, inline=True, fontsize=9, fmt='%.1f')

textstr = 'Higher Lc (fine soil) → Better prediction\nHigher porosity → Better prediction'
props = dict(boxstyle='round', facecolor='white', alpha=0.8)
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', bbox=props)

plt.tight_layout()

out_path3 = OUT_DIR / 'fig_vg_Lc_porosity.png'
plt.savefig(out_path3, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {out_path3}")

print("\nDone!")
