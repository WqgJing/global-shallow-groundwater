#!/usr/bin/env python3
"""
Generate XGBoost paper figures:
1. Feature importance (XGBoost native + permutation importance)
2. Partial dependence plots for top features
3. Feature correlation heatmap
4. Residual plot by depth

Note: SHAP has compatibility issues with multi-class XGBoost (100 classes).
Using permutation importance and partial dependence as alternatives.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
import warnings
warnings.filterwarnings('ignore')

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

print("="*70)
print("GENERATING XGBOOST PAPER FIGURES")
print("="*70)

MODEL_PATH = Path('/path/to/project/forward_sensitivity_lib/output/xgboost_model_global_montzka_monthly_29feat/model.pkl')
DATA_DIR = Path('/path/to/project/forward_sensitivity_lib/output/training_data_global_montzka_monthly')
OUT_DIR = Path('output/xgboost_model_global_montzka/paper_figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Features to exclude (same as training)
EXCLUDE_FEATURES = ['skewness', 'autocorr_lag1']
EXCLUDE_YEARS = [2024]

print("\nLoading model...")
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

print(f"  Best iteration: {model.best_iteration}")

print("\nLoading test data...")
site_dirs = sorted([d for d in DATA_DIR.iterdir() if d.is_dir() and (d / 'training_data.npz').exists()])

X_list = []
zb_list = []
zb_bin_list = []
site_id_list = []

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

    if (i + 1) % 1000 == 0:
        print(f"  Loading: {i+1}/{len(site_dirs)} sites")

X = np.vstack(X_list)
zb = np.concatenate(zb_list)
zb_bin = np.concatenate(zb_bin_list)
site_id = np.concatenate(site_id_list)

feature_names_orig = list(np.load(site_dirs[0] / 'training_data.npz', allow_pickle=True)['feature_names'])
exclude_indices = [feature_names_orig.index(f) for f in EXCLUDE_FEATURES]
keep_indices = [i for i in range(len(feature_names_orig)) if i not in exclude_indices]
X = X[:, keep_indices]
feature_names = [feature_names_orig[i] for i in keep_indices]

print(f"  Total samples: {len(X):,}")
print(f"  Features: {len(feature_names)}")

valid_mask = ~np.isnan(X).any(axis=1) & ~np.isinf(X).any(axis=1)
X = X[valid_mask]
zb_bin = zb_bin[valid_mask]
zb = zb[valid_mask]
site_id = site_id[valid_mask]

# Apply v2 filter
alpha_idx = feature_names.index('alpha')
precip_idx = feature_names.index('precip_total')
alpha_mask = X[:, alpha_idx] >= 3.5
precip_mask = X[:, precip_idx] < 1.0
zb_shallow_mask = zb_bin < 20
filter_mask = alpha_mask & precip_mask & zb_shallow_mask
keep_mask = ~filter_mask
X = X[keep_mask]
zb_bin = zb_bin[keep_mask]
zb = zb[keep_mask]
site_id = site_id[keep_mask]

unique_sites = np.unique(site_id)
np.random.seed(42)
np.random.shuffle(unique_sites)
test_sites = unique_sites[int(0.8 * len(unique_sites)):]
test_mask = np.isin(site_id, test_sites)

X_test = X[test_mask]
y_test = zb_bin[test_mask]
zb_test = zb[test_mask]

print(f"  Test samples: {len(X_test):,}")

# PLOT 1: Permutation Feature Importance
print("\n" + "="*70)
print("PLOT 1: Permutation Feature Importance")
print("="*70)

# Subsample for permutation importance (computation intensive)
PERM_SAMPLES = 20000
np.random.seed(42)
perm_idx = np.random.choice(len(X_test), min(PERM_SAMPLES, len(X_test)), replace=False)
X_perm = X_test[perm_idx]
y_perm = y_test[perm_idx]

print(f"  Computing permutation importance on {len(X_perm):,} samples...")
print("  (This may take a few minutes...)")

result = permutation_importance(model, X_perm, y_perm, n_repeats=5, random_state=42, n_jobs=-1)
perm_importance = result.importances_mean
perm_std = result.importances_std

sorted_idx = np.argsort(perm_importance)[::-1]

# Create figure with two panels: XGBoost native importance + Permutation importance
fig, axes = plt.subplots(1, 2, figsize=(14, 8))

# Panel 1: XGBoost native feature importance (gain)
ax1 = axes[0]
xgb_importance = model.feature_importances_
sorted_idx_xgb = np.argsort(xgb_importance)[::-1][:20]

colors_xgb = []
category_colors = {
    'SM Distribution': '#2196F3',  # Blue
    'GLDAS Forcing': '#9C27B0',    # Purple
    'Soil VG Params': '#F44336',   # Red
    'SM Aridity': '#FF9800',       # Orange
    'SM Temporal': '#4CAF50'       # Green
}
feature_categories = {
    'Q05': 'SM Distribution', 'Q10': 'SM Distribution', 'Q25': 'SM Distribution',
    'Q75': 'SM Distribution', 'mean': 'SM Distribution', 'std': 'SM Distribution',
    'range': 'SM Distribution', 'CV': 'SM Distribution',
    'n_wetting': 'SM Temporal', 'drydown_slope': 'SM Temporal',
    'raw_mean_theta': 'SM Aridity', 'dryness_ratio': 'SM Aridity',
    'precip_total': 'GLDAS Forcing', 'precip_days': 'GLDAS Forcing',
    'precip_mean': 'GLDAS Forcing', 'et_mean': 'GLDAS Forcing',
    'max_dry_spell': 'GLDAS Forcing', 'mean_dry_spell': 'GLDAS Forcing',
    'net_flux': 'GLDAS Forcing', 'qsurf_std': 'GLDAS Forcing',
    'tp_mean': 'GLDAS Forcing', 'tp_std': 'GLDAS Forcing',
    'tp_max': 'GLDAS Forcing', 'aridity_index': 'GLDAS Forcing',
    'theta_s': 'Soil VG Params', 'theta_r': 'Soil VG Params',
    'alpha': 'Soil VG Params', 'n_vg': 'Soil VG Params', 'Ks': 'Soil VG Params'
}

for idx in sorted_idx_xgb:
    feat = feature_names[idx]
    cat = feature_categories.get(feat, 'Other')
    colors_xgb.append(category_colors.get(cat, 'gray'))

y_pos = np.arange(len(sorted_idx_xgb))
ax1.barh(y_pos, xgb_importance[sorted_idx_xgb], color=colors_xgb, edgecolor='white', linewidth=0.5)
ax1.set_yticks(y_pos)
ax1.set_yticklabels([feature_names[i] for i in sorted_idx_xgb], fontsize=9)
ax1.invert_yaxis()
ax1.set_xlabel('Feature Importance (Gain)', fontsize=11)
ax1.set_title('(a) XGBoost Native Importance', fontsize=12, fontweight='bold')
ax1.grid(True, axis='x', alpha=0.3)

# Panel 2: Permutation importance
ax2 = axes[1]
sorted_idx_perm = np.argsort(perm_importance)[::-1][:20]

colors_perm = []
for idx in sorted_idx_perm:
    feat = feature_names[idx]
    cat = feature_categories.get(feat, 'Other')
    colors_perm.append(category_colors.get(cat, 'gray'))

y_pos = np.arange(len(sorted_idx_perm))
ax2.barh(y_pos, perm_importance[sorted_idx_perm], xerr=perm_std[sorted_idx_perm],
         color=colors_perm, edgecolor='white', linewidth=0.5, capsize=3)
ax2.set_yticks(y_pos)
ax2.set_yticklabels([feature_names[i] for i in sorted_idx_perm], fontsize=9)
ax2.invert_yaxis()
ax2.set_xlabel('Permutation Importance (Accuracy Drop)', fontsize=11)
ax2.set_title('(b) Permutation Importance', fontsize=12, fontweight='bold')
ax2.grid(True, axis='x', alpha=0.3)

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=c, label=cat) for cat, c in category_colors.items()]
fig.legend(handles=legend_elements, loc='lower center', ncol=5, fontsize=9,
           bbox_to_anchor=(0.5, -0.02))

plt.tight_layout()
plt.subplots_adjust(bottom=0.1)
out_path = OUT_DIR / 'fig_feature_importance_combined.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {out_path}")

# PLOT 2: Partial Dependence Plots for Top 3 Features
print("\n" + "="*70)
print("PLOT 2: Partial Dependence Plots (Top 3 Features)")
print("="*70)

# Get top 3 features by XGBoost importance
top3_idx = np.argsort(model.feature_importances_)[::-1][:3]
top3_features = [feature_names[i] for i in top3_idx]
print(f"  Top 3 features: {top3_features}")

PDP_SAMPLES = 5000
np.random.seed(42)
pdp_idx = np.random.choice(len(X_test), min(PDP_SAMPLES, len(X_test)), replace=False)
X_pdp = X_test[pdp_idx]

X_pdp_df = pd.DataFrame(X_pdp, columns=feature_names)

print("  Computing partial dependence...")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for i, (feat_idx, feat_name) in enumerate(zip(top3_idx, top3_features)):
    ax = axes[i]

    # Manual PDP computation (faster than sklearn for classification)
    feat_values = np.linspace(
        np.percentile(X_pdp[:, feat_idx], 5),
        np.percentile(X_pdp[:, feat_idx], 95),
        50
    )

    # For each feature value, predict mean WTD
    pdp_values = []
    for val in feat_values:
        X_temp = X_pdp.copy()
        X_temp[:, feat_idx] = val
        y_pred = model.predict(X_temp)
        zb_pred = (y_pred + 1) * 0.1  # Convert to depth
        pdp_values.append(np.mean(zb_pred))

    ax.plot(feat_values, pdp_values, 'b-', linewidth=2)
    ax.fill_between(feat_values, pdp_values, alpha=0.2, color='blue')

    ax.scatter(X_pdp[:, feat_idx], np.full(len(X_pdp), min(pdp_values) - 0.1),
               alpha=0.02, s=1, c='gray', marker='|')

    ax.set_xlabel(feat_name, fontsize=11)
    ax.set_ylabel('Mean Predicted WTD (m)', fontsize=11)
    ax.set_title(f'({chr(97+i)}) {feat_name}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
out_path = OUT_DIR / 'fig_partial_dependence.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {out_path}")

# PLOT 3: Feature Correlation Heatmap
print("\n" + "="*70)
print("PLOT 3: Feature Correlation Heatmap")
print("="*70)

# Use a larger sample for correlation
CORR_SAMPLES = 50000
np.random.seed(42)
corr_idx = np.random.choice(len(X_test), min(CORR_SAMPLES, len(X_test)), replace=False)
X_corr_df = pd.DataFrame(X_test[corr_idx], columns=feature_names)

corr_matrix = X_corr_df.corr()

fig, ax = plt.subplots(figsize=(14, 12))
im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Pearson Correlation', fontsize=11)

ax.set_xticks(np.arange(len(feature_names)))
ax.set_yticks(np.arange(len(feature_names)))
ax.set_xticklabels(feature_names, rotation=45, ha='right', fontsize=9)
ax.set_yticklabels(feature_names, fontsize=9)

# Add correlation values in cells (only for strong correlations)
for i in range(len(feature_names)):
    for j in range(len(feature_names)):
        val = corr_matrix.iloc[i, j]
        if abs(val) > 0.5 and i != j:
            color = 'white' if abs(val) > 0.7 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                   fontsize=7, color=color)

ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
out_path = OUT_DIR / 'fig_correlation_heatmap.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {out_path}")

# PLOT 4: Residual Plot by Depth
print("\n" + "="*70)
print("PLOT 4: Residual Plot")
print("="*70)

RESID_SAMPLES = 200000
np.random.seed(42)
resid_idx = np.random.choice(len(X_test), min(RESID_SAMPLES, len(X_test)), replace=False)
X_resid = X_test[resid_idx]
y_resid = y_test[resid_idx]
zb_resid = zb_test[resid_idx]

print(f"  Predicting on {len(X_resid):,} samples...")
y_pred_resid = model.predict(X_resid)
zb_pred_resid = (y_pred_resid + 1) * 0.1

residuals = zb_pred_resid - zb_resid

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Panel 1: Residual vs True WTD
ax1 = axes[0]
scatter = ax1.scatter(zb_resid, residuals, c=zb_resid, cmap='viridis',
                      s=1, alpha=0.3, rasterized=True)
ax1.axhline(0, color='red', linestyle='--', linewidth=1.5, label='Zero residual')
ax1.set_xlabel('True WTD (m)', fontsize=11)
ax1.set_ylabel('Residual (Predicted - True) (m)', fontsize=11)
ax1.set_title('(a) Residual vs True WTD', fontsize=12, fontweight='bold')
ax1.set_xlim(0, 10)
ax1.set_ylim(-8, 8)
ax1.grid(True, alpha=0.3)

# Add bias line (rolling mean)
bins = np.arange(0, 10.5, 0.5)
bin_centers = (bins[:-1] + bins[1:]) / 2
bin_means = []
bin_stds = []
for i in range(len(bins)-1):
    mask = (zb_resid >= bins[i]) & (zb_resid < bins[i+1])
    if mask.sum() > 100:
        bin_means.append(np.mean(residuals[mask]))
        bin_stds.append(np.std(residuals[mask]))
    else:
        bin_means.append(np.nan)
        bin_stds.append(np.nan)

ax1.plot(bin_centers, bin_means, 'k-', linewidth=2, label='Mean bias')
ax1.fill_between(bin_centers,
                  np.array(bin_means) - np.array(bin_stds),
                  np.array(bin_means) + np.array(bin_stds),
                  alpha=0.2, color='gray', label='±1 std')
ax1.legend(loc='upper right', fontsize=9)

# Panel 2: Residual histogram
ax2 = axes[1]
ax2.hist(residuals, bins=100, color='steelblue', edgecolor='white', linewidth=0.3, density=True)
ax2.axvline(0, color='red', linestyle='--', linewidth=1.5)
ax2.axvline(np.mean(residuals), color='orange', linestyle='-', linewidth=1.5,
            label=f'Mean: {np.mean(residuals):.2f}m')
ax2.set_xlabel('Residual (m)', fontsize=11)
ax2.set_ylabel('Density', fontsize=11)
ax2.set_title('(b) Residual Distribution', fontsize=12, fontweight='bold')
ax2.set_xlim(-8, 8)
ax2.legend(loc='upper right', fontsize=9)
ax2.grid(True, alpha=0.3, axis='y')

mae = np.mean(np.abs(residuals))
rmse = np.sqrt(np.mean(residuals**2))
stats_text = f'MAE: {mae:.2f}m\nRMSE: {rmse:.2f}m'
ax2.text(0.95, 0.85, stats_text, transform=ax2.transAxes, fontsize=10,
         verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
out_path = OUT_DIR / 'fig_residual_plot.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {out_path}")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"\nGenerated figures in {OUT_DIR}:")
for f in sorted(OUT_DIR.glob('*.png')):
    print(f"  - {f.name}")

print("\nDone!")
