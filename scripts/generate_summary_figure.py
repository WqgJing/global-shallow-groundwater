#!/usr/bin/env python3
"""
Generate paper-quality XGBoost summary figure.
3-panel layout: Feature Importance, Predicted vs Actual, Performance by Depth
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from sklearn.metrics import accuracy_score
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.size'] = 10

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

print("="*70)
print("GENERATING PAPER-QUALITY XGBOOST SUMMARY FIGURE")
print("="*70)

MODEL_PATH = Path('/path/to/project/forward_sensitivity_lib/output/xgboost_model_global_montzka_monthly_29feat/model.pkl')
DATA_DIR = Path('/path/to/project/forward_sensitivity_lib/output/training_data_global_montzka_monthly')
OUT_DIR = Path('output/xgboost_model_global_montzka/paper_figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Feature name mapping (matching paper Table)
# SM distribution: Percentiles, mean, std, range, CV of Se
# Temporal dynamics: wetting events*, drydown slope
# Aridity: Mean raw θ, dryness ratio, aridity index (ET/P)
# GLDAS forcing: P (total*, days*, intensity), ET mean, dry spell, net flux*, runoff std, T
# Soil hydraulic: θs, θr, α, n, Ks
FEATURE_NAMES_READABLE = {
    # SM distribution (θ)
    'Q05': 'θ (5th pctl)',
    'Q10': 'θ (10th pctl)',
    'Q25': 'θ (25th pctl)',
    'Q75': 'θ (75th pctl)',
    'mean': 'θ (mean)',
    'std': 'θ (std)',
    'range': 'θ (range)',
    'CV': 'θ (CV)',
    'n_wetting': 'Wetting events',
    'drydown_slope': 'Drydown slope',
    'raw_mean_theta': 'Mean raw θ',
    'dryness_ratio': 'Dryness ratio',
    'aridity_index': 'Aridity index (ET/P)',
    'precip_total': 'P total',
    'precip_days': 'P days',
    'precip_mean': 'P intensity',
    'et_mean': 'ET mean',
    'max_dry_spell': 'Dry spell (max)',
    'mean_dry_spell': 'Dry spell (mean)',
    'net_flux': 'Net flux',
    'qsurf_std': 'Runoff std',
    'tp_mean': 'T mean',
    'tp_std': 'T std',
    'tp_max': 'T max',
    'theta_s': 'θs',
    'theta_r': 'θr',
    'alpha': 'α',
    'n_vg': 'n',
    'Ks': 'Ks'
}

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

# Apply v2 filter
alpha_idx, precip_idx = feature_names.index('alpha'), feature_names.index('precip_total')
filter_mask = (X[:, alpha_idx] >= 3.5) & (X[:, precip_idx] < 1.0) & (zb_bin < 20)
X, zb_bin, zb, site_id = X[~filter_mask], zb_bin[~filter_mask], zb[~filter_mask], site_id[~filter_mask]

unique_sites = np.unique(site_id)
np.random.seed(42)
np.random.shuffle(unique_sites)
test_sites = unique_sites[int(0.8 * len(unique_sites)):]
test_mask = np.isin(site_id, test_sites)
X_test, y_test, zb_test = X[test_mask], zb_bin[test_mask], zb[test_mask]

print(f"  Test samples: {len(X_test):,}")

# Subsample for predictions (match xgboost_results: 100k samples)
SAMPLE_SIZE = 100000
np.random.seed(42)
idx = np.random.choice(len(X_test), min(SAMPLE_SIZE, len(X_test)), replace=False)
X_sub, y_sub, zb_sub = X_test[idx], y_test[idx], zb_test[idx]

print("  Making predictions...")
y_pred = model.predict(X_sub)
zb_pred = (y_pred + 1) * 0.1

# Create Paper-Quality Summary Figure (1x3 layout)
print("\nGenerating paper-quality summary figure...")

fig = plt.figure(figsize=(14, 4.5))
gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35, width_ratios=[1, 1, 1])

# (a) Feature Importance (Top 15)
ax1 = fig.add_subplot(gs[0, 0])

xgb_importance = model.feature_importances_
sorted_idx = np.argsort(xgb_importance)[::-1][:15]

readable_names = [FEATURE_NAMES_READABLE.get(feature_names[i], feature_names[i]) for i in sorted_idx]

y_pos = np.arange(len(sorted_idx))
bars = ax1.barh(y_pos, xgb_importance[sorted_idx], color='steelblue', edgecolor='none', height=0.7)

ax1.set_yticks(y_pos)
ax1.set_yticklabels(readable_names, fontsize=9)
ax1.invert_yaxis()
ax1.set_xlabel('Feature Importance (Gain)', fontsize=10)
ax1.set_title('(a)', fontsize=11, fontweight='bold', loc='left')
ax1.set_xlim(0, max(xgb_importance[sorted_idx]) * 1.1)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# (b) Predicted vs Actual Scatter
ax2 = fig.add_subplot(gs[0, 1])

# Subsample for scatter (match xgboost_results style exactly - no seed reset)
scatter_idx = np.random.choice(len(zb_sub), min(5000, len(zb_sub)), replace=False)

ax2.scatter(zb_sub[scatter_idx], zb_pred[scatter_idx], alpha=0.3, s=5)
ax2.plot([0, 10], [0, 10], 'r--', lw=1)

ax2.set_xlabel('True WTD (m)', fontsize=10)
ax2.set_ylabel('Predicted WTD (m)', fontsize=10)
ax2.set_title('(b)', fontsize=11, fontweight='bold', loc='left')
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 10)
ax2.set_aspect('equal', adjustable='box')

# Calculate metrics (for reporting, not displayed on figure)
rmse = np.sqrt(np.mean((zb_pred - zb_sub)**2))
mae = np.mean(np.abs(zb_pred - zb_sub))
r, _ = stats.pearsonr(zb_sub, zb_pred)
print(f"  Panel (b) metrics: r={r:.2f}, RMSE={rmse:.2f}m, MAE={mae:.2f}m")

# (c) MAE by Depth
ax3 = fig.add_subplot(gs[0, 2])

DEPTH_BINS = [
    (0, 1.0, '0–1'),
    (1.0, 2.0, '1–2'),
    (2.0, 4.0, '2–4'),
    (4.0, 6.0, '4–6'),
    (6.0, 10.0, '6–10')
]

# Calculate MAE for each depth band
mae_vals, labels = [], []
for d_min, d_max, label in DEPTH_BINS:
    mask = (zb_sub >= d_min) & (zb_sub < d_max)
    if mask.sum() > 0:
        mae_vals.append(np.mean(np.abs(zb_pred[mask] - zb_sub[mask])))
        labels.append(label)

x = np.arange(len(labels))

bars = ax3.bar(x, mae_vals, color='steelblue', edgecolor='none', width=0.6)

ax3.set_xlabel('Water Table Depth (m)', fontsize=10)
ax3.set_ylabel('MAE (m)', fontsize=10)
ax3.set_title('(c)', fontsize=11, fontweight='bold', loc='left')
ax3.set_xticks(x)
ax3.set_xticklabels(labels, fontsize=9)
ax3.set_ylim(0, max(mae_vals) * 1.15)

ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

plt.tight_layout()

out_path = OUT_DIR / 'fig_xgboost_summary.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig(OUT_DIR / 'fig_xgboost_summary.pdf', bbox_inches='tight', facecolor='white')
plt.close()
print(f"\nSaved: {out_path}")
print(f"Saved: {OUT_DIR / 'fig_xgboost_summary.pdf'}")

print("\nDone!")
