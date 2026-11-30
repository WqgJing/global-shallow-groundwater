#!/usr/bin/env python3
"""
Generate XGBoost training plots for paper:
1. Learning curve (train/val log loss vs iterations)
2. Performance by depth (shallow vs deep accuracy/RMSE)
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

print("="*70)
print("GENERATING XGBOOST TRAINING PLOTS FOR PAPER")
print("="*70)

MODEL_PATH = Path('/path/to/project/forward_sensitivity_lib/output/xgboost_model_global_montzka_monthly_29feat/model.pkl')
DATA_DIR = Path('/path/to/project/forward_sensitivity_lib/output/training_data_global_montzka_monthly')
OUT_DIR = Path('output/xgboost_model_global_montzka/figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nLoading model...")
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

print(f"  Best iteration: {model.best_iteration}")
print(f"  Best score: {model.best_score:.4f}")

# PLOT 1: Learning Curve
print("\n" + "="*70)
print("PLOT 1: Learning Curve")
print("="*70)

evals_result = model.evals_result_
train_loss = evals_result['validation_0']['mlogloss']
val_loss = evals_result['validation_1']['mlogloss']
iterations = np.arange(1, len(train_loss) + 1)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(iterations, train_loss, label='Training', linewidth=1.5, color='#2196F3')
ax.plot(iterations, val_loss, label='Validation', linewidth=1.5, color='#FF5722')
ax.axvline(model.best_iteration, color='gray', linestyle='--', alpha=0.7,
           label=f'Best iteration ({model.best_iteration})')

ax.set_xlabel('Boosting Iterations', fontsize=12)
ax.set_ylabel('Multi-class Log Loss', fontsize=12)
ax.set_title('XGBoost Learning Curve', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, len(train_loss))

# Add text annotation for best score
ax.annotate(f'Best val loss: {model.best_score:.3f}',
            xy=(model.best_iteration, model.best_score),
            xytext=(model.best_iteration + 20, model.best_score + 0.1),
            fontsize=9, ha='left',
            arrowprops=dict(arrowstyle='->', color='gray', alpha=0.7))

plt.tight_layout()
out_path = OUT_DIR / 'fig_learning_curve.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {out_path}")

# PLOT 2: Performance by Depth
print("\n" + "="*70)
print("PLOT 2: Performance by Depth (Shallow vs Deep)")
print("="*70)

# Features to exclude (same as training)
EXCLUDE_FEATURES = ['skewness', 'autocorr_lag1']
EXCLUDE_YEARS = [2024]

print("\nLoading test data...")
site_dirs = sorted([d for d in DATA_DIR.iterdir() if d.is_dir() and (d / 'training_data.npz').exists()])
print(f"  Found {len(site_dirs)} sites")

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

# Apply v2 filter (same as training)
ALPHA_THRESH = 3.5
PRECIP_THRESH = 1.0
ZB_THRESH = 20

alpha_idx = feature_names.index('alpha')
precip_idx = feature_names.index('precip_total')

alpha_mask = X[:, alpha_idx] >= ALPHA_THRESH
precip_mask = X[:, precip_idx] < PRECIP_THRESH
zb_shallow_mask = zb_bin < ZB_THRESH

filter_mask = alpha_mask & precip_mask & zb_shallow_mask
keep_mask = ~filter_mask
X = X[keep_mask]
zb_bin = zb_bin[keep_mask]
zb = zb[keep_mask]
site_id = site_id[keep_mask]

print(f"  After filter: {len(X):,} samples")

# Train/test split by SITE (same as training)
unique_sites = np.unique(site_id)
np.random.seed(42)
np.random.shuffle(unique_sites)

test_sites = unique_sites[int(0.8 * len(unique_sites)):]
test_mask = np.isin(site_id, test_sites)

X_test = X[test_mask]
y_test = zb_bin[test_mask]
zb_test = zb[test_mask]

print(f"  Test samples: {len(X_test):,}")

# Subsample for faster prediction (stratified by depth bin)
MAX_SAMPLES = 500000
if len(X_test) > MAX_SAMPLES:
    print(f"\nSubsampling {MAX_SAMPLES:,} from {len(X_test):,} for faster prediction...")
    np.random.seed(42)

    indices = []
    unique_bins = np.unique(y_test)
    samples_per_bin = MAX_SAMPLES // len(unique_bins)

    for b in unique_bins:
        bin_indices = np.where(y_test == b)[0]
        n_take = min(samples_per_bin, len(bin_indices))
        if n_take > 0:
            chosen = np.random.choice(bin_indices, n_take, replace=False)
            indices.extend(chosen)

    indices = np.array(indices)
    np.random.shuffle(indices)

    X_test = X_test[indices]
    y_test = y_test[indices]
    zb_test = zb_test[indices]

    print(f"  Subsampled to {len(X_test):,} samples")

print("\nMaking predictions...")
y_pred = model.predict(X_test)
zb_pred = (y_pred + 1) * 0.1  # Convert bin to depth (bins are 0-99, depths are 0.1-10.0m)

DEPTH_BINS = [
    (0, 1.0, 'Very Shallow (0-1m)'),
    (1.0, 2.0, 'Shallow (1-2m)'),
    (2.0, 4.0, 'Moderate (2-4m)'),
    (4.0, 6.0, 'Deep (4-6m)'),
    (6.0, 10.0, 'Very Deep (6-10m)')
]

print("\nCalculating metrics by depth bin...")
results = []
for d_min, d_max, label in DEPTH_BINS:
    mask = (zb_test >= d_min) & (zb_test < d_max)
    n = mask.sum()

    if n == 0:
        continue

    y_true_bin = y_test[mask]
    y_pred_bin = y_pred[mask]
    zb_true = zb_test[mask]
    zb_pred_bin = zb_pred[mask]

    acc = accuracy_score(y_true_bin, y_pred_bin) * 100

    # Within ±1 bin accuracy
    acc_1bin = np.mean(np.abs(y_true_bin - y_pred_bin) <= 1) * 100

    # Within ±2 bins accuracy (±0.2m)
    acc_2bin = np.mean(np.abs(y_true_bin - y_pred_bin) <= 2) * 100

    # Within ±5 bins accuracy (±0.5m)
    acc_5bin = np.mean(np.abs(y_true_bin - y_pred_bin) <= 5) * 100

    # RMSE and MAE (in meters)
    rmse = np.sqrt(mean_squared_error(zb_true, zb_pred_bin))
    mae = mean_absolute_error(zb_true, zb_pred_bin)

    bias = np.mean(zb_pred_bin - zb_true)

    results.append({
        'label': label,
        'd_min': d_min,
        'd_max': d_max,
        'n': n,
        'acc': acc,
        'acc_1bin': acc_1bin,
        'acc_2bin': acc_2bin,
        'acc_5bin': acc_5bin,
        'rmse': rmse,
        'mae': mae,
        'bias': bias
    })

    print(f"  {label}: n={n:,}, Acc={acc:.1f}%, ±2bin={acc_2bin:.1f}%, RMSE={rmse:.2f}m, MAE={mae:.2f}m, Bias={bias:+.2f}m")

# Create performance by depth plot (2 panels)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

labels = [r['label'].split(' ')[0] for r in results]  # Short labels
x = np.arange(len(results))
width = 0.6

# Panel 1: Accuracy metrics
ax1 = axes[0]
colors = ['#E53935', '#FF9800', '#4CAF50', '#2196F3']
acc_metrics = ['acc', 'acc_1bin', 'acc_2bin', 'acc_5bin']
acc_labels = ['Exact', '±0.1m', '±0.2m', '±0.5m']

bar_width = 0.18
for i, (metric, mlabel, color) in enumerate(zip(acc_metrics, acc_labels, colors)):
    vals = [r[metric] for r in results]
    offset = (i - 1.5) * bar_width
    ax1.bar(x + offset, vals, bar_width, label=mlabel, color=color, edgecolor='white', linewidth=0.5)

ax1.set_xlabel('Water Table Depth Category', fontsize=11)
ax1.set_ylabel('Accuracy (%)', fontsize=11)
ax1.set_title('(a) Classification Accuracy by Depth', fontsize=12, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(labels, rotation=15, ha='right', fontsize=9)
ax1.legend(loc='upper right', fontsize=9, title='Tolerance')
ax1.set_ylim(0, 100)
ax1.grid(True, axis='y', alpha=0.3)

for j, r in enumerate(results):
    ax1.annotate(f'n={r["n"]//1000}k', xy=(j, 5), ha='center', fontsize=8, color='gray')

# Panel 2: RMSE and MAE
ax2 = axes[1]
rmse_vals = [r['rmse'] for r in results]
mae_vals = [r['mae'] for r in results]

ax2.bar(x - 0.15, rmse_vals, 0.3, label='RMSE', color='#E53935', edgecolor='white', linewidth=0.5)
ax2.bar(x + 0.15, mae_vals, 0.3, label='MAE', color='#2196F3', edgecolor='white', linewidth=0.5)

ax2.set_xlabel('Water Table Depth Category', fontsize=11)
ax2.set_ylabel('Error (m)', fontsize=11)
ax2.set_title('(b) Prediction Error by Depth', fontsize=12, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(labels, rotation=15, ha='right', fontsize=9)
ax2.legend(loc='upper left', fontsize=10)
ax2.grid(True, axis='y', alpha=0.3)

for j, r in enumerate(results):
    bias_str = f'{r["bias"]:+.2f}m'
    ax2.annotate(bias_str, xy=(j, max(r['rmse'], r['mae']) + 0.1),
                ha='center', fontsize=8, color='gray')

plt.tight_layout()
out_path = OUT_DIR / 'fig_performance_by_depth.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print(f"\n  Saved: {out_path}")

print("\n" + "="*70)
print("SUMMARY STATISTICS")
print("="*70)

overall_acc = accuracy_score(y_test, y_pred) * 100
overall_acc_2bin = np.mean(np.abs(y_test - y_pred) <= 2) * 100
overall_acc_5bin = np.mean(np.abs(y_test - y_pred) <= 5) * 100
overall_rmse = np.sqrt(mean_squared_error(zb_test, zb_pred))
overall_mae = mean_absolute_error(zb_test, zb_pred)
overall_bias = np.mean(zb_pred - zb_test)

print(f"\nOverall Test Performance:")
print(f"  Exact Accuracy: {overall_acc:.1f}%")
print(f"  ±0.2m Accuracy: {overall_acc_2bin:.1f}%")
print(f"  ±0.5m Accuracy: {overall_acc_5bin:.1f}%")
print(f"  RMSE: {overall_rmse:.2f}m")
print(f"  MAE: {overall_mae:.2f}m")
print(f"  Bias: {overall_bias:+.2f}m")

import pandas as pd
df = pd.DataFrame(results)
csv_path = OUT_DIR / 'performance_by_depth.csv'
df.to_csv(csv_path, index=False)
print(f"\n  Saved: {csv_path}")

print("\nDone!")
