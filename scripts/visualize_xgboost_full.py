#!/usr/bin/env python3
"""
Generate comprehensive publication-quality figures for XGBoost WTD prediction model.

Recreates the train/test split and generates:
1. Clean confusion matrix
2. Predicted vs True scatter with density
3. Error distribution by WTD range
4. Training loss curve (if available)
5. Feature importance (grouped)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import pickle
from pathlib import Path
from sklearn.metrics import confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

BASE = Path('/path/to/project')
DATA_DIR = BASE / 'forward_sensitivity_lib/output/training_data_global_montzka'
MODEL_DIR = BASE / 'Recharge_Xgboost_montzka/output/xgboost_model_global_montzka'
OUT_DIR = MODEL_DIR / 'figures'
OUT_DIR.mkdir(exist_ok=True)

FEATURE_CATEGORIES = {
    'SM Distribution': ['Q05', 'Q10', 'Q25', 'Q75', 'mean', 'std', 'range', 'CV', 'skewness'],
    'SM Temporal': ['autocorr_lag1', 'n_wetting', 'drydown_slope'],
    'SM Aridity': ['raw_mean_theta', 'dryness_ratio', 'aridity_index'],
    'GLDAS Forcing': ['precip_total', 'precip_days', 'precip_mean', 'et_mean',
                      'max_dry_spell', 'mean_dry_spell', 'net_flux', 'qsurf_std',
                      'tp_mean', 'tp_std', 'tp_max'],
    'Soil VG Params': ['theta_s', 'theta_r', 'alpha', 'n_vg', 'Ks']
}

CATEGORY_COLORS = {
    'SM Distribution': '#2196F3',
    'SM Temporal': '#4CAF50',
    'SM Aridity': '#FF9800',
    'GLDAS Forcing': '#9C27B0',
    'Soil VG Params': '#F44336'
}


def load_data():
    """Reload training data with same split as original training."""
    print("Loading training data...")

    site_dirs = sorted([d for d in DATA_DIR.iterdir() if d.is_dir() and (d / 'training_data.npz').exists()])
    print(f"  Found {len(site_dirs)} sites")

    EXCLUDE_YEARS = [2023]

    X_list, zb_list, zb_bin_list, site_id_list, year_list = [], [], [], [], []

    for i, site_dir in enumerate(site_dirs):
        data_file = site_dir / 'training_data.npz'
        if not data_file.exists():
            continue

        data = np.load(data_file)
        year = data['year']
        mask = ~np.isin(year, EXCLUDE_YEARS)

        if mask.sum() == 0:
            continue

        X_list.append(data['X'][mask])
        zb_list.append(data['zb'][mask])
        zb_bin_list.append(data['zb_bin'][mask])
        year_list.append(year[mask])
        site_id_list.append(np.full(mask.sum(), i))

        if (i + 1) % 500 == 0:
            print(f"  Loading: {i+1}/{len(site_dirs)}")

    X = np.vstack(X_list)
    zb = np.concatenate(zb_list)
    zb_bin = np.concatenate(zb_bin_list)
    site_id = np.concatenate(site_id_list)
    year = np.concatenate(year_list)

    feature_names = list(np.load(site_dirs[0] / 'training_data.npz')['feature_names'])

    print(f"  Total samples: {len(X)}")

    valid_mask = ~np.isnan(X).any(axis=1) & ~np.isinf(X).any(axis=1)
    X, zb_bin, zb, site_id, year = X[valid_mask], zb_bin[valid_mask], zb[valid_mask], site_id[valid_mask], year[valid_mask]

    # v2 filter
    alpha_idx = feature_names.index('alpha')
    precip_idx = feature_names.index('precip_total')
    ALPHA_THRESH, PRECIP_THRESH, ZB_BIN_THRESH = 3.5, 100, 20

    arid_sandy_shallow = (X[:, alpha_idx] >= ALPHA_THRESH) & (X[:, precip_idx] < PRECIP_THRESH) & (zb_bin < ZB_BIN_THRESH)
    keep = ~arid_sandy_shallow
    X, zb_bin, zb, site_id, year = X[keep], zb_bin[keep], zb[keep], site_id[keep], year[keep]

    print(f"  After filter: {len(X)} samples")

    # Same split as training (seed=42)
    unique_sites = np.unique(site_id)
    np.random.seed(42)
    np.random.shuffle(unique_sites)
    n_test_sites = max(1, int(len(unique_sites) * 0.2))
    test_sites = set(unique_sites[:n_test_sites])

    train_mask = ~np.isin(site_id, list(test_sites))
    test_mask = np.isin(site_id, list(test_sites))

    X_train, y_train = X[train_mask], zb_bin[train_mask]
    X_test, y_test = X[test_mask], zb_bin[test_mask]

    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    return X_train, y_train, X_test, y_test, feature_names


def plot_confusion_matrix(y_true, y_pred, out_path):
    """Clean confusion matrix."""
    print("Creating confusion matrix...")

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(cm, cmap='Blues', norm=LogNorm(vmin=1, vmax=cm.max()))

    ax.set_xlabel('Predicted WTD Bin', fontsize=12)
    ax.set_ylabel('True WTD Bin', fontsize=12)

    # Add bin labels (every 10 bins = 1m)
    tick_positions = np.arange(0, 100, 10)
    tick_labels = [f'{(i*0.1)+0.1:.0f}m' for i in tick_positions]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=9)
    ax.set_yticks(tick_positions)
    ax.set_yticklabels(tick_labels, fontsize=9)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Count (log scale)', fontsize=11)

    acc = accuracy_score(y_true, y_pred)
    ax.text(0.98, 0.02, f'Accuracy: {acc:.1%}', transform=ax.transAxes,
            fontsize=12, ha='right', va='bottom',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_scatter_density(y_true, y_pred, out_path):
    """Predicted vs True scatter with density coloring."""
    print("Creating scatter plot...")

    zb_true = (y_true * 0.1) + 0.1
    zb_pred = (y_pred * 0.1) + 0.1

    fig, ax = plt.subplots(figsize=(8, 8))

    # 2D histogram for density
    h, xedges, yedges = np.histogram2d(zb_true, zb_pred, bins=100, range=[[0, 10], [0, 10]])

    im = ax.imshow(h.T, origin='lower', extent=[0, 10, 0, 10],
                   cmap='viridis', norm=LogNorm(vmin=1, vmax=h.max()),
                   aspect='equal')

    # 1:1 line
    ax.plot([0, 10], [0, 10], 'r--', lw=2, label='1:1 line')

    # ±1m lines
    ax.plot([0, 9], [1, 10], 'r:', lw=1, alpha=0.5)
    ax.plot([1, 10], [0, 9], 'r:', lw=1, alpha=0.5)

    ax.set_xlabel('True WTD (m)', fontsize=12)
    ax.set_ylabel('Predicted WTD (m)', fontsize=12)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Count (log scale)', fontsize=11)

    rmse = np.sqrt(np.mean((zb_pred - zb_true)**2))
    mae = np.mean(np.abs(zb_pred - zb_true))
    r = np.corrcoef(zb_true, zb_pred)[0, 1]

    metrics_text = f'RMSE: {rmse:.2f} m\nMAE: {mae:.2f} m\nr: {r:.3f}'
    ax.text(0.02, 0.98, metrics_text, transform=ax.transAxes,
            fontsize=11, ha='left', va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_error_by_depth(y_true, y_pred, out_path):
    """Error distribution by WTD range."""
    print("Creating error by depth plot...")

    zb_true = (y_true * 0.1) + 0.1
    zb_pred = (y_pred * 0.1) + 0.1
    error = zb_pred - zb_true

    bins = np.arange(0, 10.5, 1.0)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    rmse_by_bin = []
    mae_by_bin = []
    bias_by_bin = []
    count_by_bin = []

    for i in range(len(bins) - 1):
        mask = (zb_true >= bins[i]) & (zb_true < bins[i+1])
        if mask.sum() > 0:
            rmse_by_bin.append(np.sqrt(np.mean(error[mask]**2)))
            mae_by_bin.append(np.mean(np.abs(error[mask])))
            bias_by_bin.append(np.mean(error[mask]))
            count_by_bin.append(mask.sum())
        else:
            rmse_by_bin.append(np.nan)
            mae_by_bin.append(np.nan)
            bias_by_bin.append(np.nan)
            count_by_bin.append(0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: RMSE and MAE by depth
    ax = axes[0]
    ax.bar(bin_centers - 0.15, rmse_by_bin, width=0.3, label='RMSE', color='#2196F3', alpha=0.8)
    ax.bar(bin_centers + 0.15, mae_by_bin, width=0.3, label='MAE', color='#FF9800', alpha=0.8)
    ax.set_xlabel('True WTD (m)', fontsize=12)
    ax.set_ylabel('Error (m)', fontsize=12)
    ax.set_xticks(bin_centers)
    ax.set_xticklabels([f'{b:.0f}-{b+1:.0f}' for b in bins[:-1]], fontsize=9)
    ax.legend()
    ax.set_title('(a) Error by WTD Range', fontsize=12, fontweight='bold')

    # Right: Bias by depth
    ax = axes[1]
    colors = ['#F44336' if b > 0 else '#4CAF50' for b in bias_by_bin]
    ax.bar(bin_centers, bias_by_bin, width=0.6, color=colors, alpha=0.8)
    ax.axhline(0, color='black', lw=1)
    ax.set_xlabel('True WTD (m)', fontsize=12)
    ax.set_ylabel('Bias (Pred - True) (m)', fontsize=12)
    ax.set_xticks(bin_centers)
    ax.set_xticklabels([f'{b:.0f}-{b+1:.0f}' for b in bins[:-1]], fontsize=9)
    ax.set_title('(b) Bias by WTD Range', fontsize=12, fontweight='bold')

    for i, (x, c) in enumerate(zip(bin_centers, count_by_bin)):
        ax.text(x, ax.get_ylim()[1] * 0.95, f'n={c//1000}k', ha='center', fontsize=8, alpha=0.7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_accuracy_tolerance(y_true, y_pred, out_path):
    """Accuracy within various tolerances."""
    print("Creating accuracy tolerance plot...")

    zb_true = (y_true * 0.1) + 0.1
    zb_pred = (y_pred * 0.1) + 0.1
    abs_error = np.abs(zb_pred - zb_true)

    tolerances = np.arange(0, 3.1, 0.1)
    accuracies = [np.mean(abs_error <= t) for t in tolerances]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(tolerances, accuracies, 'b-', lw=2)
    ax.fill_between(tolerances, accuracies, alpha=0.2)

    for t, label in [(0.5, '±0.5m'), (1.0, '±1.0m'), (2.0, '±2.0m')]:
        acc = np.mean(abs_error <= t)
        ax.axvline(t, color='gray', ls='--', alpha=0.5)
        ax.plot(t, acc, 'ro', markersize=8)
        ax.annotate(f'{label}: {acc:.1%}', (t, acc), textcoords='offset points',
                    xytext=(10, -10), fontsize=10)

    ax.set_xlabel('Tolerance (m)', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {out_path}")


def main():
    print("=" * 70)
    print("GENERATE XGBOOST PUBLICATION FIGURES (FULL)")
    print("=" * 70)

    print("\nLoading model...")
    with open(MODEL_DIR / 'model.pkl', 'rb') as f:
        model = pickle.load(f)
    print(f"  Model loaded")

    # Check for evals_result (loss curve)
    has_evals = hasattr(model, 'evals_result_') and model.evals_result_ is not None
    print(f"  Has training history: {has_evals}")

    X_train, y_train, X_test, y_test, feature_names = load_data()

    print("\nGenerating predictions...")
    y_pred_test = model.predict(X_test)
    print(f"  Test predictions: {len(y_pred_test)}")

    print("\n" + "=" * 70)
    print("GENERATING FIGURES")
    print("=" * 70)

    # 1. Confusion matrix
    plot_confusion_matrix(y_test, y_pred_test, OUT_DIR / 'fig_confusion_matrix.png')

    # 2. Scatter plot
    plot_scatter_density(y_test, y_pred_test, OUT_DIR / 'fig_scatter_density.png')

    # 3. Error by depth
    plot_error_by_depth(y_test, y_pred_test, OUT_DIR / 'fig_error_by_depth.png')

    # 4. Accuracy vs tolerance
    plot_accuracy_tolerance(y_test, y_pred_test, OUT_DIR / 'fig_accuracy_tolerance.png')

    # 5. Loss curve (if available)
    if has_evals:
        print("Creating loss curve...")
        evals = model.evals_result_
        fig, ax = plt.subplots(figsize=(10, 6))

        for key, values in evals.items():
            for metric, vals in values.items():
                ax.plot(vals, label=f'{key} {metric}')

        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('Log Loss', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(OUT_DIR / 'fig_loss_curve.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  Saved: {OUT_DIR / 'fig_loss_curve.png'}")
    else:
        print("\nNote: No training history available for loss curve.")
        print("  To generate loss curve, re-run training with:")
        print("  model.fit(..., eval_set=[...], verbose=True)")
        print("  Then save: np.save('evals_result.npy', model.evals_result())")

    print("\n" + "=" * 70)
    print("DONE")
    print(f"Figures saved to: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
