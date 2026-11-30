#!/usr/bin/env python
"""
Generate 3-panel figure of XGBoost model training results:
  (a) Feature Importance (Gain)
  (b) True WTD vs Predicted WTD
  (c) MAE by Water Table Depth

Loads the trained model from wtd_pipeline and reproduces the exact
train/test split to evaluate on held-out sites.
"""

import numpy as np
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import sys
import time

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

WTD_PIPELINE = Path('/path/to/project/wtd_pipeline')
TRAINING_DATA_DIR = WTD_PIPELINE / 'output/training_data_continuous_92day'
MODEL_PATH = WTD_PIPELINE / 'output/model/model.pkl'
OUT_DIR = Path('/path/to/project/wtd_pipeline/figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Config (must match 00_train.py)
FEATURE_COLS = [
    'Q05', 'Q10', 'Q25', 'Q75', 'mean', 'std', 'range', 'CV', 'skewness',
    'autocorr_lag1', 'n_wetting', 'drydown_slope',
    'raw_mean_theta', 'dryness_ratio',
    'precip_total', 'precip_days', 'precip_mean', 'et_mean',
    'max_dry_spell', 'mean_dry_spell', 'net_flux', 'qsurf_std',
    'tp_mean', 'tp_std', 'tp_max',
    'aridity_index',
    'theta_s', 'theta_r', 'alpha', 'n_vg', 'Ks'
]
TRAINING_WINDOW = 92
EXCLUDE_YEARS = [2023]
ALPHA_THRESH = 3.5
PRECIP_THRESH_DAILY = 1.09
ZB_BIN_THRESH = 20
NORM_BY_WINDOW = ['max_dry_spell', 'mean_dry_spell']


def main():
    t0_total = time.time()

    # 1. Load model
    print("Loading model...")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    # Ensure model runs on available device
    import xgboost as xgb
    try:
        import torch
        if torch.cuda.is_available():
            model.set_params(device='cuda')
            print("  Using GPU")
        else:
            model.set_params(device='cpu')
            print("  Using CPU")
    except ImportError:
        model.set_params(device='cpu')
        print("  Using CPU")
    print(f"  Model loaded: {model.best_iteration} trees")

    # 2. Load training data (same as 00_train.py)
    print("\nLoading training data...")
    site_dirs = sorted([d for d in TRAINING_DATA_DIR.iterdir()
                        if d.is_dir() and (d / 'training_data.npz').exists()])
    print(f"  Found {len(site_dirs)} sites")

    X_list, zb_bin_list, site_id_list, year_list = [], [], [], []

    for i, site_dir in enumerate(site_dirs):
        data = np.load(site_dir / 'training_data.npz', allow_pickle=True)
        feature_names = list(data['feature_names'])
        year = data['year']
        mask = ~np.isin(year, EXCLUDE_YEARS)
        if mask.sum() == 0:
            continue
        X_list.append(data['X'][mask])
        zb_bin_list.append(data['zb_bin'][mask])
        year_list.append(year[mask])
        site_id_list.append(np.full(mask.sum(), i))
        if (i + 1) % 500 == 0:
            print(f"  Loading: {i+1}/{len(site_dirs)}")

    X = np.vstack(X_list)
    zb_bin = np.concatenate(zb_bin_list)
    site_id = np.concatenate(site_id_list)
    year = np.concatenate(year_list)

    print(f"  Samples: {len(X):,}, Features: {len(feature_names)}")
    assert feature_names == FEATURE_COLS

    valid = ~np.isnan(X).any(axis=1) & ~np.isinf(X).any(axis=1)
    X, zb_bin, site_id, year = X[valid], zb_bin[valid], site_id[valid], year[valid]
    print(f"  Valid: {len(X):,}")

    for feat_name in NORM_BY_WINDOW:
        idx = feature_names.index(feat_name)
        X[:, idx] /= TRAINING_WINDOW

    # v2 filter
    alpha_idx = feature_names.index('alpha')
    precip_idx = feature_names.index('precip_total')
    arid_sandy_shallow = (
        (X[:, alpha_idx] >= ALPHA_THRESH) &
        (X[:, precip_idx] < PRECIP_THRESH_DAILY) &
        (zb_bin < ZB_BIN_THRESH)
    )
    keep = ~arid_sandy_shallow
    X, zb_bin, site_id = X[keep], zb_bin[keep], site_id[keep]
    print(f"  After filter: {len(X):,}")

    # Train/test split (same seed as 00_train.py)
    unique_sites = np.unique(site_id)
    np.random.seed(42)
    np.random.shuffle(unique_sites)
    n_test = max(1, int(len(unique_sites) * 0.2))
    test_sites = set(unique_sites[:n_test])

    test_mask = np.isin(site_id, list(test_sites))
    X_test = X[test_mask]
    y_test = zb_bin[test_mask]

    print(f"  Test set: {len(X_test):,} samples ({len(test_sites)} sites)")

    # 3. Predict on test set
    print("\nPredicting on test set...")
    t0 = time.time()
    y_pred = model.predict(X_test)
    print(f"  Prediction time: {time.time()-t0:.1f}s")

    zb_true = y_test * 0.1 + 0.1  # bin 0 -> 0.1m, bin 99 -> 10.0m
    zb_pred = y_pred * 0.1 + 0.1

    mae = np.mean(np.abs(zb_pred - zb_true))
    rmse = np.sqrt(np.mean((zb_pred - zb_true)**2))
    within_02 = np.mean(np.abs(y_pred - y_test) <= 2) * 100
    within_05 = np.mean(np.abs(y_pred - y_test) <= 5) * 100
    within_10 = np.mean(np.abs(y_pred - y_test) <= 10) * 100
    print(f"\n  MAE: {mae:.3f} m")
    print(f"  RMSE: {rmse:.3f} m")
    print(f"  Within ±0.2m: {within_02:.1f}%")
    print(f"  Within ±0.5m: {within_05:.1f}%")
    print(f"  Within ±1.0m: {within_10:.1f}%")

    # 4. Feature importance
    importance = model.feature_importances_
    feat_order = np.argsort(importance)[::-1]

    # 5. MAE by depth bin
    depth_edges = np.arange(0, 10.5, 0.5)  # 0.5m bins
    depth_centers = (depth_edges[:-1] + depth_edges[1:]) / 2
    mae_by_depth = []
    count_by_depth = []
    for lo, hi in zip(depth_edges[:-1], depth_edges[1:]):
        mask_d = (zb_true >= lo) & (zb_true < hi)
        if mask_d.sum() > 0:
            mae_by_depth.append(np.mean(np.abs(zb_pred[mask_d] - zb_true[mask_d])))
            count_by_depth.append(mask_d.sum())
        else:
            mae_by_depth.append(np.nan)
            count_by_depth.append(0)
    mae_by_depth = np.array(mae_by_depth)
    count_by_depth = np.array(count_by_depth)

    # 6. Plot 3-panel figure
    print("\nGenerating figure...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # --- (a) Feature Importance (Gain) ---
    ax = axes[0]
    n_show = len(feature_names)  # show all 31
    top_idx = feat_order[:n_show]
    top_names = [feature_names[i] for i in top_idx]
    top_imp = importance[top_idx]

    colors = []
    cat_colors = {
        'sm': '#2196F3',       # blue - SM distribution
        'temporal': '#FF9800', # orange - temporal
        'aridity': '#4CAF50',  # green - aridity
        'forcing': '#9C27B0',  # purple - GLDAS forcing
        'soil': '#F44336',     # red - soil VG params
    }
    sm_feats = {'Q05', 'Q10', 'Q25', 'Q75', 'mean', 'std', 'range', 'CV'}
    temporal_feats = {'n_wetting', 'drydown_slope', 'skewness', 'autocorr_lag1'}
    aridity_feats = {'raw_mean_theta', 'dryness_ratio'}
    forcing_feats = {'precip_total', 'precip_days', 'precip_mean', 'et_mean',
                     'max_dry_spell', 'mean_dry_spell', 'net_flux', 'qsurf_std',
                     'tp_mean', 'tp_std', 'tp_max', 'aridity_index'}
    soil_feats = {'theta_s', 'theta_r', 'alpha', 'n_vg', 'Ks'}

    for name in top_names:
        if name in sm_feats:
            colors.append(cat_colors['sm'])
        elif name in temporal_feats:
            colors.append(cat_colors['temporal'])
        elif name in aridity_feats:
            colors.append(cat_colors['aridity'])
        elif name in forcing_feats:
            colors.append(cat_colors['forcing'])
        elif name in soil_feats:
            colors.append(cat_colors['soil'])
        else:
            colors.append('#999999')

    y_pos = np.arange(n_show)
    ax.barh(y_pos, top_imp[::-1], color=colors[::-1], edgecolor='none', height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names[::-1], fontsize=8)
    ax.set_xlabel('Gain', fontsize=11)
    ax.set_title('(a) Feature Importance (Gain)', fontsize=12, fontweight='bold', loc='left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=cat_colors['sm'], label='SM Distribution'),
        Patch(facecolor=cat_colors['temporal'], label='Temporal'),
        Patch(facecolor=cat_colors['aridity'], label='Aridity'),
        Patch(facecolor=cat_colors['forcing'], label='GLDAS Forcing'),
        Patch(facecolor=cat_colors['soil'], label='Soil VG Params'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=7,
              framealpha=0.9)

    # --- (b) True vs Predicted WTD (scatter) ---
    ax = axes[1]
    # Subsample for plotting (5.9M points too dense)
    np.random.seed(0)
    n_plot = min(500000, len(zb_true))
    idx_plot = np.random.choice(len(zb_true), n_plot, replace=False)
    ax.scatter(zb_true[idx_plot], zb_pred[idx_plot], s=2, alpha=0.15,
               c='black', edgecolors='none', rasterized=True)
    ax.plot([0, 10], [0, 10], 'r-', lw=1.5, alpha=0.8, label='1:1')
    ax.set_xlabel('True WTD (m)', fontsize=11)
    ax.set_ylabel('Predicted WTD (m)', fontsize=11)
    ax.set_title('(b) True WTD vs Predicted WTD', fontsize=12, fontweight='bold', loc='left')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect('equal')
    ax.legend(fontsize=9, loc='lower right')

    text_str = f'MAE = {mae:.2f} m\nRMSE = {rmse:.2f} m\nn = {len(zb_true)/1e6:.1f}M'
    ax.text(0.03, 0.97, text_str, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))

    # --- (c) MAE by Water Table Depth ---
    ax = axes[2]

    # Bar plot with color gradient by MAE
    bar_colors = plt.cm.RdYlGn_r(mae_by_depth / np.nanmax(mae_by_depth))
    bars = ax.bar(depth_centers, mae_by_depth, width=0.45, color=bar_colors,
                  edgecolor='none', alpha=0.85)

    ax.set_xlabel('Water Table Depth (m)', fontsize=11)
    ax.set_ylabel('MAE (m)', fontsize=11)
    ax.set_title('(c) MAE by Water Table Depth', fontsize=12, fontweight='bold', loc='left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add sample count on secondary axis
    ax2 = ax.twinx()
    ax2.plot(depth_centers, count_by_depth / 1e6, 'k-', alpha=0.3, lw=1)
    ax2.fill_between(depth_centers, 0, count_by_depth / 1e6, alpha=0.08, color='gray')
    ax2.set_ylabel('Samples (millions)', fontsize=10, color='gray')
    ax2.tick_params(axis='y', labelcolor='gray')
    ax2.spines['top'].set_visible(False)

    ax.axhline(mae, color='red', ls='--', lw=1, alpha=0.6)
    ax.text(9.5, mae + 0.05, f'Overall MAE = {mae:.2f} m', ha='right',
            fontsize=8, color='red', alpha=0.8)

    plt.tight_layout()
    out_path = OUT_DIR / 'xgboost_training_results.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {out_path}")

    print(f"\nTotal time: {(time.time()-t0_total)/60:.1f} min")
    print("Done!")


if __name__ == '__main__':
    main()
