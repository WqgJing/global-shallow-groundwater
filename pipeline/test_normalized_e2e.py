#!/usr/bin/env python
"""
End-to-end test with normalized features:
  Step 0: Train XGBoost on normalized training data (divide by 92)
  Step 1: Inference — load existing feature CSVs, divide 6 cols by n_days, predict
  Step 2: Plot and compare with original

No re-extraction needed — just divide at load time.
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
import sys
import time
import hashlib

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    BASE, FEATURES_DIR, WTD_CSV_DIR, CONF_THRESH, WINDOW_HALF,
    MONTHS, FEATURE_COLS, FIGURES_DIR, QUARTERLY_MONTHS,
    WTD_VMIN, WTD_VMAX,
)

NORM_MODEL_DIR = BASE / "output/model_normalized"
NORM_WTD_DIR = BASE / "output/wtd_normalized"
NORM_MODEL_DIR.mkdir(parents=True, exist_ok=True)
NORM_WTD_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TRAINING_WINDOW = 92
NORM_COLS = ['precip_total', 'precip_days', 'net_flux',
             'n_wetting', 'max_dry_spell', 'mean_dry_spell']

DAYS_IN_MONTH = {
    'jan': 31, 'feb': 29, 'mar': 31, 'apr': 30,
    'may': 31, 'jun': 30, 'jul': 31, 'aug': 31,
    'sep': 30, 'oct': 31, 'nov': 30, 'dec': 31,
}


def step0_train():
    """Train XGBoost with features normalized by /92."""
    import xgboost as xgb
    from sklearn.metrics import accuracy_score

    TRAINING_DATA_DIR = Path("/path/to/project/forward_sensitivity_lib/output/training_data_global_montzka")
    EXCLUDE_YEARS = [2023]
    ALPHA_THRESH = 3.5
    PRECIP_THRESH = 100
    ZB_BIN_THRESH = 20

    print("=" * 70)
    print("STEP 0: TRAIN (features normalized by /92)")
    print("=" * 70)

    site_dirs = sorted([d for d in TRAINING_DATA_DIR.iterdir()
                        if d.is_dir() and (d / 'training_data.npz').exists()])
    print(f"  {len(site_dirs)} sites")

    X_list, zb_bin_list, site_id_list, year_list = [], [], [], []
    for i, site_dir in enumerate(site_dirs):
        data = np.load(site_dir / 'training_data.npz')
        year = data['year']
        mask = ~np.isin(year, EXCLUDE_YEARS)
        if mask.sum() == 0:
            continue
        X_list.append(data['X'][mask])
        zb_bin_list.append(data['zb_bin'][mask])
        year_list.append(year[mask])
        site_id_list.append(np.full(mask.sum(), i))
        if (i + 1) % 500 == 0:
            print(f"    Loading: {i+1}/{len(site_dirs)}")

    X = np.vstack(X_list)
    zb_bin = np.concatenate(zb_bin_list)
    site_id = np.concatenate(site_id_list)
    feature_names = list(np.load(site_dirs[0] / 'training_data.npz')['feature_names'])

    print(f"  Samples: {len(X)}")

    valid = ~np.isnan(X).any(axis=1) & ~np.isinf(X).any(axis=1)
    X, zb_bin, site_id = X[valid], zb_bin[valid], site_id[valid]

    # Normalize 6 features by /92
    print(f"\n  Normalizing by /{TRAINING_WINDOW}:")
    for feat_name in NORM_COLS:
        idx = feature_names.index(feat_name)
        before = np.mean(X[:, idx])
        X[:, idx] /= TRAINING_WINDOW
        print(f"    {feat_name:20s}: {before:8.2f} -> {np.mean(X[:, idx]):8.4f}")

    # v2 filter (on normalized scale)
    alpha_idx = feature_names.index('alpha')
    precip_idx = feature_names.index('precip_total')
    precip_thresh_norm = PRECIP_THRESH / TRAINING_WINDOW

    remove = (X[:, alpha_idx] >= ALPHA_THRESH) & \
             (X[:, precip_idx] < precip_thresh_norm) & \
             (zb_bin < ZB_BIN_THRESH)
    X, zb_bin, site_id = X[~remove], zb_bin[~remove], site_id[~remove]
    print(f"  After filter: {len(X)} (removed {remove.sum()})")

    unique_sites = np.unique(site_id)
    np.random.seed(42)
    np.random.shuffle(unique_sites)
    n_test = max(1, int(len(unique_sites) * 0.2))
    test_sites = set(unique_sites[:n_test])
    train_mask = ~np.isin(site_id, list(test_sites))
    X_train, y_train = X[train_mask], zb_bin[train_mask]
    X_test, y_test = X[~train_mask], zb_bin[~train_mask]
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    EVAL_SIZE = 500000
    np.random.seed(123)
    eval_idx = np.random.choice(len(X_train), min(EVAL_SIZE, len(X_train)), replace=False)

    model = xgb.XGBClassifier(
        n_estimators=10000, max_depth=10, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        objective='multi:softprob', random_state=42,
        tree_method='hist', device='cuda',
        verbosity=1, callbacks=[xgb.callback.EarlyStopping(
            rounds=50, min_delta=0.005, save_best=True,
            maximize=False, data_name="validation_1", metric_name="mlogloss")],
    )

    print("\n  Training...")
    t0 = time.time()
    model.fit(X_train, y_train,
              eval_set=[(X_train[eval_idx], y_train[eval_idx]), (X_test, y_test)],
              verbose=50)
    print(f"  Time: {(time.time()-t0)/60:.1f} min, best iter: {model.best_iteration}")

    model_path = NORM_MODEL_DIR / "model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"  Saved: {model_path}")

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    rmse = np.sqrt(np.mean(((y_pred - y_test) * 0.1)**2))
    print(f"  Test acc: {acc*100:.1f}%, RMSE: {rmse:.3f}m")

    return model_path


def step1_inference(model_path):
    print("\n" + "=" * 70)
    print("STEP 1: INFERENCE (normalize existing features on the fly)")
    print("=" * 70)

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print(f"  {model.n_estimators} trees")

    norm_idx = [FEATURE_COLS.index(c) for c in NORM_COLS]

    for month_prefix, month_name, *_ in MONTHS:
        features_path = FEATURES_DIR / f"features_{month_name}_2024.csv"
        if not features_path.exists():
            continue

        n_days = DAYS_IN_MONTH[month_name]
        features_df = pd.read_csv(features_path)
        X = features_df[FEATURE_COLS].values.copy()

        # Normalize: divide by n_days (inference) to match /92 (training)
        for idx in norm_idx:
            X[:, idx] /= n_days

        y_pred = model.predict(X)
        proba = model.predict_proba(X)

        window_conf = np.zeros(len(y_pred))
        for i in range(len(y_pred)):
            lo = max(0, y_pred[i] - WINDOW_HALF)
            hi = min(proba.shape[1] - 1, y_pred[i] + WINDOW_HALF)
            window_conf[i] = proba[i, lo:hi+1].sum()

        zb_bins = np.arange(0.1, 10.1, 0.1)
        features_df['zb_pred'] = zb_bins[y_pred]
        features_df['confidence'] = window_conf

        csv_path = NORM_WTD_DIR / f"wtd_{month_name}_2024.csv"
        features_df.to_csv(csv_path, index=False)

        n_conf = (window_conf >= CONF_THRESH).sum()
        print(f"  {month_name}: {n_conf:,} confident ({n_days}d, /{n_days})")


def step2_plot():
    print("\n" + "=" * 70)
    print("STEP 2: PLOT AND COMPARE")
    print("=" * 70)

    def load_wtd(csv_dir, month_code):
        p = csv_dir / f"wtd_{month_code}_2024.csv"
        if not p.exists():
            return None
        df = pd.read_csv(p)
        conf = df[df['confidence'] >= CONF_THRESH].copy()
        if len(conf) == 0:
            return None
        return conf[conf['raw_mean_theta'] <= conf['theta_s']]

    fig, axes = plt.subplots(3, 4, figsize=(24, 12),
                              subplot_kw={'projection': ccrs.PlateCarree()},
                              facecolor='white')
    plt.subplots_adjust(left=0.02, right=0.88, top=0.95, bottom=0.05,
                        wspace=0.02, hspace=0.08)

    sm_wtd, sm_diff = None, None

    for col, (mc, ml) in enumerate(QUARTERLY_MONTHS):
        orig = load_wtd(WTD_CSV_DIR, mc)
        norm = load_wtd(NORM_WTD_DIR, mc)

        for row, (label, df) in enumerate([("Original", orig), ("Normalized", norm)]):
            ax = axes[row, col]
            ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
            ax.set_aspect('auto'); ax.set_facecolor('white')
            ax.add_feature(cfeature.LAND, facecolor='lightgrey', zorder=1)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)
            n_pix = 0
            if df is not None and len(df) > 0:
                n_pix = len(df)
                sc = ax.scatter(df['lon'].values, df['lat'].values,
                    c=df['zb_pred'].values, cmap='RdYlBu', vmin=WTD_VMIN, vmax=WTD_VMAX,
                    s=4, edgecolors='none', alpha=0.9, marker='s',
                    transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
                if sm_wtd is None: sm_wtd = sc
            pi = row * 4 + col
            ax.text(0.02, 0.05, f'({chr(97+pi)}) {ml} — {label}\nn={n_pix:,}',
                transform=ax.transAxes, fontsize=8, fontweight='bold', color='black',
                ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.85))
            if col == 0:
                ax.set_yticks([-30, 0, 30, 60], crs=ccrs.PlateCarree())
                ax.set_yticklabels(['-30°', '0°', '30°', '60°'], fontsize=7)
            else: ax.set_yticks([])
            ax.set_xticks([])

        ax = axes[2, col]
        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.set_aspect('auto'); ax.set_facecolor('white')
        ax.add_feature(cfeature.LAND, facecolor='lightgrey', zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)
        if orig is not None and norm is not None:
            merged = orig[['grid_id','lat','lon','zb_pred']].merge(
                norm[['grid_id','zb_pred']], on='grid_id', suffixes=('_orig','_norm'))
            if len(merged) > 0:
                diff = merged['zb_pred_norm'] - merged['zb_pred_orig']
                rmse = np.sqrt((diff**2).mean())
                sc_d = ax.scatter(merged['lon'].values, merged['lat'].values,
                    c=diff.values, cmap='RdBu', vmin=-1.0, vmax=1.0, s=4,
                    edgecolors='none', alpha=0.9, marker='s',
                    transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
                if sm_diff is None: sm_diff = sc_d
                print(f"  {mc}: {len(orig)} orig, {len(norm)} norm, {len(merged)} common, RMSE={rmse:.3f}m")
                ax.text(0.02, 0.05, f'({chr(105+col)}) {ml} — Diff\nn={len(merged):,}, RMSE={rmse:.2f}m',
                    transform=ax.transAxes, fontsize=8, fontweight='bold', color='black',
                    ha='left', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.85))
        if col == 0:
            ax.set_yticks([-30, 0, 30, 60], crs=ccrs.PlateCarree())
            ax.set_yticklabels(['-30°', '0°', '30°', '60°'], fontsize=7)
        else: ax.set_yticks([])
        ax.set_xticks([-90, 0, 90], crs=ccrs.PlateCarree())
        ax.set_xticklabels(['-90°', '0°', '90°'], fontsize=7)

    if sm_wtd:
        ca1 = fig.add_axes([0.90, 0.40, 0.015, 0.52])
        cb1 = plt.colorbar(sm_wtd, cax=ca1); cb1.set_label('WTD (m)', fontsize=11)
    if sm_diff:
        ca2 = fig.add_axes([0.90, 0.05, 0.015, 0.28])
        cb2 = plt.colorbar(sm_diff, cax=ca2); cb2.set_label('Diff: norm−orig (m)', fontsize=11)

    out = FIGURES_DIR / "wtd_2024_normalized_vs_original.png"
    plt.savefig(out, dpi=300, facecolor='white', bbox_inches='tight'); plt.close()
    print(f"\n  Saved: {out}")


def main():
    print("=" * 70)
    print("NORMALIZED PIPELINE: Train → Inference → Compare")
    print("(No re-extraction — just divide 6 features by n_days at load time)")
    print("=" * 70)
    t0 = time.time()

    model_path = step0_train()
    step1_inference(model_path)
    step2_plot()

    print(f"\n{'='*70}")
    print(f"TOTAL TIME: {(time.time()-t0)/60:.1f} min")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
