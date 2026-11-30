#!/usr/bin/env python
"""
End-to-end pipeline test: retrain → inference → plot → compare.

Outputs go to separate directories so nothing is overwritten:
  - output/model_retrained/model.pkl
  - output/wtd_retrained/wtd_{month}_2024.csv
  - figures/wtd_2024_4panel_retrained.png

Final comparison: md5sum of original vs retrained 4-panel figure.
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
import warnings
warnings.filterwarnings('ignore')

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    FEATURES_DIR, CONF_THRESH, WINDOW_HALF, MONTHS, FEATURE_COLS,
    WTD_VMIN, WTD_VMAX, QUARTERLY_MONTHS, BASE, WTD_CSV_DIR,
)

# Test output dirs (never overwrite originals)
MODEL_OUT = BASE / "output/model_retrained"
WTD_OUT = BASE / "output/wtd_retrained"
FIG_OUT = BASE / "figures"

MODEL_OUT.mkdir(parents=True, exist_ok=True)
WTD_OUT.mkdir(parents=True, exist_ok=True)
FIG_OUT.mkdir(parents=True, exist_ok=True)

TRAINING_DATA_DIR = Path("/path/to/project/forward_sensitivity_lib/output/training_data_global_montzka")

EXCLUDE_YEARS = [2023]
ALPHA_THRESH = 3.5
PRECIP_THRESH = 100
ZB_BIN_THRESH = 20


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def step1_train():
    import xgboost as xgb

    print("=" * 70)
    print("STEP 1: RETRAIN XGBOOST MODEL")
    print("=" * 70)

    site_dirs = sorted([d for d in TRAINING_DATA_DIR.iterdir()
                        if d.is_dir() and (d / 'training_data.npz').exists()])
    print(f"Found {len(site_dirs)} sites")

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
            print(f"  Loading: {i+1}/{len(site_dirs)}")

    X = np.vstack(X_list)
    zb_bin = np.concatenate(zb_bin_list)
    site_id = np.concatenate(site_id_list)
    year = np.concatenate(year_list)
    feature_names = list(np.load(site_dirs[0] / 'training_data.npz')['feature_names'])

    print(f"  Samples: {len(X)}, Features: {len(feature_names)}")

    valid = ~np.isnan(X).any(axis=1) & ~np.isinf(X).any(axis=1)
    X, zb_bin, site_id, year = X[valid], zb_bin[valid], site_id[valid], year[valid]
    print(f"  Valid: {len(X)}")

    # v2 filter
    alpha_idx = feature_names.index('alpha')
    precip_idx = feature_names.index('precip_total')
    remove = (X[:, alpha_idx] >= ALPHA_THRESH) & (X[:, precip_idx] < PRECIP_THRESH) & (zb_bin < ZB_BIN_THRESH)
    keep = ~remove
    X, zb_bin, site_id = X[keep], zb_bin[keep], site_id[keep]
    print(f"  After v2 filter: {len(X)} (removed {remove.sum()})")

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
    eval_train_idx = np.random.choice(len(X_train), min(EVAL_SIZE, len(X_train)), replace=False)
    eval_test_idx = np.random.choice(len(X_test), min(EVAL_SIZE, len(X_test)), replace=False)

    es_callback = xgb.callback.EarlyStopping(
        rounds=50, min_delta=0.005, save_best=True,
        maximize=False, data_name="validation_1", metric_name="mlogloss",
    )

    model = xgb.XGBClassifier(
        n_estimators=10000, max_depth=10, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        objective='multi:softprob', random_state=42,
        tree_method='hist', device='cuda',
        verbosity=1, callbacks=[es_callback],
    )

    print("\n  Training...")
    t0 = time.time()
    model.fit(X_train, y_train,
              eval_set=[(X_train[eval_train_idx], y_train[eval_train_idx]),
                        (X_test, y_test)],
              verbose=50)
    print(f"  Training time: {(time.time()-t0)/60:.1f} min")
    print(f"  Best iteration: {model.best_iteration}")

    model_path = MODEL_OUT / "model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"  Saved: {model_path}")

    return model_path


def step2_inference(model_path):
    print("\n" + "=" * 70)
    print("STEP 2: INFERENCE WITH RETRAINED MODEL")
    print("=" * 70)

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print(f"  {model.n_estimators} trees")

    for month_prefix, month_name, *_ in MONTHS:
        features_path = FEATURES_DIR / f"features_{month_name}_2024.csv"
        if not features_path.exists():
            print(f"  {month_name}: features not found, skipping")
            continue

        features_df = pd.read_csv(features_path)
        X = features_df[FEATURE_COLS].values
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

        csv_path = WTD_OUT / f"wtd_{month_name}_2024.csv"
        features_df.to_csv(csv_path, index=False)

        n_conf = (window_conf >= CONF_THRESH).sum()
        print(f"  {month_name}: {n_conf} confident pixels -> {csv_path.name}")


def step3_plot():
    print("\n" + "=" * 70)
    print("STEP 3: PLOT 4-PANEL FROM RETRAINED")
    print("=" * 70)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5),
                              subplot_kw={'projection': ccrs.PlateCarree()},
                              facecolor='white')
    plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.15, wspace=0.02)

    sm = None
    for idx, (month_code, month_label) in enumerate(QUARTERLY_MONTHS):
        ax = axes[idx]
        csv_path = WTD_OUT / f"wtd_{month_code}_2024.csv"
        if not csv_path.exists():
            print(f"  {month_code}: not found")
            continue

        df = pd.read_csv(csv_path)
        conf = df[df['confidence'] >= CONF_THRESH].copy()
        conf['saturated'] = conf['raw_mean_theta'] > conf['theta_s']
        data = conf[~conf['saturated']]

        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.set_aspect('auto')
        ax.set_facecolor('white')
        ax.add_feature(cfeature.LAND, facecolor='lightgrey', zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)

        if len(data) > 0:
            print(f"  {month_code}: {len(data)} pixels")
            sc = ax.scatter(data['lon'].values, data['lat'].values,
                            c=data['zb_pred'].values,
                            cmap='RdYlBu', vmin=WTD_VMIN, vmax=WTD_VMAX, s=4,
                            edgecolors='none', alpha=0.9, marker='s',
                            transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
            if sm is None:
                sm = sc

        ax.text(0.02, 0.05, f'({chr(97 + idx)}) {month_label}',
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                color='black', ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='none', alpha=0.8))
        if idx == 0:
            ax.set_yticks([-30, 0, 30, 60], crs=ccrs.PlateCarree())
            ax.set_yticklabels(['-30°', '0°', '30°', '60°'], fontsize=7)
        else:
            ax.set_yticks([])
        ax.set_xticks([-90, 0, 90], crs=ccrs.PlateCarree())
        ax.set_xticklabels(['-90°', '0°', '90°'], fontsize=7)

    if sm is not None:
        cbar_ax = fig.add_axes([0.30, 0.08, 0.40, 0.03])
        cbar = plt.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Water Table Depth (m)', fontsize=11)
        cbar.ax.tick_params(labelsize=9)

    out_path = FIG_OUT / "wtd_2024_4panel_retrained.png"
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


def step4_compare(retrained_path):
    print("\n" + "=" * 70)
    print("STEP 4: COMPARE ORIGINAL vs RETRAINED")
    print("=" * 70)

    original_path = FIG_OUT / "wtd_2024_4panel.png"
    if not original_path.exists():
        print(f"  Original not found: {original_path}")
        return

    h_orig = md5_file(original_path)
    h_retrained = md5_file(retrained_path)

    print(f"  Original:   {h_orig}  ({original_path.name})")
    print(f"  Retrained:  {h_retrained}  ({retrained_path.name})")

    if h_orig == h_retrained:
        print("\n  RESULT: IDENTICAL (byte-for-byte match)")
    else:
        print("\n  RESULT: DIFFERENT (expected — GPU training is deterministic")
        print("  only with same hardware + same XGBoost version)")
        print("\n  Checking pixel-level agreement...")

        # Compare per-month CSV pixel counts and WTD values
        for month_code, _ in QUARTERLY_MONTHS:
            orig_csv = WTD_CSV_DIR / f"wtd_{month_code}_2024.csv"
            new_csv = WTD_OUT / f"wtd_{month_code}_2024.csv"
            if not orig_csv.exists() or not new_csv.exists():
                continue

            df_orig = pd.read_csv(orig_csv)
            df_new = pd.read_csv(new_csv)

            orig_conf = df_orig[df_orig['confidence'] >= CONF_THRESH]
            new_conf = df_new[df_new['confidence'] >= CONF_THRESH]

            # Merge on grid_id
            merged = orig_conf[['grid_id', 'zb_pred']].merge(
                new_conf[['grid_id', 'zb_pred']], on='grid_id', suffixes=('_orig', '_new'))

            if len(merged) > 0:
                diff = np.abs(merged['zb_pred_orig'] - merged['zb_pred_new'])
                exact_match = (diff == 0).mean() * 100
                within_01 = (diff <= 0.1).mean() * 100
                within_02 = (diff <= 0.2).mean() * 100
                rmse = np.sqrt((diff**2).mean())

                print(f"\n  {month_code.upper()}: {len(orig_conf)} orig, {len(new_conf)} new, {len(merged)} common")
                print(f"    Exact match: {exact_match:.1f}%")
                print(f"    Within ±0.1m: {within_01:.1f}%")
                print(f"    Within ±0.2m: {within_02:.1f}%")
                print(f"    RMSE: {rmse:.3f}m")


def main():
    print("=" * 70)
    print("END-TO-END PIPELINE TEST")
    print("Retrain → Inference → Plot → Compare")
    print("=" * 70)

    t0 = time.time()

    model_path = step1_train()
    step2_inference(model_path)
    fig_path = step3_plot()
    step4_compare(fig_path)

    print(f"\n{'='*70}")
    print(f"TOTAL TIME: {(time.time()-t0)/60:.1f} min")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
