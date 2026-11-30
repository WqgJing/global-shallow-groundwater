#!/usr/bin/env python
"""
Step 0: Train XGBoost on existing NPZ training data with normalized features.

Loads pre-generated training NPZs, normalizes window-dependent features
to per-day rates (dividing by 92-day training window), then trains XGBoost.

This ensures feature scale matches inference (which normalizes by n_days).
"""

import numpy as np
import pickle
from pathlib import Path
import sys
import time

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASE, FEATURE_COLS

TRAINING_DATA_DIR = Path("/path/to/project/forward_sensitivity_lib/output/training_data_global_montzka")
MODEL_OUT = BASE / "output/model_normalized"
MODEL_OUT.mkdir(parents=True, exist_ok=True)

TRAINING_WINDOW = 92  # days
EXCLUDE_YEARS = [2023]

# v2 filter thresholds
ALPHA_THRESH = 3.5
PRECIP_THRESH = 100  # Will be adjusted for normalized scale
ZB_BIN_THRESH = 20

# Features to normalize to per-day rates
NORM_BY_WINDOW = ['precip_total', 'precip_days', 'net_flux',
                  'max_dry_spell', 'mean_dry_spell']
NORM_BY_OBS = ['n_wetting']


def main():
    import xgboost as xgb

    print("=" * 70)
    print("STEP 0: TRAIN XGBOOST (NORMALIZED FEATURES)")
    print(f"  Normalizing window-dependent features by /{TRAINING_WINDOW}")
    print("=" * 70)

    site_dirs = sorted([d for d in TRAINING_DATA_DIR.iterdir()
                        if d.is_dir() and (d / 'training_data.npz').exists()])
    print(f"Found {len(site_dirs)} sites")

    X_list, zb_bin_list, site_id_list, year_list = [], [], [], []

    for i, site_dir in enumerate(site_dirs):
        data = np.load(site_dir / 'training_data.npz')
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

    print(f"  Samples: {len(X)}, Features: {len(feature_names)}")
    print(f"  Feature order: {feature_names}")

    assert feature_names == FEATURE_COLS, \
        f"Feature mismatch!\n  NPZ: {feature_names}\n  Config: {FEATURE_COLS}"
    print("  Feature order matches config: OK")

    valid = ~np.isnan(X).any(axis=1) & ~np.isinf(X).any(axis=1)
    X, zb_bin, site_id, year = X[valid], zb_bin[valid], site_id[valid], year[valid]
    print(f"  Valid: {len(X)}")

    # NORMALIZE: divide window-dependent features by training window length
    print(f"\n  Normalizing features by /{TRAINING_WINDOW} days:")
    for feat_name in NORM_BY_WINDOW:
        idx = feature_names.index(feat_name)
        before_mean = np.mean(X[:, idx])
        X[:, idx] /= TRAINING_WINDOW
        after_mean = np.mean(X[:, idx])
        print(f"    {feat_name:20s}: {before_mean:8.2f} -> {after_mean:8.4f} (per day)")

    # n_wetting: normalize by typical obs count in 92-day window
    # SMAPization: 3-day revisit, 20% miss -> ~25 obs per 92 days
    # Use actual observation count if available, otherwise estimate
    # For simplicity, normalize by window days (same as others)
    for feat_name in NORM_BY_OBS:
        idx = feature_names.index(feat_name)
        before_mean = np.mean(X[:, idx])
        X[:, idx] /= TRAINING_WINDOW
        after_mean = np.mean(X[:, idx])
        print(f"    {feat_name:20s}: {before_mean:8.2f} -> {after_mean:8.4f} (per day)")

    # v2 FILTER (on normalized scale)
    alpha_idx = feature_names.index('alpha')
    precip_idx = feature_names.index('precip_total')

    # precip_total is now per-day: threshold was 100mm over 92 days = ~1.09 mm/day
    precip_thresh_normalized = PRECIP_THRESH / TRAINING_WINDOW

    arid_sandy_shallow = (
        (X[:, alpha_idx] >= ALPHA_THRESH) &
        (X[:, precip_idx] < precip_thresh_normalized) &
        (zb_bin < ZB_BIN_THRESH)
    )
    n_removed = arid_sandy_shallow.sum()
    print(f"\n  v2 filter (normalized): alpha>={ALPHA_THRESH}, "
          f"precip<{precip_thresh_normalized:.2f} mm/day, zb<2m")
    print(f"  Removed: {n_removed} ({100*n_removed/len(X):.2f}%)")

    keep = ~arid_sandy_shallow
    X, zb_bin, site_id = X[keep], zb_bin[keep], site_id[keep]
    print(f"  After filter: {len(X)}")

    # TRAIN/TEST SPLIT (by site)
    unique_sites = np.unique(site_id)
    np.random.seed(42)
    np.random.shuffle(unique_sites)
    n_test = max(1, int(len(unique_sites) * 0.2))
    test_sites = set(unique_sites[:n_test])

    train_mask = ~np.isin(site_id, list(test_sites))
    X_train, y_train = X[train_mask], zb_bin[train_mask]
    X_test, y_test = X[~train_mask], zb_bin[~train_mask]
    print(f"\n  Train: {len(X_train)}, Test: {len(X_test)}")

    EVAL_SIZE = 500000
    np.random.seed(123)
    eval_train_idx = np.random.choice(len(X_train), min(EVAL_SIZE, len(X_train)), replace=False)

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

    y_pred_test = model.predict(X_test)
    from sklearn.metrics import accuracy_score
    acc = accuracy_score(y_test, y_pred_test)
    within_2 = np.mean(np.abs(y_pred_test - y_test) <= 2)
    zb_pred = (y_pred_test * 0.1) + 0.1
    zb_true = (y_test * 0.1) + 0.1
    rmse = np.sqrt(np.mean((zb_pred - zb_true)**2))
    print(f"\n  Test accuracy: {acc*100:.1f}%")
    print(f"  Within ±0.2m: {within_2*100:.1f}%")
    print(f"  RMSE: {rmse:.3f}m")

    print("\nDone!")


if __name__ == "__main__":
    main()
