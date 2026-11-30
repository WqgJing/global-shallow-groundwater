#!/usr/bin/env python
"""
Diagnostic: measure impact of 92-day vs 30-day feature normalization mismatch.

Runs inference twice with the SAME model:
  A) As-is (current: raw 30-day features)
  B) Scaled to 92-day equivalent (multiply sum/count features by 92/n_days)

Compares predictions to quantify how much the mismatch matters.
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import sys

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    FEATURES_DIR, MODEL_PATH, CONF_THRESH, WINDOW_HALF,
    MONTHS, FEATURE_COLS, BASE,
)

TRAINING_WINDOW = 92  # days

# Features that are raw sums/counts (scale with window length)
SCALE_FEATURES = ['precip_total', 'precip_days', 'net_flux', 'n_wetting']
# Features where longer window allows larger values
MAX_FEATURES = ['max_dry_spell', 'mean_dry_spell']

DAYS_IN_MONTH = {
    'jan': 31, 'feb': 29, 'mar': 31, 'apr': 30,
    'may': 31, 'jun': 30, 'jul': 31, 'aug': 31,
    'sep': 30, 'oct': 31, 'nov': 30, 'dec': 31,
}


def run_inference(X, model):
    y_pred = model.predict(X)
    proba = model.predict_proba(X)

    window_conf = np.zeros(len(y_pred))
    for i in range(len(y_pred)):
        lo = max(0, y_pred[i] - WINDOW_HALF)
        hi = min(proba.shape[1] - 1, y_pred[i] + WINDOW_HALF)
        window_conf[i] = proba[i, lo:hi+1].sum()

    zb_bins = np.arange(0.1, 10.1, 0.1)
    return zb_bins[y_pred], window_conf


def main():
    print("=" * 70)
    print("DIAGNOSTIC: 92-day vs 30-day feature normalization impact")
    print("=" * 70)

    print("\nLoading model...")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print(f"  {model.n_estimators} trees")

    scale_idx = [FEATURE_COLS.index(f) for f in SCALE_FEATURES]
    max_idx = [FEATURE_COLS.index(f) for f in MAX_FEATURES]
    print(f"  Scale features: {SCALE_FEATURES} (indices {scale_idx})")
    print(f"  Max features: {MAX_FEATURES} (indices {max_idx})")

    results = []

    for month_prefix, month_name, *_ in MONTHS:
        features_path = FEATURES_DIR / f"features_{month_name}_2024.csv"
        if not features_path.exists():
            continue

        n_days = DAYS_IN_MONTH[month_name]
        scale_factor = TRAINING_WINDOW / n_days

        features_df = pd.read_csv(features_path)

        # A) As-is (current 30-day features)
        X_asis = features_df[FEATURE_COLS].values.copy()
        zb_asis, conf_asis = run_inference(X_asis, model)

        # B) Scaled to 92-day equivalent
        X_scaled = features_df[FEATURE_COLS].values.copy()
        for idx in scale_idx:
            X_scaled[:, idx] *= scale_factor
        for idx in max_idx:
            X_scaled[:, idx] *= scale_factor
        zb_scaled, conf_scaled = run_inference(X_scaled, model)

        # Compare on confident pixels (using as-is confidence)
        conf_mask = conf_asis >= CONF_THRESH
        n_conf = conf_mask.sum()

        if n_conf == 0:
            continue

        diff = zb_scaled[conf_mask] - zb_asis[conf_mask]
        abs_diff = np.abs(diff)

        conf_mask_scaled = conf_scaled >= CONF_THRESH
        n_conf_scaled = conf_mask_scaled.sum()

        # Feature value comparison (show how different they are)
        print(f"\n{'='*70}")
        print(f"{month_name.upper()} (n_days={n_days}, scale_factor={scale_factor:.2f})")
        print(f"{'='*70}")
        print(f"  Confident pixels: {n_conf:,} (as-is) vs {n_conf_scaled:,} (scaled)")
        print(f"  Feature scaling examples (mean values):")
        for feat in SCALE_FEATURES:
            idx = FEATURE_COLS.index(feat)
            orig_mean = X_asis[conf_mask, idx].mean()
            scaled_mean = X_scaled[conf_mask, idx].mean()
            print(f"    {feat:20s}: {orig_mean:8.1f} -> {scaled_mean:8.1f}")

        print(f"\n  WTD prediction shift (on {n_conf:,} as-is confident pixels):")
        print(f"    Mean shift:    {diff.mean():+.3f} m")
        print(f"    Median shift:  {np.median(diff):+.3f} m")
        print(f"    Std of shift:  {abs_diff.std():.3f} m")
        print(f"    RMSE:          {np.sqrt((diff**2).mean()):.3f} m")
        print(f"    Exact match:   {(abs_diff == 0).mean()*100:.1f}%")
        print(f"    Within ±0.1m:  {(abs_diff <= 0.1).mean()*100:.1f}%")
        print(f"    Within ±0.2m:  {(abs_diff <= 0.2).mean()*100:.1f}%")
        print(f"    Within ±0.5m:  {(abs_diff <= 0.5).mean()*100:.1f}%")
        print(f"    > 1.0m shift:  {(abs_diff > 1.0).mean()*100:.1f}%")

        shallower = (diff < -0.05).sum()
        deeper = (diff > 0.05).sum()
        same = n_conf - shallower - deeper
        print(f"    Shallower (>0.05m): {shallower:,} ({100*shallower/n_conf:.1f}%)")
        print(f"    Deeper (>0.05m):    {deeper:,} ({100*deeper/n_conf:.1f}%)")
        print(f"    Same (±0.05m):      {same:,} ({100*same/n_conf:.1f}%)")

        results.append({
            'month': month_name,
            'n_days': n_days,
            'scale_factor': scale_factor,
            'n_conf_asis': n_conf,
            'n_conf_scaled': n_conf_scaled,
            'mean_shift': diff.mean(),
            'rmse': np.sqrt((diff**2).mean()),
            'pct_exact': (abs_diff == 0).mean()*100,
            'pct_within_02': (abs_diff <= 0.2).mean()*100,
        })

    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    df = pd.DataFrame(results)
    print(df[['month', 'n_days', 'scale_factor', 'n_conf_asis', 'n_conf_scaled',
              'mean_shift', 'rmse', 'pct_exact', 'pct_within_02']].to_string(index=False))

    print(f"\n  Overall mean RMSE: {df['rmse'].mean():.3f} m")
    print(f"  Overall mean shift: {df['mean_shift'].mean():+.3f} m")
    print(f"  If RMSE > 0.3m, normalization is a significant issue.")
    print(f"  If RMSE < 0.1m, XGBoost is robust to this mismatch.")


if __name__ == "__main__":
    main()
