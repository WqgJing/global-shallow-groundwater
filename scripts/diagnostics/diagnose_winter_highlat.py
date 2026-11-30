#!/usr/bin/env python
"""
Diagnose why high-latitude winter pixels show shallow GW predictions.
These areas should be frozen - why is the model predicting shallow GW?
"""

import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path('/path/to/project/Recharge_Xgboost_montzka')
PRED_DIR = BASE / 'output/global_predictions_monthly_2024'
FEAT_DIR = BASE / 'output/global_features_monthly_2024'

CONF_THRESH = 0.6
HIGH_LAT_THRESH = 50  # Latitude threshold for "high latitude"

def analyze_month(month):
    """Analyze high-latitude predictions for a month."""
    print(f"\n{'='*70}")
    print(f"MONTH: {month.upper()}")
    print(f"{'='*70}")

    pred_csv = PRED_DIR / f'wtd_{month}_2024.csv'
    feat_csv = FEAT_DIR / f'features_{month}_2024.csv'

    if not pred_csv.exists():
        print(f"  Predictions not found")
        return None

    pred = pd.read_csv(pred_csv)
    feat = pd.read_csv(feat_csv)

    conf = pred[pred['confidence'] >= CONF_THRESH].copy()
    print(f"Total confident pixels: {len(conf)}")

    highlat = conf[conf['lat'].abs() >= HIGH_LAT_THRESH]
    print(f"High latitude (|lat| >= {HIGH_LAT_THRESH}): {len(highlat)}")

    if len(highlat) == 0:
        return None

    print(f"\nLatitude breakdown (confident shallow GW):")
    for lat_min in [50, 55, 60, 65]:
        lat_max = lat_min + 5
        band = highlat[(highlat['lat'].abs() >= lat_min) & (highlat['lat'].abs() < lat_max)]
        if len(band) > 0:
            print(f"  |lat| {lat_min}-{lat_max}: {len(band)} pixels, mean zb={band['zb_pred'].mean():.2f}m")

    very_high = highlat[highlat['lat'].abs() >= 60]
    print(f"\nVery high latitude (|lat| >= 60): {len(very_high)}")

    if len(very_high) > 0:
        print(f"  Mean zb_pred: {very_high['zb_pred'].mean():.2f} m")
        print(f"  Mean confidence: {very_high['confidence'].mean():.3f}")

        print(f"\n  Northern vs Southern hemisphere:")
        north = very_high[very_high['lat'] >= 60]
        south = very_high[very_high['lat'] <= -60]
        print(f"    North (lat >= 60): {len(north)} pixels")
        print(f"    South (lat <= -60): {len(south)} pixels")

        if len(north) > 0:
            print(f"\n  Sample Northern high-lat pixels:")
            sample = north.nlargest(5, 'lat')[['lat', 'lon', 'zb_pred', 'confidence']]
            print(sample.to_string(index=False))

    # Now merge with features to understand WHY
    print(f"\n--- Feature Analysis for High-Lat Pixels ---")

    if 'grid_id' in pred.columns and 'grid_id' in feat.columns:
        highlat_gids = highlat['grid_id'].values
        highlat_feat = feat[feat['grid_id'].isin(highlat_gids)]

        if len(highlat_feat) > 0:
            key_features = ['raw_mean_theta', 'mean', 'std', 'Q05', 'Q75',
                           'dryness_ratio', 'aridity_index', 'precip_total',
                           'theta_s', 'theta_r', 'alpha', 'n_vg', 'Ks']

            available_features = [f for f in key_features if f in highlat_feat.columns]

            print(f"\nHigh-lat feature statistics:")
            for feat_name in available_features:
                vals = highlat_feat[feat_name].values
                print(f"  {feat_name:20s}: mean={np.nanmean(vals):.4f}, std={np.nanstd(vals):.4f}")

            print(f"\nComparison: High-lat vs All pixels")
            for feat_name in available_features[:6]:
                highlat_mean = highlat_feat[feat_name].mean()
                all_mean = feat[feat_name].mean()
                diff = highlat_mean - all_mean
                print(f"  {feat_name:20s}: highlat={highlat_mean:.4f}, all={all_mean:.4f}, diff={diff:+.4f}")

    # Check for theta > theta_s issue
    if 'raw_mean_theta' in pred.columns and 'theta_s' in pred.columns:
        highlat_theta = highlat['raw_mean_theta'].values
        highlat_theta_s = highlat['theta_s'].values
        exceeds = highlat_theta > highlat_theta_s
        print(f"\nTheta > theta_s: {exceeds.sum()} / {len(highlat)} ({100*exceeds.mean():.1f}%)")

    return {
        'month': month,
        'total_confident': len(conf),
        'highlat_confident': len(highlat),
        'highlat_mean_zb': highlat['zb_pred'].mean() if len(highlat) > 0 else np.nan,
    }


def main():
    print("="*70)
    print("WINTER HIGH-LATITUDE SHALLOW GW DIAGNOSIS")
    print("="*70)

    winter_months = ['jan', 'feb', 'dec']
    summer_months = ['jul', 'aug']  # For comparison

    results = []

    print("\n" + "="*70)
    print("WINTER MONTHS (should have frozen ground at high latitudes)")
    print("="*70)

    for month in winter_months:
        result = analyze_month(month)
        if result:
            results.append(result)

    print("\n" + "="*70)
    print("SUMMER MONTHS (for comparison)")
    print("="*70)

    for month in summer_months:
        result = analyze_month(month)
        if result:
            results.append(result)

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    if results:
        df = pd.DataFrame(results)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
