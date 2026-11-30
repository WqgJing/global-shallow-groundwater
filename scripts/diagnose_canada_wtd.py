#!/usr/bin/env python
"""
Diagnose why Canada shows shallow WTD in annual mean.
Check:
1. How many months of data per pixel
2. Which months have data (seasonal bias?)
3. SMAP soil moisture values
4. Comparison with other high-latitude regions
"""

import numpy as np
import pandas as pd
from pathlib import Path

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

BASE = Path(__file__).resolve().parent.parent
PRED_DIR = BASE / "output/global_predictions_monthly_2024/csv"

CONF_THRESH = 0.6

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

def main():
    print("=" * 70)
    print("DIAGNOSE CANADA SHALLOW WTD")
    print("=" * 70)

    # Load all months and track which months each pixel has data
    pixel_data = {}

    for i, month in enumerate(MONTHS):
        csv_path = PRED_DIR / f"wtd_{month}_2024.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        conf = df[df['confidence'] >= CONF_THRESH].copy()
        conf['saturated'] = conf['raw_mean_theta'] > conf['theta_s']
        conf = conf[~conf['saturated']]

        for _, row in conf.iterrows():
            gid = row['grid_id']
            if gid not in pixel_data:
                pixel_data[gid] = {
                    'lat': row['lat'],
                    'lon': row['lon'],
                    'months': [],
                    'zb_values': [],
                    'theta_values': [],
                    'theta_s': row['theta_s']
                }
            pixel_data[gid]['months'].append(month)
            pixel_data[gid]['zb_values'].append(row['zb_pred'])
            pixel_data[gid]['theta_values'].append(row['raw_mean_theta'])

    results = []
    for gid, data in pixel_data.items():
        results.append({
            'lat': data['lat'],
            'lon': data['lon'],
            'n_months': len(data['months']),
            'months_list': ','.join(data['months']),
            'mean_zb': np.mean(data['zb_values']),
            'mean_theta': np.mean(data['theta_values']),
            'theta_s': data['theta_s'],
            'has_winter': any(m in data['months'] for m in ['dec', 'jan', 'feb']),
            'has_summer': any(m in data['months'] for m in ['jun', 'jul', 'aug']),
        })

    df = pd.DataFrame(results)

    # Define Canada region (lat > 45, lon -140 to -50)
    canada = df[(df['lat'] > 45) & (df['lon'] > -140) & (df['lon'] < -50)]

    # Define other high-latitude regions for comparison
    scandinavia = df[(df['lat'] > 55) & (df['lon'] > 5) & (df['lon'] < 30)]
    russia = df[(df['lat'] > 50) & (df['lon'] > 30) & (df['lon'] < 140)]

    tropics = df[(df['lat'] > -23) & (df['lat'] < 23)]

    print("\n" + "=" * 70)
    print("REGIONAL COMPARISON")
    print("=" * 70)

    for name, region in [('Canada (lat>45, lon:-140 to -50)', canada),
                         ('Scandinavia (lat>55, lon:5-30)', scandinavia),
                         ('Russia (lat>50, lon:30-140)', russia),
                         ('Tropics (lat:-23 to 23)', tropics)]:
        if len(region) == 0:
            print(f"\n{name}: No data")
            continue

        print(f"\n{name}:")
        print(f"  Pixels: {len(region)}")
        print(f"  Mean WTD: {region['mean_zb'].mean():.2f} ± {region['mean_zb'].std():.2f} m")
        print(f"  Mean θ: {region['mean_theta'].mean():.3f}")
        print(f"  Mean θs: {region['theta_s'].mean():.3f}")
        print(f"  θ/θs ratio: {(region['mean_theta']/region['theta_s']).mean():.2f}")
        print(f"  Avg months with data: {region['n_months'].mean():.1f}")
        print(f"  Has winter data: {region['has_winter'].sum()} ({100*region['has_winter'].mean():.1f}%)")
        print(f"  Has summer data: {region['has_summer'].sum()} ({100*region['has_summer'].mean():.1f}%)")

    print("\n" + "=" * 70)
    print("CANADA DETAILED ANALYSIS")
    print("=" * 70)

    if len(canada) > 0:
        print("\nMonths with data in Canada:")
        month_counts = {m: 0 for m in MONTHS}
        for months_str in canada['months_list']:
            for m in months_str.split(','):
                month_counts[m] += 1

        for m in MONTHS:
            pct = 100 * month_counts[m] / len(canada) if len(canada) > 0 else 0
            bar = '█' * int(pct / 5)
            print(f"  {m:3s}: {month_counts[m]:5d} ({pct:5.1f}%) {bar}")

        # WTD distribution by number of months
        print("\nWTD by data availability:")
        for n in sorted(canada['n_months'].unique()):
            subset = canada[canada['n_months'] == n]
            print(f"  {n} months: {len(subset):4d} pixels, mean WTD = {subset['mean_zb'].mean():.2f} m")

        # Check if pixels with more months have different WTD
        few_months = canada[canada['n_months'] <= 6]
        many_months = canada[canada['n_months'] > 6]

        print(f"\n  Pixels with ≤6 months: {len(few_months)}, mean WTD = {few_months['mean_zb'].mean():.2f} m")
        print(f"  Pixels with >6 months: {len(many_months)}, mean WTD = {many_months['mean_zb'].mean():.2f} m")

        summer_only = canada[canada['has_summer'] & ~canada['has_winter']]
        year_round = canada[canada['has_summer'] & canada['has_winter']]

        print(f"\n  Summer-only pixels: {len(summer_only)}, mean WTD = {summer_only['mean_zb'].mean():.2f} m" if len(summer_only) > 0 else "  Summer-only: 0 pixels")
        print(f"  Year-round pixels: {len(year_round)}, mean WTD = {year_round['mean_zb'].mean():.2f} m" if len(year_round) > 0 else "  Year-round: 0 pixels")

        print("\nSoil moisture in Canada:")
        print(f"  Mean SMAP θ: {canada['mean_theta'].mean():.3f}")
        print(f"  Mean θs: {canada['theta_s'].mean():.3f}")
        print(f"  θ/θs ratio: {(canada['mean_theta']/canada['theta_s']).mean():.2f}")

        high_theta = canada[canada['mean_theta'] > 0.4]
        print(f"\n  High moisture pixels (θ > 0.4): {len(high_theta)} ({100*len(high_theta)/len(canada):.1f}%)")
        if len(high_theta) > 0:
            print(f"    Mean WTD: {high_theta['mean_zb'].mean():.2f} m")

    print("\n" + "=" * 70)
    print("DIAGNOSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
