#!/usr/bin/env python3
"""Extract regional WTD statistics for validation against published values."""

import pandas as pd
import numpy as np
from pathlib import Path

# Define validation regions with bounding boxes
REGIONS = {
    # Florida Everglades (South Florida)
    'Florida_Everglades': {'lat': (25.0, 27.0), 'lon': (-81.5, -80.0)},

    'Bangladesh_Floodplain': {'lat': (22.0, 26.0), 'lon': (88.0, 92.0)},

    # Amazon Basin (central)
    'Amazon_Central': {'lat': (-5.0, 2.0), 'lon': (-70.0, -60.0)},

    'Netherlands': {'lat': (51.0, 53.5), 'lon': (3.5, 7.5)},

    # Mekong Delta (Vietnam)
    'Mekong_Delta': {'lat': (9.0, 11.0), 'lon': (105.0, 107.0)},

    # North China Plain (Yellow River)
    'North_China_Plain': {'lat': (34.0, 40.0), 'lon': (114.0, 120.0)},

    # US Gulf Coast (Louisiana/Texas)
    'US_Gulf_Coast': {'lat': (29.0, 31.0), 'lon': (-95.0, -89.0)},

    'Congo_Basin': {'lat': (-5.0, 5.0), 'lon': (15.0, 30.0)},

    # Pantanal (Brazil)
    'Pantanal': {'lat': (-20.0, -16.0), 'lon': (-58.0, -55.0)},

    # Ganges Plain (India)
    'Ganges_India': {'lat': (25.0, 28.0), 'lon': (80.0, 88.0)},

    # Mediterranean Spain (Valencia coast)
    'Mediterranean_Spain': {'lat': (38.0, 40.0), 'lon': (-1.0, 1.0)},

    # UK East Anglia (Fenlands)
    'UK_Fenlands': {'lat': (52.0, 53.0), 'lon': (-0.5, 1.0)},
}

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

csv_dir = Path('/path/to/project/Recharge_Xgboost_montzka/output/global_predictions_monthly_2024/csv')

def extract_region(df, region_bounds):
    """Extract pixels within a region's bounding box."""
    lat_min, lat_max = region_bounds['lat']
    lon_min, lon_max = region_bounds['lon']
    mask = (df['lat'] >= lat_min) & (df['lat'] <= lat_max) & \
           (df['lon'] >= lon_min) & (df['lon'] <= lon_max)
    return df[mask]

results = {}

for region_name, bounds in REGIONS.items():
    results[region_name] = {'monthly': {}, 'stats': {}}
    all_zb = []

    for month in MONTHS:
        csv_path = csv_dir / f'wtd_{month}_2024.csv'
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            region_df = extract_region(df, bounds)

            if len(region_df) > 0:
                zb_values = region_df['zb_pred'].values
                all_zb.extend(zb_values)

                results[region_name]['monthly'][month] = {
                    'n_pixels': len(region_df),
                    'median': np.median(zb_values),
                    'mean': np.mean(zb_values),
                    'std': np.std(zb_values),
                    'min': np.min(zb_values),
                    'max': np.max(zb_values),
                    'Q25': np.percentile(zb_values, 25),
                    'Q75': np.percentile(zb_values, 75),
                    'pct_below_0.5m': 100 * np.sum(zb_values < 0.5) / len(zb_values),
                    'pct_below_1m': 100 * np.sum(zb_values < 1.0) / len(zb_values),
                }

    if all_zb:
        all_zb = np.array(all_zb)
        results[region_name]['stats'] = {
            'annual_median': np.median(all_zb),
            'annual_mean': np.mean(all_zb),
            'annual_std': np.std(all_zb),
            'annual_min': np.min(all_zb),
            'annual_max': np.max(all_zb),
        }

print("=" * 100)
print("REGIONAL WTD VALIDATION STATISTICS")
print("=" * 100)

for region_name, data in results.items():
    print(f"\n{'='*80}")
    print(f"REGION: {region_name}")
    print(f"{'='*80}")

    if data['stats']:
        print(f"Annual Statistics:")
        print(f"  Median: {data['stats']['annual_median']:.2f} m")
        print(f"  Mean: {data['stats']['annual_mean']:.2f} m")
        print(f"  Std: {data['stats']['annual_std']:.2f} m")
        print(f"  Range: {data['stats']['annual_min']:.2f} - {data['stats']['annual_max']:.2f} m")

    print(f"\nMonthly Statistics:")
    print(f"{'Month':<8} {'N':>6} {'Median':>8} {'Mean':>8} {'Q25':>8} {'Q75':>8} {'<0.5m%':>8} {'<1m%':>8}")
    print("-" * 70)

    for month in MONTHS:
        if month in data['monthly']:
            m = data['monthly'][month]
            print(f"{month:<8} {m['n_pixels']:>6} {m['median']:>8.2f} {m['mean']:>8.2f} "
                  f"{m['Q25']:>8.2f} {m['Q75']:>8.2f} {m['pct_below_0.5m']:>8.1f} {m['pct_below_1m']:>8.1f}")
        else:
            print(f"{month:<8} {'--':>6}")

print("\n" + "=" * 100)
print("SEASONAL ANALYSIS")
print("=" * 100)

# Bangladesh: Monsoon (Jun-Sep) vs Dry (Nov-Apr)
if 'Bangladesh_Floodplain' in results:
    data = results['Bangladesh_Floodplain']['monthly']
    monsoon_months = ['jun', 'jul', 'aug', 'sep']
    dry_months = ['nov', 'dec', 'jan', 'feb', 'mar', 'apr']

    monsoon_medians = [data[m]['median'] for m in monsoon_months if m in data]
    dry_medians = [data[m]['median'] for m in dry_months if m in data]

    monsoon_below_05 = [data[m]['pct_below_0.5m'] for m in monsoon_months if m in data]

    if monsoon_medians and dry_medians:
        print(f"\nBangladesh Floodplain:")
        print(f"  Monsoon (Jun-Sep) median WTD: {np.mean(monsoon_medians):.2f} m")
        print(f"  Dry season (Nov-Apr) median WTD: {np.mean(dry_medians):.2f} m")
        print(f"  July median: {data.get('jul', {}).get('median', 'N/A')} m")
        print(f"  July % below 0.5m: {data.get('jul', {}).get('pct_below_0.5m', 'N/A'):.1f}%")
        print(f"  April median: {data.get('apr', {}).get('median', 'N/A')} m")

# Florida: Wet (Jun-Oct) vs Dry (Nov-May)
if 'Florida_Everglades' in results:
    data = results['Florida_Everglades']['monthly']
    wet_months = ['jun', 'jul', 'aug', 'sep', 'oct']
    dry_months = ['nov', 'dec', 'jan', 'feb', 'mar', 'apr', 'may']

    wet_medians = [data[m]['median'] for m in wet_months if m in data]
    dry_medians = [data[m]['median'] for m in dry_months if m in data]

    if wet_medians and dry_medians:
        print(f"\nFlorida Everglades:")
        print(f"  Wet season (Jun-Oct) median WTD: {np.mean(wet_medians):.2f} m")
        print(f"  Dry season (Nov-May) median WTD: {np.mean(dry_medians):.2f} m")
        for m in ['jan', 'apr', 'jul', 'oct']:
            if m in data:
                print(f"  {m.capitalize()} median: {data[m]['median']:.2f} m (Q25-Q75: {data[m]['Q25']:.2f}-{data[m]['Q75']:.2f})")

# Mediterranean: Winter wet vs Summer dry
if 'Mediterranean_Spain' in results:
    data = results['Mediterranean_Spain']['monthly']
    winter_months = ['dec', 'jan', 'feb', 'mar']
    summer_months = ['jun', 'jul', 'aug', 'sep']

    winter_medians = [data[m]['median'] for m in winter_months if m in data]
    summer_medians = [data[m]['median'] for m in summer_months if m in data]

    if winter_medians and summer_medians:
        print(f"\nMediterranean Spain (Valencia coast):")
        print(f"  Winter (Dec-Mar) median WTD: {np.mean(winter_medians):.2f} m")
        print(f"  Summer (Jun-Sep) median WTD: {np.mean(summer_medians):.2f} m")

# Amazon: Wet (Dec-May) vs Dry (Jun-Nov)
if 'Amazon_Central' in results:
    data = results['Amazon_Central']['monthly']
    wet_months = ['dec', 'jan', 'feb', 'mar', 'apr', 'may']
    dry_months = ['jun', 'jul', 'aug', 'sep', 'oct', 'nov']

    wet_medians = [data[m]['median'] for m in wet_months if m in data]
    dry_medians = [data[m]['median'] for m in dry_months if m in data]

    if wet_medians and dry_medians:
        print(f"\nAmazon Central:")
        print(f"  Wet season (Dec-May) median WTD: {np.mean(wet_medians):.2f} m")
        print(f"  Dry season (Jun-Nov) median WTD: {np.mean(dry_medians):.2f} m")

print("\n" + "=" * 100)
