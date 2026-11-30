#!/usr/bin/env python3
"""
Analyze seasonal patterns in WTD predictions to identify regions
with physically plausible hydrological behavior.
"""

import pandas as pd
import numpy as np
from pathlib import Path

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

# Define validation regions with bounding boxes and expected hydrology
REGIONS = {
    'Florida_Everglades': {
        'lat': (25.0, 27.0), 'lon': (-81.5, -80.0),
        'wet_months': ['jun', 'jul', 'aug', 'sep', 'oct'],
        'dry_months': ['nov', 'dec', 'jan', 'feb', 'mar', 'apr', 'may'],
        'expected': 'Shallow in wet season, deeper in dry season'
    },
    'Bangladesh_Floodplain': {
        'lat': (22.0, 26.0), 'lon': (88.0, 92.0),
        'wet_months': ['jun', 'jul', 'aug', 'sep'],
        'dry_months': ['nov', 'dec', 'jan', 'feb', 'mar', 'apr', 'may'],
        'expected': 'Very shallow during monsoon (Jul-Aug), deeper pre-monsoon'
    },
    'Amazon_Central': {
        'lat': (-5.0, 2.0), 'lon': (-70.0, -60.0),
        'wet_months': ['dec', 'jan', 'feb', 'mar', 'apr', 'may'],
        'dry_months': ['jun', 'jul', 'aug', 'sep', 'oct', 'nov'],
        'expected': 'Shallower in wet season, deeper in dry season'
    },
    'Mekong_Delta': {
        'lat': (9.0, 11.0), 'lon': (105.0, 107.0),
        'wet_months': ['may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov'],
        'dry_months': ['dec', 'jan', 'feb', 'mar', 'apr'],
        'expected': 'Very shallow post-flood (Sep-Nov), deeper in dry season'
    },
    'Congo_Basin': {
        'lat': (-5.0, 5.0), 'lon': (15.0, 30.0),
        'wet_months': ['mar', 'apr', 'may', 'sep', 'oct', 'nov'],
        'dry_months': ['jun', 'jul', 'aug', 'dec', 'jan', 'feb'],
        'expected': 'Relatively stable, bimodal rainfall'
    },
    'US_Gulf_Coast': {
        'lat': (29.0, 31.0), 'lon': (-95.0, -89.0),
        'wet_months': ['dec', 'jan', 'feb', 'mar', 'apr', 'may'],
        'dry_months': ['jun', 'jul', 'aug', 'sep', 'oct', 'nov'],
        'expected': 'Shallower in winter/spring, deeper in summer (high ET)'
    },
    'Pantanal_Brazil': {
        'lat': (-20.0, -16.0), 'lon': (-58.0, -55.0),
        'wet_months': ['oct', 'nov', 'dec', 'jan', 'feb', 'mar'],
        'dry_months': ['apr', 'may', 'jun', 'jul', 'aug', 'sep'],
        'expected': 'Shallow in wet season (flooding), deep in dry season'
    },
    'Sundarbans_Delta': {
        'lat': (21.5, 22.5), 'lon': (88.5, 89.5),
        'wet_months': ['jun', 'jul', 'aug', 'sep'],
        'dry_months': ['nov', 'dec', 'jan', 'feb', 'mar', 'apr', 'may'],
        'expected': 'Very shallow during monsoon, deeper pre-monsoon'
    },
    'Louisiana_Wetlands': {
        'lat': (29.0, 30.5), 'lon': (-93.0, -89.0),
        'wet_months': ['dec', 'jan', 'feb', 'mar', 'apr', 'may'],
        'dry_months': ['jun', 'jul', 'aug', 'sep', 'oct', 'nov'],
        'expected': 'Shallower winter, deeper summer'
    },
    'SE_Asia_Monsoon': {
        'lat': (10.0, 20.0), 'lon': (100.0, 110.0),
        'wet_months': ['may', 'jun', 'jul', 'aug', 'sep', 'oct'],
        'dry_months': ['nov', 'dec', 'jan', 'feb', 'mar', 'apr'],
        'expected': 'Shallow during monsoon, deeper in dry season'
    },
    'Orinoco_Llanos': {
        'lat': (6.0, 10.0), 'lon': (-72.0, -66.0),
        'wet_months': ['apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct'],
        'dry_months': ['nov', 'dec', 'jan', 'feb', 'mar'],
        'expected': 'Shallow in wet season, deeper in dry season'
    },
    'Parana_Floodplain': {
        'lat': (-34.0, -28.0), 'lon': (-60.0, -56.0),
        'wet_months': ['oct', 'nov', 'dec', 'jan', 'feb', 'mar'],
        'dry_months': ['apr', 'may', 'jun', 'jul', 'aug', 'sep'],
        'expected': 'Shallow in wet season, deeper in dry season'
    },
}

csv_dir = Path('/path/to/project/Recharge_Xgboost_montzka/output/global_predictions_monthly_2024/csv')

def extract_region(df, region_bounds):
    """Extract pixels within a region's bounding box."""
    lat_min, lat_max = region_bounds['lat']
    lon_min, lon_max = region_bounds['lon']
    mask = (df['lat'] >= lat_min) & (df['lat'] <= lat_max) & \
           (df['lon'] >= lon_min) & (df['lon'] <= lon_max)
    return df[mask]

def analyze_pattern_quality(monthly_medians, wet_months, dry_months):
    """
    Analyze if the seasonal pattern is physically plausible.
    Returns quality score and assessment.
    """
    wet_values = [monthly_medians.get(m) for m in wet_months if m in monthly_medians]
    dry_values = [monthly_medians.get(m) for m in dry_months if m in monthly_medians]

    if not wet_values or not dry_values:
        return 0, "Insufficient data"

    wet_values = [v for v in wet_values if v is not None]
    dry_values = [v for v in dry_values if v is not None]

    if not wet_values or not dry_values:
        return 0, "Insufficient data"

    wet_mean = np.mean(wet_values)
    dry_mean = np.mean(dry_values)
    wet_std = np.std(wet_values)
    dry_std = np.std(dry_values)

    # Check for correct direction (wet should be shallower)
    direction_correct = wet_mean < dry_mean

    # Check for smooth transitions (low month-to-month variance)
    all_values = list(monthly_medians.values())
    month_to_month_changes = [abs(all_values[i+1] - all_values[i]) for i in range(len(all_values)-1)]
    max_jump = max(month_to_month_changes)
    mean_jump = np.mean(month_to_month_changes)

    median_val = np.median(all_values)
    max_deviation = max([abs(v - median_val) for v in all_values])

    score = 0
    issues = []

    if direction_correct:
        score += 30
    else:
        issues.append(f"Wrong direction: wet={wet_mean:.2f}m > dry={dry_mean:.2f}m")

    seasonal_amplitude = abs(dry_mean - wet_mean)
    if seasonal_amplitude > 0.2:
        score += 20
    else:
        issues.append(f"Weak seasonality: amplitude={seasonal_amplitude:.2f}m")

    if max_jump < 3.0:
        score += 25
    else:
        issues.append(f"Large jump: max={max_jump:.2f}m")

    if mean_jump < 1.0:
        score += 15
    else:
        issues.append(f"High variability: mean_jump={mean_jump:.2f}m")

    if wet_std < 0.5 and dry_std < 1.0:
        score += 10
    else:
        issues.append(f"Within-season variance: wet_std={wet_std:.2f}, dry_std={dry_std:.2f}")

    if score >= 70:
        assessment = "GOOD - Physically plausible"
    elif score >= 50:
        assessment = "MODERATE - Some concerns"
    else:
        assessment = "POOR - Likely artifacts"

    return score, assessment, issues, {
        'wet_mean': wet_mean,
        'dry_mean': dry_mean,
        'seasonal_amplitude': seasonal_amplitude,
        'max_jump': max_jump,
        'direction_correct': direction_correct
    }

print("=" * 120)
print("SEASONAL PATTERN QUALITY ANALYSIS")
print("=" * 120)

results = {}
good_regions = []

for region_name, config in REGIONS.items():
    monthly_data = {}
    monthly_medians = {}
    monthly_pct_shallow = {}
    total_pixels = 0

    for month in MONTHS:
        csv_path = csv_dir / f'wtd_{month}_2024.csv'
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            region_df = extract_region(df, config)

            if len(region_df) > 0:
                zb = region_df['zb_pred'].values
                monthly_medians[month] = np.median(zb)
                monthly_pct_shallow[month] = 100 * np.sum(zb < 0.5) / len(zb)
                monthly_data[month] = {
                    'n': len(region_df),
                    'median': np.median(zb),
                    'mean': np.mean(zb),
                    'std': np.std(zb),
                    'Q25': np.percentile(zb, 25),
                    'Q75': np.percentile(zb, 75),
                    'pct_below_05': 100 * np.sum(zb < 0.5) / len(zb),
                    'pct_below_1': 100 * np.sum(zb < 1.0) / len(zb),
                }
                total_pixels += len(region_df)

    if len(monthly_medians) < 10:
        continue

    score, assessment, issues, stats = analyze_pattern_quality(
        monthly_medians, config['wet_months'], config['dry_months']
    )

    results[region_name] = {
        'monthly_data': monthly_data,
        'monthly_medians': monthly_medians,
        'score': score,
        'assessment': assessment,
        'issues': issues,
        'stats': stats,
        'total_pixels': total_pixels // 12,
        'config': config
    }

    if score >= 60:
        good_regions.append(region_name)

sorted_regions = sorted(results.items(), key=lambda x: x[1]['score'], reverse=True)

print(f"\n{'Region':<25} {'Score':>6} {'Assessment':<30} {'Wet Mean':>10} {'Dry Mean':>10} {'Amplitude':>10}")
print("-" * 100)

for region_name, data in sorted_regions:
    stats = data['stats']
    print(f"{region_name:<25} {data['score']:>6} {data['assessment']:<30} "
          f"{stats['wet_mean']:>10.2f} {stats['dry_mean']:>10.2f} {stats['seasonal_amplitude']:>10.2f}")

print("\n" + "=" * 120)
print("DETAILED ANALYSIS OF GOOD REGIONS (Score >= 60)")
print("=" * 120)

for region_name in good_regions:
    data = results[region_name]
    config = data['config']

    print(f"\n{'='*80}")
    print(f"REGION: {region_name}")
    print(f"Expected pattern: {config['expected']}")
    print(f"Score: {data['score']}/100 - {data['assessment']}")
    print(f"Average pixels per month: {data['total_pixels']}")
    print(f"{'='*80}")

    print(f"\n{'Month':<8} {'N':>6} {'Median':>8} {'Q25':>8} {'Q75':>8} {'<0.5m%':>8} {'<1m%':>8}")
    print("-" * 60)

    for month in MONTHS:
        if month in data['monthly_data']:
            m = data['monthly_data'][month]
            print(f"{month:<8} {m['n']:>6} {m['median']:>8.2f} {m['Q25']:>8.2f} "
                  f"{m['Q75']:>8.2f} {m['pct_below_05']:>8.1f} {m['pct_below_1']:>8.1f}")

    print(f"\nSeasonal Statistics:")
    stats = data['stats']
    print(f"  Wet season ({', '.join(config['wet_months'])}): mean = {stats['wet_mean']:.2f} m")
    print(f"  Dry season ({', '.join(config['dry_months'])}): mean = {stats['dry_mean']:.2f} m")
    print(f"  Seasonal amplitude: {stats['seasonal_amplitude']:.2f} m")
    print(f"  Direction correct: {stats['direction_correct']}")

    if data['issues']:
        print(f"\nIssues detected:")
        for issue in data['issues']:
            print(f"  - {issue}")

print("\n" + "=" * 120)
print("REGIONS SUITABLE FOR VALIDATION (Score >= 60)")
print("=" * 120)
print(f"\nGood regions: {good_regions}")

# Print summary statistics for good regions
print("\n\nSUMMARY FOR VALIDATION REPORT:")
print("=" * 120)

for region_name in good_regions:
    data = results[region_name]
    config = data['config']
    monthly = data['monthly_data']
    stats = data['stats']

    print(f"\n{region_name}:")
    print(f"  Expected: {config['expected']}")

    wettest_month = min(data['monthly_medians'].items(), key=lambda x: x[1])
    driest_month = max(data['monthly_medians'].items(), key=lambda x: x[1])

    print(f"  Wettest month: {wettest_month[0].capitalize()} (median {wettest_month[1]:.2f} m)")
    print(f"  Driest month: {driest_month[0].capitalize()} (median {driest_month[1]:.2f} m)")
    print(f"  Seasonal amplitude: {stats['seasonal_amplitude']:.2f} m")

    wet_months_data = [(m, monthly[m]) for m in config['wet_months'] if m in monthly]
    dry_months_data = [(m, monthly[m]) for m in config['dry_months'] if m in monthly]

    if wet_months_data:
        peak_wet = min(wet_months_data, key=lambda x: x[1]['median'])
        print(f"  Peak wet season ({peak_wet[0].capitalize()}): median {peak_wet[1]['median']:.2f} m, "
              f"{peak_wet[1]['pct_below_05']:.0f}% below 0.5m, {peak_wet[1]['pct_below_1']:.0f}% below 1m")

    if dry_months_data:
        peak_dry = max(dry_months_data, key=lambda x: x[1]['median'])
        print(f"  Peak dry season ({peak_dry[0].capitalize()}): median {peak_dry[1]['median']:.2f} m, "
              f"IQR {peak_dry[1]['Q25']:.2f}-{peak_dry[1]['Q75']:.2f} m")
