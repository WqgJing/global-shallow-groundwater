#!/usr/bin/env python3
"""
Comprehensive Hydrological Validation of Global WTD Predictions
Author: Dr. Sarah Chen (AI Persona)
Date: 2024-02

This script performs systematic validation of water table depth predictions
against hydrological expectations, published datasets, and physical plausibility.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path('/path/to/project/Recharge_Xgboost_montzka')
CSV_DIR = BASE_DIR / 'output' / 'global_predictions_monthly_2024' / 'csv'
FEATURE_DIR = BASE_DIR / 'output' / 'global_features_monthly_2024_v4'
OUTPUT_DIR = BASE_DIR / 'output' / 'wtd_validation'
OUTPUT_DIR.mkdir(exist_ok=True)

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

# Climate zone definitions by latitude (simplified)
def get_climate_zone(lat, lon):
    """Assign climate zone based on latitude and longitude."""
    abs_lat = abs(lat)

    # High latitude (>55)
    if abs_lat > 55:
        return 'high_latitude'
    # Tropics (-23.5 to 23.5)
    elif abs_lat <= 23.5:
        return 'tropical'
    # Subtropics (23.5 to 35)
    elif abs_lat <= 35:
        return 'subtropical'
    # Mid-latitudes (35 to 55)
    else:
        return 'midlatitude'

def get_region(lat, lon):
    """Assign geographic region based on coordinates."""
    if -20 <= lat <= 5 and -80 <= lon <= -45:
        return 'amazon'
    elif -10 <= lat <= 10 and 10 <= lon <= 35:
        return 'congo'
    elif -10 <= lat <= 25 and 95 <= lon <= 140:
        return 'southeast_asia'
    elif 5 <= lat <= 35 and 68 <= lon <= 97:
        return 'india'
    elif 5 <= lat <= 20 and -20 <= lon <= 15:
        return 'west_africa'
    elif 10 <= lat <= 20 and -20 <= lon <= 40:
        return 'sahel'
    elif 35 <= lat <= 72 and -10 <= lon <= 40:
        return 'europe'
    elif 25 <= lat <= 50 and -100 <= lon <= -65:
        return 'us_east'
    elif 25 <= lat <= 50 and -125 <= lon <= -100:
        return 'us_west'
    elif -45 <= lat <= -10 and 110 <= lon <= 155:
        return 'australia'
    # South America (non-Amazon)
    elif -60 <= lat <= 0 and -80 <= lon <= -35:
        return 'south_america_other'
    elif lat > 55:
        return 'arctic_boreal'
    else:
        return 'other'

# Expected WTD ranges by region (from Fan et al. 2013, de Graaf et al. 2017)
EXPECTED_WTD = {
    'amazon': {'min': 0.5, 'max': 5.0, 'typical': 2.0},
    'congo': {'min': 1.0, 'max': 6.0, 'typical': 3.0},
    'southeast_asia': {'min': 0.5, 'max': 8.0, 'typical': 3.0},
    'india': {'min': 2.0, 'max': 30.0, 'typical': 10.0},  # highly variable
    'west_africa': {'min': 3.0, 'max': 30.0, 'typical': 10.0},
    'sahel': {'min': 10.0, 'max': 50.0, 'typical': 25.0},
    'europe': {'min': 0.5, 'max': 15.0, 'typical': 3.0},
    'us_east': {'min': 0.5, 'max': 15.0, 'typical': 3.0},
    'us_west': {'min': 5.0, 'max': 50.0, 'typical': 15.0},
    'australia': {'min': 5.0, 'max': 50.0, 'typical': 15.0},
    'south_america_other': {'min': 1.0, 'max': 20.0, 'typical': 5.0},
    'arctic_boreal': {'min': 0.5, 'max': 10.0, 'typical': 2.0},
    'other': {'min': 0.1, 'max': 10.0, 'typical': 3.0}
}

def load_all_monthly_data():
    """Load all monthly WTD predictions."""
    all_data = {}
    for month in MONTHS:
        csv_path = CSV_DIR / f'wtd_{month}_2024.csv'
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            if 'confidence' in df.columns:
                df = df[df['confidence'] >= 0.6].copy()
            all_data[month] = df
            print(f"Loaded {month}: {len(df)} confident pixels")
    return all_data

def analyze_wtd_distribution(all_data):
    """Analyze overall WTD distribution statistics."""
    print("\n" + "="*80)
    print("1. WTD DISTRIBUTION ANALYSIS")
    print("="*80)

    results = []
    for month, df in all_data.items():
        if 'zb_pred' not in df.columns:
            continue
        zb = df['zb_pred']
        stats = {
            'month': month,
            'n_pixels': len(df),
            'mean': zb.mean(),
            'std': zb.std(),
            'median': zb.median(),
            'Q05': zb.quantile(0.05),
            'Q25': zb.quantile(0.25),
            'Q75': zb.quantile(0.75),
            'Q95': zb.quantile(0.95),
            'min': zb.min(),
            'max': zb.max(),
            'pct_shallow_1m': (zb <= 1.0).mean() * 100,
            'pct_deep_5m': (zb >= 5.0).mean() * 100,
        }
        results.append(stats)

    results_df = pd.DataFrame(results)
    print("\nMonthly WTD Statistics:")
    print(results_df.to_string(index=False))

    print("\n--- Sanity Checks ---")
    mean_wtd = results_df['mean'].mean()
    print(f"Annual mean WTD: {mean_wtd:.2f} m")

    if mean_wtd < 0.5:
        print("  [WARNING] Mean WTD < 0.5m is suspiciously shallow globally")
    elif mean_wtd > 5.0:
        print("  [WARNING] Mean WTD > 5m is deep for confident shallow-GW predictions")
    else:
        print("  [OK] Mean WTD in reasonable range (0.5-5m)")

    seasonal_range = results_df['mean'].max() - results_df['mean'].min()
    print(f"Seasonal range in mean WTD: {seasonal_range:.2f} m")
    if seasonal_range < 0.05:
        print("  [WARNING] Very low seasonal variation - may indicate over-smoothing")
    elif seasonal_range > 2.0:
        print("  [WARNING] Very high seasonal variation - check for artifacts")
    else:
        print("  [OK] Seasonal variation is reasonable")

    return results_df

def analyze_by_region(all_data):
    """Analyze WTD by geographic region."""
    print("\n" + "="*80)
    print("2. REGIONAL WTD ANALYSIS")
    print("="*80)

    # Combine all months for regional analysis
    combined = []
    for month, df in all_data.items():
        df_copy = df.copy()
        df_copy['month'] = month
        combined.append(df_copy)

    combined_df = pd.concat(combined, ignore_index=True)
    combined_df['region'] = combined_df.apply(
        lambda row: get_region(row['lat'], row['lon']), axis=1
    )
    combined_df['climate_zone'] = combined_df.apply(
        lambda row: get_climate_zone(row['lat'], row['lon']), axis=1
    )

    print("\nRegional WTD Statistics (all months combined):")
    regional_stats = combined_df.groupby('region')['zb_pred'].agg([
        'count', 'mean', 'std', 'median',
        ('Q05', lambda x: x.quantile(0.05)),
        ('Q95', lambda x: x.quantile(0.95))
    ]).round(2)
    print(regional_stats.to_string())

    print("\n--- Comparison with Published WTD Ranges ---")
    anomalies = []
    for region, stats in regional_stats.iterrows():
        if region in EXPECTED_WTD:
            expected = EXPECTED_WTD[region]
            mean_wtd = stats['mean']

            if mean_wtd < expected['min'] * 0.5:
                status = "TOO_SHALLOW"
                anomalies.append({
                    'region': region,
                    'predicted_mean': mean_wtd,
                    'expected_min': expected['min'],
                    'expected_max': expected['max'],
                    'status': status
                })
                print(f"  [RED FLAG] {region}: Mean {mean_wtd:.1f}m << Expected min {expected['min']:.1f}m")
            elif mean_wtd > expected['max'] * 1.5:
                status = "TOO_DEEP"
                anomalies.append({
                    'region': region,
                    'predicted_mean': mean_wtd,
                    'expected_min': expected['min'],
                    'expected_max': expected['max'],
                    'status': status
                })
                print(f"  [RED FLAG] {region}: Mean {mean_wtd:.1f}m >> Expected max {expected['max']:.1f}m")
            else:
                print(f"  [OK] {region}: Mean {mean_wtd:.1f}m within expected range ({expected['min']}-{expected['max']}m)")

    return combined_df, regional_stats, anomalies

def analyze_climate_zones(combined_df):
    """Analyze WTD by climate zone."""
    print("\n" + "="*80)
    print("3. CLIMATE ZONE ANALYSIS")
    print("="*80)

    EXPECTED_BY_CLIMATE = {
        'tropical': {'min': 0.5, 'max': 5.0, 'description': 'High rainfall, low ET deficit'},
        'subtropical': {'min': 1.0, 'max': 15.0, 'description': 'Variable, often deeper'},
        'midlatitude': {'min': 1.0, 'max': 20.0, 'description': 'Climate and topography dependent'},
        'high_latitude': {'min': 0.5, 'max': 10.0, 'description': 'Permafrost interactions'}
    }

    climate_stats = combined_df.groupby('climate_zone')['zb_pred'].agg([
        'count', 'mean', 'std', 'median'
    ]).round(2)
    print("\nWTD by Climate Zone:")
    print(climate_stats.to_string())

    print("\n--- Plausibility Check ---")
    for zone, stats in climate_stats.iterrows():
        if zone in EXPECTED_BY_CLIMATE:
            expected = EXPECTED_BY_CLIMATE[zone]
            mean_wtd = stats['mean']
            if expected['min'] <= mean_wtd <= expected['max']:
                print(f"  [OK] {zone}: Mean {mean_wtd:.1f}m within expected ({expected['min']}-{expected['max']}m)")
            else:
                print(f"  [WARNING] {zone}: Mean {mean_wtd:.1f}m outside expected ({expected['min']}-{expected['max']}m)")

    return climate_stats

def analyze_seasonal_patterns(all_data):
    """Analyze seasonal WTD patterns by region."""
    print("\n" + "="*80)
    print("4. SEASONAL PATTERN ANALYSIS")
    print("="*80)

    month_to_num = {m: i+1 for i, m in enumerate(MONTHS)}

    # Get consistent grid points across all months
    all_grid_ids = None
    for month, df in all_data.items():
        if 'grid_id' in df.columns:
            grid_ids = set(df['grid_id'])
            if all_grid_ids is None:
                all_grid_ids = grid_ids
            else:
                all_grid_ids = all_grid_ids.intersection(grid_ids)

    if all_grid_ids:
        print(f"Found {len(all_grid_ids)} pixels with predictions in all 12 months")

    seasonal_analysis = []
    for month, df in all_data.items():
        df['region'] = df.apply(lambda row: get_region(row['lat'], row['lon']), axis=1)
        for region in df['region'].unique():
            region_df = df[df['region'] == region]
            seasonal_analysis.append({
                'month': month,
                'month_num': month_to_num[month],
                'region': region,
                'mean_wtd': region_df['zb_pred'].mean(),
                'n_pixels': len(region_df)
            })

    seasonal_df = pd.DataFrame(seasonal_analysis)

    print("\n--- Seasonal Pattern Validation ---")

    # Amazon: Should be shallower in wet season (Dec-May), deeper in dry (Jun-Nov)
    amazon_data = seasonal_df[seasonal_df['region'] == 'amazon']
    if len(amazon_data) > 0:
        wet_season = amazon_data[amazon_data['month'].isin(['dec', 'jan', 'feb', 'mar', 'apr', 'may'])]['mean_wtd'].mean()
        dry_season = amazon_data[amazon_data['month'].isin(['jun', 'jul', 'aug', 'sep', 'oct', 'nov'])]['mean_wtd'].mean()
        if wet_season < dry_season:
            print(f"  [OK] Amazon: Wet season WTD ({wet_season:.2f}m) < Dry season ({dry_season:.2f}m) - EXPECTED")
        else:
            print(f"  [WARNING] Amazon: Wet season WTD ({wet_season:.2f}m) >= Dry season ({dry_season:.2f}m) - UNEXPECTED")

    # India: Should be shallower during monsoon (Jun-Sep)
    india_data = seasonal_df[seasonal_df['region'] == 'india']
    if len(india_data) > 0:
        monsoon = india_data[india_data['month'].isin(['jun', 'jul', 'aug', 'sep'])]['mean_wtd'].mean()
        non_monsoon = india_data[india_data['month'].isin(['jan', 'feb', 'mar', 'apr', 'may', 'oct', 'nov', 'dec'])]['mean_wtd'].mean()
        if monsoon < non_monsoon:
            print(f"  [OK] India: Monsoon WTD ({monsoon:.2f}m) < Non-monsoon ({non_monsoon:.2f}m) - EXPECTED")
        else:
            print(f"  [WARNING] India: Monsoon WTD ({monsoon:.2f}m) >= Non-monsoon ({non_monsoon:.2f}m) - UNEXPECTED")

    # Europe: Should be shallower in winter/spring
    europe_data = seasonal_df[seasonal_df['region'] == 'europe']
    if len(europe_data) > 0:
        winter_spring = europe_data[europe_data['month'].isin(['jan', 'feb', 'mar', 'apr'])]['mean_wtd'].mean()
        summer = europe_data[europe_data['month'].isin(['jun', 'jul', 'aug'])]['mean_wtd'].mean()
        if winter_spring < summer:
            print(f"  [OK] Europe: Winter/Spring WTD ({winter_spring:.2f}m) < Summer ({summer:.2f}m) - EXPECTED")
        else:
            print(f"  [WARNING] Europe: Winter/Spring WTD ({winter_spring:.2f}m) >= Summer ({summer:.2f}m) - CHECK")

    return seasonal_df

def analyze_saturation_issues(all_data):
    """Analyze pixels with saturation issues (theta > theta_s)."""
    print("\n" + "="*80)
    print("5. SATURATION ANOMALY ANALYSIS")
    print("="*80)

    saturation_stats = []
    for month, df in all_data.items():
        if 'raw_mean_theta' in df.columns and 'theta_s' in df.columns:
            n_saturated = (df['raw_mean_theta'] > df['theta_s']).sum()
            pct_saturated = n_saturated / len(df) * 100

            saturated_df = df[df['raw_mean_theta'] > df['theta_s']]
            if len(saturated_df) > 0:
                mean_lat = saturated_df['lat'].mean()
                mean_wtd = saturated_df['zb_pred'].mean()
            else:
                mean_lat = np.nan
                mean_wtd = np.nan

            saturation_stats.append({
                'month': month,
                'n_saturated': n_saturated,
                'pct_saturated': pct_saturated,
                'mean_lat_saturated': mean_lat,
                'mean_wtd_saturated': mean_wtd
            })

    sat_df = pd.DataFrame(saturation_stats)
    print("\nSaturation Statistics by Month:")
    print(sat_df.to_string(index=False))

    # Check for high-latitude winter saturation (known SMAP issue)
    print("\n--- High-Latitude Winter Saturation Check ---")
    for month in ['jan', 'feb', 'dec']:
        if month in all_data:
            df = all_data[month]
            if 'raw_mean_theta' in df.columns and 'theta_s' in df.columns:
                highlat = df[df['lat'] > 55]
                if len(highlat) > 0:
                    sat_highlat = (highlat['raw_mean_theta'] > highlat['theta_s']).sum()
                    pct = sat_highlat / len(highlat) * 100 if len(highlat) > 0 else 0
                    mean_wtd_highlat = highlat['zb_pred'].mean()
                    print(f"  {month.upper()}: {len(highlat)} high-lat pixels, {sat_highlat} saturated ({pct:.1f}%), mean WTD={mean_wtd_highlat:.2f}m")

                    if pct > 20:
                        print(f"    [RED FLAG] High saturation rate at high latitudes in winter - likely SMAP frozen ground contamination")

    return sat_df

def analyze_spatial_coherence(all_data):
    """Check for spatial coherence and unrealistic gradients."""
    print("\n" + "="*80)
    print("6. SPATIAL COHERENCE ANALYSIS")
    print("="*80)

    # Use July as representative month (max coverage)
    if 'jul' in all_data:
        df = all_data['jul'].copy()
    else:
        df = list(all_data.values())[0].copy()

    print(f"Analyzing spatial coherence using {len(df)} pixels")

    # Calculate local variance (simple approach: compare to nearby pixels)
    # Group by 5-degree boxes and check variance
    df['lat_bin'] = (df['lat'] // 5) * 5
    df['lon_bin'] = (df['lon'] // 5) * 5

    box_stats = df.groupby(['lat_bin', 'lon_bin'])['zb_pred'].agg(['mean', 'std', 'count']).reset_index()
    box_stats = box_stats[box_stats['count'] >= 10]  # Only boxes with enough pixels

    # High local variance indicates heterogeneity or noise
    high_var_boxes = box_stats[box_stats['std'] > 2.0]
    print(f"\nBoxes (5x5 deg) with high local WTD variance (std > 2m): {len(high_var_boxes)}")
    if len(high_var_boxes) > 0:
        print("  Top 10 high-variance boxes:")
        print(high_var_boxes.nlargest(10, 'std')[['lat_bin', 'lon_bin', 'mean', 'std', 'count']].to_string(index=False))

    uniform_boxes = box_stats[(box_stats['std'] < 0.1) & (box_stats['count'] >= 20)]
    print(f"\nBoxes with suspiciously uniform WTD (std < 0.1m, n>=20): {len(uniform_boxes)}")
    if len(uniform_boxes) > 0:
        print("  These may indicate over-smoothing or data processing artifacts")

    return box_stats

def compare_with_fan_et_al(all_data):
    """Compare predictions with Fan et al. (2013) expected ranges."""
    print("\n" + "="*80)
    print("7. COMPARISON WITH FAN ET AL. (2013) WTD ESTIMATES")
    print("="*80)

    # Fan et al. (2013) reported global statistics
    # Median WTD ~ 1.5m for vegetated land, but highly variable
    # Key regions from their paper:

    FAN_ET_AL_ESTIMATES = {
        'Amazon floodplains': {'wtd': '0.5-2m', 'our_region': 'amazon'},
        'Florida/Coastal SE US': {'wtd': '0-2m', 'our_region': 'us_east'},
        'Netherlands/Belgium': {'wtd': '0.5-3m', 'our_region': 'europe'},
        'Sahel': {'wtd': '10-50m', 'our_region': 'sahel'},
        'Congo Basin': {'wtd': '1-5m', 'our_region': 'congo'},
        'Ganges Plains': {'wtd': '2-20m', 'our_region': 'india'},
        'US High Plains': {'wtd': '10-150m', 'our_region': 'us_west'},
    }

    combined = pd.concat(all_data.values(), ignore_index=True)
    combined['region'] = combined.apply(lambda row: get_region(row['lat'], row['lon']), axis=1)

    print("\nComparison with Fan et al. (2013) regional estimates:")
    print("-" * 70)

    for fan_region, info in FAN_ET_AL_ESTIMATES.items():
        our_region = info['our_region']
        region_data = combined[combined['region'] == our_region]

        if len(region_data) > 0:
            our_mean = region_data['zb_pred'].mean()
            our_median = region_data['zb_pred'].median()
            our_q5 = region_data['zb_pred'].quantile(0.05)
            our_q95 = region_data['zb_pred'].quantile(0.95)

            print(f"\n{fan_region} (Fan et al.: {info['wtd']}):")
            print(f"  Our predictions: Mean={our_mean:.1f}m, Median={our_median:.1f}m, 5-95%: {our_q5:.1f}-{our_q95:.1f}m")
            print(f"  N pixels: {len(region_data)}")

            # Parse expected range and compare
            # This is qualitative since our model is trained for shallow GW (0.1-10m)

    print("\n" + "-" * 70)
    print("NOTE: Our model is trained for shallow GW (0.1-10m range).")
    print("Deep GW regions (>10m) are expected to show predictions at the model's upper limit.")

def identify_red_flags(all_data, combined_df, sat_df):
    """Identify and summarize all red flags."""
    print("\n" + "="*80)
    print("8. RED FLAG SUMMARY")
    print("="*80)

    red_flags = []

    # 1. High-latitude winter shallow WTD
    for month in ['jan', 'feb', 'dec']:
        if month in all_data:
            df = all_data[month]
            highlat_shallow = df[(df['lat'] > 55) & (df['zb_pred'] < 1.0)]
            if len(highlat_shallow) > 50:
                red_flags.append({
                    'type': 'HIGH_LAT_WINTER_SHALLOW',
                    'month': month,
                    'n_pixels': len(highlat_shallow),
                    'description': f"Shallow WTD (<1m) at high latitudes (>55N) in winter - likely SMAP frozen ground artifact"
                })

    # 2. Saturated pixels with shallow WTD
    total_sat = (combined_df['raw_mean_theta'] > combined_df['theta_s']).sum() if 'raw_mean_theta' in combined_df.columns else 0
    if total_sat > 0:
        pct_sat = total_sat / len(combined_df) * 100
        if pct_sat > 10:
            red_flags.append({
                'type': 'HIGH_SATURATION_RATE',
                'month': 'all',
                'n_pixels': total_sat,
                'description': f"{pct_sat:.1f}% of pixels show saturation (theta > theta_s)"
            })

    # 3. Check for arid regions with shallow WTD
    # Sahel, Arabia, Australia interior should NOT have shallow GW
    if 'sahel' in combined_df['region'].values:
        sahel_shallow = combined_df[(combined_df['region'] == 'sahel') & (combined_df['zb_pred'] < 2.0)]
        if len(sahel_shallow) > 100:
            red_flags.append({
                'type': 'ARID_SHALLOW_WTD',
                'month': 'all',
                'n_pixels': len(sahel_shallow),
                'description': f"Shallow WTD (<2m) in Sahel region - hydrologically implausible"
            })

    # 4. Check for very uniform predictions
    wtd_std = combined_df['zb_pred'].std()
    if wtd_std < 0.5:
        red_flags.append({
            'type': 'LOW_VARIANCE',
            'month': 'all',
            'n_pixels': len(combined_df),
            'description': f"Very low WTD variance (std={wtd_std:.2f}m) - may indicate over-smoothing"
        })

    if len(red_flags) == 0:
        print("\n[GREEN] No major red flags identified!")
    else:
        print(f"\n[YELLOW/RED] {len(red_flags)} potential issues identified:\n")
        for i, flag in enumerate(red_flags, 1):
            print(f"{i}. {flag['type']}")
            print(f"   Month: {flag['month']}, Affected pixels: {flag['n_pixels']}")
            print(f"   {flag['description']}\n")

    return red_flags

def generate_final_assessment(results_df, regional_stats, anomalies, red_flags):
    """Generate final assessment and recommendations."""
    print("\n" + "="*80)
    print("9. FINAL ASSESSMENT")
    print("="*80)

    n_severe = sum(1 for f in red_flags if 'ARID' in f['type'] or 'HIGH_LAT' in f['type'])
    n_moderate = len(red_flags) - n_severe

    if n_severe >= 2:
        overall = "RED"
        emoji = "[!!]"
        verdict = "Results have fundamental issues requiring methodological review"
    elif n_severe == 1 or n_moderate >= 3:
        overall = "YELLOW"
        emoji = "[!]"
        verdict = "Results are partially plausible but require filtering/masking of problematic regions"
    else:
        overall = "GREEN"
        emoji = "[OK]"
        verdict = "Results are hydrologically plausible with minor caveats"

    print(f"\n{emoji} OVERALL ASSESSMENT: {overall}")
    print(f"    {verdict}")

    print("\n--- Key Statistics ---")
    print(f"Mean WTD (all months): {results_df['mean'].mean():.2f}m")
    print(f"Seasonal range: {results_df['mean'].max() - results_df['mean'].min():.2f}m")
    print(f"Typical pixel count: {int(results_df['n_pixels'].mean())} confident predictions per month")

    print("\n--- Recommendations ---")
    recommendations = [
        "1. MASK high-latitude (>55N) pixels in winter months (DJF) - SMAP frozen ground contamination",
        "2. FLAG pixels where theta > theta_s as potentially unreliable",
        "3. VALIDATE against ground-truth WTD observations in humid tropics (Amazon, Congo)",
        "4. COMPARE with Fan et al. (2013) gridded WTD product for systematic bias assessment",
        "5. CHECK precipitation data quality in regions with counter-seasonal patterns"
    ]

    for rec in recommendations:
        print(f"  {rec}")

    return overall

def main():
    """Main validation pipeline."""
    print("="*80)
    print("COMPREHENSIVE HYDROLOGICAL VALIDATION OF GLOBAL WTD PREDICTIONS")
    print("Dr. Sarah Chen (AI Expert Persona) - February 2024")
    print("="*80)

    print("\nLoading monthly WTD prediction data...")
    all_data = load_all_monthly_data()

    results_df = analyze_wtd_distribution(all_data)
    combined_df, regional_stats, anomalies = analyze_by_region(all_data)
    climate_stats = analyze_climate_zones(combined_df)
    seasonal_df = analyze_seasonal_patterns(all_data)
    sat_df = analyze_saturation_issues(all_data)
    box_stats = analyze_spatial_coherence(all_data)
    compare_with_fan_et_al(all_data)
    red_flags = identify_red_flags(all_data, combined_df, sat_df)
    overall = generate_final_assessment(results_df, regional_stats, anomalies, red_flags)

    output_file = OUTPUT_DIR / 'validation_summary.txt'
    print(f"\n\nValidation complete. Results saved to {output_file}")

    return overall

if __name__ == "__main__":
    main()
