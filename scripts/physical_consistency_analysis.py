"""
Comprehensive Physical Consistency Analysis of XGBoost Global WTD Predictions

Systematically evaluates:
1. Magnitude reasonableness
2. Spatial coherence
3. Climate-WTD relationships
4. Soil-WTD relationships
5. SMAP-WTD consistency
6. Temporal consistency
7. Saturation physics
8. Geographic pattern validation
9. Mass balance check
10. Anomaly detection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from scipy.spatial import cKDTree
import warnings
warnings.filterwarnings('ignore')

CSV_DIR = Path('/path/to/project/Recharge_Xgboost_montzka/output/global_predictions_monthly_2024/csv')
OUT_DIR = Path('/path/to/project/Recharge_Xgboost_montzka/output/physical_consistency_analysis')
OUT_DIR.mkdir(exist_ok=True, parents=True)

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
CONF_THRESH = 0.6

print("="*80)
print("PHYSICAL CONSISTENCY ANALYSIS OF GLOBAL WTD PREDICTIONS")
print("="*80)

print("\n[1/10] Loading data...")

all_data = {}
for month in MONTHS:
    fpath = CSV_DIR / f'wtd_{month}_2024.csv'
    df = pd.read_csv(fpath)
    df = df[df['confidence'] >= CONF_THRESH].copy()
    all_data[month] = df
    print(f"  {month}: {len(df):,} pixels (conf >= {CONF_THRESH})")

# Combine all months for global statistics
df_all = pd.concat(all_data.values(), ignore_index=True)
print(f"\nTotal observations across all months: {len(df_all):,}")

# 1. MAGNITUDE REASONABLENESS
print("\n" + "="*80)
print("[CHECK 1] MAGNITUDE REASONABLENESS")
print("="*80)

zb_stats = df_all['zb_pred'].describe(percentiles=[0.01, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99])
print("\nGlobal WTD Distribution (all months):")
print(zb_stats)

impossible = df_all[(df_all['zb_pred'] < 0) | (df_all['zb_pred'] > 10)]
print(f"\nPhysically impossible values (zb < 0 or zb > 10): {len(impossible):,} ({100*len(impossible)/len(df_all):.3f}%)")

# Expected ranges by climate zone (based on Fan et al. 2013)
# Humid tropics: 0.5-3m, Temperate: 1-5m, Arid: >5m (but often no data)
# Our model range: 0.1-10m binned

print("\nExpected WTD ranges (Fan et al. 2013):")
print("  - Humid tropics: 0.5-3m")
print("  - Temperate: 1-5m")
print("  - Arid: >5m")
print("  - River valleys/wetlands: <1m")
print(f"\nObserved median WTD: {df_all['zb_pred'].median():.2f}m")
print(f"Observed 90th percentile: {zb_stats['90%']:.2f}m")

mag_score = 100.0
if len(impossible) > 0:
    mag_score -= 50  # Major penalty for impossible values
if zb_stats['50%'] < 0.5 or zb_stats['50%'] > 5.0:
    mag_score -= 20  # Global median outside typical range

print(f"\n>>> MAGNITUDE SCORE: {mag_score:.0f}/100")

# 2. SPATIAL COHERENCE
print("\n" + "="*80)
print("[CHECK 2] SPATIAL COHERENCE")
print("="*80)

# Use January data for spatial analysis (representative)
df_jan = all_data['jan'].copy()

# Compute neighbor correlation (sample 10k points for speed)
np.random.seed(42)
if len(df_jan) > 10000:
    sample_idx = np.random.choice(len(df_jan), 10000, replace=False)
    df_sample = df_jan.iloc[sample_idx].copy()
else:
    df_sample = df_jan.copy()

# Build KDTree for nearest neighbor search
coords = df_sample[['lat', 'lon']].values
tree = cKDTree(coords)

# Find 4 nearest neighbors for each point
distances, indices = tree.query(coords, k=5)  # k=5 includes self

# Calculate correlation with mean of 4 neighbors (excluding self)
neighbor_means = []
own_values = []
for i in range(len(df_sample)):
    own_zb = df_sample.iloc[i]['zb_pred']
    neighbor_zb = df_sample.iloc[indices[i, 1:]]['zb_pred'].mean()  # Exclude self (index 0)
    own_values.append(own_zb)
    neighbor_means.append(neighbor_zb)

spatial_corr = np.corrcoef(own_values, neighbor_means)[0, 1]
print(f"\nSpatial autocorrelation (correlation with 4 nearest neighbors): r = {spatial_corr:.3f}")

# Check for unrealistic gradients (neighbors >3m apart)
max_diff = []
for i in range(len(df_sample)):
    own_zb = df_sample.iloc[i]['zb_pred']
    neighbor_zb = df_sample.iloc[indices[i, 1:]]['zb_pred'].values
    max_diff.append(np.abs(neighbor_zb - own_zb).max())

large_gradients = np.sum(np.array(max_diff) > 3.0)
print(f"Pixels with >3m difference from nearest neighbor: {large_gradients:,} ({100*large_gradients/len(df_sample):.2f}%)")

spatial_score = 100.0
if spatial_corr < 0.5:
    spatial_score -= 50  # Poor spatial coherence
elif spatial_corr < 0.7:
    spatial_score -= 20
if large_gradients / len(df_sample) > 0.1:
    spatial_score -= 20  # Too many large gradients

print(f"\n>>> SPATIAL COHERENCE SCORE: {spatial_score:.0f}/100")

# 3. CLIMATE-WTD RELATIONSHIPS
print("\n" + "="*80)
print("[CHECK 3] CLIMATE-WTD RELATIONSHIPS")
print("="*80)

# Use all months to get annual patterns
# Group by grid_id to get annual means
df_climate = df_all.groupby('grid_id').agg({
    'lat': 'first',
    'lon': 'first',
    'zb_pred': 'mean',
    'precip_total': 'sum',  # Annual total
    'et_mean': 'mean',  # Annual mean
    'aridity_index': 'mean',
    'net_flux': 'mean'
}).reset_index()

# Convert precip_total from monthly sum to annual (already summed across months)
# Actually, precip_total is already monthly total, so we sum across months for annual
# But we grouped by grid_id, so sum gives us annual

# Correlation: precip vs WTD (expect negative: more rain → shallower WT)
corr_precip = pearsonr(df_climate['precip_total'], df_climate['zb_pred'])
print(f"\nPrecipitation vs WTD: r = {corr_precip[0]:.3f}, p = {corr_precip[1]:.2e}")
print(f"  Expected: negative (more rain → shallower WT)")

# Correlation: aridity index vs WTD (expect positive: drier → deeper WT)
corr_arid = pearsonr(df_climate['aridity_index'], df_climate['zb_pred'])
print(f"Aridity index vs WTD: r = {corr_arid[0]:.3f}, p = {corr_arid[1]:.2e}")
print(f"  Expected: positive (drier → deeper WT)")

# Correlation: net flux vs WTD (P-ET, expect negative: more recharge → shallower WT)
corr_flux = pearsonr(df_climate['net_flux'], df_climate['zb_pred'])
print(f"Net flux (P-ET) vs WTD: r = {corr_flux[0]:.3f}, p = {corr_flux[1]:.2e}")
print(f"  Expected: negative (more recharge → shallower WT)")

humid = df_climate[df_climate['aridity_index'] < 0.5]
temperate = df_climate[(df_climate['aridity_index'] >= 0.5) & (df_climate['aridity_index'] < 1.5)]
arid = df_climate[df_climate['aridity_index'] >= 1.5]

print(f"\nWTD by climate zone:")
print(f"  Humid (AI < 0.5): median = {humid['zb_pred'].median():.2f}m (n={len(humid):,})")
print(f"  Temperate (0.5 ≤ AI < 1.5): median = {temperate['zb_pred'].median():.2f}m (n={len(temperate):,})")
print(f"  Arid (AI ≥ 1.5): median = {arid['zb_pred'].median():.2f}m (n={len(arid):,})")

climate_score = 100.0
if corr_precip[0] > 0:  # Wrong sign
    climate_score -= 40
elif corr_precip[0] > -0.2:  # Weak correlation
    climate_score -= 20

if corr_arid[0] < 0:  # Wrong sign
    climate_score -= 40
elif corr_arid[0] < 0.2:  # Weak correlation
    climate_score -= 20

print(f"\n>>> CLIMATE-WTD SCORE: {climate_score:.0f}/100")

# 4. SOIL-WTD RELATIONSHIPS
print("\n" + "="*80)
print("[CHECK 4] SOIL-WTD RELATIONSHIPS")
print("="*80)

# Use all data
# Correlation: alpha (pore size) vs WTD
# High alpha = sandy (large pores), expect deeper WT?
corr_alpha = pearsonr(df_all['alpha'], df_all['zb_pred'])
print(f"\nAlpha (pore size) vs WTD: r = {corr_alpha[0]:.3f}, p = {corr_alpha[1]:.2e}")

# Correlation: Ks (saturated conductivity) vs WTD
corr_ks = pearsonr(df_all['Ks'], df_all['zb_pred'])
print(f"Ks (saturated conductivity) vs WTD: r = {corr_ks[0]:.3f}, p = {corr_ks[1]:.2e}")

# Correlation: theta_s (porosity) vs WTD
corr_thetas = pearsonr(df_all['theta_s'], df_all['zb_pred'])
print(f"Theta_s (porosity) vs WTD: r = {corr_thetas[0]:.3f}, p = {corr_thetas[1]:.2e}")

sandy = df_all[df_all['alpha'] > 3.0]  # Sandy soils
loamy = df_all[(df_all['alpha'] >= 1.0) & (df_all['alpha'] <= 3.0)]
clayey = df_all[df_all['alpha'] < 1.0]

print(f"\nWTD by soil texture:")
print(f"  Sandy (alpha > 3.0): median = {sandy['zb_pred'].median():.2f}m (n={len(sandy):,})")
print(f"  Loamy (1.0 ≤ alpha ≤ 3.0): median = {loamy['zb_pred'].median():.2f}m (n={len(loamy):,})")
print(f"  Clayey (alpha < 1.0): median = {clayey['zb_pred'].median():.2f}m (n={len(clayey):,})")

# Soil score (relationships are complex, so just check for reasonable patterns)
soil_score = 100.0
# No strong expectations here, soil-WT relationship depends on climate too

print(f"\n>>> SOIL-WTD SCORE: {soil_score:.0f}/100 (exploratory)")

# 5. SMAP-WTD CONSISTENCY
print("\n" + "="*80)
print("[CHECK 5] SMAP-WTD CONSISTENCY")
print("="*80)

# Correlation: SMAP theta vs WTD (expect negative: high moisture → shallow WT)
corr_smap = pearsonr(df_all['raw_mean_theta'], df_all['zb_pred'])
print(f"\nSMAP soil moisture vs WTD: r = {corr_smap[0]:.3f}, p = {corr_smap[1]:.2e}")
print(f"  Expected: negative (high moisture → shallow WT)")

df_all['Se'] = (df_all['raw_mean_theta'] - df_all['theta_r']) / (df_all['theta_s'] - df_all['theta_r'])
df_all['Se'] = df_all['Se'].clip(0, 1.5)  # Allow slight overshoot

corr_se = pearsonr(df_all['Se'], df_all['zb_pred'])
print(f"Effective saturation (Se) vs WTD: r = {corr_se[0]:.3f}, p = {corr_se[1]:.2e}")

dry = df_all[df_all['Se'] < 0.3]
moderate = df_all[(df_all['Se'] >= 0.3) & (df_all['Se'] < 0.7)]
wet = df_all[df_all['Se'] >= 0.7]

print(f"\nWTD by soil wetness:")
print(f"  Dry (Se < 0.3): median = {dry['zb_pred'].median():.2f}m (n={len(dry):,})")
print(f"  Moderate (0.3 ≤ Se < 0.7): median = {moderate['zb_pred'].median():.2f}m (n={len(moderate):,})")
print(f"  Wet (Se ≥ 0.7): median = {wet['zb_pred'].median():.2f}m (n={len(wet):,})")

smap_score = 100.0
if corr_smap[0] > 0:  # Wrong sign!
    smap_score -= 60
elif corr_smap[0] > -0.2:  # Weak correlation
    smap_score -= 30

if wet['zb_pred'].median() > dry['zb_pred'].median():
    smap_score -= 20  # Wet soils should have shallower WT

print(f"\n>>> SMAP-WTD SCORE: {smap_score:.0f}/100")

# 6. TEMPORAL CONSISTENCY
print("\n" + "="*80)
print("[CHECK 6] TEMPORAL CONSISTENCY")
print("="*80)

# Find pixels present in all 12 months
grid_counts = df_all.groupby('grid_id').size()
persistent_grids = grid_counts[grid_counts == 12].index

df_temporal = df_all[df_all['grid_id'].isin(persistent_grids)].copy()
print(f"\nPixels present in all 12 months: {len(persistent_grids):,}")

# Calculate seasonal amplitude for each pixel
seasonal_stats = df_temporal.groupby('grid_id').agg({
    'zb_pred': ['min', 'max', 'std', 'mean']
}).reset_index()
seasonal_stats.columns = ['grid_id', 'zb_min', 'zb_max', 'zb_std', 'zb_mean']
seasonal_stats['amplitude'] = seasonal_stats['zb_max'] - seasonal_stats['zb_min']

print(f"\nSeasonal WTD variation (pixels present all 12 months):")
print(f"  Mean amplitude: {seasonal_stats['amplitude'].mean():.2f}m")
print(f"  Median amplitude: {seasonal_stats['amplitude'].median():.2f}m")
print(f"  90th percentile amplitude: {seasonal_stats['amplitude'].quantile(0.90):.2f}m")
print(f"  Max amplitude: {seasonal_stats['amplitude'].max():.2f}m")

# Check for unrealistic jumps (>3m amplitude)
large_amplitude = seasonal_stats[seasonal_stats['amplitude'] > 3.0]
print(f"\nPixels with >3m seasonal amplitude: {len(large_amplitude):,} ({100*len(large_amplitude)/len(seasonal_stats):.2f}%)")

# Expected: Most locations 0.5-2m amplitude
# Desert ephemeral streams might have larger amplitudes

temporal_score = 100.0
if seasonal_stats['amplitude'].median() > 2.5:
    temporal_score -= 20  # Too much variability
if len(large_amplitude) / len(seasonal_stats) > 0.2:
    temporal_score -= 30  # Too many large swings

print(f"\n>>> TEMPORAL CONSISTENCY SCORE: {temporal_score:.0f}/100")

# 7. SATURATION PHYSICS
print("\n" + "="*80)
print("[CHECK 7] SATURATION PHYSICS")
print("="*80)

# When theta > theta_s, WTD should be very shallow
saturated = df_all[df_all['raw_mean_theta'] > df_all['theta_s']]
near_saturated = df_all[(df_all['Se'] > 0.95) & (df_all['Se'] <= 1.0)]
dry_pixels = df_all[df_all['Se'] < 0.3]

print(f"\nPixels where SMAP θ > θs (saturated): {len(saturated):,} ({100*len(saturated)/len(df_all):.2f}%)")
print(f"  Median WTD: {saturated['zb_pred'].median():.2f}m")
print(f"  Expected: <0.5m (very shallow)")

print(f"\nPixels near saturation (0.95 < Se ≤ 1.0): {len(near_saturated):,}")
print(f"  Median WTD: {near_saturated['zb_pred'].median():.2f}m")

print(f"\nDry pixels (Se < 0.3): {len(dry_pixels):,}")
print(f"  Median WTD: {dry_pixels['zb_pred'].median():.2f}m")
print(f"  Expected: >1m (deeper)")

# Check if dry pixels have deeper WT than saturated pixels
sat_score = 100.0
if saturated['zb_pred'].median() > 1.0:
    sat_score -= 40  # Saturated pixels should have shallow WT
if dry_pixels['zb_pred'].median() < saturated['zb_pred'].median():
    sat_score -= 40  # Wrong relationship

print(f"\n>>> SATURATION PHYSICS SCORE: {sat_score:.0f}/100")

# 8. GEOGRAPHIC PATTERN VALIDATION
print("\n" + "="*80)
print("[CHECK 8] GEOGRAPHIC PATTERN VALIDATION")
print("="*80)

amazon = df_all[(df_all['lat'] >= -10) & (df_all['lat'] <= 0) & (df_all['lon'] >= -75) & (df_all['lon'] <= -50)]
congo = df_all[(df_all['lat'] >= -5) & (df_all['lat'] <= 5) & (df_all['lon'] >= 10) & (df_all['lon'] <= 30)]
coastal = df_all[np.abs(df_all['lat']) < 5]  # Near equator coasts
boreal = df_all[df_all['lat'] > 60]

print(f"\nWTD by geographic region:")
print(f"  Amazon basin: median = {amazon['zb_pred'].median():.2f}m (n={len(amazon):,})")
print(f"  Congo basin: median = {congo['zb_pred'].median():.2f}m (n={len(congo):,})")
print(f"  Coastal equatorial: median = {coastal['zb_pred'].median():.2f}m (n={len(coastal):,})")
print(f"  Boreal (>60°N): median = {boreal['zb_pred'].median():.2f}m (n={len(boreal):,})")

print("\nExpected patterns:")
print("  - Amazon/Congo: Shallow WT in floodplains (<1m), deeper on uplands")
print("  - Coastal: Generally shallow (<2m)")
print("  - Boreal: Variable, but winter values suspect (frozen ground)")

# Geographic score (qualitative)
geo_score = 100.0
if amazon['zb_pred'].median() > 2.0:
    geo_score -= 20  # Amazon should be generally shallow
if congo['zb_pred'].median() > 2.0:
    geo_score -= 20

print(f"\n>>> GEOGRAPHIC PATTERN SCORE: {geo_score:.0f}/100")

# 9. MASS BALANCE CHECK
print("\n" + "="*80)
print("[CHECK 9] MASS BALANCE CHECK")
print("="*80)

# For persistent pixels, check if WTD change correlates with net flux
# Positive net_flux (P > ET) should lead to shallower WT over time

# Get month-to-month changes for persistent pixels
df_temporal_sorted = df_temporal.sort_values(['grid_id', 'lat']).copy()  # Proxy for time ordering

month_map = {month: i for i, month in enumerate(MONTHS)}
# Need to add month column - reconstruct from original data
df_temporal_with_month = []
for month in MONTHS:
    df_month = all_data[month][all_data[month]['grid_id'].isin(persistent_grids)].copy()
    df_month['month_num'] = month_map[month]
    df_temporal_with_month.append(df_month)

df_temporal_full = pd.concat(df_temporal_with_month, ignore_index=True).sort_values(['grid_id', 'month_num'])

changes = []
for gid in persistent_grids[:1000]:  # Sample for speed
    df_pixel = df_temporal_full[df_temporal_full['grid_id'] == gid].sort_values('month_num')
    if len(df_pixel) == 12:
        zb_change = np.diff(df_pixel['zb_pred'].values)
        net_flux = df_pixel['net_flux'].values[:-1]  # Match length
        changes.append(pd.DataFrame({'zb_change': zb_change, 'net_flux': net_flux}))

if changes:
    df_changes = pd.concat(changes, ignore_index=True)
    corr_balance = pearsonr(df_changes['net_flux'], df_changes['zb_change'])
    print(f"\nNet flux (P-ET) vs WTD change (month-to-month): r = {corr_balance[0]:.3f}, p = {corr_balance[1]:.2e}")
    print(f"  Expected: negative (positive net flux → shallower WT → negative change)")

    balance_score = 100.0
    if corr_balance[0] > 0:  # Wrong sign
        balance_score -= 30
else:
    balance_score = 50.0
    print("\nInsufficient data for mass balance check")

print(f"\n>>> MASS BALANCE SCORE: {balance_score:.0f}/100")

# 10. ANOMALY DETECTION
print("\n" + "="*80)
print("[CHECK 10] ANOMALY DETECTION")
print("="*80)

anomalies = []

# 1. WTD < 0
anom1 = df_all[df_all['zb_pred'] < 0]
if len(anom1) > 0:
    anomalies.append(f"WTD < 0: {len(anom1):,} pixels")

# 2. WTD > 10m
anom2 = df_all[df_all['zb_pred'] > 10]
if len(anom2) > 0:
    anomalies.append(f"WTD > 10m: {len(anom2):,} pixels")

# 3. WTD > 5m with high SMAP moisture (>0.4)
anom3 = df_all[(df_all['zb_pred'] > 5) & (df_all['raw_mean_theta'] > 0.4)]
if len(anom3) > 0:
    anomalies.append(f"Deep WTD (>5m) + high moisture (>0.4): {len(anom3):,} pixels")

# 4. WTD < 0.3m with very low SMAP moisture (<0.1)
anom4 = df_all[(df_all['zb_pred'] < 0.3) & (df_all['raw_mean_theta'] < 0.1)]
if len(anom4) > 0:
    anomalies.append(f"Shallow WTD (<0.3m) + low moisture (<0.1): {len(anom4):,} pixels")

# 5. Large spatial gradients (from earlier)
anomalies.append(f"Large spatial gradients (>3m to neighbor): {large_gradients:,} / {len(df_sample):,} sampled")

# 6. Large temporal swings (from earlier)
if len(large_amplitude) > 0:
    anomalies.append(f"Large seasonal amplitude (>3m): {len(large_amplitude):,} pixels")

print("\nDetected anomalies:")
if anomalies:
    for a in anomalies:
        print(f"  - {a}")
else:
    print("  None")

anomaly_score = 100.0
anomaly_count = len(anom1) + len(anom2) + len(anom3) + len(anom4)
anomaly_rate = anomaly_count / len(df_all)
if anomaly_rate > 0.05:
    anomaly_score -= 50
elif anomaly_rate > 0.01:
    anomaly_score -= 20

print(f"\nTotal physical anomalies: {anomaly_count:,} ({100*anomaly_rate:.2f}%)")
print(f"\n>>> ANOMALY DETECTION SCORE: {anomaly_score:.0f}/100")

print("\n" + "="*80)
print("OVERALL PHYSICAL CONSISTENCY ASSESSMENT")
print("="*80)

scores = {
    'Magnitude Reasonableness': mag_score,
    'Spatial Coherence': spatial_score,
    'Climate-WTD Relationships': climate_score,
    'Soil-WTD Relationships': soil_score,
    'SMAP-WTD Consistency': smap_score,
    'Temporal Consistency': temporal_score,
    'Saturation Physics': sat_score,
    'Geographic Patterns': geo_score,
    'Mass Balance': balance_score,
    'Anomaly Detection': anomaly_score
}

print("\nScores by category:")
for category, score in scores.items():
    status = "PASS" if score >= 70 else "FAIL" if score < 50 else "WARN"
    print(f"  {category:30s}: {score:5.0f}/100  [{status}]")

overall_score = np.mean(list(scores.values()))
print(f"\nOVERALL CONSISTENCY SCORE: {overall_score:.1f}/100")

if overall_score >= 80:
    verdict = "HIGHLY CREDIBLE"
elif overall_score >= 70:
    verdict = "CREDIBLE"
elif overall_score >= 60:
    verdict = "MARGINAL"
else:
    verdict = "NOT CREDIBLE"

print(f"VERDICT: {verdict}")

summary_file = OUT_DIR / 'summary_scores.csv'
pd.DataFrame([scores]).to_csv(summary_file, index=False)
print(f"\nSummary saved to: {summary_file}")

print("\n" + "="*80)
print("GENERATING DIAGNOSTIC PLOTS")
print("="*80)

# Plot 1: WTD distribution histogram
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(df_all['zb_pred'], bins=50, edgecolor='black', alpha=0.7)
ax.axvline(df_all['zb_pred'].median(), color='red', linestyle='--', linewidth=2, label=f'Median: {df_all["zb_pred"].median():.2f}m')
ax.set_xlabel('Predicted WTD (m)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Global WTD Distribution (All Months)', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / 'wtd_histogram.png', dpi=150, facecolor='white')
plt.close()
print("  Saved: wtd_histogram.png")

# Plot 2: SMAP vs WTD scatter
fig, ax = plt.subplots(figsize=(10, 8))
sample_idx = np.random.choice(len(df_all), min(50000, len(df_all)), replace=False)
df_plot = df_all.iloc[sample_idx]
sc = ax.scatter(df_plot['raw_mean_theta'], df_plot['zb_pred'],
                c=df_plot['Se'], cmap='viridis', s=5, alpha=0.5, edgecolors='none')
ax.set_xlabel('SMAP Soil Moisture (m³/m³)', fontsize=12)
ax.set_ylabel('Predicted WTD (m)', fontsize=12)
ax.set_title(f'SMAP Moisture vs WTD (r={corr_smap[0]:.3f})', fontsize=14, fontweight='bold')
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label('Effective Saturation (Se)', fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / 'smap_vs_wtd.png', dpi=150, facecolor='white')
plt.close()
print("  Saved: smap_vs_wtd.png")

# Plot 3: Climate vs WTD
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]
sample_idx = np.random.choice(len(df_climate), min(20000, len(df_climate)), replace=False)
df_plot = df_climate.iloc[sample_idx]
ax.scatter(df_plot['precip_total'], df_plot['zb_pred'], s=10, alpha=0.3, edgecolors='none')
ax.set_xlabel('Annual Precipitation (mm)', fontsize=12)
ax.set_ylabel('Mean WTD (m)', fontsize=12)
ax.set_title(f'Precipitation vs WTD (r={corr_precip[0]:.3f})', fontsize=13, fontweight='bold')
ax.grid(alpha=0.3)

ax = axes[1]
ax.scatter(df_plot['aridity_index'], df_plot['zb_pred'], s=10, alpha=0.3, edgecolors='none', color='orange')
ax.set_xlabel('Aridity Index (ET/P)', fontsize=12)
ax.set_ylabel('Mean WTD (m)', fontsize=12)
ax.set_title(f'Aridity Index vs WTD (r={corr_arid[0]:.3f})', fontsize=13, fontweight='bold')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / 'climate_vs_wtd.png', dpi=150, facecolor='white')
plt.close()
print("  Saved: climate_vs_wtd.png")

# Plot 4: Seasonal variation (box plot by month)
fig, ax = plt.subplots(figsize=(14, 6))
monthly_data = [all_data[month]['zb_pred'].values for month in MONTHS]
bp = ax.boxplot(monthly_data, labels=[m.upper() for m in MONTHS], patch_artist=True)
for patch in bp['boxes']:
    patch.set_facecolor('lightblue')
ax.set_ylabel('Predicted WTD (m)', fontsize=12)
ax.set_xlabel('Month', fontsize=12)
ax.set_title('Seasonal WTD Variation (2024)', fontsize=14, fontweight='bold')
ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(OUT_DIR / 'seasonal_variation.png', dpi=150, facecolor='white')
plt.close()
print("  Saved: seasonal_variation.png")

# Plot 5: Spatial map of mean annual WTD
fig, ax = plt.subplots(figsize=(16, 8))
sc = ax.scatter(df_climate['lon'], df_climate['lat'], c=df_climate['zb_pred'],
                cmap='RdYlBu', vmin=0, vmax=3, s=3, edgecolors='none', alpha=0.8)
ax.set_xlabel('Longitude', fontsize=12)
ax.set_ylabel('Latitude', fontsize=12)
ax.set_title('Mean Annual WTD (2024)', fontsize=14, fontweight='bold')
cbar = plt.colorbar(sc, ax=ax, orientation='horizontal', pad=0.05, shrink=0.8)
cbar.set_label('WTD (m)', fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / 'spatial_mean_wtd.png', dpi=150, facecolor='white')
plt.close()
print("  Saved: spatial_mean_wtd.png")

# Plot 6: Correlation matrix
corr_vars = ['zb_pred', 'raw_mean_theta', 'Se', 'precip_total', 'aridity_index',
             'alpha', 'Ks', 'theta_s', 'net_flux']
corr_matrix = df_all[corr_vars].corr()

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax.set_xticks(range(len(corr_vars)))
ax.set_yticks(range(len(corr_vars)))
ax.set_xticklabels(corr_vars, rotation=45, ha='right')
ax.set_yticklabels(corr_vars)
for i in range(len(corr_vars)):
    for j in range(len(corr_vars)):
        text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                      ha='center', va='center', color='black', fontsize=9)
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Correlation', fontsize=11)
ax.set_title('Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'correlation_matrix.png', dpi=150, facecolor='white')
plt.close()
print("  Saved: correlation_matrix.png")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print(f"All outputs saved to: {OUT_DIR}")
print("="*80)
