#!/usr/bin/env python
"""
Generate monthly WTD maps for all 12 months of 2024.
1-month features -> 1-month WTD prediction.

Data sources:
- SMAP: parquet (full year)
- GLDAS: parquet (full year)
- Soil: soil_global_montzka.csv
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy import stats
from scipy.spatial import cKDTree
from pathlib import Path
import sys
import glob
import warnings
warnings.filterwarnings('ignore')

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data/global"
MODEL_PATH = BASE / "output/xgboost_model_global_montzka/model.pkl"
SOIL_CSV = DATA_DIR / "soil_global_montzka.csv"
OUT_DIR = BASE / "output/global_monthly_wtd_2024"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_OBS = 3
CONF_THRESH = 0.6
WINDOW_HALF = 2

MONTHS = [
    ('2024-01', 'jan'), ('2024-02', 'feb'), ('2024-03', 'mar'),
    ('2024-04', 'apr'), ('2024-05', 'may'), ('2024-06', 'jun'),
    ('2024-07', 'jul'), ('2024-08', 'aug'), ('2024-09', 'sep'),
    ('2024-10', 'oct'), ('2024-11', 'nov'), ('2024-12', 'dec'),
]


def load_all_smap():
    """Load SMAP data for 2024 from parquet."""
    print("\n[1] Loading SMAP data from parquet...")
    smap = pd.read_parquet(DATA_DIR / "smap_2024_full.parquet")
    smap['date'] = pd.to_datetime(smap['date'])
    print(f"  Loaded: {len(smap)} rows, {smap['date'].min()} to {smap['date'].max()}")
    return smap


def load_all_gldas():
    """Load GLDAS data for 2024 from parquet."""
    print("\n[2] Loading GLDAS data from parquet...")
    gldas = pd.read_parquet(DATA_DIR / "gldas_2024_full.parquet")
    gldas['date'] = pd.to_datetime(gldas['date'])
    print(f"  Loaded: {len(gldas)} rows, {gldas['date'].min()} to {gldas['date'].max()}")
    return gldas


def extract_features(grid_id, smap_groups, gldas_groups, grid_coords, soil_tree, soil_params):
    """Extract 31 features for one pixel."""
    try:
        pixel_smap = smap_groups.get_group(grid_id)
    except KeyError:
        return None
    try:
        pixel_gldas = gldas_groups.get_group(grid_id)
    except KeyError:
        return None

    lat = grid_coords.loc[grid_id, 'lat']
    lon = grid_coords.loc[grid_id, 'lon']

    dist, idx = soil_tree.query([lat, lon])
    if dist > 0.5:
        return None
    theta_s, theta_r, alpha, n_vg, Ks = soil_params[idx]
    if not np.isfinite(alpha) or alpha <= 0:
        return None

    smap_am = pixel_smap[['date', 'soil_moisture_am']].dropna()
    smap_pm = pixel_smap[['date', 'soil_moisture_pm']].dropna()
    if len(smap_am) >= len(smap_pm):
        theta = smap_am['soil_moisture_am'].values
        dates = pd.to_datetime(smap_am['date']).values
    else:
        theta = smap_pm['soil_moisture_pm'].values
        dates = pd.to_datetime(smap_pm['date']).values

    if len(theta) < MIN_OBS:
        return None

    day0 = dates.min()
    days_obs = ((dates - day0) / np.timedelta64(1, 'D')).astype(int)

    denom = max(theta_s - theta_r, 0.01)
    Se = np.clip((theta - theta_r) / denom, 0, 1)

    features = {'lat': lat, 'lon': lon}

    features['Q05'] = np.percentile(Se, 5)
    features['Q10'] = np.percentile(Se, 10)
    features['Q25'] = np.percentile(Se, 25)
    features['Q75'] = np.percentile(Se, 75)
    features['mean'] = np.mean(Se)
    features['std'] = np.std(Se)
    features['range'] = np.ptp(Se)
    features['CV'] = features['std'] / features['mean'] if features['mean'] > 0.01 else 0
    features['skewness'] = stats.skew(Se) if features['std'] > 0.001 else 0.0

    if len(Se) > 3:
        Se_centered = Se - features['mean']
        var = np.var(Se)
        if var > 1e-10:
            autocorr_sum = 0
            autocorr_count = 0
            for i in range(len(Se) - 1):
                if days_obs[i+1] - days_obs[i] <= 5:
                    autocorr_sum += Se_centered[i] * Se_centered[i+1]
                    autocorr_count += 1
            features['autocorr_lag1'] = autocorr_sum / (autocorr_count * var) if autocorr_count > 0 else 0.0
        else:
            features['autocorr_lag1'] = 0.0
    else:
        features['autocorr_lag1'] = 0.0

    n_wetting = 0
    for i in range(len(theta) - 1):
        dt = days_obs[i+1] - days_obs[i]
        if dt > 0 and (theta[i+1] - theta[i]) / dt > 0.01:
            n_wetting += 1
    features['n_wetting'] = n_wetting

    if len(Se) >= 2:
        dSe = np.diff(Se)
        drydowns = dSe[dSe < 0]
        features['drydown_slope'] = np.mean(drydowns) if len(drydowns) > 0 else 0.0
    else:
        features['drydown_slope'] = 0.0

    features['raw_mean_theta'] = np.mean(theta)
    features['dryness_ratio'] = features['raw_mean_theta'] / theta_s if theta_s > 0.01 else 0

    qsurf_mm = pixel_gldas['qsurf_mm'].values
    tp_mm = pixel_gldas['Tp_mm'].values if 'Tp_mm' in pixel_gldas.columns else np.zeros(len(pixel_gldas))

    precip = -qsurf_mm.copy()
    precip[precip < 0] = 0
    features['precip_total'] = np.sum(precip)
    features['precip_days'] = np.sum(precip > 0)
    features['precip_mean'] = np.mean(precip[precip > 0]) if np.sum(precip > 0) > 0 else 0

    et = qsurf_mm.copy()
    et[et < 0] = 0
    features['et_mean'] = np.mean(et)

    is_dry = precip <= 0
    dry_spells = []
    spell = 0
    for d in is_dry:
        if d:
            spell += 1
        else:
            if spell > 0:
                dry_spells.append(spell)
            spell = 0
    if spell > 0:
        dry_spells.append(spell)
    features['max_dry_spell'] = max(dry_spells) if dry_spells else 0
    features['mean_dry_spell'] = np.mean(dry_spells) if dry_spells else 0

    features['net_flux'] = np.sum(qsurf_mm)
    features['qsurf_std'] = np.std(qsurf_mm)
    features['tp_mean'] = np.mean(tp_mm)
    features['tp_std'] = np.std(tp_mm)
    features['tp_max'] = np.max(tp_mm)
    features['aridity_index'] = features['et_mean'] / (features['precip_mean'] + 0.01)

    features['theta_s'] = theta_s
    features['theta_r'] = theta_r
    features['alpha'] = alpha
    features['n_vg'] = n_vg
    features['Ks'] = Ks

    return features


def run_inference(features_df, model):
    """Run XGBoost inference."""
    feature_cols = [
        'Q05', 'Q10', 'Q25', 'Q75', 'mean', 'std', 'range', 'CV', 'skewness',
        'autocorr_lag1', 'n_wetting', 'drydown_slope',
        'raw_mean_theta', 'dryness_ratio', 'aridity_index',
        'precip_total', 'precip_days', 'precip_mean', 'et_mean',
        'max_dry_spell', 'mean_dry_spell', 'net_flux', 'qsurf_std',
        'tp_mean', 'tp_std', 'tp_max',
        'theta_s', 'theta_r', 'alpha', 'n_vg', 'Ks'
    ]
    X = features_df[feature_cols].values
    y_pred = model.predict(X)
    proba = model.predict_proba(X)

    window_conf = np.zeros(len(y_pred))
    for i in range(len(y_pred)):
        lo = max(0, y_pred[i] - WINDOW_HALF)
        hi = min(proba.shape[1] - 1, y_pred[i] + WINDOW_HALF)
        window_conf[i] = proba[i, lo:hi+1].sum()

    zb_bins = np.arange(0.1, 10.1, 0.1)
    return zb_bins[y_pred], window_conf


def plot_satellite_map(df, month_str, out_path):
    """Plot satellite basemap."""
    conf = df[df['confidence'] >= CONF_THRESH]

    fig = plt.figure(figsize=(16, 10))
    ax = plt.axes(projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor='#1a1a2e', zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor='#0a0a1a', zorder=0)
    ax.coastlines(color='#444444', linewidth=0.3, zorder=2)

    if len(conf) > 0:
        sc = ax.scatter(
            conf['lon'], conf['lat'], c=conf['zb_pred'],
            s=3, cmap='viridis_r', vmin=0, vmax=5, alpha=0.8,
            transform=ccrs.PlateCarree(), zorder=3
        )
        cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
        cbar.set_label('Water Table Depth (m)', fontsize=12)

    ax.set_title(f'Predicted Water Table Depth - {month_str}\n'
                 f'Confident pixels (≥{CONF_THRESH}): {len(conf):,}', fontsize=14)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#0a0a1a')
    plt.close()


def main():
    print("=" * 70)
    print("MONTHLY WTD PREDICTION - 2024 (12 MONTHS)")
    print("=" * 70)

    smap = load_all_smap()
    gldas = load_all_gldas()

    print("\n[3] Loading Montzka soil...")
    soil = pd.read_csv(SOIL_CSV)
    soil_valid = soil.dropna(subset=['alpha', 'n', 'theta_s', 'theta_r', 'Ks'])
    soil_coords = np.column_stack([soil_valid['lat'].values, soil_valid['lon'].values])
    soil_tree = cKDTree(soil_coords)
    soil_params = soil_valid[['theta_s', 'theta_r', 'alpha', 'n', 'Ks']].values
    print(f"  {len(soil_valid)} grid points with valid soil")

    print("\n[4] Loading XGBoost model...")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print(f"  {model.n_estimators} trees")

    grid_coords = smap.groupby('grid_id')[['lat', 'lon']].first()

    results_summary = []

    for month_prefix, month_name in MONTHS:
        print(f"\n{'='*70}")
        print(f"MONTH: {month_name.upper()} ({month_prefix})")
        print("=" * 70)

        smap_month = smap[smap['date'].dt.strftime('%Y-%m') == month_prefix]
        gldas_month = gldas[gldas['date'].dt.strftime('%Y-%m') == month_prefix]

        print(f"  SMAP: {len(smap_month)} obs, {smap_month['grid_id'].nunique()} pixels")
        print(f"  GLDAS: {len(gldas_month)} obs")

        if len(smap_month) == 0 or len(gldas_month) == 0:
            print(f"  No data, skipping")
            continue

        smap_groups = smap_month.groupby('grid_id')
        gldas_groups = gldas_month.groupby('grid_id')

        grid_ids = sorted(set(smap_month['grid_id'].unique()) & set(gldas_month['grid_id'].unique()))
        print(f"  Grid points: {len(grid_ids)}")

        print(f"  Extracting features...")
        results = []
        for i, gid in enumerate(grid_ids):
            feat = extract_features(gid, smap_groups, gldas_groups, grid_coords, soil_tree, soil_params)
            if feat is not None:
                feat['grid_id'] = gid
                results.append(feat)
            if (i + 1) % 50000 == 0:
                print(f"    {i+1}/{len(grid_ids)}")

        if len(results) == 0:
            print(f"  No valid features, skipping")
            continue

        features_df = pd.DataFrame(results)
        print(f"  Valid features: {len(features_df)}")

        print(f"  Running inference...")
        zb_pred, conf = run_inference(features_df, model)
        features_df['zb_pred'] = zb_pred
        features_df['confidence'] = conf

        n_conf = (conf >= CONF_THRESH).sum()
        print(f"  Confident (≥{CONF_THRESH}): {n_conf}")

        csv_path = OUT_DIR / f"wtd_{month_name}_2024.csv"
        features_df.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path}")

        png_path = OUT_DIR / f"wtd_{month_name}_2024_satellite.png"
        plot_satellite_map(features_df, f"{month_name.upper()} 2024", png_path)
        print(f"  Saved: {png_path}")

        results_summary.append({
            'month': month_name,
            'total': len(features_df),
            'confident': n_conf,
            'mean_zb': features_df[features_df['confidence'] >= CONF_THRESH]['zb_pred'].mean() if n_conf > 0 else np.nan
        })

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    summary_df = pd.DataFrame(results_summary)
    print(summary_df.to_string(index=False))
    summary_df.to_csv(OUT_DIR / "monthly_summary.csv", index=False)
    print("\nDone!")


if __name__ == "__main__":
    main()
