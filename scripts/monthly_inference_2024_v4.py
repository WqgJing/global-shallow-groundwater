#!/usr/bin/env python
"""
Monthly WTD inference using 29-feature model.

Excludes 2 unreliable features: 'skewness' and 'autocorr_lag1'
Uses existing features, normalizes on-the-fly, drops 2 features.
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
import warnings
warnings.filterwarnings('ignore')

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

BASE = Path(__file__).resolve().parent.parent
FEATURES_DIR = BASE / "output/global_features_monthly_2024_v4"  # Fixed n_wetting normalization
MODEL_PATH = Path("/path/to/project/forward_sensitivity_lib/output/xgboost_model_global_montzka_monthly_29feat/model.pkl")
OUT_DIR = BASE / "output/global_predictions_monthly_2024_v4"  # V4: fixed n_wetting bug
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Features to EXCLUDE (unreliable with monthly ~8 obs)
EXCLUDE_FEATURES = ['skewness', 'autocorr_lag1']

DAYS_PER_MONTH = {
    'jan': 31, 'feb': 29, 'mar': 31, 'apr': 30, 'may': 31, 'jun': 30,
    'jul': 31, 'aug': 31, 'sep': 30, 'oct': 31, 'nov': 30, 'dec': 31
}

CONF_THRESH = 0.6
WINDOW_HALF = 2

MONTHS = [
    ('2024-01', 'jan'), ('2024-02', 'feb'), ('2024-03', 'mar'),
    ('2024-04', 'apr'), ('2024-05', 'may'), ('2024-06', 'jun'),
    ('2024-07', 'jul'), ('2024-08', 'aug'), ('2024-09', 'sep'),
    ('2024-10', 'oct'), ('2024-11', 'nov'), ('2024-12', 'dec'),
]

# 29 features (31 minus skewness and autocorr_lag1)
FEATURE_COLS_29 = [
    'Q05', 'Q10', 'Q25', 'Q75', 'mean', 'std', 'range', 'CV',
    # 'skewness' removed
    # 'autocorr_lag1' removed
    'n_wetting', 'drydown_slope',
    'raw_mean_theta', 'dryness_ratio',
    'precip_total', 'precip_days', 'precip_mean', 'et_mean',
    'max_dry_spell', 'mean_dry_spell', 'net_flux', 'qsurf_std',
    'tp_mean', 'tp_std', 'tp_max',
    'aridity_index',
    'theta_s', 'theta_r', 'alpha', 'n_vg', 'Ks'
]

try:
    from cartopy.io.img_tiles import GoogleTiles
    class ESRIWorldImagery(GoogleTiles):
        def _image_url(self, tile):
            x, y, z = tile
            return (f'https://server.arcgisonline.com/ArcGIS/rest/services/'
                    f'World_Imagery/MapServer/tile/{z}/{y}/{x}')
    tile_source = ESRIWorldImagery()
    use_tiles = True
except:
    use_tiles = False


def plot_satellite_map(df, month_label, out_path):
    """Generate satellite-style WTD map."""
    conf = df[df['confidence'] >= CONF_THRESH]
    if len(conf) == 0:
        return

    vmin, vmax = 0.0, 2.0

    fig = plt.figure(figsize=(20, 10), facecolor='none')
    ax_pos = [0.01, 0.02, 0.85, 0.96]

    if use_tiles:
        ax = fig.add_axes(ax_pos, projection=tile_source.crs)
        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.add_image(tile_source, 3)
    else:
        ax = fig.add_axes(ax_pos, projection=ccrs.PlateCarree())
        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.stock_img()

    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)

    sc = ax.scatter(conf['lon'].values, conf['lat'].values,
                    c=conf['zb_pred'].values,
                    cmap='RdYlBu', vmin=vmin, vmax=vmax, s=12,
                    edgecolors='none', alpha=0.9,
                    transform=ccrs.PlateCarree(), zorder=3, rasterized=True)

    cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
    cbar = plt.colorbar(sc, cax=cbar_ax, orientation='vertical')
    cbar.set_label('WTD (m)', fontsize=12, color='black')
    cbar.ax.tick_params(colors='black')

    ax.text(0.02, 0.98, month_label,
            transform=ax.transAxes, fontsize=18, fontweight='bold', color='black',
            ha='left', va='top')

    plt.savefig(out_path, dpi=200, transparent=True)
    plt.close()


def main():
    print("=" * 70)
    print("MONTHLY WTD INFERENCE - 2024 (29 FEATURES)")
    print("Excluded features:", EXCLUDE_FEATURES)
    print("=" * 70)

    print(f"\n[1] Loading model from {MODEL_PATH}...")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print(f"  Model loaded: {model.n_estimators} trees")

    summary_rows = []

    for month_str, month_name in MONTHS:
        print(f"\n{'='*70}")
        print(f"MONTH: {month_name.upper()} ({month_str})")
        print("=" * 70)

        feat_path = FEATURES_DIR / f"features_{month_name}_2024.csv"
        if not feat_path.exists():
            print(f"  Features not found: {feat_path}")
            continue

        features_df = pd.read_csv(feat_path)
        print(f"  Loaded: {len(features_df):,} pixels")

        # Normalize on-the-fly (same as training)
        n_days = DAYS_PER_MONTH[month_name]
        features_df['precip_total'] = features_df['precip_total'] / n_days  # mm/day
        features_df['precip_days'] = features_df['precip_days'] / n_days    # fraction
        features_df['net_flux'] = features_df['net_flux'] / n_days          # mm/day
        # n_wetting already normalized in v2 feature extraction (by actual obs count)

        print(f"  Normalized features (n_days={n_days})")

        # Select 29 features (excluding skewness and autocorr_lag1)
        X = features_df[FEATURE_COLS_29].values
        print(f"  Using {len(FEATURE_COLS_29)} features (excluded: {EXCLUDE_FEATURES})")

        valid_mask = ~np.isnan(X).any(axis=1) & ~np.isinf(X).any(axis=1)
        X_valid = X[valid_mask]
        features_valid = features_df[valid_mask].reset_index(drop=True)

        if len(X_valid) == 0:
            print("  No valid pixels")
            continue

        print("  Running inference...")
        proba = model.predict_proba(X_valid)
        y_pred = np.argmax(proba, axis=1)

        zb_pred = (y_pred + 1) * 0.1

        # Confidence (window ±2 bins)
        confidence = np.zeros(len(y_pred))
        for i in range(len(y_pred)):
            lo = max(0, y_pred[i] - WINDOW_HALF)
            hi = min(99, y_pred[i] + WINDOW_HALF)
            confidence[i] = proba[i, lo:hi+1].sum()

        out_df = features_valid[['lat', 'lon', 'grid_id', 'raw_mean_theta', 'theta_s']].copy()
        out_df['zb_pred'] = zb_pred
        out_df['confidence'] = confidence

        csv_path = OUT_DIR / f"wtd_{month_name}_2024.csv"
        out_df.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path}")

        confident = out_df['confidence'] >= CONF_THRESH
        n_conf = confident.sum()
        pct_conf = 100 * n_conf / len(out_df)
        mean_zb = out_df.loc[confident, 'zb_pred'].mean() if n_conf > 0 else np.nan

        print(f"  Confident: {n_conf:,}/{len(out_df):,} ({pct_conf:.1f}%)")
        print(f"  Mean WTD (confident): {mean_zb:.2f} m")

        png_path = OUT_DIR / f"wtd_{month_name}_2024_satellite.png"
        plot_satellite_map(out_df, month_name.capitalize(), png_path)
        print(f"    Saved map: {png_path}")

        summary_rows.append({
            'month': month_name,
            'total_pixels': len(out_df),
            'confident_pixels': n_conf,
            'pct_confident': pct_conf,
            'mean_zb_conf': mean_zb
        })

    print(f"\n{'='*70}")
    print("INFERENCE SUMMARY")
    print("=" * 70)
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))
    summary_df.to_csv(OUT_DIR / "inference_summary.csv", index=False)

    print("\nDone!")


if __name__ == "__main__":
    main()
