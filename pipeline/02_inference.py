#!/usr/bin/env python
"""
Step 2: Run XGBoost inference on pre-extracted monthly features.
Reads features_jan_2024.csv through features_dec_2024.csv
Outputs wtd_jan_2024.csv and satellite maps.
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
import sys
import warnings
warnings.filterwarnings('ignore')

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    FEATURES_DIR, MODEL_PATH, WTD_CSV_DIR,
    CONF_THRESH, WINDOW_HALF, MONTHS, FEATURE_COLS,
    NORMALIZE_COLS, DAYS_IN_MONTH,
)

OUT_DIR = WTD_CSV_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

_NORM_IDX = [FEATURE_COLS.index(c) for c in NORMALIZE_COLS]


def normalize_features(X, month_name):
    """Divide window-dependent features by n_days to get per-day rates.
    Must match training normalization (/92)."""
    X = X.copy()
    n_days = DAYS_IN_MONTH[month_name]
    for idx in _NORM_IDX:
        X[:, idx] /= n_days
    return X


def run_inference(features_df, model, month_name):
    """Run XGBoost inference with feature normalization."""
    X = normalize_features(features_df[FEATURE_COLS].values, month_name)
    y_pred = model.predict(X)
    proba = model.predict_proba(X)

    window_conf = np.zeros(len(y_pred))
    for i in range(len(y_pred)):
        lo = max(0, y_pred[i] - WINDOW_HALF)
        hi = min(proba.shape[1] - 1, y_pred[i] + WINDOW_HALF)
        window_conf[i] = proba[i, lo:hi+1].sum()

    zb_bins = np.arange(0.1, 10.1, 0.1)
    return zb_bins[y_pred], window_conf


def plot_satellite_map(df, month_str, out_path, n_conf):
    """Plot satellite basemap with confident predictions (adaptive colorbar)."""
    conf = df[df['confidence'] >= CONF_THRESH]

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

    if len(conf) > 0:
        conf_lats = conf['lat'].values
        conf_lons = conf['lon'].values
        conf_zb = conf['zb_pred'].values

        vmin = np.percentile(conf_zb, 2)
        vmax = np.percentile(conf_zb, 98)
        vmin = max(0, np.floor(vmin * 10) / 10)
        vmax = np.ceil(vmax * 10) / 10
        if vmax - vmin < 0.5:
            vmax = vmin + 0.5

        if use_tiles:
            fig = plt.figure(figsize=(20, 10), facecolor='black')
            ax = fig.add_subplot(1, 1, 1, projection=tile_source.crs)
            ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
            ax.add_image(tile_source, 3)
        else:
            fig = plt.figure(figsize=(20, 10), facecolor='black')
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
            ax.stock_img()

        ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='white', zorder=2)

        sc = ax.scatter(conf_lons, conf_lats, c=conf_zb,
                        cmap='RdYlBu', vmin=vmin, vmax=vmax, s=3,
                        edgecolors='none', alpha=0.9,
                        transform=ccrs.PlateCarree(), zorder=3, rasterized=True)

        cbar = plt.colorbar(sc, ax=ax, orientation='vertical', shrink=0.6, pad=0.02)
        cbar.set_label('Predicted WTD (m)', fontsize=12, color='white')
        cbar.ax.tick_params(colors='white')

        ax.set_title(f'Confident Shallow GW Predictions (Montzka Model)\n'
                     f'{month_str} | confidence > {CONF_THRESH} | {n_conf:,} pixels | range: {vmin:.1f}-{vmax:.1f}m',
                     fontsize=14, fontweight='bold', color='white',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

        plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='black')
        plt.close()
        print(f"  Colorbar range: {vmin:.1f} - {vmax:.1f} m (adaptive)")
    else:
        print(f"  No confident pixels to plot")


def main():
    print("=" * 70)
    print("MONTHLY INFERENCE - 2024 (12 MONTHS)")
    print("=" * 70)

    print("\n[1] Loading XGBoost model...")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print(f"  {model.n_estimators} trees")

    summary = []

    for month_prefix, month_name, *_ in MONTHS:
        print(f"\n{'='*70}")
        print(f"MONTH: {month_name.upper()} ({month_prefix})")
        print("=" * 70)

        features_path = FEATURES_DIR / f"features_{month_name}_2024.csv"
        if not features_path.exists():
            print(f"  Features not found: {features_path}")
            print(f"  Skipping...")
            continue

        features_df = pd.read_csv(features_path)
        print(f"  Loaded {len(features_df)} pixels")

        print(f"  Running inference...")
        zb_pred, confidence = run_inference(features_df, model, month_name)
        features_df['zb_pred'] = zb_pred
        features_df['confidence'] = confidence

        n_conf = (confidence >= CONF_THRESH).sum()
        print(f"  Confident (>={CONF_THRESH}): {n_conf}")

        csv_path = OUT_DIR / f"wtd_{month_name}_2024.csv"
        features_df.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path}")

        png_path = OUT_DIR / f"wtd_{month_name}_2024_satellite.png"
        plot_satellite_map(features_df, f"{month_name.upper()} 2024", png_path, n_conf)
        print(f"  Saved: {png_path}")

        conf_df = features_df[features_df['confidence'] >= CONF_THRESH]
        summary.append({
            'month': month_name,
            'total_pixels': len(features_df),
            'confident_pixels': n_conf,
            'mean_zb': conf_df['zb_pred'].mean() if n_conf > 0 else np.nan,
            'median_zb': conf_df['zb_pred'].median() if n_conf > 0 else np.nan,
        })

    print("\n" + "=" * 70)
    print("INFERENCE SUMMARY")
    print("=" * 70)
    summary_df = pd.DataFrame(summary)
    print(summary_df.to_string(index=False))
    summary_df.to_csv(OUT_DIR / "inference_summary.csv", index=False)

    print("\nDone!")


if __name__ == "__main__":
    main()
