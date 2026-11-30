#!/usr/bin/env python
"""
Run scaled inference (92-day equivalent) and plot comparison:
  Row 1: Original (30-day as-is)
  Row 2: Scaled (92-day equivalent)
  Row 3: Difference (scaled - original)

4 months × 3 rows = 12 panels.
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

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    FEATURES_DIR, MODEL_PATH, WTD_CSV_DIR, CONF_THRESH, WINDOW_HALF,
    MONTHS, FEATURE_COLS, BASE, FIGURES_DIR,
    WTD_VMIN, WTD_VMAX, QUARTERLY_MONTHS,
)

TRAINING_WINDOW = 92
SCALE_FEATURES = ['precip_total', 'precip_days', 'net_flux', 'n_wetting',
                  'max_dry_spell', 'mean_dry_spell']

DAYS_IN_MONTH = {
    'jan': 31, 'feb': 29, 'mar': 31, 'apr': 30,
    'may': 31, 'jun': 30, 'jul': 31, 'aug': 31,
    'sep': 30, 'oct': 31, 'nov': 30, 'dec': 31,
}

SCALED_OUT = BASE / "output/wtd_scaled92"
SCALED_OUT.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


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
    print("SCALED INFERENCE + COMPARISON PLOT")
    print("=" * 70)

    print("\nLoading model...")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print(f"  {model.n_estimators} trees")

    scale_idx = [FEATURE_COLS.index(f) for f in SCALE_FEATURES]

    # Run scaled inference for all months and save CSVs
    for month_prefix, month_name, *_ in MONTHS:
        features_path = FEATURES_DIR / f"features_{month_name}_2024.csv"
        if not features_path.exists():
            continue

        n_days = DAYS_IN_MONTH[month_name]
        scale_factor = TRAINING_WINDOW / n_days

        features_df = pd.read_csv(features_path)
        X_scaled = features_df[FEATURE_COLS].values.copy()
        for idx in scale_idx:
            X_scaled[:, idx] *= scale_factor

        zb_pred, confidence = run_inference(X_scaled, model)
        features_df['zb_pred'] = zb_pred
        features_df['confidence'] = confidence

        csv_path = SCALED_OUT / f"wtd_{month_name}_2024.csv"
        features_df.to_csv(csv_path, index=False)

        n_conf = (confidence >= CONF_THRESH).sum()
        print(f"  {month_name}: {n_conf:,} confident -> {csv_path.name}")

    # Now plot: 3 rows × 4 cols
    print("\nGenerating comparison plot...")

    fig, axes = plt.subplots(3, 4, figsize=(24, 12),
                              subplot_kw={'projection': ccrs.PlateCarree()},
                              facecolor='white')
    plt.subplots_adjust(left=0.02, right=0.88, top=0.95, bottom=0.05,
                        wspace=0.02, hspace=0.08)

    sm_wtd = None
    sm_diff = None

    for col, (month_code, month_label) in enumerate(QUARTERLY_MONTHS):
        orig_csv = WTD_CSV_DIR / f"wtd_{month_code}_2024.csv"
        scaled_csv = SCALED_OUT / f"wtd_{month_code}_2024.csv"

        orig_df = pd.read_csv(orig_csv) if orig_csv.exists() else None
        scaled_df = pd.read_csv(scaled_csv) if scaled_csv.exists() else None

        for row, (label, df) in enumerate([
            ("Original (30-day)", orig_df),
            ("Scaled (92-day eq.)", scaled_df),
        ]):
            ax = axes[row, col]
            ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
            ax.set_aspect('auto')
            ax.set_facecolor('white')
            ax.add_feature(cfeature.LAND, facecolor='lightgrey', zorder=1)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)

            n_pix = 0
            if df is not None:
                conf = df[df['confidence'] >= CONF_THRESH].copy()
                conf = conf[conf['raw_mean_theta'] <= conf['theta_s']]
                n_pix = len(conf)
                if n_pix > 0:
                    sc = ax.scatter(conf['lon'].values, conf['lat'].values,
                                    c=conf['zb_pred'].values,
                                    cmap='RdYlBu', vmin=WTD_VMIN, vmax=WTD_VMAX, s=4,
                                    edgecolors='none', alpha=0.9, marker='s',
                                    transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
                    if sm_wtd is None:
                        sm_wtd = sc

            panel_idx = row * 4 + col
            ax.text(0.02, 0.05, f'({chr(97 + panel_idx)}) {month_label} — {label}\nn={n_pix:,}',
                    transform=ax.transAxes, fontsize=8, fontweight='bold',
                    color='black', ha='left', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor='none', alpha=0.85))

            if col == 0:
                ax.set_yticks([-30, 0, 30, 60], crs=ccrs.PlateCarree())
                ax.set_yticklabels(['-30°', '0°', '30°', '60°'], fontsize=7)
            else:
                ax.set_yticks([])
            ax.set_xticks([])

        # Row 3: Difference map (scaled - original)
        ax = axes[2, col]
        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.set_aspect('auto')
        ax.set_facecolor('white')
        ax.add_feature(cfeature.LAND, facecolor='lightgrey', zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)

        n_pix = 0
        if orig_df is not None and scaled_df is not None:
            orig_conf = orig_df[orig_df['confidence'] >= CONF_THRESH].copy()
            orig_conf = orig_conf[orig_conf['raw_mean_theta'] <= orig_conf['theta_s']]
            scaled_conf = scaled_df[scaled_df['confidence'] >= CONF_THRESH].copy()
            scaled_conf = scaled_conf[scaled_conf['raw_mean_theta'] <= scaled_conf['theta_s']]

            merged = orig_conf[['grid_id', 'lat', 'lon', 'zb_pred']].merge(
                scaled_conf[['grid_id', 'zb_pred']], on='grid_id', suffixes=('_orig', '_scaled'))
            n_pix = len(merged)

            if n_pix > 0:
                diff = merged['zb_pred_scaled'] - merged['zb_pred_orig']
                rmse = np.sqrt((diff**2).mean())

                sc_diff = ax.scatter(merged['lon'].values, merged['lat'].values,
                                     c=diff.values,
                                     cmap='RdBu', vmin=-1.0, vmax=1.0, s=4,
                                     edgecolors='none', alpha=0.9, marker='s',
                                     transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
                if sm_diff is None:
                    sm_diff = sc_diff

                ax.text(0.02, 0.05,
                        f'({chr(105 + col)}) {month_label} — Difference\nn={n_pix:,}, RMSE={rmse:.2f}m',
                        transform=ax.transAxes, fontsize=8, fontweight='bold',
                        color='black', ha='left', va='bottom',
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                  edgecolor='none', alpha=0.85))
        else:
            ax.text(0.02, 0.05, f'({chr(105 + col)}) {month_label} — Difference',
                    transform=ax.transAxes, fontsize=8, fontweight='bold',
                    color='black', ha='left', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor='none', alpha=0.85))

        if col == 0:
            ax.set_yticks([-30, 0, 30, 60], crs=ccrs.PlateCarree())
            ax.set_yticklabels(['-30°', '0°', '30°', '60°'], fontsize=7)
        else:
            ax.set_yticks([])
        ax.set_xticks([-90, 0, 90], crs=ccrs.PlateCarree())
        ax.set_xticklabels(['-90°', '0°', '90°'], fontsize=7)

    if sm_wtd is not None:
        cbar_ax1 = fig.add_axes([0.90, 0.40, 0.015, 0.52])
        cbar1 = plt.colorbar(sm_wtd, cax=cbar_ax1, orientation='vertical')
        cbar1.set_label('Water Table Depth (m)', fontsize=11)
        cbar1.ax.tick_params(labelsize=9)

    if sm_diff is not None:
        cbar_ax2 = fig.add_axes([0.90, 0.05, 0.015, 0.28])
        cbar2 = plt.colorbar(sm_diff, cax=cbar_ax2, orientation='vertical')
        cbar2.set_label('WTD Shift: scaled−original (m)', fontsize=11)
        cbar2.ax.tick_params(labelsize=9)

    out_path = FIGURES_DIR / "wtd_2024_normalization_comparison.png"
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
