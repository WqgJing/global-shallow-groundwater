#!/usr/bin/env python
"""Check what columns/flags are in SMAP data and whether frozen pixels are filtered."""

import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path('/path/to/project/Recharge_Xgboost_montzka')
SMAP_FILE = BASE / 'data/global/smap_2024_full.parquet'

print("Loading SMAP data...")
smap = pd.read_parquet(SMAP_FILE)

print(f"\nSMAP columns: {list(smap.columns)}")
print(f"\nTotal rows: {len(smap):,}")

flag_cols = [c for c in smap.columns if any(x in c.lower() for x in ['flag', 'quality', 'freeze', 'thaw', 'retrieval'])]
print(f"\nFlag/quality columns found: {flag_cols}")

print("\n" + "="*60)
print("HIGH-LATITUDE WINTER ANALYSIS")
print("="*60)

# Filter for January and high latitude
smap['date'] = pd.to_datetime(smap['date'])
smap['month'] = smap['date'].dt.month

jan_highlat = smap[(smap['month'] == 1) & (smap['lat'] >= 60)]
print(f"\nJanuary, lat >= 60: {len(jan_highlat):,} rows")

if len(jan_highlat) > 0:
    print(f"  Unique pixels: {jan_highlat['grid_id'].nunique()}")
    print(f"  SM range: {jan_highlat['sm'].min():.3f} - {jan_highlat['sm'].max():.3f}")
    print(f"  SM mean: {jan_highlat['sm'].mean():.3f}")

    for col in flag_cols:
        if col in jan_highlat.columns:
            print(f"\n  {col} values: {jan_highlat[col].value_counts().head()}")

jul_highlat = smap[(smap['month'] == 7) & (smap['lat'] >= 60)]
print(f"\nJuly, lat >= 60: {len(jul_highlat):,} rows")
if len(jul_highlat) > 0:
    print(f"  Unique pixels: {jul_highlat['grid_id'].nunique()}")
    print(f"  SM range: {jul_highlat['sm'].min():.3f} - {jul_highlat['sm'].max():.3f}")
    print(f"  SM mean: {jul_highlat['sm'].mean():.3f}")

print("\n" + "="*60)
print("SAMPLE HIGH-LAT WINTER PIXELS (Scandinavia)")
print("="*60)

scandi = jan_highlat[(jan_highlat['lon'] >= 15) & (jan_highlat['lon'] <= 30)]
if len(scandi) > 0:
    print(f"\nScandinavia Jan (lat>=60, lon 15-30): {len(scandi)} obs")
    sample = scandi.groupby('grid_id').agg({
        'lat': 'first',
        'lon': 'first',
        'sm': ['mean', 'std', 'count']
    }).head(10)
    sample.columns = ['lat', 'lon', 'sm_mean', 'sm_std', 'n_obs']
    print(sample.to_string())

print("\nDone!")
