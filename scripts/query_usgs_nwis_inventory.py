#!/usr/bin/env python3
"""
USGS NWIS Groundwater Well Inventory
=====================================

Queries USGS NWIS directly to get accurate counts of:
1. All GW sites with water level data in CONUS
2. Sites by data type (IV = instantaneous, DV = daily values)
3. Sites by time period (historical, recent, 2024)
4. Comparison with what we have fetched

Author: GW-SMAP Project
Date: February 2026
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime
import time
from pathlib import Path
import json

SITE_SERVICE = 'https://waterservices.usgs.gov/nwis/site/'
IV_SERVICE = 'https://waterservices.usgs.gov/nwis/iv/'
DV_SERVICE = 'https://waterservices.usgs.gov/nwis/dv/'

# Water level parameters (depth to water)
WL_PARAMS = ['72019', '62610', '62611', '72020']

CONUS_STATES = [
    'AL', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA',
    'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 'MD',
    'MA', 'MI', 'MN', 'MS', 'MO', 'MT', 'NE', 'NV', 'NH', 'NJ',
    'NM', 'NY', 'NC', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC',
    'SD', 'TN', 'TX', 'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY'
]

OUTPUT_DIR = Path('/path/to/project/Recharge_Xgboost_montzka/output/usgs_nwis_inventory')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_METADATA = Path('/path/to/project/ML_map/data/all_gw_sites_metadata.csv')
LOCAL_TIER1 = Path('/path/to/project/ML_map/data/tier1_filtered_wells.csv')
LOCAL_GW_DIR = Path('/path/to/project/ML_map/data/gw_2022_2024')


def query_sites_by_state(state, data_type='all', start_date=None, end_date=None):
    """Query NWIS for GW sites with water level data in a state."""
    sites = set()

    params = {
        'format': 'rdb',
        'stateCd': state,
        'siteType': 'GW',
        'siteStatus': 'all',
        'parameterCd': ','.join(WL_PARAMS),
    }

    if start_date:
        params['startDT'] = start_date
    if end_date:
        params['endDT'] = end_date

    data_types = ['iv', 'dv'] if data_type == 'all' else [data_type]

    for dtype in data_types:
        params['hasDataTypeCd'] = dtype
        try:
            response = requests.get(SITE_SERVICE, params=params, timeout=120)
            if response.status_code == 200:
                lines = response.text.split('\n')
                for line in lines:
                    if line.strip() and not line.startswith('#') and '\t' in line:
                        parts = line.split('\t')
                        if len(parts) > 1 and parts[1] == 'USGS':
                            sites.add(parts[0])  # site_no
        except Exception as e:
            print(f"  Error querying {state} {dtype}: {str(e)[:50]}")

        time.sleep(0.2)  # Rate limiting

    return sites


def query_active_sites(state):
    """Query sites with data in last 7 days (truly active monitoring)."""
    sites = set()

    for param in WL_PARAMS[:2]:  # Just check main params
        url = f"{IV_SERVICE}?format=json&stateCd={state}&parameterCd={param}&siteType=GW&period=P7D"
        try:
            response = requests.get(url, timeout=60)
            if response.status_code == 200:
                data = response.json()
                for ts in data.get('value', {}).get('timeSeries', []):
                    site_no = ts.get('sourceInfo', {}).get('siteCode', [{}])[0].get('value', '')
                    if site_no:
                        sites.add(site_no)
        except:
            pass
        time.sleep(0.15)

    return sites


def get_site_details(sites_list, batch_size=100):
    """Get detailed info for a list of sites."""
    all_details = []

    for i in range(0, len(sites_list), batch_size):
        batch = sites_list[i:i+batch_size]
        sites_str = ','.join(batch)

        params = {
            'format': 'rdb',
            'sites': sites_str,
            'siteOutput': 'expanded',
        }

        try:
            response = requests.get(SITE_SERVICE, params=params, timeout=120)
            if response.status_code == 200:
                lines = response.text.split('\n')
                header = None
                for line in lines:
                    if line.startswith('#'):
                        continue
                    if header is None and '\t' in line:
                        header = line.split('\t')
                        continue
                    if header and '\t' in line:
                        parts = line.split('\t')
                        if len(parts) == len(header):
                            all_details.append(dict(zip(header, parts)))
        except Exception as e:
            print(f"  Error getting details: {str(e)[:50]}")

        time.sleep(0.3)

    return all_details


def main():
    print("=" * 70)
    print("USGS NWIS GROUNDWATER WELL INVENTORY - CONUS")
    print("=" * 70)
    print(f"Start time: {datetime.now()}")
    print(f"Parameters: {', '.join(WL_PARAMS)}")
    print("=" * 70)

    results = {
        'by_state': {},
        'totals': {},
        'time_periods': {}
    }

    # 1. Query ALL GW sites with water level data (any time)
    print("\n[1/5] Querying ALL GW sites with water level data...")

    all_sites = set()
    state_counts_all = {}

    for state in CONUS_STATES:
        sites = query_sites_by_state(state)
        state_counts_all[state] = len(sites)
        all_sites.update(sites)
        if len(sites) > 0:
            print(f"  {state}: {len(sites):,}")

    results['totals']['all_time'] = len(all_sites)
    results['by_state']['all_time'] = state_counts_all
    print(f"\n  TOTAL ALL-TIME: {len(all_sites):,} sites")

    # 2. Query sites with data since 2015 (SMAP era)
    print("\n[2/5] Querying sites with data since 2015 (SMAP era)...")

    smap_sites = set()
    state_counts_smap = {}

    for state in CONUS_STATES:
        sites = query_sites_by_state(state, start_date='2015-01-01')
        state_counts_smap[state] = len(sites)
        smap_sites.update(sites)
        if len(sites) > 0:
            print(f"  {state}: {len(sites):,}")

    results['totals']['smap_era_2015_plus'] = len(smap_sites)
    results['by_state']['smap_era'] = state_counts_smap
    print(f"\n  TOTAL SMAP ERA (2015+): {len(smap_sites):,} sites")

    # 3. Query sites with 2024 data
    print("\n[3/5] Querying sites with 2024 data...")

    sites_2024 = set()
    state_counts_2024 = {}

    for state in CONUS_STATES:
        sites = query_sites_by_state(state, start_date='2024-01-01', end_date='2024-12-31')
        state_counts_2024[state] = len(sites)
        sites_2024.update(sites)
        if len(sites) > 0:
            print(f"  {state}: {len(sites):,}")

    results['totals']['year_2024'] = len(sites_2024)
    results['by_state']['2024'] = state_counts_2024
    print(f"\n  TOTAL 2024: {len(sites_2024):,} sites")

    # 4. Query ACTIVE sites (data in last 7 days)
    print("\n[4/5] Querying ACTIVE sites (data in last 7 days)...")

    active_sites = set()
    state_counts_active = {}

    for state in CONUS_STATES:
        sites = query_active_sites(state)
        state_counts_active[state] = len(sites)
        active_sites.update(sites)
        if len(sites) > 0:
            print(f"  {state}: {len(sites):,}")

    results['totals']['active_7days'] = len(active_sites)
    results['by_state']['active'] = state_counts_active
    print(f"\n  TOTAL ACTIVE (7 days): {len(active_sites):,} sites")

    # 5. Query by year (2015-2024) for temporal coverage
    print("\n[5/5] Querying temporal coverage by year...")

    yearly_counts = {}
    for year in range(2015, 2025):
        year_sites = set()
        for state in CONUS_STATES:
            sites = query_sites_by_state(
                state,
                start_date=f'{year}-01-01',
                end_date=f'{year}-12-31'
            )
            year_sites.update(sites)
        yearly_counts[year] = len(year_sites)
        print(f"  {year}: {len(year_sites):,} sites")

    results['time_periods']['yearly'] = yearly_counts

    # 6. Compare with what we have locally
    print("\n" + "=" * 70)
    print("COMPARISON WITH LOCAL DATA")
    print("=" * 70)

    local_sites = set()
    if LOCAL_METADATA.exists():
        local_df = pd.read_csv(LOCAL_METADATA)
        local_sites = set(local_df['site_no'].astype(str))
        print(f"Local metadata sites: {len(local_sites):,}")

    # Load tier1
    tier1_sites = set()
    if LOCAL_TIER1.exists():
        tier1_df = pd.read_csv(LOCAL_TIER1)
        tier1_sites = set(tier1_df['site_no'].astype(str))
        print(f"Tier1 filtered sites: {len(tier1_sites):,}")

    local_files = set()
    if LOCAL_GW_DIR.exists():
        local_files = set(f.stem for f in LOCAL_GW_DIR.glob('*.csv'))
        print(f"Local time series files: {len(local_files):,}")

    overlap_all = len(local_sites & all_sites)
    overlap_2024 = len(local_sites & sites_2024)
    overlap_active = len(local_sites & active_sites)

    missing_2024 = sites_2024 - local_sites
    missing_active = active_sites - local_sites

    print(f"\nOverlap with ALL-TIME NWIS: {overlap_all:,} / {len(all_sites):,} ({100*overlap_all/len(all_sites):.1f}%)")
    print(f"Overlap with 2024 NWIS: {overlap_2024:,} / {len(sites_2024):,} ({100*overlap_2024/len(sites_2024):.1f}%)")
    print(f"Overlap with ACTIVE NWIS: {overlap_active:,} / {len(active_sites):,} ({100*overlap_active/len(active_sites):.1f}%)")
    print(f"\nMissing from 2024: {len(missing_2024):,} sites")
    print(f"Missing from ACTIVE: {len(missing_active):,} sites")

    results['comparison'] = {
        'local_metadata': len(local_sites),
        'tier1_filtered': len(tier1_sites),
        'local_files': len(local_files),
        'overlap_all': overlap_all,
        'overlap_2024': overlap_2024,
        'overlap_active': overlap_active,
        'missing_2024': len(missing_2024),
        'missing_active': len(missing_active)
    }

    # 7. Generate Report
    print("\n" + "=" * 70)
    print("GENERATING REPORT")
    print("=" * 70)

    with open(OUTPUT_DIR / 'nwis_inventory_raw.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved: nwis_inventory_raw.json")

    pd.DataFrame({'site_no': list(all_sites)}).to_csv(
        OUTPUT_DIR / 'all_nwis_gw_sites.csv', index=False
    )
    pd.DataFrame({'site_no': list(sites_2024)}).to_csv(
        OUTPUT_DIR / 'nwis_sites_2024.csv', index=False
    )
    pd.DataFrame({'site_no': list(active_sites)}).to_csv(
        OUTPUT_DIR / 'nwis_sites_active.csv', index=False
    )
    pd.DataFrame({'site_no': list(missing_2024)}).to_csv(
        OUTPUT_DIR / 'missing_sites_2024.csv', index=False
    )
    print("Saved site lists")

    report_lines = [
        "=" * 70,
        "USGS NWIS GROUNDWATER WELL INVENTORY - CONUS",
        "=" * 70,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Parameters queried: {', '.join(WL_PARAMS)}",
        "",
        "=" * 70,
        "SUMMARY",
        "=" * 70,
        "",
        "USGS NWIS Available Sites:",
        "-" * 40,
        f"  All-time (any water level data):     {results['totals']['all_time']:>8,}",
        f"  SMAP era (2015+):                    {results['totals']['smap_era_2015_plus']:>8,}",
        f"  Year 2024:                           {results['totals']['year_2024']:>8,}",
        f"  Active (last 7 days):                {results['totals']['active_7days']:>8,}",
        "",
        "What We Have Locally:",
        "-" * 40,
        f"  Metadata file:                       {results['comparison']['local_metadata']:>8,}",
        f"  Tier1 filtered (unconfined+shallow): {results['comparison']['tier1_filtered']:>8,}",
        f"  Time series files:                   {results['comparison']['local_files']:>8,}",
        "",
        "Coverage Analysis:",
        "-" * 40,
        f"  Overlap with 2024 NWIS:              {results['comparison']['overlap_2024']:>8,} ({100*results['comparison']['overlap_2024']/results['totals']['year_2024']:.1f}%)",
        f"  Missing from 2024:                   {results['comparison']['missing_2024']:>8,}",
        f"  Overlap with ACTIVE:                 {results['comparison']['overlap_active']:>8,} ({100*results['comparison']['overlap_active']/results['totals']['active_7days']:.1f}%)",
        f"  Missing from ACTIVE:                 {results['comparison']['missing_active']:>8,}",
        "",
        "=" * 70,
        "YEARLY SITE COUNTS (2015-2024)",
        "=" * 70,
    ]

    for year, count in sorted(results['time_periods']['yearly'].items()):
        bar = "#" * int(count / 500)
        report_lines.append(f"  {year}: {count:>6,}  {bar}")

    report_lines.extend([
        "",
        "=" * 70,
        "TOP 10 STATES BY 2024 SITE COUNT",
        "=" * 70,
    ])

    sorted_states = sorted(results['by_state']['2024'].items(), key=lambda x: x[1], reverse=True)[:10]
    for state, count in sorted_states:
        report_lines.append(f"  {state}: {count:>5,}")

    report_lines.extend([
        "",
        "=" * 70,
        "RECOMMENDATIONS FOR VALIDATION",
        "=" * 70,
        "",
        f"1. We have {results['comparison']['overlap_2024']:,} of {results['totals']['year_2024']:,} sites with 2024 data ({100*results['comparison']['overlap_2024']/results['totals']['year_2024']:.1f}%)",
        f"2. Missing {results['comparison']['missing_2024']:,} sites that have 2024 data on NWIS",
        f"3. For XGBoost validation, consider:",
        f"   - Current: {results['comparison']['tier1_filtered']:,} tier1 wells (unconfined + shallow)",
        f"   - Could use: {results['totals']['year_2024']:,} sites with 2024 data",
        f"   - For temporal patterns: {results['totals']['smap_era_2015_plus']:,} sites since 2015",
        "",
        "=" * 70,
    ])

    report_text = '\n'.join(report_lines)

    with open(OUTPUT_DIR / 'nwis_inventory_report.txt', 'w') as f:
        f.write(report_text)

    print(report_text)

    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
    print(f"End time: {datetime.now()}")


if __name__ == '__main__':
    main()
