"""
Centralized configuration for the WTD/Recharge pipeline.

All paths, feature definitions, and shared constants live here.
Scripts import from this module instead of defining paths locally.

Pipeline order:
  1. 01_extract_features.py  (SMAP+GLDAS+Soil -> feature CSVs)
  2. 02_inference.py         (features + model -> WTD CSVs)
  3. 03_recharge.py          (WTD + GLDAS + FEM -> recharge CSVs)
  4. 04_plot.py              (WTD + recharge CSVs -> figures)
"""

from pathlib import Path

# pipeline/ lives one level below the project root
BASE = Path(__file__).resolve().parent.parent

DATA_DIR = BASE / "data/global"
SMAP_PARQUET = DATA_DIR / "smap_2024_full.parquet"
GLDAS_PARQUET = DATA_DIR / "gldas_2024_full.parquet"
SOIL_CSV = DATA_DIR / "soil_global_montzka.csv"

MODEL_PATH = BASE / "output/xgboost_model_global_montzka/model.pkl"

# Output directories (symlinked to Recharge_v1)
FEATURES_DIR = BASE / "output/global_features_monthly_2024"
PREDICTIONS_DIR = BASE / "output/global_predictions_monthly_2024"
WTD_CSV_DIR = PREDICTIONS_DIR / "csv"
RECHARGE_DIR = BASE / "output/global_recharge_monthly_2024"
FIGURES_DIR = BASE / "figures"

CONF_THRESH = 0.6
WINDOW_HALF = 2
MIN_OBS = 5  # Match training (was 3, corrected to match)

# IMPORTANT: These 6 features are raw sums/counts that scale with window length.
# Training uses 92-day windows; inference uses ~30-day months.
# Both sides MUST divide by their window length to get per-day rates.
#   - Training:  X[:, idx] /= 92
#   - Inference:  X[:, idx] /= n_days_in_month
#
# Without this, inference values are ~3x smaller than training → biased predictions.
TRAINING_WINDOW_DAYS = 92
NORMALIZE_COLS = ['precip_total', 'precip_days', 'net_flux',
                  'n_wetting', 'max_dry_spell', 'mean_dry_spell']

DAYS_IN_MONTH = {
    'jan': 31, 'feb': 29, 'mar': 31, 'apr': 30,
    'may': 31, 'jun': 30, 'jul': 31, 'aug': 31,
    'sep': 30, 'oct': 31, 'nov': 30, 'dec': 31,
}

# zb bins: 0.1m to 10.0m in 0.1m steps (100 classes)
ZB_BINS_MIN = 0.1
ZB_BINS_MAX = 10.0
ZB_BINS_STEP = 0.1

FEM_L = 12.0
FEM_N_NODES = 101
FEM_MAX_ITER = 50
FEM_TOL = 1e-5
FEM_OMEGA = 0.5
FEM_BATCH_SIZE = 3000

MONTHS = [
    ('2024-01', 'jan', 31, '2024-01-01', '2024-01-31'),
    ('2024-02', 'feb', 29, '2024-02-01', '2024-02-29'),
    ('2024-03', 'mar', 31, '2024-03-01', '2024-03-31'),
    ('2024-04', 'apr', 30, '2024-04-01', '2024-04-30'),
    ('2024-05', 'may', 31, '2024-05-01', '2024-05-31'),
    ('2024-06', 'jun', 30, '2024-06-01', '2024-06-30'),
    ('2024-07', 'jul', 31, '2024-07-01', '2024-07-31'),
    ('2024-08', 'aug', 31, '2024-08-01', '2024-08-31'),
    ('2024-09', 'sep', 30, '2024-09-01', '2024-09-30'),
    ('2024-10', 'oct', 31, '2024-10-01', '2024-10-31'),
    ('2024-11', 'nov', 30, '2024-11-01', '2024-11-30'),
    ('2024-12', 'dec', 31, '2024-12-01', '2024-12-31'),
]

# Quarterly months for 4-panel figures
QUARTERLY_MONTHS = [
    ('mar', 'Mar'),
    ('jun', 'Jun'),
    ('sep', 'Sep'),
    ('dec', 'Dec'),
]

# Feature columns (must match training order exactly)
# 31-feature version (original model, includes skewness & autocorr_lag1)
FEATURE_COLS_31 = [
    'Q05', 'Q10', 'Q25', 'Q75', 'mean', 'std', 'range', 'CV', 'skewness',
    'autocorr_lag1', 'n_wetting', 'drydown_slope',
    'raw_mean_theta', 'dryness_ratio',
    'precip_total', 'precip_days', 'precip_mean', 'et_mean',
    'max_dry_spell', 'mean_dry_spell', 'net_flux', 'qsurf_std',
    'tp_mean', 'tp_std', 'tp_max',
    'aridity_index',
    'theta_s', 'theta_r', 'alpha', 'n_vg', 'Ks'
]

# 29-feature version (drops skewness & autocorr_lag1)
FEATURE_COLS_29 = [
    'Q05', 'Q10', 'Q25', 'Q75', 'mean', 'std', 'range', 'CV',
    'n_wetting', 'drydown_slope',
    'raw_mean_theta', 'dryness_ratio',
    'precip_total', 'precip_days', 'precip_mean', 'et_mean',
    'max_dry_spell', 'mean_dry_spell', 'net_flux', 'qsurf_std',
    'tp_mean', 'tp_std', 'tp_max', 'aridity_index',
    'theta_s', 'theta_r', 'alpha', 'n_vg', 'Ks'
]

# Current pipeline uses the 31-feature model
FEATURE_COLS = FEATURE_COLS_31

WTD_VMIN = 0.0
WTD_VMAX = 2.0
RECHARGE_VMIN = -5.0
RECHARGE_VMAX = 5.0
