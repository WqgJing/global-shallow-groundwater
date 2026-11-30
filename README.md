# Global Shallow Groundwater

Monthly water table depth (WTD) and groundwater recharge maps at 0.25°, 2024.

An XGBoost model is trained on synthetic soil moisture series from a 1D Richards
equation FEM solver (water table as the lower boundary). It is then applied to
SMAP soil moisture and GLDAS forcing to predict WTD. Recharge is computed by
running the FEM forward with the predicted WTD.

## Layout

    pipeline/   main workflow, run in order (SLURM wrappers in pipeline/slurm/)
    fem/        Richards equation solver (NumPy and batched PyTorch), Feddes root uptake
    scripts/    analysis, validation (USGS NWIS, Soylu et al.) and plotting

## Running

    sbatch pipeline/slurm/01_extract_features.slurm   # SMAP + GLDAS + soil -> monthly features
    sbatch pipeline/slurm/02_inference.slurm          # features -> WTD
    sbatch pipeline/slurm/03_recharge.slurm           # WTD + GLDAS -> recharge (1-month spin-up)
    sbatch pipeline/slurm/04_plot.slurm               # maps

`pipeline/00_train.py` retrains the model from the FEM training NPZs.
Paths are set in `pipeline/config.py`.

Inputs (not tracked) go in `data/global/`: `smap_2024_full.parquet`,
`gldas_2024_full.parquet`, `soil_global_montzka.csv` (van Genuchten parameters
from Montzka et al., 2017). Outputs are written to `output/` and `figures/`.

Environment: Python 3 with numpy, pandas, xgboost, torch, matplotlib, cartopy.
