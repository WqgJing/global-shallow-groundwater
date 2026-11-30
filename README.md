# global-shallow-groundwater

Monthly maps of shallow water table depth and groundwater recharge at 0.25°, estimated from SMAP surface soil moisture.

A 1-D Richards equation solver (finite elements, with the water table as the lower boundary) generates synthetic soil moisture series over a range of soils, climates and water table depths. An XGBoost model trained on these series predicts water table depth from SMAP soil moisture and GLDAS forcing. Recharge is then computed by running the solver forward with the predicted water table.

## Layout

    pipeline/   main workflow, run in order (SLURM wrappers in pipeline/slurm/)
    fem/        Richards equation solver (NumPy and batched PyTorch) with Feddes root uptake
    scripts/    analysis, comparison with USGS wells, plots

## Usage

Set the paths in `pipeline/config.py`, then

    sbatch pipeline/slurm/01_extract_features.slurm   # SMAP, GLDAS and soil -> monthly features
    sbatch pipeline/slurm/02_inference.slurm          # features -> water table depth
    sbatch pipeline/slurm/03_recharge.slurm           # water table depth and GLDAS -> recharge
    sbatch pipeline/slurm/04_plot.slurm               # maps

`pipeline/00_train.py` retrains the model from the solver output.

Input data are not included. Soil van Genuchten parameters are from Montzka et al. (2017).

## Requirements

Python 3 with numpy, pandas, xgboost, torch, matplotlib and cartopy.

The method is described in a paper under review at Water Resources Research.
