#!/bin/bash
#SBATCH --job-name=nwis_wtd_maps
#SBATCH --output=logs/nwis_wtd_maps_%j.out
#SBATCH --error=logs/nwis_wtd_maps_%j.err
#SBATCH --account=<your-account>
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

echo "========================================"
echo "USGS NWIS Monthly WTD Maps"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"
echo "========================================"

source ~/.bashrc
conda activate gw_viz

cd /path/to/project/Recharge_Xgboost_montzka
mkdir -p output/nwis_monthly_wtd_2024 logs

export PYTHONUNBUFFERED=1
python scripts/plot_nwis_monthly_wtd.py

echo "========================================"
echo "Done: $(date)"
echo "========================================"
