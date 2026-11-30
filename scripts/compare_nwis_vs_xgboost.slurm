#!/bin/bash
#SBATCH --job-name=compare_wtd
#SBATCH --output=logs/compare_wtd_%j.out
#SBATCH --error=logs/compare_wtd_%j.err
#SBATCH --account=<your-account>
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00

echo "========================================"
echo "NWIS vs XGBoost WTD Comparison"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"
echo "========================================"

source ~/.bashrc
conda activate gw_viz

cd /path/to/project/Recharge_Xgboost_montzka
mkdir -p output/validation_nwis_vs_xgboost logs

export PYTHONUNBUFFERED=1
python scripts/compare_nwis_vs_xgboost.py

echo "========================================"
echo "Done: $(date)"
echo "========================================"
