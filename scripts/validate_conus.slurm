#!/bin/bash
#SBATCH --job-name=validate_conus
#SBATCH --output=logs/validate_conus_%j.out
#SBATCH --error=logs/validate_conus_%j.err
#SBATCH --account=<your-account>
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

echo "========================================"
echo "CONUS WTD Validation vs USGS NWIS Wells"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "========================================"

# Activate conda environment
source ~/.bashrc
conda activate gw_viz

# Change to project directory
cd /path/to/project/Recharge_Xgboost_montzka

# Create logs directory if not exists
mkdir -p logs

# Run validation
python scripts/validate_wtd_conus_nwis.py

echo ""
echo "========================================"
echo "Job completed: $(date)"
echo "========================================"
