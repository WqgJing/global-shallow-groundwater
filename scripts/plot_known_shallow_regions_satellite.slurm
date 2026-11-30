#!/bin/bash
#SBATCH --job-name=shallow_reg
#SBATCH --account=<your-account>
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/shallow_reg_%j.out
#SBATCH --error=/path/to/project/Recharge_Xgboost_montzka/logs/shallow_reg_%j.out
#SBATCH --partition=cpu-small
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

echo "======================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "======================================"

cd /path/to/project/Recharge_Xgboost_montzka

source ~/.bashrc
conda activate gw_viz

python scripts/plot_known_shallow_regions_satellite.py

echo "======================================"
echo "End time: $(date)"
echo "======================================"
