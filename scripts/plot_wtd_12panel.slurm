#!/bin/bash
#SBATCH --job-name=wtd_12panel
#SBATCH --account=<your-account>
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/wtd_12panel_%j.out
#SBATCH --error=/path/to/project/Recharge_Xgboost_montzka/logs/wtd_12panel_%j.out
#SBATCH --partition=cpu-small
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

echo "======================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "======================================"

cd /path/to/project/Recharge_Xgboost_montzka

source ~/.bashrc
conda activate gw_viz

python scripts/plot_wtd_12panel.py

echo "======================================"
echo "End time: $(date)"
echo "======================================"
