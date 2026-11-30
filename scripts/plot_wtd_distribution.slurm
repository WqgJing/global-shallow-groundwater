#!/bin/bash
#SBATCH --job-name=wtd_dist
#SBATCH --account=<your-account>
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/wtd_dist_%j.out
#SBATCH --error=/path/to/project/Recharge_Xgboost_montzka/logs/wtd_dist_%j.err

echo "======================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "======================================"

cd /path/to/project/Recharge_Xgboost_montzka

source ~/.bashrc
conda activate gw_viz

python scripts/plot_wtd_distribution.py

echo "======================================"
echo "End time: $(date)"
echo "======================================"
