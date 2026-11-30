#!/bin/bash
#SBATCH --job-name=plot_4panel
#SBATCH --output=logs/plot_4panel_%j.out
#SBATCH --error=logs/plot_4panel_%j.out
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --account=<your-account>

cd /path/to/project/Recharge_Xgboost_montzka
mkdir -p logs figures

source ~/.bashrc
conda activate gw_viz

echo "Starting 4-panel highlights figure generation"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo ""

python scripts/plot_4panel_highlights.py

echo ""
echo "Done: $(date)"
