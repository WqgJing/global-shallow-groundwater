#!/bin/bash
#SBATCH --job-name=plot_4panel
#SBATCH --output=logs/plot_%j.out
#SBATCH --error=logs/plot_%j.out
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
mkdir -p logs figures

source ~/.bashrc
conda activate gw_viz

echo "Step 4: Plot 4-Panel Figures"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo ""

python pipeline/04_plot.py

echo ""
echo "Done: $(date)"
