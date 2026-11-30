#!/bin/bash
#SBATCH --job-name=shallow_deep_dist
#SBATCH --account=<your-account>
#SBATCH --partition=inferno
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/shallow_deep_dist_%j.out

cd /path/to/project/Recharge_Xgboost_montzka
source ~/.bashrc
conda activate gw_viz

python scripts/plot_shallow_deep_distributions.py
