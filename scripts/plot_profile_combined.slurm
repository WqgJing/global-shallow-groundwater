#!/bin/bash
#SBATCH --job-name=profile_combined
#SBATCH --output=logs/profile_combined_%j.out
#SBATCH --error=logs/profile_combined_%j.out
#SBATCH --partition=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
source ~/.bashrc
conda activate gw_viz

python scripts/plot_profile_combined.py
