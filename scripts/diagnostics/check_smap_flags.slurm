#!/bin/bash
#SBATCH --job-name=check_smap
#SBATCH --output=logs/check_smap_%j.out
#SBATCH --error=logs/check_smap_%j.out
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
source ~/.bashrc
conda activate gw_viz

python scripts/diagnostics/check_smap_flags.py
