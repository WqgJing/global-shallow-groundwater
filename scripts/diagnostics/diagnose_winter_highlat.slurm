#!/bin/bash
#SBATCH --job-name=diag_winter
#SBATCH --output=logs/diag_winter_%j.out
#SBATCH --error=logs/diag_winter_%j.out
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
source ~/.bashrc
conda activate gw_viz

python scripts/diagnostics/diagnose_winter_highlat.py
