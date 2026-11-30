#!/bin/bash
#SBATCH --job-name=debug_soylu
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/debug_soylu_%j.out
#SBATCH --partition=inferno
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --account=<your-account>

source ~/.bashrc
conda activate gw_viz
python /path/to/project/Recharge_Xgboost_montzka/scripts/debug_soylu.py
