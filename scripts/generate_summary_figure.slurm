#!/bin/bash
#SBATCH --job-name=gen_summary
#SBATCH --output=logs/generate_summary_figure_%j.out
#SBATCH --account=<your-account>
#SBATCH --partition=cpu-small
#SBATCH --time=00:30:00
#SBATCH --mem=64G
#SBATCH --ntasks=4

cd /path/to/project/Recharge_Xgboost_montzka

source ~/.bashrc
conda activate gw_viz

python scripts/generate_summary_figure.py
