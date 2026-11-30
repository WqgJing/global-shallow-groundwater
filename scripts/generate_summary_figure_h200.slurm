#!/bin/bash
#SBATCH --job-name=gen_summary_h200
#SBATCH --output=logs/generate_summary_figure_h200_%j.out
#SBATCH --account=<your-account>
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mem=64G
#SBATCH --ntasks=1

cd /path/to/project/Recharge_Xgboost_montzka

source ~/.bashrc
conda activate gw_viz

python scripts/generate_summary_figure.py
