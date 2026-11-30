#!/bin/bash
#SBATCH --job-name=gen_shap_plots
#SBATCH --output=logs/generate_shap_plots_%j.out
#SBATCH --account=<your-account>
#SBATCH --partition=gpu-v100
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=64G
#SBATCH --ntasks=1

cd /path/to/project/Recharge_Xgboost_montzka

source ~/.bashrc
conda activate gw_viz

# Install shap if not present
pip install shap --quiet

python scripts/generate_shap_plots.py
