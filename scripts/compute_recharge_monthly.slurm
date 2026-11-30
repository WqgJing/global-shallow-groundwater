#!/bin/bash
#SBATCH --job-name=recharge_monthly
#SBATCH --output=logs/recharge_monthly_%j.out
#SBATCH --error=logs/recharge_monthly_%j.out
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
source ~/.bashrc
conda activate gw_viz

python scripts/compute_recharge_monthly.py
