#!/bin/bash
#SBATCH --job-name=monthly_wtd
#SBATCH --output=logs/monthly_wtd_2024_%j.out
#SBATCH --error=logs/monthly_wtd_2024_%j.out
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

echo "Monthly WTD Generation - 2024 (12 months)"
echo "=========================================="
echo "Start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1

cd /path/to/project/Recharge_Xgboost_montzka

source ~/.bashrc
conda activate gw_viz

python scripts/generate_monthly_wtd_2024.py

echo ""
echo "Finished: $(date)"
