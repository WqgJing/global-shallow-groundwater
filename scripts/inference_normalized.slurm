#!/bin/bash
#SBATCH --job-name=inf_norm
#SBATCH --output=logs/inference_normalized_%j.out
#SBATCH --error=logs/inference_normalized_%j.err
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --qos=inferno
#SBATCH -A <your-account>

cd /path/to/project/Recharge_Xgboost_montzka
source ~/.bashrc
conda activate gw_viz 2>/dev/null || true

echo "Monthly Inference (Normalized) at $(date)"
python scripts/monthly_inference_2024_normalized.py
echo "Finished at $(date)"
