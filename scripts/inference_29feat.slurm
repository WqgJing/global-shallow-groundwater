#!/bin/bash
#SBATCH --job-name=inf_29f
#SBATCH --output=logs/inference_29feat_%j.out
#SBATCH --error=logs/inference_29feat_%j.err
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --qos=inferno
#SBATCH -A <your-account>

cd /path/to/project/Recharge_Xgboost_montzka
source ~/.bashrc
conda activate gw_viz 2>/dev/null || true

echo "Monthly Inference (29 features) at $(date)"
python scripts/monthly_inference_2024_29feat.py
echo "Finished at $(date)"
