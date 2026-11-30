#!/bin/bash
#SBATCH --job-name=inf_v4
#SBATCH --account=<your-account>
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/inference_v4_%j.out

echo "Inference V4 (fixed n_wetting) at $(date)"

cd /path/to/project/Recharge_Xgboost_montzka

source ~/.bashrc
conda activate gw_viz

python scripts/monthly_inference_2024_v4.py

echo "Finished at $(date)"
