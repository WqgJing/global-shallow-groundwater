#!/bin/bash
#SBATCH --job-name=xgb_eval
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/plot_model_training_results_%j.out
#SBATCH --error=logs/plot_model_training_results_%j.err
#SBATCH -A <your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
mkdir -p logs figures

echo "XGBoost Evaluation at $(date)"
python scripts/plot_model_training_results.py
echo "Finished at $(date)"
