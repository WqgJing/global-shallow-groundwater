#!/bin/bash
#SBATCH --job-name=se_sweep
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=logs/sweep_se_confidence_%j.out
#SBATCH --error=logs/sweep_se_confidence_%j.err
#SBATCH -A <your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
python scripts/sweep_se_confidence.py
