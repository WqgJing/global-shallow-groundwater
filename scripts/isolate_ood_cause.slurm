#!/bin/bash
#SBATCH --job-name=isolate
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=logs/isolate_ood_%j.out
#SBATCH --error=logs/isolate_ood_%j.err
#SBATCH -A <your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
python scripts/isolate_ood_cause.py
