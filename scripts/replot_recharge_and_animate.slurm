#!/bin/bash
#SBATCH --job-name=recharge_anim
#SBATCH --output=logs/recharge_anim_%j.out
#SBATCH --error=logs/recharge_anim_%j.out
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
source ~/.bashrc
conda activate gw_viz

python scripts/replot_recharge_and_animate.py
