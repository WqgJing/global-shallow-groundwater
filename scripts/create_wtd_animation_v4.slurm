#!/bin/bash
#SBATCH --job-name=anim_v4
#SBATCH --account=<your-account>
#SBATCH --partition=cpu-small
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/anim_v4_%j.out

cd /path/to/project/Recharge_Xgboost_montzka
source ~/.bashrc
conda activate gw_viz

python scripts/create_wtd_animation_v4.py
