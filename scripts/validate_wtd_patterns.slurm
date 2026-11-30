#!/bin/bash
#SBATCH --job-name=validate_wtd
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/validate_wtd_%j.out

cd /path/to/project/Recharge_Xgboost_montzka

python scripts/validate_wtd_patterns.py
