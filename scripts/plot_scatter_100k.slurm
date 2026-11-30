#!/bin/bash
#SBATCH --job-name=scatter_100k
#SBATCH --output=logs/scatter_100k_%j.out
#SBATCH --error=logs/scatter_100k_%j.out
#SBATCH --partition=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --account=<your-account>

cd /path/to/project/Recharge_Xgboost_montzka
module load anaconda3
conda activate gw_viz

python scripts/plot_scatter_100k.py
