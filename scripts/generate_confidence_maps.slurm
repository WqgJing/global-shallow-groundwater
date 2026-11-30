#!/bin/bash
#SBATCH --job-name=conf_maps
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/conf_maps_%j.out
#SBATCH --error=/path/to/project/Recharge_Xgboost_montzka/logs/conf_maps_%j.out
#SBATCH --partition=inferno
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --account=<your-account>

echo "========================================"
echo "Generating Confidence Maps"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $HOSTNAME"
echo "Start time: $(date)"
echo "========================================"

source ~/.bashrc
conda activate gw_viz

cd /path/to/project/Recharge_Xgboost_montzka

python scripts/generate_confidence_maps.py

echo "========================================"
echo "End time: $(date)"
echo "========================================"
