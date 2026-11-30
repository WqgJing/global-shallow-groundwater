#!/bin/bash
#SBATCH --job-name=extract_feat
#SBATCH --output=logs/extract_features_%j.out
#SBATCH --error=logs/extract_features_%j.out
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
mkdir -p logs

source ~/.bashrc
conda activate gw_viz

echo "Step 1: Feature Extraction"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo ""

python pipeline/01_extract_features.py

echo ""
echo "Done: $(date)"
