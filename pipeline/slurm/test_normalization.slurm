#!/bin/bash
#SBATCH --job-name=norm_test
#SBATCH --output=logs/test_norm_%j.out
#SBATCH --error=logs/test_norm_%j.out
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
mkdir -p logs

source ~/.bashrc
conda activate gw_viz

echo "Normalization mismatch diagnostic"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
echo ""

python pipeline/test_normalization.py

echo ""
echo "Done: $(date)"
