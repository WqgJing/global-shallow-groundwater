#!/bin/bash
#SBATCH --job-name=inference
#SBATCH --output=logs/inference_%j.out
#SBATCH --error=logs/inference_%j.out
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
mkdir -p logs

source ~/.bashrc
conda activate gw_viz

echo "Step 2: XGBoost Inference"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
echo ""

python pipeline/02_inference.py

echo ""
echo "Done: $(date)"
