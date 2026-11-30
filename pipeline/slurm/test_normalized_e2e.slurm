#!/bin/bash
#SBATCH --job-name=norm_e2e
#SBATCH --output=logs/norm_e2e_%j.out
#SBATCH --error=logs/norm_e2e_%j.out
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --account=<your-account>
#SBATCH -q inferno

cd /path/to/project/Recharge_Xgboost_montzka
mkdir -p logs output/model_normalized output/features_normalized output/wtd_normalized figures

source ~/.bashrc
conda activate gw_viz

echo "Normalized E2E: Train -> Extract -> Inference -> Plot"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
echo ""

python pipeline/test_normalized_e2e.py

echo ""
echo "Done: $(date)"
