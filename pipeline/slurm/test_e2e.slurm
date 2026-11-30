#!/bin/bash
#SBATCH --job-name=e2e_test
#SBATCH --output=logs/test_e2e_%j.out
#SBATCH --error=logs/test_e2e_%j.out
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
mkdir -p logs output/model_retrained output/wtd_retrained figures

source ~/.bashrc
conda activate gw_viz

echo "End-to-End Pipeline Test: Retrain -> Inference -> Plot -> Compare"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
echo ""

python pipeline/test_e2e.py

echo ""
echo "Done: $(date)"
