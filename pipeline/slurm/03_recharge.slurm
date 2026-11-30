#!/bin/bash
#SBATCH --job-name=recharge
#SBATCH --output=logs/recharge_%j.out
#SBATCH --error=logs/recharge_%j.out
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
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

echo "Step 3: Recharge Computation"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
echo ""

python pipeline/03_recharge.py

echo ""
echo "Done: $(date)"
