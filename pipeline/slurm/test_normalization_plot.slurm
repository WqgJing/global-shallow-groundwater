#!/bin/bash
#SBATCH --job-name=norm_plot
#SBATCH --output=logs/test_norm_plot_%j.out
#SBATCH --error=logs/test_norm_plot_%j.out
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
mkdir -p logs output/wtd_scaled92 figures

source ~/.bashrc
conda activate gw_viz

echo "Normalization plot: scaled inference + save CSVs + 3-row comparison"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
echo ""

python pipeline/test_normalization_plot.py

echo ""
echo "Done: $(date)"
