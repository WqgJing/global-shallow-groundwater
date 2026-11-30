#!/bin/bash
#SBATCH --job-name=compare_usgs
#SBATCH --account=<your-account>
#SBATCH --output=logs/compare_usgs_%j.out
#SBATCH --error=logs/compare_usgs_%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

cd /path/to/project/Recharge_Xgboost_montzka

module load anaconda3
conda activate gw_viz

echo "Starting USGS vs XGBoost comparison at $(date)"
echo "Job ID: $SLURM_JOB_ID"

python scripts/compare_usgs_xgboost.py

echo "Finished at $(date)"
