#!/bin/bash
#SBATCH --job-name=phys_consistency
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/phys_consistency_%j.out
#SBATCH --error=/path/to/project/Recharge_Xgboost_montzka/logs/phys_consistency_%j.err
#SBATCH --account=<your-account>
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00

# Load Python environment
module load anaconda3/2024.02
source activate /path/to/home/.conda/envs/fem_env

# Run analysis
cd /path/to/project/Recharge_Xgboost_montzka
python scripts/physical_consistency_analysis.py

echo "Physical consistency analysis complete"
