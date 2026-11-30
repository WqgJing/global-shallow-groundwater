#!/bin/bash
#SBATCH --job-name=wtd_validation
#SBATCH --output=/path/to/project/Recharge_Xgboost_montzka/logs/wtd_validation_%j.out
#SBATCH --error=/path/to/project/Recharge_Xgboost_montzka/logs/wtd_validation_%j.err
#SBATCH --account=<your-account>
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00

# Load modules
module load anaconda3/2024.02
source activate /path/to/home/.conda/envs/fem_env

# Run validation analysis
cd /path/to/project/Recharge_Xgboost_montzka
python scripts/wtd_validation_analysis.py

echo "Validation complete"
