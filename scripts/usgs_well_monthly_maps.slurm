#!/bin/bash
#SBATCH --job-name=usgs_wells
#SBATCH --account=<your-account>
#SBATCH --output=logs/usgs_wells_%j.out
#SBATCH --error=logs/usgs_wells_%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00

cd /path/to/project/Recharge_Xgboost_montzka

module load anaconda3
conda activate gw_viz

echo "Starting USGS well monthly maps at $(date)"
echo "Job ID: $SLURM_JOB_ID"

python scripts/usgs_well_monthly_maps.py

echo "Finished at $(date)"
