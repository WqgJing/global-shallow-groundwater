#!/bin/bash
#SBATCH --job-name=nwis_inventory
#SBATCH --output=logs/nwis_inventory_%j.out
#SBATCH --error=logs/nwis_inventory_%j.err
#SBATCH --account=<your-account>
#SBATCH --partition=cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00

echo "========================================"
echo "USGS NWIS Groundwater Well Inventory"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "========================================"

# Activate conda environment
source ~/.bashrc
conda activate gw_viz

# Change to project directory
cd /path/to/project/Recharge_Xgboost_montzka

# Create output directory
mkdir -p output/usgs_nwis_inventory
mkdir -p logs

# Run inventory query
python scripts/query_usgs_nwis_inventory.py

echo ""
echo "========================================"
echo "Job completed: $(date)"
echo "========================================"
