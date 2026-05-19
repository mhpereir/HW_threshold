#!/bin/bash
#PBS -S /bin/bash
#PBS -N hw_extrap_test
#PBS -l select=1:ncpus=6:mem=24gb
#PBS -j oe
#PBS -o /dev/null
# PBS -o /home/mhpereir/HW_thresholds/logs/

LOGFILE="/home/mhpereir/HW_thresholds/logs/${PBS_JOBID}_hw_clim_thresh_visualization.log"
exec > >(tee -a "${LOGFILE}") 2>&1

set -euo pipefail

export MAMBA_ROOT_PREFIX=/home/mhpereir/miniconda3
source /home/mhpereir/miniconda3/etc/profile.d/mamba.sh
mamba activate dev_env

cd /home/mhpereir/HW_thresholds

mkdir -p logs

SCRIPT_PATH="/home/mhpereir/HW_thresholds/scripts/hw_climatology_threshold_visualization.py"
LOG_PATH="logs/hw_climatology_threshold_visualization_era5.log"


/usr/bin/time -v python "$SCRIPT_PATH" \
  --periods 1940:1980 1984:2024 \
  --percentiles 5 95
  2>&1 | tee "$LOG_PATH"

echo "[info] $(date -Is) finished extrapolation benchmark"
