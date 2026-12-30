#!/bin/bash
# Fit one model on Engaging. Submit from the repo root on the cluster, e.g.
#   sbatch --job-name=sim_diverge code/engaging/fit_model.slurm code/run_similarity_mod_diverge.R
# 24 CPUs = 4 chains x 6 threads, as set in the model scripts.
#SBATCH --partition=ou_bcs_normal
#SBATCH --account=mit_general
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

set -eo pipefail
if [ "$#" -ne 1 ]; then
  echo "Usage: sbatch --job-name=<name> code/engaging/fit_model.slurm <model script>" >&2
  exit 1
fi
source code/engaging/env.sh
export TBB_CXX_TYPE=gcc
echo "Fitting: $1"
Rscript "$1"
