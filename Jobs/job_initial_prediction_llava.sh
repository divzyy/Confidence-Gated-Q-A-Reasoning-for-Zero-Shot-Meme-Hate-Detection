#!/bin/bash
#SBATCH --job-name=v2_initial_prediction
#SBATCH --output=Logs/initial_prediction_llava_l4_%j.out
#SBATCH --error=Logs/initial_prediction_llava_l4_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=24:00:00
#SBATCH --partition=gpu-mig-40g
#SBATCH --gres=gpu:4g.40gb:1

echo "========================================"
echo "Job started: $(date)"
echo "Node: $HOSTNAME"
echo "Job ID: $SLURM_JOB_ID"
echo "========================================"

module purge
module load ALICE/default
module load CUDA/12.4.0
module load Miniconda3/24.7.1-0

# 1. Install GPU dependencies
source /easybuild/software/Miniconda3/24.7.1-0/etc/profile.d/conda.sh
conda activate base
conda activate nlp_env

echo "Python: $(which python)"

cd "$SLURM_SUBMIT_DIR/Codes"

# 1. Code execution
echo "Running initial Hate meme prediction using Llava .."
python -u initial_prediction_llava.py

echo "Job finished: $(date)"

