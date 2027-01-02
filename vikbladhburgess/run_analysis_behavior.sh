#!/bin/bash
#SBATCH --job-name=vb
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --mem-per-cpu=4G
#SBATCH -e ./results/slurm-%A_%a.err
#SBATCH -o ./results/slurm-%A_%a.out
#SBATCH --array=0-4

python -u analysis_behavior.py \
    --jobid=$SLURM_ARRAY_TASK_ID \
    --path=./results \
    --sr_corrupt=${1} \
    --sr_corrupt_mode=${2} \
    --cost=${3}
