#!/bin/bash
#SBATCH --job-name=ep
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --mem-per-cpu=10G
#SBATCH -e ./results/slurm-%A_%a.err
#SBATCH -o ./results/slurm-%A_%a.out
#SBATCH --array=0-4

python -u train.py \
    --jobid=$SLURM_ARRAY_TASK_ID \
    --path=./results \
    --sr_corrupt=${1} \
    --sr_corrupt_mode_pretrain=${2} \
    --sr_corrupt_mode=${3} \
    --on_path_bonus=${4} \
    --bonus_mode=${5} \
    --cost_pretrain=${6} \
    --cost=${7}
