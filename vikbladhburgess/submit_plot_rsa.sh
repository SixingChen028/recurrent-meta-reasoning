#!/bin/bash


for cost in 0.05
do
    sbatch run_plot_rsa.sh ${cost}
done
