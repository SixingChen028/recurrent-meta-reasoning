#!/bin/bash


for cost in 0.1
do
    sbatch run_plot_rsa.sh ${cost}
done
