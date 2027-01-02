#!/bin/bash

for cost in 0.02
do
    sbatch run_plot_behavior.sh ${cost}
done
