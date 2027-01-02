#!/bin/bash


for sr_corrupt in 1
do
    for sr_corrupt_mode in episode
    do
        for cost in 0.06 0.1 0.14 0.18
        do
            sbatch run_analysis_behavior.sh ${sr_corrupt} ${sr_corrupt_mode} ${cost}
        done
    done
done
