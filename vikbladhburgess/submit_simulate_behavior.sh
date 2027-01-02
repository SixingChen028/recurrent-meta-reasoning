#!/bin/bash


for sr_corrupt in 1
do
    for sr_corrupt_mode in episode
    do
        for cost in 0.03 0.05 0.07 0.09
        do
            sbatch run_simulate_behavior.sh ${sr_corrupt} ${sr_corrupt_mode} ${cost}
        done
    done
done
