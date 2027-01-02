#!/bin/bash


for sr_corrupt in 1
do
    for sr_corrupt_mode in episode
    do
        for cost in 0.05
        do
            sbatch run_simulate_rsa.sh ${sr_corrupt} ${sr_corrupt_mode} ${cost}
        done
    done
done
