#!/bin/bash

for stay_cost in 0.01
do
    for switch_cost in 0.08
    do
        for beta_e_final in 0.01
        do
            sbatch run_analysis_behavior.sh ${stay_cost} ${switch_cost} ${beta_e_final}
        done
    done
done
