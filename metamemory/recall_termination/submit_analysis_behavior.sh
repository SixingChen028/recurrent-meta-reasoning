#!/bin/bash

for cost in 0.02
do
    sbatch run_analysis_behavior.sh ${cost}
done
