#!/bin/bash

for cost in 0.02
do
    sbatch run_train.sh ${cost}
done
