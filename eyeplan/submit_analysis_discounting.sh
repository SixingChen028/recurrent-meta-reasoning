#!/bin/bash

# for cost in 0.16 0.24 0.32
# do
#     for beta_e_final in 0.04
#     do
#         for kappa_squared in 0.0 0.1 0.2 0.3 0.4 0.5 0.6
#         do
#             sbatch run_analysis_discounting.sh ${cost} ${beta_e_final} ${kappa_squared}
#         done
#     done
# done

for cost in 0.24
do
    for beta_e_final in 0.04
    do
        for kappa_squared in 0.0
        do
            sbatch run_analysis_discounting.sh ${cost} ${beta_e_final} ${kappa_squared}
        done
    done
done