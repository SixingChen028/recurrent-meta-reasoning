#!/bin/bash

for sr_corrupt in 1
do
    for sr_corrupt_mode_pretrain in episode # rule # world
    do
        for sr_corrupt_mode in episode
        do
            for on_path_bonus in 0.05
            do
                for bonus_mode in ordered
                do
                    for cost in 0.03 0.05 0.07 0.09
                    do
                        cost_pretrain=${cost}
                        sbatch run_train.sh ${sr_corrupt} ${sr_corrupt_mode_pretrain} ${sr_corrupt_mode} ${on_path_bonus} ${bonus_mode} ${cost_pretrain} ${cost}
                    done
                done
            done
        done
    done
done