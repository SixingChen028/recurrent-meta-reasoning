import os
import numpy as np
import random
import torch
import warnings
warnings.filterwarnings('ignore')

from modules import *

torch.set_num_threads(1)


if __name__ == '__main__':

    # set random seed
    seed = 15
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # parse args
    parser = ArgParser()
    args = parser.args

    # set experiment path
    exp_path = os.path.join(args.path, f'exp_{args.cost}_{args.jobid}')

    # load net
    net = torch.load(os.path.join(exp_path, f'net.pth'), weights_only = False)

    # set environment
    env = MetaLearningWrapper(
        CircularRolloutEnv(
            reward_point = args.reward_point,
            default_point = args.default_point,
            t_max = args.t_max,
            cost = args.cost,
            on_path_bonus = 0.,
            scale_factor = args.scale_factor,
            shuffle_nodes = False,
            sr_corrupt = bool(args.sr_corrupt),
            sr_corrupt_mode = args.sr_corrupt_mode,
        )
    )

    # simulate
    num_trials = 100000
    data = simulate(
        net = net,
        env = env,
        num_trials = num_trials,
        greedy = False,
        include_hidden = False,
        include_logits = False,
        include_policy = False,
    )
    save_data(data, os.path.join(exp_path, f'data_simulation_behavior.p'))
