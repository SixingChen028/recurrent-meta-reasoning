import os
import gymnasium as gym
import torch

from modules import *

torch.set_num_threads(1)


if __name__ == '__main__':

    # parse args
    parser = ArgParser()
    args = parser.args

    # set random seed
    seed = int(args.jobid)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # set experiment path
    exp_path = os.path.join(args.path, f'exp_{args.cost}_{args.jobid}')
    if not os.path.exists(exp_path):
        os.makedirs(exp_path)

    # set environment
    seeds = [random.randint(0, 1000) for _ in range(args.batch_size)]
    env = gym.vector.SyncVectorEnv([
        lambda: MetaLearningWrapper(
            CircularRolloutEnv(
                reward_point = args.reward_point,
                default_point = args.default_point,
                t_max = args.t_max,
                cost = args.cost_pretrain,
                on_path_bonus = args.on_path_bonus,
                bonus_mode = args.bonus_mode,
                scale_factor = args.scale_factor,
                shuffle_nodes = args.shuffle_nodes,
                sr_corrupt = bool(args.sr_corrupt),
                sr_corrupt_mode = args.sr_corrupt_mode_pretrain,
                seed = seeds[i],
            )
        )
        for i in range(args.batch_size)
    ])

    # set net
    net = SharedGRURecurrentActorCriticPolicy(
        feature_size = env.single_observation_space.shape[0],
        action_size = env.single_action_space.n,
        hidden_size = args.hidden_size,
        kappa_squared = args.kappa_squared,
    )

    # compute number of batches
    num_batches = args.num_episodes_pretrain // args.batch_size

    # set model
    model = BatchMaskA2C(
        net = net,
        env = env,
        lr = args.lr,
        batch_size = args.batch_size,
        max_grad_norm = args.max_grad_norm,
        gamma = args.gamma,
        lamda = args.lamda,
        beta_v = args.beta_v,
        beta_e = args.beta_e,
        entropy_schedule = np.linspace(
            args.beta_e_init,
            args.beta_e_final,
            num_batches // 2,
        )
    )

    # set on-path bonus schedule
    on_path_bonus_schedule = np.concatenate([
        np.full(num_batches // 2, args.on_path_bonus),
        np.linspace(args.on_path_bonus, 0., num_batches - num_batches // 2),
    ])

    # train network
    data_pretrain = model.learn(
        num_episodes = args.num_episodes_pretrain,
        print_frequency = 2000,
        on_path_bonus_schedule = on_path_bonus_schedule,
    )

    # set environment
    seeds = [random.randint(0, 1000) for _ in range(args.batch_size)]
    env = gym.vector.SyncVectorEnv([
        lambda: MetaLearningWrapper(
            CircularRolloutEnv(
                reward_point = args.reward_point,
                default_point = args.default_point,
                t_max = args.t_max,
                cost = args.cost,
                on_path_bonus = 0.,
                bonus_mode = args.bonus_mode,
                scale_factor = args.scale_factor,
                shuffle_nodes = args.shuffle_nodes,
                sr_corrupt = bool(args.sr_corrupt),
                sr_corrupt_mode = args.sr_corrupt_mode,
                seed = seeds[i],
            )
        )
        for i in range(args.batch_size)
    ])

    # set model
    model = BatchMaskA2C(
        net = net,
        env = env,
        lr = args.lr,
        batch_size = args.batch_size,
        max_grad_norm = args.max_grad_norm,
        gamma = args.gamma,
        lamda = args.lamda,
        beta_v = args.beta_v,
        beta_e = args.beta_e_final,
        entropy_schedule = None,
    )

    # train network
    data_finetune = model.learn(
        num_episodes = args.num_episodes,
        print_frequency = 2000,
    )

    # save net
    model.save_net(os.path.join(exp_path, f'net.pth'))