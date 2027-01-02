import numpy as np
import random

import gymnasium as gym
from gymnasium import Wrapper 
from gymnasium.spaces import Box, Discrete


class RecallSelectEnv(gym.Env):
    """
    A memory recall environment.
    """

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(
            self,
            drift_rate_mean = 0.,
            drift_rate_std = 0.185,
            evidence_std = 0.14,
            threshold = 1.0,
            utility = 2.0,
            t_max = 150,
            stay_cost = 0.02,
            switch_cost = 0.04,
            scale_factor = 1.0,
            seed = None,
        ):
        """
        Construct an environment.
        """

        # set random seed
        self.set_random_seed(seed)

        # initialize parameters
        self.drift_rate_mean = drift_rate_mean # drift rate mean
        self.drift_rate_std = drift_rate_std # drift rate std
        self.evidence_std = evidence_std # std of evidence observation
        self.threshold = threshold # threshold
        self.utility = utility # utility of successful recall
        self.t_max = t_max # max time steps per episode
        self.stay_cost = stay_cost # stay cost
        self.switch_cost = switch_cost # switch cost
        self.scale_factor = scale_factor # reward scale factor
        self.num_items = 2 # number of items

        # initialize action space
        self.action_space = Discrete(3) # (stay, switch, stop)

        # initialize observation space
        observation_shape = (
            1 + # evidence observation
            self.num_items + # current item
            1, # timer
        )
        self.observation_space = Box(low = -np.inf, high = np.inf, shape = observation_shape,)


    def reset(self):
        """
        Reset the environment.
        """

        # reset the trial
        self.init_trial()

        # get observation
        obs = self.get_obs()
    
        # get info
        info = {
            'evidence': self.evidence,
            'cumulative_evidence': self.cumulative_evidences,
            'posterior_mean': self.posterior_means,
            'posterior_std': self.posterior_stds,
            'mask': self.get_action_mask(),
            'current_item': self.current_item,
        }

        return obs, info


    def step(self, action):
        """
        Step the environment.
        """

        self.timer += 1
        done = False
        reward = 0. # initialize reward as 0

        # if stay
        if action == 0:

            # sample evidence
            self.sample_evidence()

            # if reach threshold
            if self.cumulative_evidences[self.current_item] >= self.threshold:

                # add reward
                reward = self.utility * self.scale_factor

                # end episode
                done = True
            
            # if not reached
            elif self.cumulative_evidences[self.current_item] < self.threshold:

                # add cost
                reward = -self.stay_cost * self.scale_factor
        
        # if switch
        elif action == 1:

            # switch current item
            self.current_item = 1 - self.current_item

            # sample evidence
            self.sample_evidence()

            # if reach threshold
            if self.cumulative_evidences[self.current_item] >= self.threshold:

                # add reward
                reward = self.utility * self.scale_factor

                # end episode
                done = True
            
            # if not reached
            elif self.cumulative_evidences[self.current_item] < self.threshold:

                # add cost
                reward = -self.switch_cost * self.scale_factor

        # if stop
        elif action == 2:

            # no cost
            reward = 0.

        # if stop or time out, end epsiode
        if action == 2 or self.timer == self.t_max:
            done = True
        
        # get observation
        obs = self.get_obs()

        # get info
        info = {
            'evidence': self.evidence,
            'cumulative_evidence': self.cumulative_evidences,
            'posterior_mean': self.posterior_means,
            'posterior_std': self.posterior_stds,
            'mask': self.get_action_mask(),
            'current_item': self.current_item,
        }

        return obs, reward, done, False, info
    
    
    def init_trial(self):
        """
        Initialize a trial.
        """

        # initialize timer
        self.timer = 0

        # initialize current item randomly
        self.current_item = np.random.randint(0, self.num_items)

        # sample drift rate
        self.drift_rates = np.random.normal(loc = self.drift_rate_mean, scale = self.drift_rate_std, size = self.num_items)

        # initialize evidence obs
        self.evidence = 0.

        # initialize cumulative evidence
        self.cumulative_evidences = np.zeros((self.num_items,))

        # initialize posterior
        self.posterior_means = np.ones((self.num_items,)) * self.drift_rate_mean
        self.posterior_stds = np.ones((self.num_items,)) * self.drift_rate_std
        self.evidence_histories = [[] for _ in range(self.num_items)]
    

    def sample_evidence(self):
        """
        Sample an evidence.
        """

        # sample evidence
        self.evidence = np.random.normal(loc = self.drift_rates[self.current_item], scale = self.evidence_std)

        # append evidence
        self.evidence_histories[self.current_item].append(self.evidence)

        # update posterior
        self.update_posterior(self.current_item)

        # accumulate evidence
        self.cumulative_evidences[self.current_item] += self.evidence
        
        return self.evidence
    

    def update_posterior(self, item):
        """
        Perform Bayesian update of drift rate posterior given evidence history.
        """

        t = len(self.evidence_histories[item])

        sigma0_sq = self.drift_rate_std ** 2
        sigmae_sq = self.evidence_std ** 2
        precision = 1 / sigma0_sq + t / sigmae_sq
        sigma_post_sq = 1 / precision

        weighted_sum = (self.drift_rate_mean / sigma0_sq) + (sum(self.evidence_histories[item]) / sigmae_sq)
        mu_post = sigma_post_sq * weighted_sum

        self.posterior_means[item] = mu_post
        self.posterior_stds[item] = np.sqrt(sigma_post_sq)
    

    def get_obs(self):
        """
        Get observation.
        """

        # wrap observation
        obs = np.hstack([
            self.evidence,
            self.one_hot_coding(num_classes = self.num_items, labels = self.current_item),
            self.timer,
        ])

        return obs
    

    def get_action_mask(self):
        """
        Get action mask.

        Note:
            no batching is considered here. batching is implemented by vectorzation wrapper.
            if no batch training is used, add the batch dimension and transfer the mask to torch.tensor in trainer.
            if batch training is used, concatenate batches and transfer the mask to torch.tensor in trainer.
        """

        mask = np.ones((self.action_space.n,), dtype = bool)
        
        return mask
    

    def set_random_seed(self, seed):
        """
        Set random seed.
        """

        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)


    def one_hot_coding(self, num_classes, labels = None):
        """
        One-hot code nodes.
        """

        if labels is None:
            labels_one_hot = np.zeros((num_classes,))
        else:
            labels_one_hot = np.eye(num_classes)[labels]

        return labels_one_hot



class MetaLearningWrapper(Wrapper):
    """
    A meta-RL wrapper.
    """

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self, env):
        """
        Construct an wrapper.
        """

        super().__init__(env)

        self.env = env
        # self.drift_rate = env.get_wrapper_attr('drift_rate')
        self.one_hot_coding = env.get_wrapper_attr('one_hot_coding')

        # initialize previous variables
        self.init_prev_variables()

        # define new observation space
        new_observation_shape = (
            self.env.observation_space.shape[0] + # obs
            self.env.action_space.n + # previous action
            1, # previous reward
        )
        self.observation_space = Box(low = -np.inf, high = np.inf, shape = new_observation_shape)


    def step(self, action):
        """
        Step the environment.
        """

        obs, reward, done, truncated, info = self.env.step(action)

        # update previous variables
        self.prev_action = action
        self.prev_reward = reward

        # concatenate previous variables into observation
        obs_wrapped = self.wrap_obs(obs)

        return obs_wrapped, reward, done, truncated, info
    

    def reset(self, seed = None, options = {}):
        """
        Reset the environment.
        """

        obs, info = self.env.reset()

        # initialize previous physical action and reward
        self.init_prev_variables()

        # concatenate previous physical action and reward into observation
        obs_wrapped = self.wrap_obs(obs)

        return obs_wrapped, info
    

    def init_prev_variables(self):
        """
        Reset previous variables.
        """

        self.prev_action = None
        self.prev_reward = 0.


    def wrap_obs(self, obs):
        """
        Wrap observation with previous variables.
        """

        obs_wrapped = np.hstack([
            obs, # current obs
            self.one_hot_coding(num_classes = self.env.action_space.n, labels = self.prev_action),
            self.prev_reward,
        ])
        return obs_wrapped
    



if __name__ == '__main__':
    # test single environment

    import warnings
    warnings.filterwarnings('ignore')
    
    env = RecallSelectEnv()
    env = MetaLearningWrapper(env)

    for i in range(50):

        obs, info = env.reset()
        done = False

        print(f'episode {i + 1}')
        print('initial obs:', obs.shape)
        print('initial info:', info)

        while not done:
            # sample action
            action = env.action_space.sample()

            # step env
            obs, reward, done, truncated, info = env.step(action)

            print(
                'action:', action, '|',
                'reward:', round(reward, 3), '|',
                'obs:', obs.shape, '|',
                'timer:', env.env.timer, '|',
                'done:', done, '|',
                info
            )
        print()