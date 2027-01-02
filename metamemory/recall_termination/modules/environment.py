import numpy as np
import random

import gymnasium as gym
from gymnasium import Wrapper 
from gymnasium.spaces import Box, Discrete


class RecallStopEnv(gym.Env):
    """
    A memory recall environment.
    """

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(
            self,
            drift_rate_mean = -0.002,
            drift_rate_std = 0.186,
            evidence_std = 0.139,
            threshold = 1.0,
            utility = 3.0,
            t_max = 100,
            cost = 0.014,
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
        self.cost = cost # cost per action
        self.scale_factor = scale_factor # reward scale factor

        # initialize action space
        self.action_space = Discrete(2) # (search, stop)

        # initialize observation space
        observation_shape = (
            2, # evidence obs, timer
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
            'cumulative_evidence': self.cumulative_evidence,
            'posterior_mean': self.posterior_mean,
            'posterior_std': self.posterior_std,
            'mask': self.get_action_mask(),
        }

        return obs, info


    def step(self, action):
        """
        Step the environment.
        """

        self.timer += 1
        done = False
        reward = 0. # initialize reward as 0

        # if search
        if action == 0:

            # sample evidence
            self.sample_evidence()

            # if reach threshold
            if self.cumulative_evidence >= self.threshold:

                # add reward
                reward = self.utility * self.scale_factor

                # end episode
                done = True
            
            # if not reached
            elif self.cumulative_evidence < self.threshold:

                # add cost
                reward = -self.cost * self.scale_factor

        # if stop
        elif action == 1:

            # no cost
            reward = 0.

        # if stop or time out, end epsiode
        if action == 1 or self.timer == self.t_max:
            done = True
        
        # get observation
        obs = self.get_obs()

        # get info
        info = {
            'evidence': self.evidence,
            'cumulative_evidence': self.cumulative_evidence,
            'posterior_mean': self.posterior_mean,
            'posterior_std': self.posterior_std,
            'mask': self.get_action_mask(),
        }

        return obs, reward, done, False, info
    
    
    def init_trial(self):
        """
        Initialize a trial.
        """

        # initialize timer
        self.timer = 0

        # sample drift rate
        self.drift_rate = np.random.normal(loc = self.drift_rate_mean, scale = self.drift_rate_std)

        # initialize evidence obs
        self.evidence = 0.

        # initialize cumulative evidence
        self.cumulative_evidence = 0.

        # initialize posterior
        self.posterior_mean = self.drift_rate_mean
        self.posterior_std = self.drift_rate_std
        self.evidence_history = []


    def sample_evidence(self):
        """
        Sample an evidence.
        """

        # sample evidence
        self.evidence = np.random.normal(loc = self.drift_rate, scale = self.evidence_std)

        # append evidence
        self.evidence_history.append(self.evidence)

        # update posterior
        self.update_posterior()

        # accumulate evidence
        self.cumulative_evidence += self.evidence
        
        return self.evidence
    

    def update_posterior(self):
        """
        Perform Bayesian update of drift rate posterior given evidence history.
        """

        t = len(self.evidence_history)

        # prior variance
        sigma0_sq = self.drift_rate_std ** 2

        # likelihood variance
        sigmae_sq = self.evidence_std ** 2

        # posterior variance and precision
        precision = 1 / sigma0_sq + t / sigmae_sq
        sigma_post_sq = 1 / precision

        # posterior mean
        weighted_sum = (self.drift_rate_mean / sigma0_sq) + (sum(self.evidence_history) / sigmae_sq)
        mu_post = sigma_post_sq * weighted_sum

        # set posterior mean and std
        self.posterior_mean = mu_post
        self.posterior_std = np.sqrt(sigma_post_sq)
    

    def get_obs(self):
        """
        Get observation.
        """

        # wrap observation
        obs = np.hstack([
            self.evidence,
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
    
    env = RecallStopEnv()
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