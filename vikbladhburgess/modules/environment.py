import numpy as np
import random
import gymnasium as gym
from gymnasium import Wrapper 
from gymnasium.spaces import Box, Discrete


class CircularRolloutEnv(gym.Env):
    """
    A decision tree environment.
    """

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(
            self,
            reward_point = 2.,
            default_point = -1.,
            t_max = 30,
            cost = 0.01,
            on_path_bonus = 0.1,
            bonus_mode = 'unordered',
            scale_factor = 1,
            shuffle_nodes = True,
            sr_corrupt = False,
            sr_corrupt_mode = 'world',
            seed = None,
        ):
        """
        Construct an environment.
        """

        self.reward_point = reward_point # reward point
        self.default_point = default_point # default point
        self.t_max = t_max # max time steps per episode
        self.cost = cost # cost per action
        self.scale_factor = scale_factor # reward scale facto
        self.shuffle_nodes = shuffle_nodes # if resample node features every episode

        # on-path bonus parameters
        self.on_path_bonus = on_path_bonus
        self.bonus_mode = bonus_mode # 'unordered' or 'ordered'

        # successor feature parameters
        self.sr_corrupt = sr_corrupt # if corrupt successor features
        self.sr_corrupt_mode = sr_corrupt_mode # 'world', 'rule', or 'episode'

        # set random seed
        self.set_random_seed(seed)

        # initialize graph
        self.num_nodes = 9
        self.nodes = np.arange(9)

        # initialize stop features
        self.num_stop_features = 3
        self.stop_feature_dict = {
            0: 0, # yellow
            1: 1, # green
            2: 2, # red
            3: 0,
            4: 1,
            5: 2,
            6: 0,
            7: 1,
            8: 2,
        }

        # initialize reward features
        self.num_reward_features = 3
        self.reward_feature_dict = {
            0: 0, # vehicle
            1: 1, # animal
            2: 0,
            3: 2, # fruit
            4: 0,
            5: 1,
            6: 1,
            7: 2,
            8: 2,
        }

        # initialize action space
        self.action_space = Discrete(self.num_nodes + 2) # rollout, reset, accept, reject

        # initialize observation space
        observation_shape = (
            self.num_nodes + # fixation node (num_nodes,)
            self.num_nodes + # start node (num_nodes,)
            self.num_reward_features + # fixated reward feature (num_reward_features,)
            self.num_stop_features + # fixated stop feature (num_stop_features,)
            self.num_reward_features + # reward rule (num_reward_features,)
            self.num_stop_features + # stop rule (num_stop_features,)
            self.num_nodes + # next node (num_nodes,)
            self.num_reward_features + # successor reward feature counts (num_reward_features,)
            self.num_stop_features, # successor stop feature counts (num_stop_features,)
        )
        self.observation_space = Box(low = -np.inf, high = np.inf, shape = observation_shape)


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
            'mask': self.get_action_mask(),
        }

        return obs, info


    def step(self, action):
        """
        Step the environment.
        """

        action = int(action)

        self.time_elapsed += 1
        done = False
        reward = -self.cost * self.scale_factor # initialize reward as cost

        # simulate
        if action < self.num_nodes:

            # bonus for simulating the next node on the path
            if self.bonus_mode == 'ordered':
                if (
                    self.path_progress + 1 < len(self.rollout_path)
                    and self.fixation_node == self.rollout_path[self.path_progress]
                    and action == self.rollout_path[self.path_progress + 1]
                ):
                    reward += self.on_path_bonus * self.scale_factor
                    self.path_progress += 1

            # bonus for simulating any unvisited node on the path
            else:
                if action in self.rollout_path[1:] and action not in self.on_path_visited:
                    reward += self.on_path_bonus * self.scale_factor
                    self.on_path_visited.add(action)

            self.fixation_node = action

        # accept
        elif action == self.num_nodes:
            reward = self.compute_cumulative_reward() * self.scale_factor

        # reject
        elif action == self.num_nodes + 1:
            reward = 0.

        # done
        if action in [self.num_nodes, self.num_nodes + 1] or self.time_elapsed == self.t_max:
            # finish the trial
            done = True

        # get observation
        obs = self.get_obs()
    
        # get info
        info = {
            'mask': self.get_action_mask(),
        }

        return obs, reward, done, False, info
    
    
    def init_trial(self):
        """
        Initialize a trial.
        """

        # initialize time elapsed
        self.time_elapsed = 0

        # shuffle nodes
        if self.shuffle_nodes:
            self.nodes = np.random.permutation(self.num_nodes)
        else:
            self.nodes = np.arange(self.num_nodes)

        # sample start node
        self.start_node = np.random.choice(self.nodes)

        # sample features of the trial
        self.reward_feature = np.random.choice(np.arange(self.num_reward_features))
        self.stop_feature = np.random.choice(np.arange(self.num_stop_features))

        # sample features of the nodes
        if self.shuffle_nodes:
            self.reward_feature_dict = {i: int(np.random.choice(self.num_reward_features)) for i in range(self.num_nodes)}
            self.stop_feature_dict = {i: int(np.random.choice(self.num_stop_features)) for i in range(self.num_nodes)}

            # make sure at least one non-start node has the stop feature
            non_start_nodes = [i for i in range(self.num_nodes) if i != self.start_node]
            if not any(self.stop_feature_dict[i] == self.stop_feature for i in non_start_nodes):
                self.stop_feature_dict[np.random.choice(non_start_nodes)] = self.stop_feature

        # initialize fixation node
        self.fixation_node = self.start_node.copy()

        # pre-compute the true rollout path for this trial (used by on-path bonus)
        self.rollout_path = self.compute_rollout_path()
        self.on_path_visited = set() # visited nodes on the path
        self.path_progress = 0 # progress along the path

        # set the graph for successor features
        self.set_sr_corruption()


    def set_sr_corruption(self):
        """
        Set the graph and the stop feature for successor features.
        """

        # accurate successor features
        if not self.sr_corrupt:
            self.sr_nodes = self.nodes
            self.sr_reward_feature_dict = self.reward_feature_dict
            self.sr_stop_feature_dict = self.stop_feature_dict
            self.sr_stop_feature = self.stop_feature
            return

        # resample the stop feature
        if self.sr_corrupt_mode in ('rule', 'episode'):
            self.sr_nodes = self.nodes
            self.sr_reward_feature_dict = self.reward_feature_dict
            self.sr_stop_feature_dict = self.stop_feature_dict

            non_start_nodes = [i for i in range(self.num_nodes) if i != self.start_node]
            present = {self.stop_feature_dict[i] for i in non_start_nodes}

            # sample from all stop features
            if self.sr_corrupt_mode == 'episode':
                candidate = int(np.random.choice(self.num_stop_features))
                if candidate == self.stop_feature:
                    self.sr_stop_feature = self.stop_feature
                else:
                    self.sr_stop_feature = candidate if candidate in present else self.stop_feature

            # sample from the other stop features
            else:
                alternatives = [f for f in range(self.num_stop_features) if f != self.stop_feature and f in present]
                self.sr_stop_feature = int(np.random.choice(alternatives)) if alternatives else self.stop_feature
            return

        # resample the graph
        self.sr_nodes = np.random.permutation(self.num_nodes)
        self.sr_reward_feature_dict = {i: int(np.random.choice(self.num_reward_features)) for i in range(self.num_nodes)}
        self.sr_stop_feature_dict = {i: int(np.random.choice(self.num_stop_features)) for i in range(self.num_nodes)}
        self.sr_stop_feature = self.stop_feature

        # make sure at least one non-start node has the stop feature
        non_start_nodes = [i for i in range(self.num_nodes) if i != self.start_node]
        if not any(self.sr_stop_feature_dict[i] == self.stop_feature for i in non_start_nodes):
            self.sr_stop_feature_dict[int(np.random.choice(non_start_nodes))] = self.stop_feature
    

    def set_on_path_bonus(self, value):
        """
        Set on-path bonus.
        """

        self.on_path_bonus = value


    def compute_rollout_path(self):
        """
        Compute the ordered list of nodes visited in a correct forward rollout,
        starting from start_node and stopping (inclusive) at the first stop node.
 
        Returns:
            path: list of int. nodes on the true rollout path, including start ans stop node.
        """
 
        path = [self.start_node]
        node = self.start_node
 
        while self.get_stop(node) != 1:
            node = self.transition(node)
            path.append(node)
 
        return path


    def transition(self, node, nodes = None):
        """
        Transit to the next node.
        """

        if nodes is None:
            nodes = self.nodes

        slot = int(np.where(nodes == node)[0][0])
        node_next = int(nodes[(slot + 1) % self.num_nodes])

        return node_next


    def compute_cumulative_reward(self):
        """
        Compute cumulative reward.
        """

        # initialize cumulative reward and node
        cum_reward = 0.
        node = self.start_node

        while self.get_stop(node) != 1:
            # transit to the next node
            node = self.transition(node)

            # accumulate reward
            cum_reward += self.get_reward(node)
        
        return cum_reward


    def compute_successor_features(
            self,
            from_node,
            stop_feature = None,
            nodes = None,
            reward_feature_dict = None,
            stop_feature_dict = None,
        ):
        """
        Compute successor feature counts from a node to the stop node.

        Returns:
            reward_counts: an array with shape (num_reward_features,).
            stop_counts: an array with shape (num_stop_features,).
        """

        # use the true graph and stop feature by default
        if stop_feature is None:
            stop_feature = self.stop_feature
        if nodes is None:
            nodes = self.nodes
        if reward_feature_dict is None:
            reward_feature_dict = self.reward_feature_dict
        if stop_feature_dict is None:
            stop_feature_dict = self.stop_feature_dict

        # check if a node is a stop node
        def is_stop(node):
            # always return False for the start node
            if node == self.start_node:
                return False
            return stop_feature_dict[node] == stop_feature

        # initialize feature counts
        reward_counts = np.zeros(self.num_reward_features)
        stop_counts = np.zeros(self.num_stop_features)

        # initialize node
        node = from_node

        while not is_stop(node):
            # transit to the next node
            node = self.transition(node, nodes = nodes)

            # accumulate feature counts
            reward_counts[reward_feature_dict[node]] += 1
            stop_counts[stop_feature_dict[node]] += 1

        return reward_counts, stop_counts


    def get_reward(self, node):
        """
        Get reward based on the node and reward feature.
        """

        # always return 0 for the start node
        if node == self.start_node:
            return self.default_point

        feature = self.reward_feature_dict[node]

        if feature == self.reward_feature:
            return self.reward_point
        else:
            return self.default_point
    

    def get_stop(self, node):
        """
        Get stop based on the node and stop feature.
        """

        # always return 0 for the start node
        if node == self.start_node:
            return 0

        feature = self.stop_feature_dict[node]

        if feature == self.stop_feature:
            return 1
        else:
            return 0
    

    def get_obs(self):
        """
        Get observation.
        """

        fixated_reward_feature = self.reward_feature_dict[self.fixation_node]
        fixated_stop_feature = self.stop_feature_dict[self.fixation_node]

        # get next node
        next_node = self.transition(self.fixation_node)

        # get successor features
        successor_reward_counts, successor_stop_counts = self.compute_successor_features(
            self.fixation_node,
            stop_feature = self.sr_stop_feature,
            nodes = self.sr_nodes,
            reward_feature_dict = self.sr_reward_feature_dict,
            stop_feature_dict = self.sr_stop_feature_dict,
        )

        # wrap observation
        obs = np.hstack([
            self.one_hot_coding(num_classes = self.num_nodes, labels = self.fixation_node),
            self.one_hot_coding(num_classes = self.num_nodes, labels = self.start_node),
            self.one_hot_coding(num_classes = self.num_reward_features, labels = fixated_reward_feature),
            self.one_hot_coding(num_classes = self.num_stop_features, labels = fixated_stop_feature),
            self.one_hot_coding(num_classes = self.num_reward_features, labels = self.reward_feature),
            self.one_hot_coding(num_classes = self.num_stop_features, labels = self.stop_feature),
            self.one_hot_coding(num_classes = self.num_nodes, labels = next_node),
            successor_reward_counts,
            successor_stop_counts,
            # self.time_elapsed,
        ])

        return obs
    

    def get_action_mask(self):
        """
        Get action mask.

        Note:
            no batching is considered here. batching is implemented by vectorization wrapper.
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
        self.num_nodes = env.get_wrapper_attr('num_nodes')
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
    
    env = CircularRolloutEnv()
    env = MetaLearningWrapper(env)

    for i in range(50):

        obs, info = env.reset()
        done = False

        print('initial obs:', obs.shape)
        
        while not done:
            # sample action
            # action = env.action_space.sample()
            valid_actions = np.where(info['mask'])[0]
            action = random.choice(valid_actions)

            # step env
            obs, reward, done, truncated, info = env.step(action)

            print(
                'action:', action, '|',
                'reward:', np.round(reward, 3), '|',
                'obs:', obs.shape, '|',
                'fixation node:', env.env.fixation_node, '|',
                'time elapsed:', env.env.time_elapsed, '|',
                'done:', done, '|',
            )
        print()