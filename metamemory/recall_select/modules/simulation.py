import numpy as np
import random
import pickle
import torch
import warnings
warnings.filterwarnings('ignore')

from .utils import *


def simulate(
        net,
        env,
        num_trials,
        greedy = False,
        include_hidden = False,
        include_policy = False,
    ):
    """
    Simulate.
    """

    # reset environment
    env.reset()

    # reset data
    data = {
        'drift_rates': [],
        'posterior_means_seqs': [],
        'cumulative_evidences_seqs': [],
        'item_seqs': [],
        'action_seqs': [],
    }
    if include_hidden:
        data['hidden_seqs'] = []
    if include_policy:
        data['policy_seqs'] = []

    # get net type
    net_type = type(net).__name__

    # iterate through trials
    for _ in range(num_trials):

        # initialize trial recordings
        posterior_means_seq_ep = []
        cumulative_evidences_seq_ep = []
        item_seq_ep = []
        action_seq_ep = []
        if include_hidden:
            hidden_seq_ep = []
        if include_policy:
            policy_seq_ep = []

        # initialize a trial
        done = False
        states = None

        # reset environment
        obs, info = env.reset()
        obs = torch.Tensor(obs).unsqueeze(dim = 0) # (1, feature_dim)
        action_mask = torch.tensor(info['mask']) # (action_dim,)

        with torch.no_grad():
            # iterate through a trial
            while not done:

                # step the net
                action, policy, log_prob, entropy, value, states = net(
                    obs, states, action_mask
                )
                if greedy:
                    action = torch.argmax(policy)

                # step the env
                obs, reward, done, truncated, info = env.step(action.item())
                obs = torch.Tensor(obs).unsqueeze(dim = 0) # (1, feature_dim)
                action_mask = torch.tensor(info['mask']) # (action_dim,)

                # record results for the timestep
                posterior_means_seq_ep.append(env.env.posterior_means)
                cumulative_evidences_seq_ep.append(env.env.cumulative_evidences)
                item_seq_ep.append(env.env.current_item)
                action_seq_ep.append(int(action))
                if include_hidden:
                    hidden_seq_ep.append(process_hidden(states, net_type))
                if include_policy:
                    policy_seq_ep.append(policy.squeeze().tolist())

            # record results for the trial
            data['drift_rates'].append(env.env.drift_rates)
            data['posterior_means_seqs'].append(posterior_means_seq_ep)
            data['cumulative_evidences_seqs'].append(cumulative_evidences_seq_ep)
            data['item_seqs'].append(item_seq_ep)
            data['action_seqs'].append(action_seq_ep)
            if include_hidden:
                data['hidden_seqs'].append(hidden_seq_ep)
            if include_policy:
                data['policy_seqs'].append(policy_seq_ep)
    
    return data


def preprocess(data, args):
    """
    Preprocess data.
    """

    num_trials = len(data['action_seqs'])

    # add variables
    data['lengths'] = []

    for i in range(num_trials):
        
        action_seq_ep = pull(data, i, 'action_seqs')[0]

        # get length
        length = len(action_seq_ep)
        data['lengths'].append(length)
    
    return data


def process_hidden(states, net_type):
    """
    Get hidden state.
    """

    if net_type == 'LSTMRecurrentActorCriticPolicy':
        hidden_processed = torch.cat((states[0][0], states[1][0]), axis = -1).squeeze().tolist() # (2 * num_hidden,)
    elif net_type == 'SharedLSTMRecurrentActorCriticPolicy':
        hidden_processed = states[0].squeeze().tolist() # (num_hidden,)
    elif net_type == 'GRURecurrentActorCriticPolicy':
        hidden_processed = torch.cat((states[0], states[1]), axis = -1).squeeze().tolist() # (2 * num_hidden,)
    elif net_type == 'SharedGRURecurrentActorCriticPolicy':
        hidden_processed = states.squeeze().tolist() # (num_hidden,)
    
    return hidden_processed


def pull(data, index, *keys):
    """
    Pull data according to keys.
    """
    return [data[key][index] for key in keys]


def save_data(data, path):
    """
    Save data.
    """
    with open(path, 'wb') as f:
        pickle.dump(data, f)


def load_data(path):
    """
    Load data.
    """
    with open(path, 'rb') as f:
        data = pickle.load(f)

    return data
