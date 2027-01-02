import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
import torch
import pickle
import warnings
warnings.filterwarnings('ignore')

from modules import *





"""
Set environment
"""

# set random seed
seed = 15
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# parse args
parser = ArgParser()
args = parser.args

# set experiment path
exp_path = os.path.join(args.path, f'exp_{args.stay_cost}_{args.switch_cost}_{args.beta_e_final}_{args.jobid}')

# # set printing path
# sys.stdout = open(os.path.join(exp_path, 'output_cog.txt'), 'w')

# initialize logger
logger = {}

# load net
net = torch.load(os.path.join(exp_path, f'net.pth'), weights_only = False)

# set environment
env = MetaLearningWrapper(
    RecallSelectEnv(
        drift_rate_mean = args.drift_rate_mean,
        drift_rate_std = args.drift_rate_std,
        evidence_std = args.evidence_std,
        threshold = args.threshold,
        utility = args.utility,
        t_max = args.t_max,
        stay_cost = args.stay_cost,
        switch_cost = args.switch_cost,
        scale_factor = args.scale_factor,
    )
)





"""
Preprocessing
"""

# load data
data = load_data(os.path.join(exp_path, f'data_simulation.p'))
data = preprocess(data, args)
num_trials = len(data['action_seqs'])
print('Keys:', data.keys())
print(num_trials)





"""
Set logger path
"""

# set experiment path
exp_path = os.path.join(args.path, f'logger_{args.stay_cost}_{args.switch_cost}_{args.beta_e_final}_{args.jobid}')
if not os.path.exists(exp_path):
    os.makedirs(exp_path)





"""
Proportion of fixation time vs. drift rate
"""

drift_rate_differences = []
first_proportions = []

for i in range(num_trials):
    length_ep, drift_rates_ep, item_seq_ep, action_seq_ep = pull(
        data, i, 'lengths', 'drift_rates', 'item_seqs', 'action_seqs'
    )
    
    if length_ep < 150 and length_ep > 2:

        if (1 in action_seq_ep):
            # exclude the last item
            item_seq_ep = item_seq_ep[:-1]

            # append the first item
            if action_seq_ep[0] == 0:
                item_seq_ep = [item_seq_ep[0]] + item_seq_ep
            elif action_seq_ep[0] == 1:
                item_seq_ep = [1 - item_seq_ep[0]] + item_seq_ep

            # get the first item
            first_item = item_seq_ep[0]

            drift_rate_differences.append(drift_rates_ep[first_item] - drift_rates_ep[1 - first_item])
            first_proportions.append(item_seq_ep.count(first_item) / len(item_seq_ep))


drift_rate_differences = np.array(drift_rate_differences)
first_proportions = np.array(first_proportions)

# compute percentile thresholds (20th, 40th, 60th, 80th)
percentiles = np.percentile(drift_rate_differences, [20, 40, 60, 80])

# assign each element to a group (0 to 4)
groups = np.digitize(drift_rate_differences, percentiles)

df = pd.DataFrame({
    'first_proportions': first_proportions,
    'drift_rate_differences': drift_rate_differences,
    'groups': groups
})
df['jobid'] = args.jobid

logger['df_fixation_time'] = df
logger['percentiles'] = percentiles





"""
Probability of fixating first vs. time
"""

if_fixate_first_seqs = []
groups = []

for i in range(num_trials):
    length_ep, drift_rates_ep, item_seq_ep, action_seq_ep = pull(
        data, i, 'lengths', 'drift_rates', 'item_seqs', 'action_seqs'
    )

    if length_ep < 150 and length_ep > 2:

        if (1 in action_seq_ep):
            # exclude the last item
            item_seq_ep = item_seq_ep[:-1]

            # append the first item
            if action_seq_ep[0] == 0:
                item_seq_ep = [item_seq_ep[0]] + item_seq_ep
            elif action_seq_ep[0] == 1:
                item_seq_ep = [1 - item_seq_ep[0]] + item_seq_ep

            # get the first item
            first_item = item_seq_ep[0]

            if_fixate_first_seq_ep = [int(_ == first_item) for _ in item_seq_ep]

            if_fixate_first_seqs.append(if_fixate_first_seq_ep)
            groups.append(np.digitize(drift_rates_ep[first_item] - drift_rates_ep[1 - first_item], percentiles))

max_len = 50
if_fixate_first_matrix = np.full((len(if_fixate_first_seqs), max_len), np.nan)

for i, if_fixate_first_seq_ep in enumerate(if_fixate_first_seqs):
    length = min(len(if_fixate_first_seq_ep), max_len)
    if_fixate_first_matrix[i, :length] = if_fixate_first_seq_ep[:length]


df = pd.DataFrame(if_fixate_first_matrix)
df['groups'] = groups
if_fixate_first_matrix = df.groupby('groups').mean().to_numpy()

logger['if_fixate_first_matrix'] = if_fixate_first_matrix





"""
Save data
"""

# save the logger dictionary
with open(os.path.join(exp_path, 'logger_behavior.pkl'), 'wb') as f:
    pickle.dump(logger, f)