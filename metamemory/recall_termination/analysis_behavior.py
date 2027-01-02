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
exp_path = os.path.join(args.path, f'exp_{args.cost}_{args.jobid}')

# # set printing path
# sys.stdout = open(os.path.join(exp_path, 'output_cog.txt'), 'w')

# initialize logger
logger = {}

# load net
net = torch.load(os.path.join(exp_path, f'net.pth'), weights_only = False)

# set environment
env = MetaLearningWrapper(
    RecallStopEnv(
        drift_rate_mean = args.drift_rate_mean,
        drift_rate_std = args.drift_rate_std,
        evidence_std = args.evidence_std,
            threshold = args.threshold,
        utility = args.utility,
        t_max = args.t_max,
        cost = args.cost,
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
exp_path = os.path.join(args.path, f'logger_{args.cost}_{args.jobid}')
if not os.path.exists(exp_path):
    os.makedirs(exp_path)





"""
Behavior analysis
"""

lengths = np.array(data['lengths'])

drift_rates = np.array(data['drift_rates'])
response_types = np.array([_[-1] for _ in data['action_seqs']])
posterior_means = np.array([_[-1] for _ in data['posterior_mean_seqs']])

# filter out time out episodes
indices = np.where((lengths < args.t_max) & (lengths > 1))[0]
lengths = lengths[indices]
drift_rates = drift_rates[indices]
response_types = response_types[indices]
posterior_means = posterior_means[indices]

# separate by response type
posterior_means_0 = posterior_means[response_types == 0]
posterior_means_1 = posterior_means[response_types == 1]

# compute quantile bins for each subgroup
bins_0 = np.quantile(posterior_means_0, np.cumsum([0, 0.023, 0.039, 0.118, 0.211, 0.609])) # recalled
bins_1 = np.quantile(posterior_means_1, np.cumsum([0, 0.820, 0.107, 0.048, 0.009, 0.016])) # skipped

# assign groups separately
groups_0 = np.digitize(posterior_means_0, bins_0[1:-1], right = False)
groups_1 = np.digitize(posterior_means_1, bins_1[1:-1], right = False)

# keep group assignments aligned with original indices
groups = np.full_like(posterior_means, fill_value = -1, dtype = int)
groups[response_types == 0] = groups_0
groups[response_types == 1] = groups_1



## equal splitting
# compute quantile bins for each subgroup
bins_equal_0 = np.quantile(posterior_means_0, np.cumsum([0, 0.2, 0.2, 0.2, 0.2, 0.2])) # recalled
bins_equal_1 = np.quantile(posterior_means_1, np.cumsum([0, 0.2, 0.2, 0.2, 0.2, 0.2])) # skipped

# assign groups separately
groups_equal_0 = np.digitize(posterior_means_0, bins_equal_0[1:-1], right = False)
groups_equal_1 = np.digitize(posterior_means_1, bins_equal_1[1:-1], right = False)

# keep group assignments aligned with original indices
groups_equal = np.full_like(posterior_means, fill_value = -1, dtype = int)
groups_equal[response_types == 0] = groups_equal_0
groups_equal[response_types == 1] = groups_equal_1



df = pd.DataFrame({
    'drift_rates': drift_rates,
    'lengths': lengths,
    'response_types': response_types,
    'posterior_means': posterior_means,
    'groups': groups,
    'groups_equal': groups_equal,
})

logger['df'] = df





"""
Save data
"""
# save the logger dictionary
with open(os.path.join(exp_path, 'logger_behavior.pkl'), 'wb') as f:
    pickle.dump(logger, f)