import os
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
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

# initialize logger
logger = {}

# set actions
num_nodes = CircularRolloutEnv().num_nodes
accept_action = num_nodes
reject_action = num_nodes + 1

depths = [1, 2, 3]





"""
Preprocessing
"""

# load data
data = load_data(os.path.join(exp_path, f'data_simulation_behavior.p'))
num_trials = len(data['action_seqs'])
print('Keys:', data.keys())
print(num_trials)

# get variables
lengths = np.array([len(action_seq) for action_seq in data['action_seqs']])
path_lengths = np.array(data['path_lengths'])
final_actions = np.array([action_seq[-1] for action_seq in data['action_seqs']])
true_values = np.array(data['true_values'])
sr_values = np.array(data['sr_values'])





"""
Set logger path
"""

# set experiment path
exp_path = os.path.join(args.path, f'logger_{args.cost}_{args.jobid}')
if not os.path.exists(exp_path):
    os.makedirs(exp_path)





"""
Episode length versus planning depth
"""

# compute slope
slope = np.polyfit(path_lengths, lengths, 1)[0]
print(f'slope: {slope:.3f}')

# compute episode length by planning depth
lengths_by_depth = np.array([lengths[path_lengths == depth].mean() if (path_lengths == depth).any() else np.nan for depth in depths])
print('lengths by depth:', np.round(lengths_by_depth, 3))

logger['depths'] = depths
logger['slope'] = slope
logger['lengths_by_depth'] = lengths_by_depth





"""
Model comparison
"""

# exclude time-out trials
decided = np.isin(final_actions, [accept_action, reject_action])
choices = (final_actions[decided] == accept_action).astype(int)

# get predictors
mb_predictors = np.sign(true_values[decided])
sr_predictors = np.sign(sr_values[decided])

# fit logistic regression
if len(np.unique(choices)) > 1:
    regression = LogisticRegression()
    regression.fit(np.column_stack([mb_predictors, sr_predictors]), choices)
    beta_mb, beta_sr = regression.coef_[0]
else:
    beta_mb = beta_sr = np.nan
print(f'MB beta: {beta_mb:.3f}, SR beta: {beta_sr:.3f}')

logger['beta_mb'] = beta_mb
logger['beta_sr'] = beta_sr
logger['p_decided'] = decided.mean()





"""
Save data
"""

# save the logger dictionary
with open(os.path.join(exp_path, 'logger_behavior.pkl'), 'wb') as f:
    pickle.dump(logger, f)
