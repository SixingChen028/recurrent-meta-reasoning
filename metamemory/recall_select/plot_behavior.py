import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import pickle
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

from modules import *

plt.rcParams['font.size'] = 12

NUM_JOBS = 5





"""
Set environment
"""

# parse args
parser = ArgParser()
args = parser.args





"""
Read data
"""

data = []
for jobid in range(NUM_JOBS):
    exp_path = os.path.join(args.path, f'logger_{args.stay_cost}_{args.switch_cost}_{args.beta_e_final}_{jobid}')

    # with open(os.path.join(exp_path, 'logger_behavior.pkl'), 'rb') as file:
    #     data_jobid = pickle.load(file)
    
    # data.append(data_jobid)

    if os.path.exists(os.path.join(exp_path, 'logger_behavior.pkl')):
        with open(os.path.join(exp_path, 'logger_behavior.pkl'), 'rb') as file:
            data_jobid = pickle.load(file)
        data.append(data_jobid)
    else:
        print(f"File not found: {os.path.join(exp_path, 'logger_behavior.pkl')}")

# print(data[0].keys())




"""
Set plot path
"""

# set experiment path
exp_path = os.path.join(args.path, f'figure_{args.stay_cost}_{args.switch_cost}_{args.beta_e_final}')
if not os.path.exists(exp_path):
    os.makedirs(exp_path)





"""
Proportion of fixation time vs. drift rate
"""

df = pd.concat([data_jobid['df_fixation_time'] for data_jobid in data])
df_grouped = df.groupby(['jobid', 'groups'])['first_proportions'].mean().reset_index()
df_summary = df_grouped.groupby(['groups'])['first_proportions'].agg(['mean', 'std', 'count']).reset_index()
df_summary['se'] = df_summary['std'] / np.sqrt(df_summary['count'])

plt.figure(figsize = (4, 3.5))
colors = ['#e41a1c', '#fdae61', '#bdbdbd', '#a6cee3', '#1f78b4']
plt.plot(df_summary['groups'], df_summary['mean'], color = 'lightgray', linewidth = 2.5, zorder = 1)
plt.scatter(df_summary['groups'], df_summary['mean'], linewidth = 2, c = colors, zorder = 2)
plt.ylabel('Proportion Fixation\nTime on First Cue')
plt.xlabel('Drift Rate Group of First Cue')
plt.ylim(0, 1)
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(exp_path, 'p_behavior_fixation_time.pdf'), bbox_inches = 'tight')





"""
Probability of fixating first vs. time
"""

if_fixate_first_matrices = np.array([data_jobid['if_fixate_first_matrix'] for data_jobid in data]) # (num_jobs, num_groups, max_len)
means = if_fixate_first_matrices.mean(axis = 0) # (num_groups, max_len)
errors = if_fixate_first_matrices.std(axis = 0) / np.sqrt(if_fixate_first_matrices.shape[0]) # (num_groups, max_len)

plt.figure(figsize = (4, 3.5))
colors = ['#e41a1c', '#fdae61', '#bdbdbd', '#a6cee3', '#1f78b4']
plot_len = 20
for i in np.arange(if_fixate_first_matrices.shape[1]):
    plt.errorbar(np.arange(plot_len + 1), means[i, :plot_len + 1], yerr = errors[i, :plot_len + 1], label = i, fmt = 'o-', color = colors[i], ecolor = colors[i], elinewidth = 1, capsize = 0)
plt.xlabel('Time steps')
plt.ylabel('Prob Fixate First')
plt.xlim(-1, plot_len + 1)
plt.ylim(-0.05, 1.05)
# plt.legend(bbox_to_anchor = (1, 0.6), loc = 'center left', fontsize = 10, frameon = False, title = 'Response Type', title_fontsize = '11')
# plt.show()
plt.savefig(os.path.join(exp_path, 'p_behavior_fixate_first.pdf'), bbox_inches = 'tight')

