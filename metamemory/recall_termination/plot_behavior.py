import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import torch
import pickle
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

from modules import *

plt.rcParams['font.size'] = 14
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
font = fm.FontProperties(fname = './fonts/Arial.ttf')
fm.fontManager.addfont('./fonts/Arial.ttf') # registers the font
plt.rcParams['font.family'] = font.get_name()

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
    exp_path = os.path.join(args.path, f'logger_{args.cost}_{jobid}')
    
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
exp_path = os.path.join(args.path, f'figure_{args.cost}')
if not os.path.exists(exp_path):
    os.makedirs(exp_path)





"""
Plot figure
"""

t_ndt = 7.17
df = pd.concat([data_jobid['df'] for data_jobid in data], keys = range(len(data)), names = ['jobid']).reset_index(level = 0)
plt.figure(figsize = (3.4, 2.9))
colors = ['#1d79b8', '#ee72ac']
for i, response_type in enumerate(['Recalled', 'Skipped']):
    df_filtered = df[df['response_types'] == i]
    df_grouped = df_filtered.groupby(['jobid', 'groups'])['lengths'].mean().reset_index()
    df_summary = df_grouped.groupby(['groups'])['lengths'].agg(['mean', 'std', 'count']).reset_index()
    df_summary['se'] = df_summary['std'] / np.sqrt(df_summary['count'])
    plt.errorbar(df_summary['groups'] + 1, df_summary['mean'], yerr = df_summary['se'], label = response_type, fmt = 'o-', color = colors[i], ecolor = colors[i], elinewidth = 1, capsize = 0)
plt.xticks(np.arange(1, 6))
plt.xlim((0.7, 5.3))
plt.ylim((0, 35))
plt.xlabel('Confidence (Recalled) /\nFeeling of knowing (Skipped)')
plt.ylabel('Search steps')
plt.title('Agent', pad = 15)
# plt.legend(bbox_to_anchor = (1, 0.6), loc = 'center left', frameon = False, title = 'Response type')
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(exp_path, 'p_behavior_search.pdf'), bbox_inches = 'tight')


plt.figure(figsize = (3.3, 2.8))
colors = ['#1d79b8', '#ee72ac']
for i, response_type in enumerate(['Recalled', 'Skipped']):
    df_filtered = df[df['response_types'] == i]
    df_grouped = df_filtered.groupby(['jobid', 'groups_equal'])['lengths'].mean().reset_index()
    df_summary = df_grouped.groupby(['groups_equal'])['lengths'].agg(['mean', 'std', 'count']).reset_index()
    df_summary['se'] = df_summary['std'] / np.sqrt(df_summary['count'])
    plt.errorbar(df_summary['groups_equal'] + 1, df_summary['mean'] + t_ndt, yerr = df_summary['se'], label = response_type, fmt = 'o-', color = colors[i], ecolor = colors[i], elinewidth = 1, capsize = 0)
plt.xticks(np.arange(1, 6))
plt.xlim((0.7, 5.3))
plt.ylim((8, 32))
plt.xlabel('Confidence (Recalled) /\nFeeling of knowing (Skipped)')
plt.ylabel('Search steps')
plt.title('Agent', pad = 15)
# plt.legend(bbox_to_anchor = (1, 0.6), loc = 'center left', frameon = False, title = 'Response type')
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(exp_path, 'p_behavior_search_equal.pdf'), bbox_inches = 'tight')





"""
Plot lengths
"""

df = pd.concat([data_jobid['df'] for data_jobid in data], keys = range(len(data)), names = ['jobid']).reset_index(level = 0)
df_grouped = df.groupby(['jobid'])['lengths'].mean().reset_index()
plt.figure(figsize = (4, 2.8))
plt.plot(df_grouped['lengths'], marker = 'o')
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(exp_path, 'p_behavior_length.pdf'), bbox_inches = 'tight')





"""
Plot posterior mean distributions
"""

df = pd.concat([data_jobid['df'] for data_jobid in data], keys = range(len(data)), names = ['jobid']).reset_index(level = 0)
plt.figure(figsize = (3, 2.8))
for i, response_type in enumerate(['Recalled', 'Skipped']):
    df_filtered = df[df['response_types'] == i]
    plt.hist(df_filtered['posterior_means'], density = True, bins = 50, alpha = 0.8, color = colors[i])
plt.xlim(-0.6, 0.6)
plt.ylim(0, 8)
plt.xlabel('Confidence (Recalled) /\nFeeling of knowing (Skipped)')
plt.ylabel('Density')
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(exp_path, 'p_behavior_histogram.pdf'), bbox_inches = 'tight')





"""
Plot response type proportions
"""

df = pd.concat([data_jobid['df'] for data_jobid in data], keys = range(len(data)), names = ['jobid']).reset_index(level = 0)
df_counts = df.groupby(['jobid', 'response_types']).size().reset_index(name = 'count')
df_totals = df_counts.groupby('jobid')['count'].sum().reset_index(name = 'total')
df_merged = df_counts.merge(df_totals, on = 'jobid')
df_merged['proportion'] = df_merged['count'] / df_merged['total']
df_grouped = df_merged.groupby(['jobid', 'response_types'])['proportion'].mean().reset_index()
df_summary = df_grouped.groupby(['response_types'])['proportion'].agg(['mean', 'std', 'count']).reset_index()
df_summary['se'] = df_summary['std'] / np.sqrt(df_summary['count'])
plt.figure(figsize = (2.5, 2.8))
plt.bar(df_summary['response_types'], df_summary['mean'], yerr = df_summary['se'], capsize = 0)
plt.ylim(0, 0.8)
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(exp_path, 'p_behavior_proportion.pdf'), bbox_inches = 'tight')





"""
Plot mean lengths
"""

df = pd.concat([data_jobid['df'] for data_jobid in data], keys = range(len(data)), names = ['jobid']).reset_index(level = 0)
df_grouped = df.groupby(['jobid', 'response_types'])['lengths'].mean().reset_index()
df_summary = df_grouped.groupby(['response_types'])['lengths'].agg(['mean', 'std', 'count']).reset_index()
df_summary['se'] = df_summary['std'] / np.sqrt(df_summary['count'])
plt.figure(figsize = (2.5, 2.8))
plt.bar(df_summary['response_types'], df_summary['mean'], yerr = df_summary['se'], capsize = 0, color = colors)
plt.ylim(0, 12)
plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(exp_path, 'p_behavior_mean_length.pdf'), bbox_inches = 'tight')





print(df['drift_rates'].corr(df['posterior_means']))