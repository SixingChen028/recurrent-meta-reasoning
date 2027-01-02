import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib import colors as mcolors
import pickle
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
COSTS = [0.06, 0.1, 0.14, 0.18]





"""
Set environment
"""

# parse args
parser = ArgParser()
args = parser.args





"""
Read data
"""

data = {}
for cost in COSTS:
    data[cost] = []
    for jobid in range(NUM_JOBS):
        exp_path = os.path.join(args.path, f'logger_{cost}_{jobid}')

        with open(os.path.join(exp_path, 'logger_behavior.pkl'), 'rb') as file:
            data_jobid = pickle.load(file)

        data[cost].append(data_jobid)

depths = data[COSTS[0]][0]['depths']

# get variables
slopes = np.array([[data_jobid['slope'] for data_jobid in data[cost]] for cost in COSTS])
betas_mb = np.array([[data_jobid['beta_mb'] for data_jobid in data[cost]] for cost in COSTS])
betas_sr = np.array([[data_jobid['beta_sr'] for data_jobid in data[cost]] for cost in COSTS])
lengths_by_depth = np.array([[data_jobid['lengths_by_depth'] for data_jobid in data[cost]] for cost in COSTS])

for c, cost in enumerate(COSTS):
    print(f'cost {cost}: slope {np.nanmean(slopes[c]):.3f}, MB beta {np.nanmean(betas_mb[c]):.3f}, SR beta {np.nanmean(betas_sr[c]):.3f}')

# set colors
color_low = np.array(mcolors.to_rgb('#4745e8'))
color_high = np.array(mcolors.to_rgb('#3ac993'))
colors = [tuple((1 - c / (len(COSTS) - 1)) * color_low + c / (len(COSTS) - 1) * color_high) for c in range(len(COSTS))]

COSTS_COMPARED = [0.1, 0.18]
colors_compared = ['#4745e8', '#3ac993']





"""
Set plot path
"""

# set experiment path
exp_path = os.path.join(args.path, f'figure')
if not os.path.exists(exp_path):
    os.makedirs(exp_path)





"""
Model comparison
"""

fig, ax = plt.subplots(figsize = (3.7, 2.8))
bar_width = 0.35
gap = 0.8
xticks = []
top = 0
for i, cost in enumerate(COSTS_COMPARED):
    c = COSTS.index(cost)
    x = i * gap
    for offset, betas in [(-bar_width / 2, betas_mb[c]), (bar_width / 2, betas_sr[c])]:
        mean = np.nanmean(betas)
        error = np.nanstd(betas) / np.sqrt(NUM_JOBS)
        ax.bar(x + offset, mean, width = bar_width / 1.2, color = colors_compared[i], yerr = error, capsize = 0)
        top = max(top, mean + error)
        xticks.append(x + offset)
ax.set_xlim(xticks[0] - 0.25, xticks[-1] + 0.25)
ax.set_xticks(xticks)
ax.set_xticklabels(['MB', 'SR'] * len(COSTS_COMPARED))
ax.set_ylabel('Mean beta estimate')
ax.axhline(0, color = '#9a9a94', linewidth = 1, zorder = 0)
ax.set_ylim(top = top * 1.2)
ax.legend([plt.Rectangle((0, 0), 1, 1, color = color) for color in colors_compared], [f'{cost:.2f}' for cost in COSTS_COMPARED],
          title = 'Cost', frameon = False, loc = 'upper left', fontsize = 10, title_fontsize = 'small', bbox_to_anchor = (0, 1.1))
plt.title('Agent', pad = 15)
plt.tight_layout()
plt.savefig(os.path.join(exp_path, f'p_model_comparison.pdf'), bbox_inches = 'tight')
plt.close()





"""
Episode length by planning depth
"""

plt.figure(figsize = (3, 2.8))
for i, cost in enumerate(COSTS_COMPARED):
    c = COSTS.index(cost)
    mean = np.nanmean(lengths_by_depth[c], axis = 0)
    error = np.nanstd(lengths_by_depth[c], axis = 0) / np.sqrt(NUM_JOBS)
    plt.errorbar(depths, mean, yerr = error, marker = 'o', capsize = 0, color = colors_compared[i], label = f'{cost:.2f}')
plt.xlim(0.7, 3.3)
plt.ylim(0.7, 3.7)
plt.xlabel('Planning depth')
plt.ylabel('Episode length')
plt.xticks(depths)
plt.legend(title = 'Cost', frameon = False, fontsize = 10, title_fontsize = 'small', loc = 'upper left', bbox_to_anchor = (0, 1.1))
plt.title('Agent', pad = 15)
plt.tight_layout()
plt.savefig(os.path.join(exp_path, f'p_length_by_depth.pdf'), bbox_inches = 'tight')
plt.close()





"""
Slope by cost
"""

plt.figure(figsize = (4, 2.8))
mean = np.nanmean(slopes, axis = 1)
error = np.nanstd(slopes, axis = 1) / np.sqrt(NUM_JOBS)
plt.errorbar(COSTS, mean, yerr = error, marker = 'o', markersize = 7, linewidth = 2, capsize = 0, color = '#4745e8')
plt.xlabel('Cost per mental action')
plt.ylabel('Length-vs-depth slope')
plt.title('Depth-scaling slope vs cost')
plt.savefig(os.path.join(exp_path, f'p_slope_by_cost.pdf'), bbox_inches = 'tight')
plt.close()





"""
Betas by cost
"""

plt.figure(figsize = (4, 2.8))
mean = np.nanmean(betas_mb, axis = 1)
error = np.nanstd(betas_mb, axis = 1) / np.sqrt(NUM_JOBS)
plt.errorbar(COSTS, mean, yerr = error, marker = '^', markersize = 7, linewidth = 2, capsize = 0, color = '#d95319', label = 'MB-beta')
mean = np.nanmean(betas_sr, axis = 1)
error = np.nanstd(betas_sr, axis = 1) / np.sqrt(NUM_JOBS)
plt.errorbar(COSTS, mean, yerr = error, marker = 's', markersize = 7, linewidth = 2, capsize = 0, color = '#3ac993', label = 'SR-beta')
plt.xlabel('Cost per mental action')
plt.ylabel('Beta estimate')
plt.legend(frameon = False, fontsize = 11)
plt.title('Model-comparison betas vs cost')
plt.savefig(os.path.join(exp_path, f'p_betas_by_cost.pdf'), bbox_inches = 'tight')
plt.close()





"""
Model comparison by cost
"""

fig, ax = plt.subplots(figsize = (7, 2.8))
bar_width = 0.35
gap = 1
xticks = []
top = 0
for c, cost in enumerate(COSTS):
    x = c * gap
    for offset, betas in [(-bar_width / 2, betas_mb[c]), (bar_width / 2, betas_sr[c])]:
        mean = np.nanmean(betas)
        error = np.nanstd(betas) / np.sqrt(NUM_JOBS)
        ax.bar(x + offset, mean, width = bar_width / 1.2, color = colors[c], yerr = error, capsize = 0)
        top = max(top, mean + error)
        xticks.append(x + offset)
ax.axhline(0, color = '#9a9a94', linewidth = 1, zorder = 0)
ax.set_xticks(xticks)
ax.set_xticklabels(['MB', 'SR'] * len(COSTS))
ax.set_ylabel('Mean beta estimate')
ax.set_ylim(top = top * 1.15)
plt.title('Agent', pad = 15)
plt.tight_layout()
plt.savefig(os.path.join(exp_path, f'p_model_comparison_by_cost.pdf'), bbox_inches = 'tight')
plt.close()





"""
Episode length by planning depth by cost
"""

plt.figure(figsize = (3.7, 2.8))
for c, cost in enumerate(COSTS):
    mean = np.nanmean(lengths_by_depth[c], axis = 0)
    error = np.nanstd(lengths_by_depth[c], axis = 0) / np.sqrt(NUM_JOBS)
    plt.errorbar(depths, mean, yerr = error, marker = 'o', capsize = 0, color = colors[c], label = f'{cost:.2f}')
plt.xlim(0.8, 3.2)
plt.ylim(0.7, 3.7)
plt.xlabel('Planning depth')
plt.ylabel('Episode length')
plt.xticks(depths)
plt.legend(title = 'Cost', frameon = False, fontsize = 'small', loc = 'upper left', bbox_to_anchor = (1.01, 1))
plt.title('Agent', pad = 15)
plt.tight_layout()
plt.savefig(os.path.join(exp_path, f'p_length_by_depth_by_cost.pdf'), bbox_inches = 'tight')
plt.close()





"""
Episode length by planning depth by seed
"""

fig, axes = plt.subplots(1, len(COSTS), figsize = (3.4 * len(COSTS), 3.6), sharex = True, sharey = True)
for c, cost in enumerate(COSTS):
    ax = axes[c]
    ax.plot(depths, depths, color = '#9a9a94', linestyle = '--', linewidth = 1, zorder = 0)
    for jobid in range(NUM_JOBS):
        ax.plot(depths, lengths_by_depth[c, jobid], marker = 'o', markersize = 4, linewidth = 1, alpha = 0.45, color = colors[c], label = f'seed {jobid}')
    ax.plot(depths, np.nanmean(lengths_by_depth[c], axis = 0), marker = 'o', markersize = 7, linewidth = 2.5, color = colors[c], zorder = 5)
    ax.set_title(f'cost {cost:.2f}')
    ax.set_xticks(depths)
    ax.set_xlabel('Planning depth')
    ax.legend(frameon = False, fontsize = 7, loc = 'upper left')
axes[0].set_ylabel('Episode length')
plt.tight_layout()
plt.savefig(os.path.join(exp_path, f'p_length_by_depth_by_seed.pdf'), bbox_inches = 'tight')
plt.close()
