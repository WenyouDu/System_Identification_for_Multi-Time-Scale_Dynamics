"""
Free-run predictions of State-Space, RNN, GRU, LSTM, TCN, Transformer and PatchTST against the true target on output
channel 1 of the staircase test record (Fig. 3).
The zoomed inset covers one step transition, and all curves are read from results/multi_curve_data.

Output: results/figures/Channel_1_Test_Comparison.png
"""


import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import mark_inset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
NPY_DIR = os.path.join(BASE_DIR, 'results', 'multi_curve_data')
FIG_DIR = os.path.join(BASE_DIR, 'results', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

DT = 0.001
CHANNEL = 0

# legend name: (npy file, color, linestyle, linewidth, alpha, zorder)
MODELS = {
    'True Target': (None, 'black', '-', 2.0, 0.8, 1),
    'State-Space': ('State_Space_Model_test_preds_nolinear.npy', 'purple', '-.', 1.8, 0.8, 5),
    'RNN': ('RNN_test_preds_nolinear.npy', 'green', ':', 2.0, 0.8, 6),
    'GRU': ('GRU_test_preds_nolinear.npy', 'orange', '--', 1.8, 0.8, 7),
    'LSTM': ('Baseline_LSTM_test_preds_nolinear.npy', 'blue', '-', 1.8, 0.8, 8),
    'TCN': ('sota_TCN_test_preds_nolinear.npy', 'red', '--', 1.5, 0.9, 9),
    'Transformer': ('sota_Transformer_test_preds_nolinear.npy', 'brown', '--', 1.5, 0.9, 10),
    'PatchTST': ('sota_PatchTST_test_preds_nolinear.npy', 'magenta', '--', 1.5, 0.9, 12),
}

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'Computer Modern Roman'],
    'font.size': 18,
    'axes.titlesize': 32,
    'axes.labelsize': 26,
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'legend.fontsize': 19,
    'figure.titlesize': 36,
})
plt.rcParams['axes.unicode_minus'] = False

labels = np.load(os.path.join(NPY_DIR, 'sota_test_labels_nolinear.npy'))
true_curve = labels[:, CHANNEL]
n = len(true_curve)
t = np.arange(n) * DT

fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
axins = ax.inset_axes([0.31, 0.05, 0.30, 0.28])

for name, (npy, color, ls, lw, alpha, zorder) in MODELS.items():
    if npy is None:
        curve = true_curve
    else:
        path = os.path.join(NPY_DIR, npy)
        if not os.path.exists(path):
            print(f'warning: missing {npy}, skipped')
            continue
        curve = np.load(path)[:, CHANNEL]
    m = min(len(curve), n)
    ax.plot(t[:m], curve[:m], label=name, color=color, linestyle=ls, linewidth=lw, alpha=alpha, zorder=zorder)
    axins.plot(t[:m], curve[:m], color=color, linestyle=ls, linewidth=lw, alpha=alpha, zorder=zorder)

ax.set_title('Performance Comparison on Output Channel 1 (Test Data)', pad=15)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Normalized Value')
ax.set_xlim(0, n * DT)
ax.set_ylim(0, 1.05)
ax.legend(loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=2, framealpha=0,
          handlelength=1.6, columnspacing=1.2, borderaxespad=0.3)
ax.grid(True, linestyle=':', alpha=0.6)

x1, x2 = 850, 1250
y1, y2 = 0.13, 0.52
axins.set_xlim(x1 * DT, x2 * DT)
axins.set_ylim(y1, y2)
axins.tick_params(labelsize=18, length=3, width=0.8, direction='in')
axins.grid(True, linestyle=':', alpha=0.5)
mark_inset(ax, axins, loc1=2, loc2=4, fc='none', ec='black', lw=1.2, alpha=0.6)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'Channel_1_Test_Comparison.png'), bbox_inches='tight')
print(f"saved: {os.path.abspath(os.path.join(FIG_DIR, 'Channel_1_Test_Comparison.png'))}")
plt.close()
