"""
Staircase excitation signals and the corresponding outputs for the train, test and validation records (Fig. 2).
Six input channels in a 2x3 grid and three output channels in a 3x1 grid.

Output: results/figures/combined_input_features_nolinear.png and combined_output_features_nolinear.png
"""


import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
DATA_ROOT = os.path.join(BASE_DIR, 'Step_Dataset')
FIG_DIR = os.path.join(BASE_DIR, 'results', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

train_data = pd.read_excel(os.path.join(DATA_ROOT, 'Step_Train_Data_Nolinear.xls')).values
test_data = pd.read_excel(os.path.join(DATA_ROOT, 'Step_Test_Data_Nolinear.xls')).values
validata_data = pd.read_excel(os.path.join(DATA_ROOT, 'Step_Validata_Data_Nolinear.xls')).values

train_input = train_data[:8000, 1:7]
train_output = train_data[:8000, 7:10]
test_input = test_data[:8000, 1:7]
test_output = test_data[:8000, 7:10]
validata_input = validata_data[:8000, 1:7]
validata_output = validata_data[:8000, 7:10]

DT = 0.001


def plot_combined_figures(train_input, train_output, test_input, test_output, validata_input, validata_output):
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'Computer Modern Roman'],
        'font.size': 18,
        'axes.titlesize': 32,
        'axes.labelsize': 32,
        'xtick.labelsize': 28,
        'ytick.labelsize': 28,
        'legend.fontsize': 20,
        'figure.titlesize': 40,
    })
    plt.rcParams['axes.unicode_minus'] = False

    t_in = np.arange(len(train_input)) * DT
    t_out = np.arange(len(train_output)) * DT

    # Input features: six channels in a 2x3 grid
    fig_input = plt.figure(figsize=(16, 12))
    plt.suptitle('Input Features Across Train, Test, and Validation Sets',
                 fontsize=plt.rcParams['figure.titlesize'], y=0.98)

    for i in range(6):
        ax = plt.subplot(2, 3, i + 1)
        ax.plot(t_in, train_input[:, i], 'b-', alpha=0.8, linewidth=1.2, label='Train')
        ax.plot(t_in, test_input[:, i], 'r-', alpha=0.8, linewidth=1.2, label='Test')
        ax.plot(t_in, validata_input[:, i], 'g-', alpha=0.8, linewidth=1.2, label='Validate')
        ax.set_xlim(0, len(train_input) * DT)
        ax.set_title(f'Input Feature {i + 1}', pad=10, fontsize=plt.rcParams['axes.titlesize'])

        if i >= 3:
            ax.set_xlabel('Time (s)', labelpad=8, fontsize=plt.rcParams['axes.labelsize'])
        else:
            ax.set_xlabel('')
            ax.tick_params(labelbottom=False)

        if i % 3 == 0:
            ax.set_ylabel('Value', labelpad=8, fontsize=plt.rcParams['axes.labelsize'])
            ax.yaxis.set_label_coords(-0.12, 0.5)
        else:
            ax.set_ylabel('')

        if i == 0:
            ax.legend(loc='upper left', framealpha=0.9, edgecolor='0.8',
                      handlelength=0.8, handletextpad=0.3, columnspacing=0.5,
                      borderaxespad=0.2, labelspacing=0.3,
                      fontsize=plt.rcParams['legend.fontsize'])
        ax.grid(True, linestyle=':', alpha=0.6, linewidth=0.05)

        y_min_all = min(np.min(train_input[:, i]), np.min(test_input[:, i]), np.min(validata_input[:, i]))
        y_max_all = max(np.max(train_input[:, i]), np.max(test_input[:, i]), np.max(validata_input[:, i]))
        y_margin = (y_max_all - y_min_all) * 0.1
        ax.set_ylim(y_min_all - y_margin, y_max_all + y_margin)

        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.tick_params(axis='x', labelsize=plt.rcParams['xtick.labelsize'])
        ax.tick_params(axis='y', labelsize=plt.rcParams['ytick.labelsize'])

    plt.tight_layout(pad=0.5, h_pad=0.5, w_pad=0.5)
    plt.subplots_adjust(top=0.88, hspace=0.15)
    plt.savefig(os.path.join(FIG_DIR, 'combined_input_features_nolinear.png'), bbox_inches='tight', dpi=300)
    print(f"saved: {os.path.abspath(os.path.join(FIG_DIR, 'combined_input_features_nolinear.png'))}")
    plt.close(fig_input)

    # Output features: three channels in a 3x1 grid
    fig_output = plt.figure(figsize=(16, 12))
    plt.suptitle('Output Features Across Train, Test, and Validation Sets',
                 fontsize=plt.rcParams['figure.titlesize'], y=0.98)

    for i in range(3):
        ax = plt.subplot(3, 1, i + 1)
        ax.plot(t_out, train_output[:, i], 'b-', alpha=0.8, linewidth=1.2, label='Train')
        ax.plot(t_out, test_output[:, i], 'r-', alpha=0.8, linewidth=1.2, label='Test')
        ax.plot(t_out, validata_output[:, i], 'g-', alpha=0.8, linewidth=1.2, label='Validate')
        ax.set_xlim(0, len(train_output) * DT)
        ax.set_title(f'Output {i + 1}', pad=10, fontsize=plt.rcParams['axes.titlesize'])

        if i == 2:
            ax.set_xlabel('Time (s)', labelpad=8, fontsize=plt.rcParams['axes.labelsize'])
        else:
            ax.set_xlabel('')
            ax.tick_params(labelbottom=False)

        ax.set_ylabel('Value', labelpad=8, fontsize=plt.rcParams['axes.labelsize'])
        if i == 0:
            ax.legend(loc='upper left', framealpha=0.9, edgecolor='0.8',
                      handlelength=0.8, handletextpad=0.3, columnspacing=0.5,
                      borderaxespad=0.2, labelspacing=0.3,
                      fontsize=plt.rcParams['legend.fontsize'])
        ax.grid(True, linestyle=':', alpha=0.6, linewidth=0.05)

        y_min_all = min(np.min(train_output[:, i]), np.min(test_output[:, i]), np.min(validata_output[:, i]))
        y_max_all = max(np.max(train_output[:, i]), np.max(test_output[:, i]), np.max(validata_output[:, i]))
        y_margin = (y_max_all - y_min_all) * 0.1
        ax.set_ylim(y_min_all - y_margin, y_max_all + y_margin)

        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.tick_params(axis='x', labelsize=plt.rcParams['xtick.labelsize'])
        ax.tick_params(axis='y', labelsize=plt.rcParams['ytick.labelsize'])

    plt.tight_layout(pad=0.5, h_pad=0.5, w_pad=0.5)
    plt.subplots_adjust(top=0.90, hspace=0.25)
    plt.savefig(os.path.join(FIG_DIR, 'combined_output_features_nolinear.png'), bbox_inches='tight', dpi=300)
    print(f"saved: {os.path.abspath(os.path.join(FIG_DIR, 'combined_output_features_nolinear.png'))}")
    plt.close(fig_output)


plot_combined_figures(train_input, train_output, test_input, test_output, validata_input, validata_output)
