"""
Memory cell decay under two forget-gate biases (0 and 1) over 100 steps, with the input gate and candidate memory fixed
at zero so the forget gate alone drives the cell. Produces Fig. 6.

Output: results/figures/Memory_Decay_Comparison.png
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 12

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'results', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def simulate_memory_decay(initial_bias, seq_len=100, initial_memory=1.0):
    memory_states = [initial_memory]
    c_prev = initial_memory
    forget = torch.sigmoid(torch.tensor(initial_bias, dtype=torch.float32)).item()
    for _ in range(seq_len - 1):
        c_prev = forget * c_prev
        memory_states.append(c_prev)
    return np.array(memory_states)


seq_len = 100
initial_memory = 1.0
decay_bf0 = simulate_memory_decay(0.0, seq_len, initial_memory)
decay_bf1 = simulate_memory_decay(1.0, seq_len, initial_memory)

plt.figure(figsize=(8, 5))
plt.plot(range(seq_len), decay_bf0, label='Baseline LSTM ($b_f = 0$)',
         linestyle='--', color='blue', linewidth=2)
plt.plot(range(seq_len), decay_bf1, label='Enhanced LSTM ($b_f = 1$)',
         linestyle='-', color='red', linewidth=2)

plt.annotate(f'After 10 steps: $\\approx$ {decay_bf0[10]:.5f}',
             xy=(10, decay_bf0[10]), xytext=(20, 0.05),
             arrowprops=dict(facecolor='black', shrink=0.05, width=0.5, headwidth=5),
             fontsize=16, color='blue', ha='left')
plt.annotate(f'After 10 steps: $\\approx$ {decay_bf1[10]:.4f}',
             xy=(10, decay_bf1[10]), xytext=(20, 0.4),
             arrowprops=dict(facecolor='black', shrink=0.05, width=0.5, headwidth=5),
             fontsize=16, color='red', ha='left')

plt.title('Memory Cell Decay Characteristics with Different Forget Gate Biases',
          fontsize=20, pad=10)
plt.xlabel('Time Step', fontsize=18)
plt.ylabel(r'Memory Retention ($C_t/C_0$)', fontsize=18)
plt.grid(True, linestyle=':', alpha=0.6, linewidth=0.65)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='upper right', frameon=True, edgecolor='black', fontsize=16)
plt.xlim([-2, seq_len + 2])
plt.ylim([0.0, 1.05])
plt.tight_layout()

out_path = os.path.join(FIG_DIR, 'Memory_Decay_Comparison.png')
plt.savefig(out_path, dpi=300, bbox_inches='tight')

print(f"saved: {os.path.abspath(out_path)}")
print(f"Baseline LSTM (bf=0) retention after 10 steps: {decay_bf0[10]:.5f}")
print(f"Enhanced LSTM (bf=1) retention after 10 steps: {decay_bf1[10]:.4f}")
