"""
Ten-step memory retention against the forget-gate input term for b_f = 0, 0.5 and 1 (Fig. 8).

Output: results/figures/Forget_Gate_Bias_Margin.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 12

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def memory_retention_after_steps(z, b_f, steps=10):
    f = 1.0 / (1.0 + np.exp(-(z + b_f)))
    return f ** steps


z = np.linspace(-1.0, 1.0, 500)
biases = [0.0, 0.5, 1.0]
styles = [('--', 'blue'), ('-.', 'green'), ('-', 'red')]

plt.figure(figsize=(8, 5))
for bf, (ls, c) in zip(biases, styles):
    plt.plot(z, memory_retention_after_steps(z, bf), linestyle=ls, color=c,
             linewidth=2, label='$b_f = %.1f$' % bf)

plt.axvline(0.0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

plt.title('Memory Retention Margin against Forget-Gate Input Fluctuations', fontsize=20, pad=10)
plt.xlabel(r'$\mathbf{W}_f[\mathbf{H}_{t-1}, \mathbf{X}_t]$', fontsize=18)
plt.ylabel(r'Memory Retention ($C_{10}/C_0$)', fontsize=18)
plt.grid(True, linestyle=':', alpha=0.6, linewidth=0.65)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='upper left', frameon=True, edgecolor='black', fontsize=16)
plt.xlim([-1.0, 1.0])
plt.ylim([0.0, 0.35])
plt.tight_layout()

out_path = os.path.join(FIG_DIR, 'Forget_Gate_Bias_Margin.png')
plt.savefig(out_path, dpi=300, bbox_inches='tight')

print(f"saved: {os.path.abspath(out_path)}")
for bf in biases:
    print('b_f = %.1f | z=0 -> C10 = %.5f | z=1 -> C10 = %.4f'
          % (bf, memory_retention_after_steps(0.0, bf),
             memory_retention_after_steps(1.0, bf)))
