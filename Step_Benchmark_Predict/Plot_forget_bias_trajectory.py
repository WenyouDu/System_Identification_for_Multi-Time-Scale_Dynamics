"""
Forget-gate bias (bias_ih + bias_hh) during training for initial values 2 and 0, mean and standard deviation over five seeds.
The two runs are drawn on a broken vertical axis (Fig. 11).

Output: results/figures/Forget_Bias_Trajectory.png
"""


import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 12
plt.rcParams["xtick.labelsize"] = 14
plt.rcParams["ytick.labelsize"] = 14

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

JSON_PATH = os.path.join("results", "forget_bias_trajectory_nolinear.json")
FIG_DIR = os.path.join("results", "figures")
FIG_PATH = os.path.join(FIG_DIR, "Forget_Bias_Trajectory.png")

LAYER_KEYS = [(0, "-"), (1, "--")]


def aggregate_sum(records, layer):
    max_len = max(len(r["epoch"]) for r in records)
    grid = np.arange(max_len)
    mat = np.full((len(records), max_len), np.nan)
    for i, r in enumerate(records):
        ih = np.array(r[f"bias_ih_l{layer}"], dtype=float)
        hh = np.array(r[f"bias_hh_l{layer}"], dtype=float)
        n = min(len(ih), len(hh))
        mat[i, :n] = ih[:n] + hh[:n]
    cnt = np.sum(~np.isnan(mat), axis=0)
    mean = np.nanmean(mat, axis=0)
    std = np.zeros_like(mean)
    ok = cnt > 1
    if ok.any():
        std[ok] = np.nanstd(mat[:, ok], axis=0, ddof=1)
    return grid, mean, std


def draw_segment(ax, data, tag, color, prefix):
    records = list(data[tag].values())
    handles = []
    for layer, ls in LAYER_KEYS:
        grid, mean, std = aggregate_sum(records, layer)
        line, = ax.plot(grid, mean, color=color, linestyle=ls, linewidth=2,
                        label=f"{prefix}, Layer {layer + 1}")
        ax.fill_between(grid, mean - std, mean + std, color=color,
                        alpha=0.15, linewidth=0)
        handles.append(line)
    ax.grid(True, linestyle=":", alpha=0.6, linewidth=0.65)
    return handles


def main():
    with open(JSON_PATH, encoding="utf-8") as f:
        data = json.load(f)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(7.5, 7.5), sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1.0]})
    fig.subplots_adjust(hspace=0.0)

    h_top = draw_segment(ax_top, data, "bf_2", "#c0392b", "$b_f=2$")
    ax_top.set_ylim(1.0, 4.1)
    ax_top.set_yticks([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])

    h_bot = draw_segment(ax_bot, data, "bf_0", "#2471a3", "$b_f=0$")
    ax_bot.set_ylim(-0.06, 0)
    ax_bot.set_yticks([-0.06, -0.05, -0.04, -0.03, -0.02, -0.01, 0])

    ax_bot.axhline(0, color="gray", linestyle=":", linewidth=0.9, alpha=0.7)

    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(axis="x", bottom=False, labelbottom=False)

    d = 0.012
    kw = dict(transform=ax_top.transAxes, color="black", clip_on=False, linewidth=1)
    ax_top.plot((0, 2 * d), (-d, d), **kw)
    ax_top.plot((1 - d, 1 + d), (-d, d), **kw)
    kw = dict(transform=ax_bot.transAxes, color="black", clip_on=False, linewidth=1)
    ax_bot.plot((0, 2 * d), (1 - d, 1 + d), **kw)
    ax_bot.plot((1 - d, 1 + d), (1 - d, 1 + d), **kw)

    ax_top.set_title("Forget-gate bias during training", fontsize=18, pad=8)
    ax_bot.set_xlabel("Epoch", fontsize=16)
    fig.supylabel("Forget-gate bias", fontsize=16)

    handles = h_bot + h_top
    labels = [h.get_label() for h in handles]
    ax_bot.legend(handles, labels, loc="lower right", frameon=True, edgecolor="black", fontsize=14)

    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    print(f"saved: {os.path.abspath(FIG_PATH)}")


if __name__ == "__main__":
    main()
