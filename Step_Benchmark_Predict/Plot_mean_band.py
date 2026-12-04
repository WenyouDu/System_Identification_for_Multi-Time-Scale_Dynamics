"""
Mean and standard-deviation bands of the five-seed free-run predictions for the four Enhanced LSTM ablations.
(Figs. 4, 7, 9, 10)

Output: results/figures/mean_band/test_mean_band_<tag>_time.pdf and test_mean_band_<tag>_freq.pdf, each also saved as .png
"""

import os
import numpy as np
import pandas as pd
import torch
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import signal
from sklearn.metrics import r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

from train import prepare_data
from Enhanced_LSTM import LSTMmodel

DATA_DIR = os.path.join(BASE_DIR, "Step_Dataset")
MODEL_DIR = os.path.join("results", "saved_models")
SCALER_DIR = os.path.join(MODEL_DIR, "scalers_nolinear")
OUT_DIR = os.path.join("results", "figures", "mean_band")

DATA_FILE = "Step_Test_Data_Nolinear.xls"
SEEDS = [9, 66, 108, 88, 52]
N_CH = 3
SEQ_LEN = 8000
FS = 1000
EVAL_FREQ = (1, 100)
ERROR_YLIM = (-15, 32)

CONFIGS = [
    ("spectral_fb2", r"Spectral, $b_f=2$", "alpha_0.85_seed_{s}_bf2_nolinear.pt",        2.0),
    ("mse_fb0",      r"MSE, $b_f=0$",      "ablation_mse_fb0_seed_{s}_nolinear.pt",      0.0),
    ("mse_fb2",      r"MSE, $b_f=2$",      "ablation_mse_fb2_seed_{s}_nolinear.pt",      2.0),
    ("spectral_fb0", r"Spectral, $b_f=0$", "ablation_spectral_fb0_seed_{s}_nolinear.pt", 0.0),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "font.size": 16,
    "axes.titlesize": 28,
    "axes.labelsize": 30,
    "xtick.labelsize": 26,
    "ytick.labelsize": 26,
    "legend.fontsize": 22,
    "figure.titlesize": 34,
})
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

COLOR_REF = "blue"
COLOR_MEAN = "red"
BAND_ALPHA = 0.15
GRID_KW = dict(color="0.55", linestyle=(0, (2, 7)), linewidth=0.6, alpha=0.75)


def load_ckpt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_test():
    path = os.path.join(DATA_DIR, DATA_FILE)
    data = pd.read_excel(path).values
    return data[:SEQ_LEN, 1:7], data[:SEQ_LEN, 7:10]


def predict_norm(model_path, forget_bias, x, y, input_scaler, output_scaler):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_t, y_t, _, _ = prepare_data(x, y, input_scaler=input_scaler,
                                  output_scaler=output_scaler)
    ckpt = load_ckpt(model_path)
    model = LSTMmodel(input_size=x_t.shape[2], hidden_size=256,
                      output_size=y_t.shape[2], num_layers=2, dropout=0.2,
                      forget_bias=forget_bias).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        return model(x_t.to(device)).squeeze().cpu().numpy()


def welch_pxx(sig):
    nperseg = min(512, len(sig) // 4)
    return signal.welch(sig, fs=FS, nperseg=nperseg)


def amplitude_ratio_db(pred_sig, ref_sig):
    n = min(len(pred_sig), len(ref_sig))
    freqs = np.fft.rfftfreq(n, d=1 / FS)
    a_pred = np.abs(np.fft.rfft(pred_sig[:n]))
    a_ref = np.abs(np.fft.rfft(ref_sig[:n]))
    ratio = 20 * np.log10(np.clip(a_pred / np.clip(a_ref, 1e-12, None), 1e-2, 1e2))
    return freqs, ratio


def style_ax(ax):
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(True, which="major", **GRID_KW)


def save_fig(pdf_path):
    fig = plt.gcf()
    png_path = pdf_path.replace(".pdf", ".png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"saved: {os.path.abspath(pdf_path)}")
    print(f"saved: {os.path.abspath(png_path)}")


def plot_config(x, y, input_scaler, output_scaler, tag, label, ckpt_fmt, forget_bias):
    t = np.arange(SEQ_LEN) / FS
    preds = []
    for s in SEEDS:
        mp = os.path.join(MODEL_DIR, ckpt_fmt.format(s=s))
        if not os.path.exists(mp):
            print(f"missing weight, skipped: {mp}")
            continue
        norm_pred = predict_norm(mp, forget_bias, x, y, input_scaler, output_scaler)
        preds.append(output_scaler.inverse_transform(norm_pred))
    if not preds:
        print(f"no weight available for {tag}, skipped")
        return

    preds = np.stack(preds, axis=0)
    n_seed = preds.shape[0]
    mean_t = preds.mean(axis=0)
    std_t = preds.std(axis=0, ddof=1)

    r2_mat = np.array([[r2_score(y[:, c], preds[k][:, c]) for c in range(N_CH)] for k in range(n_seed)])
    r2_mean, r2_std = r2_mat.mean(axis=0), r2_mat.std(axis=0, ddof=1)
    r2_overall = np.array([r2_score(y, preds[k]) for k in range(n_seed)])
    overall_r2 = float(r2_overall.mean())
    overall_r2_std = float(r2_overall.std(ddof=1))

    fig, axes = plt.subplots(N_CH, 1, figsize=(14, 4.0 * N_CH), dpi=300, sharex=True)
    for i in range(N_CH):
        ax = axes[i]
        ax.fill_between(t, mean_t[:, i] - std_t[:, i],
                        mean_t[:, i] + std_t[:, i], color=COLOR_MEAN,
                        alpha=BAND_ALPHA, linewidth=0)
        ax.plot(t, y[:, i], color=COLOR_REF, lw=1.8, alpha=0.8, label="Reference")
        ax.plot(t, mean_t[:, i], color=COLOR_MEAN, ls="--", lw=1.5, alpha=0.8, label="Mean of 5 seeds")
        ax.set_title(f"Output {i + 1}  -  $R^2$ = {r2_mean[i]:.5f} "
                     f"$\\pm$ {r2_std[i]:.5f}")
        ax.set_ylabel("Value")
        ax.set_xlim(0, SEQ_LEN / FS)
        ax.set_ylim(bottom=0)
        if i < N_CH - 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Time (s)")
        if i == 0:
            ax.legend(loc="upper left", framealpha=0.9, borderpad=0.4,
                      labelspacing=0.4, handlelength=2.4)
        style_ax(ax)

    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.065, top=0.875, hspace=0.28)
    fig.suptitle(f"Testing Predictions - {label} - Overall $R^2$ = "
                 f"{overall_r2:.5f} $\\pm$ {overall_r2_std:.5f}", y=0.96)
    save_fig(os.path.join(OUT_DIR, f"test_mean_band_{tag}_time.pdf"))

    psd_curves, psd_freq = [], None
    err_curves, err_freq = [], None
    for k in range(n_seed):
        psd_k, err_k = [], []
        for i in range(N_CH):
            f, pxx = welch_pxx(preds[k][:, i])
            if psd_freq is None:
                psd_freq = f
            psd_k.append(pxx)
            fe, er = amplitude_ratio_db(preds[k][:, i], y[:, i])
            if err_freq is None:
                err_freq = fe
            err_k.append(er)
        psd_curves.append(np.array(psd_k).T)
        err_curves.append(np.array(err_k).T)

    psd_curves = np.stack(psd_curves, axis=0)
    err_curves = np.stack(err_curves, axis=0)
    psd_mean = 10 * np.log10(psd_curves.mean(axis=0) + 1e-20)
    psd_std = (10 * np.log10(psd_curves + 1e-20)).std(axis=0, ddof=1)
    err_mean = err_curves.mean(axis=0)
    err_std = err_curves.std(axis=0, ddof=1)

    eval_mask = ((err_freq >= EVAL_FREQ[0]) & (err_freq <= EVAL_FREQ[1]))
    avgabs_mat = np.array([
        [np.nanmean(np.abs(err_curves[k][eval_mask, c])) for c in range(N_CH)]
        for k in range(n_seed)
    ])

    psd_ref = np.zeros((len(psd_freq), N_CH))
    for i in range(N_CH):
        _, pxx = welch_pxx(y[:, i])
        psd_ref[:, i] = 10 * np.log10(pxx + 1e-20)

    fig, axes = plt.subplots(N_CH, 2, figsize=(16, 4.0 * N_CH), dpi=300, sharex=True)
    for i in range(N_CH):
        ax1, ax2 = axes[i, 0], axes[i, 1]

        ax1.fill_between(psd_freq, psd_mean[:, i] - psd_std[:, i],
                         psd_mean[:, i] + psd_std[:, i], color=COLOR_MEAN,
                         alpha=BAND_ALPHA, linewidth=0)
        ax1.plot(psd_freq, psd_ref[:, i], color=COLOR_REF, lw=1.8, alpha=0.8,
                 label="Reference PSD")
        ax1.plot(psd_freq, psd_mean[:, i], color=COLOR_MEAN, ls="--", lw=1.5,
                 alpha=0.8, label="Mean PSD of 5 seeds")
        ax1.set_title(f"Output {i + 1} - Power Spectral Density")
        ax1.set_ylabel("PSD [dB]")
        ax1.set_xlim(0, 100)
        if i < N_CH - 1:
            ax1.tick_params(axis="x", labelbottom=False)
        else:
            ax1.set_xlabel("Frequency [Hz]")
        if i == 2:
            ax1.legend(loc="lower left", framealpha=0.9, borderpad=0.4,
                       labelspacing=0.4, handlelength=2.4)
        style_ax(ax1)

        err_up = err_mean[:, i] + err_std[:, i]
        err_lo = err_mean[:, i] - err_std[:, i]
        ax2.fill_between(err_freq, err_lo, err_up, color="0.60", alpha=0.40, linewidth=0, zorder=1)
        ax2.plot(err_freq, err_up, color="0.45", lw=0.9, alpha=0.85, zorder=2)
        ax2.plot(err_freq, err_lo, color="0.45", lw=0.9, alpha=0.85, zorder=2)
        ax2.plot(err_freq, err_mean[:, i], color="blue", lw=1.8, alpha=0.85,
                 zorder=3, label="Spectral error (mean of 5 seeds)")
        ax2.axhline(0, color="gray", ls="--", lw=1, alpha=0.7)
        ax2.axhline(3, color="red", ls="--", lw=1.2, alpha=0.7)
        ax2.axhline(-3, color="red", ls="--", lw=1.2, alpha=0.7,
                    label=r"$\pm3$ dB tolerance")
        ax2.set_ylim(*ERROR_YLIM)
        ax2.set_xlim(0, 100)
        ax2.set_title(f"Output {i + 1} - AvgAbs = {avgabs_mat[:, i].mean():.2f}"
                      f" $\\pm$ {avgabs_mat[:, i].std(ddof=1):.2f} dB")
        ax2.set_ylabel("Amplitude [dB]")
        if i < N_CH - 1:
            ax2.tick_params(axis="x", labelbottom=False)
        else:
            ax2.set_xlabel("Frequency [Hz]")
        if i == 2:
            ax2.legend(loc="upper right", framealpha=0.9, borderpad=0.4,
                       labelspacing=0.4, handlelength=2.4)
        style_ax(ax2)

    per_seed_avgabs = avgabs_mat.mean(axis=1)
    overall_avgabs = float(per_seed_avgabs.mean())
    overall_avgabs_std = float(per_seed_avgabs.std(ddof=1))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.065, top=0.865,
                        hspace=0.28)
    fig.suptitle("Testing Spectral Analysis - Overall AvgAbs Spectral Error = "
                 f"{overall_avgabs:.1f} $\\pm$ {overall_avgabs_std:.1f} dB", y=0.96)
    save_fig(os.path.join(OUT_DIR, f"test_mean_band_{tag}_freq.pdf"))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    input_scaler = joblib.load(os.path.join(SCALER_DIR, "input_scaler.pkl"))
    output_scaler = joblib.load(os.path.join(SCALER_DIR, "output_scaler.pkl"))
    x, y = load_test()
    for tag, label, ckpt_fmt, forget_bias in CONFIGS:
        plot_config(x, y, input_scaler, output_scaler, tag, label, ckpt_fmt, forget_bias)


if __name__ == "__main__":
    main()
