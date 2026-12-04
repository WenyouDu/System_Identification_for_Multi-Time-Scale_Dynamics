"""
Trained forget-gate bias and mean forget-gate activation for the models initialized with b_f = 0 and b_f = 2, five seeds each.
The activation mean is also reported after skipping the first 50 steps.
Feeds Table 6.

Output: results/trained_forget_gate_stats_nolinear.json
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

from train import prepare_data
from Enhanced_LSTM import LSTMmodel

DATA_DIR = os.path.join(BASE_DIR, "Step_Dataset")
SEEDS = [9, 66, 108, 88, 52]
INIT_BIASES = [0.0, 2.0]
HIDDEN = 256
NUM_LAYERS = 2
DROPOUT = 0.2
TRAIN_LEN = 8000
SKIP = 50
MODEL_DIR = os.path.join("results", "saved_models")
SCALER_DIR = os.path.join(MODEL_DIR, "scalers_nolinear")


def load_data():
    train_data = pd.read_excel(
        os.path.join(DATA_DIR, "Step_Train_Data_Nolinear.xls")).values
    test_data = pd.read_excel(
        os.path.join(DATA_DIR, "Step_Test_Data_Nolinear.xls")).values
    return {
        "train_input": train_data[:TRAIN_LEN, 1:7],
        "train_output": train_data[:TRAIN_LEN, 7:10],
        "test_input": test_data[:TRAIN_LEN, 1:7],
        "test_output": test_data[:TRAIN_LEN, 7:10],
    }


def trained_forget_bias(sd, num_layers, hidden):
    out = []
    for k in range(num_layers):
        b_ih = sd[f"lstm.bias_ih_l{k}"][hidden:2 * hidden]
        b_hh = sd[f"lstm.bias_hh_l{k}"][hidden:2 * hidden]
        out.append((float(b_ih.mean()), float(b_hh.mean())))
    return out


def forget_activation_along_trajectory(model, x_norm):
    lstm = model.lstm
    H = model.hidden_size
    num_layers = lstm.num_layers
    device = x_norm.device
    B, T, _ = x_norm.shape
    h = [torch.zeros(B, H, device=device) for _ in range(num_layers)]
    c = [torch.zeros(B, H, device=device) for _ in range(num_layers)]
    f_rec = [[] for _ in range(num_layers)]
    for t in range(T):
        x_t = x_norm[:, t, :]
        for l in range(num_layers):
            w_ih = getattr(lstm, f"weight_ih_l{l}")
            w_hh = getattr(lstm, f"weight_hh_l{l}")
            b_ih = getattr(lstm, f"bias_ih_l{l}")
            b_hh = getattr(lstm, f"bias_hh_l{l}")
            gates = x_t @ w_ih.T + b_ih + h[l] @ w_hh.T + b_hh
            f = torch.sigmoid(gates[:, H:2 * H])
            i = torch.sigmoid(gates[:, :H])
            g = torch.tanh(gates[:, 2 * H:3 * H])
            o = torch.sigmoid(gates[:, 3 * H:4 * H])
            c[l] = f * c[l] + i * g
            h[l] = o * torch.tanh(c[l])
            f_rec[l].append(f)
            x_t = h[l]
    return np.stack([torch.cat(r, dim=0).cpu().numpy() for r in f_rec])


def main():
    data = load_data()
    input_scaler = joblib.load(os.path.join(SCALER_DIR, "input_scaler.pkl"))
    output_scaler = joblib.load(os.path.join(SCALER_DIR, "output_scaler.pkl"))
    inputs_tensor, _, _, _ = prepare_data(
        data["test_input"], data["test_output"],
        input_scaler=input_scaler, output_scaler=output_scaler)
    inputs_tensor = inputs_tensor.float().to(torch.device("cpu"))

    out = {}
    for fb in INIT_BIASES:
        rows = []
        for seed in SEEDS:
            mp = os.path.join(MODEL_DIR, f"fb_{fb:.2f}_seed_{seed}_nolinear.pt")
            if not os.path.exists(mp):
                print(f"missing weight, skipped: {mp}")
                continue
            ckpt = torch.load(mp, map_location="cpu")
            sd = {k: v.detach().cpu() for k, v in ckpt["model_state_dict"].items()}
            model = LSTMmodel(input_size=inputs_tensor.shape[2],
                              hidden_size=HIDDEN, num_layers=NUM_LAYERS,
                              output_size=3, dropout=DROPOUT,
                              forget_bias=fb).to(torch.device("cpu"))
            model.load_state_dict(sd)
            model.eval()

            tb = trained_forget_bias(sd, NUM_LAYERS, HIDDEN)
            with torch.no_grad():
                f_all = forget_activation_along_trajectory(model, inputs_tensor)
            layer_means = [float(f_all[l].mean()) for l in range(NUM_LAYERS)]
            layer_means_skip = [float(f_all[l][SKIP:].mean())
                                for l in range(NUM_LAYERS)]
            rows.append({
                "seed": seed,
                "bias_ih_l0": tb[0][0], "bias_hh_l0": tb[0][1],
                "bias_ih_l1": tb[1][0], "bias_hh_l1": tb[1][1],
                "bias_sum_l0": tb[0][0] + tb[0][1],
                "bias_sum_l1": tb[1][0] + tb[1][1],
                "f_mean_l0": layer_means[0], "f_mean_l1": layer_means[1],
                "f_mean_skip_l0": layer_means_skip[0],
                "f_mean_skip_l1": layer_means_skip[1],
            })
            print(f"[fb={fb:.1f} seed={seed}] l0_ih={tb[0][0]:.4f} "
                  f"l0_hh={tb[0][1]:.4f} l1_ih={tb[1][0]:.4f} "
                  f"l1_hh={tb[1][1]:.4f} | f_mean l0={layer_means[0]:.4f} "
                  f"l1={layer_means[1]:.4f}")

        def ms(key):
            arr = np.array([r[key] for r in rows])
            return [float(arr.mean()),
                    float(arr.std(ddof=1) if len(arr) > 1 else 0.0)]

        out[f"bf_{fb:.1f}"] = {
            "per_seed": rows,
            "summary": {
                "trained_bias_ih_l0": ms("bias_ih_l0"),
                "trained_bias_hh_l0": ms("bias_hh_l0"),
                "trained_bias_ih_l1": ms("bias_ih_l1"),
                "trained_bias_hh_l1": ms("bias_hh_l1"),
                "trained_bias_sum_l0": ms("bias_sum_l0"),
                "trained_bias_sum_l1": ms("bias_sum_l1"),
                "f_mean_l0": ms("f_mean_l0"),
                "f_mean_l1": ms("f_mean_l1"),
                "f_mean_skip_l0": ms("f_mean_skip_l0"),
                "f_mean_skip_l1": ms("f_mean_skip_l1"),
            },
        }

    print("\nSummary over five seeds (mean +/- std)")
    for fb in INIT_BIASES:
        s = out[f"bf_{fb:.1f}"]["summary"]
        print(f"init bf={fb:.1f}")
        for tag, kb, kf in [("layer 1", "trained_bias_sum_l0", "f_mean_l0"),
                            ("layer 2", "trained_bias_sum_l1", "f_mean_l1")]:
            print(f"  {tag}: trained bf = {s[kb][0]:.3f} +/- {s[kb][1]:.3f}, "
                  f"mean f_t = {s[kf][0]:.3f} +/- {s[kf][1]:.3f}")

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "trained_forget_gate_stats_nolinear.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"saved: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
