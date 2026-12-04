"""
Validation- and test-set R2 and RMSE for the forget-bias and alpha sweeps, all in the normalized domain with the training scaler.

Output: results/statistical_analysis/val_r2_sensitivity.json
"""


import glob
import json
import os
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from Enhanced_LSTM import LSTMmodel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE_DIR, "Step_Dataset")
SM_DIR = os.path.join(BASE_DIR, "results", "saved_models")
SC_DIR = os.path.join(SM_DIR, "scalers_nolinear")
OUT_DIR = os.path.join(BASE_DIR, "results", "statistical_analysis")

HIDDEN, NUM_LAYERS, DROPOUT = 256, 2, 0.2
TRAIN_LEN = 8000
ABLATION_SEEDS = [9, 66, 108, 88, 52]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_data():
    test_data = pd.read_excel(os.path.join(DATA_ROOT, "Step_Test_Data_Nolinear.xls")).values
    val_data = pd.read_excel(os.path.join(DATA_ROOT, "Step_Validata_Data_Nolinear.xls")).values
    return {
        "val_input": val_data[:TRAIN_LEN, 1:7].astype(float),
        "val_output": val_data[:TRAIN_LEN, 7:10].astype(float),
        "test_input": test_data[:TRAIN_LEN, 1:7].astype(float),
        "test_output": test_data[:TRAIN_LEN, 7:10].astype(float),
    }


def eval_one(ckpt_path, forget_bias, input_scaler, output_scaler, u, y):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = LSTMmodel(input_size=6, hidden_size=HIDDEN, output_size=3,
                      num_layers=NUM_LAYERS, dropout=DROPOUT, forget_bias=forget_bias)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    with torch.no_grad():
        u_tensor = torch.FloatTensor(input_scaler.transform(u)[None]).to(DEVICE)
        pred = model(u_tensor)[0].cpu().numpy()
    y_norm = output_scaler.transform(y)
    r2 = float(r2_score(y_norm, pred))
    rmse = float(np.sqrt(np.mean((y_norm - pred) ** 2, axis=0)).mean())
    return r2, rmse


def group_checkpoints(pattern, key_index, extra_filter=None):
    groups = {}
    for path in glob.glob(os.path.join(SM_DIR, pattern)):
        name = os.path.basename(path)
        parts = name.split("_")
        try:
            key = float(parts[key_index])
            seed = int(parts[3])
        except (ValueError, IndexError):
            continue
        if extra_filter and not extra_filter(name):
            continue
        groups.setdefault(key, {})[seed] = path
    return groups


def summarize(rows):
    if not rows:
        nan = "nan +/- nan"
        return {"val_r2_mean_std": nan, "val_rmse_mean_std": nan, "test_r2_mean_std": nan, "test_rmse_mean_std": nan}

    def mean_std(values):
        return f"{np.mean(values):.4f} +/- {np.std(values, ddof=1):.4f}"


    return {
        "val_r2_mean_std": mean_std([r["val_r2"] for r in rows]),
        "val_rmse_mean_std": mean_std([r["val_rmse"] for r in rows]),
        "test_r2_mean_std": mean_std([r["test_r2"] for r in rows]),
        "test_rmse_mean_std": mean_std([r["test_rmse"] for r in rows]),
    }


def collect(key, forget_bias, seeds, data, input_scaler, output_scaler):
    rows = []
    for seed, path in sorted(seeds.items()):
        val_r2, val_rmse = eval_one(path, forget_bias, input_scaler, output_scaler,
                                    data["val_input"], data["val_output"])
        test_r2, test_rmse = eval_one(path, forget_bias, input_scaler, output_scaler,
                                      data["test_input"], data["test_output"])
        rows.append({"seed": seed, "val_r2": val_r2, "val_rmse": val_rmse,
                     "test_r2": test_r2, "test_rmse": test_rmse})
    return {key: {**summarize(rows), "rows": rows}}


def main():
    data = load_data()
    input_scaler = joblib.load(os.path.join(SC_DIR, "input_scaler.pkl"))
    output_scaler = joblib.load(os.path.join(SC_DIR, "output_scaler.pkl"))
    out = {}

    for forget_bias, seeds in sorted(group_checkpoints(
            "fb_*_seed_*_nolinear.pt", key_index=1).items()):
        out.update(collect(f"bf={forget_bias}", forget_bias, seeds,
                           data, input_scaler, output_scaler))

    for flag, forget_bias in [("bf1", 1.0), ("bf2", 2.0)]:
        groups = group_checkpoints("alpha_*_seed_*_nolinear.pt", key_index=1,
                                   extra_filter=lambda n, f=flag: f"_{f}_" in n)
        if flag == "bf1":
            for seed in ABLATION_SEEDS:
                path = os.path.join(SM_DIR, f"ablation_mse_fb1_seed_{seed}_nolinear.pt")
                if os.path.exists(path):
                    groups.setdefault(0.0, {})[seed] = path
        for alpha, seeds in sorted(groups.items()):
            out.update(collect(f"alpha_{flag}={alpha}", forget_bias, seeds,
                               data, input_scaler, output_scaler))

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "val_r2_sensitivity.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print(f"\n=== normalized-domain metrics (per-channel mean), device: {DEVICE} ===")
    for key, value in out.items():
        n = len(value["rows"])
        print(f"{key:16s} n={n:<2d} val R2 {value['val_r2_mean_std']:22s} "
              f"val RMSE {value['val_rmse_mean_std']:22s} "
              f"test R2 {value['test_r2_mean_std']:22s} "
              f"test RMSE {value['test_rmse_mean_std']:22s}")
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
