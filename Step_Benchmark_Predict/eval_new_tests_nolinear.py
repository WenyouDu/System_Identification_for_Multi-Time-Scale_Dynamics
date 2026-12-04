"""
Evaluate the four LSTM ablation configs on the original test set and two additional realizations of the same system,
reusing the trained weights without retraining.
  Step_Test_Data_Nolinear.xls   original test set (10 segments x 1000 steps)
  Step_Test1_Data_Nolinear.xls  long-dwell variant (6 segments x 1300 steps)
  Step_Test2_Data_Nolinear.xls  fast-switching variant (16 segments x 500 steps)

Metrics are computed in the MinMax-normalized domain: R2 / RMSE / MAE / NRMSE / FreqErr / AvgAbs(dB).
Outputs: results/eval_new_tests_nolinear.json
"""

import os
import json
import time
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.metrics import r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

from train import prepare_data
from Enhanced_LSTM import LSTMmodel

DATA_ROOT = os.path.join(BASE_DIR, "Step_Dataset")

SEEDS = [9, 66, 108, 88, 52]
HIDDEN = 256
NUM_LAYERS = 2
DROPOUT = 0.2
TRAIN_LEN = 8000
FS = 1000
SMOKE = False

MODEL_DIR = os.path.join("results", "saved_models")
SCALER_DIR = os.path.join(MODEL_DIR, "scalers_nolinear")

CONFIGS = [
    {"tag": "mse_fb0",       "name": "MSE+LSTM (b=0)",               "forget_bias": 0.0,
     "ckpt": "ablation_mse_fb0_seed_{seed}_nolinear.pt"},
    {"tag": "mse_fb2",       "name": "MSE+LSTM (b=2)",               "forget_bias": 2.0,
     "ckpt": "ablation_mse_fb2_seed_{seed}_nolinear.pt"},
    {"tag": "spectral_fb0",  "name": "spectral loss + LSTM (b=0)",   "forget_bias": 0.0,
     "ckpt": "ablation_spectral_fb0_seed_{seed}_nolinear.pt"},
    {"tag": "spectral_fb2",  "name": "spectral loss + LSTM (b=2, main)", "forget_bias": 2.0,
     "ckpt": "alpha_0.85_seed_{seed}_bf2_nolinear.pt"},
]

TESTSETS = [
    {"key": "Test",  "file": "Step_Test_Data_Nolinear.xls",
     "desc": "original test set"},
    {"key": "Test1", "file": "Step_Test1_Data_Nolinear.xls",
     "desc": "long-dwell variant (6 x 1300 steps)"},
    {"key": "Test2", "file": "Step_Test2_Data_Nolinear.xls",
     "desc": "fast-switching variant (16 x 500 steps)"},
]


def load_testsets():
    out = {}
    for ds in TESTSETS:
        path = os.path.join(DATA_ROOT, ds["file"])
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        data = pd.read_excel(path).values
        out[ds["key"]] = (data[:TRAIN_LEN, 1:7], data[:TRAIN_LEN, 7:10])
    return out


def load_ckpt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


_SCALERS = None


def get_scalers():
    global _SCALERS
    if _SCALERS is None:
        ip = os.path.join(SCALER_DIR, "input_scaler.pkl")
        op = os.path.join(SCALER_DIR, "output_scaler.pkl")
        _SCALERS = (joblib.load(ip), joblib.load(op))
    return _SCALERS


def predict_seq(model_path, forget_bias, test_input, test_output):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_scaler, output_scaler = get_scalers()
    inputs_tensor, outputs_tensor, _, _ = prepare_data(
        test_input, test_output,
        input_scaler=input_scaler, output_scaler=output_scaler)
    true_labels = outputs_tensor.squeeze().cpu().numpy()

    checkpoint = load_ckpt(model_path)
    model = LSTMmodel(
        input_size=inputs_tensor.shape[2],
        hidden_size=HIDDEN,
        num_layers=NUM_LAYERS,
        output_size=outputs_tensor.shape[2],
        dropout=DROPOUT,
        forget_bias=forget_bias,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        predictions = model(inputs_tensor.to(device)).squeeze().cpu().numpy()
    return predictions, true_labels


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    if (np.isnan(y_true).any() or np.isnan(y_pred).any()
            or np.isinf(y_true).any() or np.isinf(y_pred).any()):
        n_c = y_true.shape[1]
        return (float("nan"), np.full(n_c, float("nan")),
                np.full(n_c, float("nan")), np.full(n_c, float("nan")),
                np.full(n_c, float("nan")), np.full(n_c, float("nan")))
    diff = y_true - y_pred
    rmse_per = np.sqrt(np.mean(diff ** 2, axis=0))
    mae_per = np.mean(np.abs(diff), axis=0)
    span = y_true.max(axis=0) - y_true.min(axis=0)
    span = np.where(span < 1e-12, 1.0, span)
    nrmse_per = rmse_per / span
    pred_fft = np.fft.rfft(y_pred, axis=0)
    true_fft = np.fft.rfft(y_true, axis=0)
    freq_err = np.mean(np.abs(pred_fft.real - true_fft.real)
                       + np.abs(pred_fft.imag - true_fft.imag), axis=0)
    n = y_true.shape[0]
    freqs = np.fft.rfftfreq(n, d=1 / FS)
    fft_true = np.abs(np.fft.rfft(y_true, axis=0))
    fft_pred = np.abs(np.fft.rfft(y_pred, axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.clip(fft_pred / np.clip(fft_true, 1e-12, None), 1e-2, 1e2)
        spec_err_db = 20 * np.log10(ratio)
    mask = (freqs >= 1) & (freqs <= 100)
    avg_abs_db = np.nanmean(np.abs(spec_err_db[mask]), axis=0)
    r2 = r2_score(y_true, y_pred)
    return r2, rmse_per, mae_per, nrmse_per, freq_err, avg_abs_db


def mstd(vals):
    v = np.array(vals, dtype=float)
    return [float(v.mean()), float(v.std(ddof=1) if len(v) > 1 else 0.0)]


def summarize(rows):
    keys = ["test_r2", "test_rmse_avg", "test_mae_avg",
            "test_nrmse_avg", "test_freq_err_avg", "test_avg_abs_db_avg"]
    s = {"n_seeds": len(rows)}
    for k in keys:
        s[k + "_mean_std"] = mstd([r[k] for r in rows])
    return s


def print_table(ds, per_cfg):
    print(f"\n===== {ds['key']}: {ds['desc']} =====")
    print(f"{'config':<32}{'R2':>18}{'RMSE':>18}{'MAE':>18}{'NRMSE':>18}{'FreqErr':>18}{'AvgAbs(dB)':>18}")
    for c in CONFIGS:
        s = per_cfg.get(c["tag"], {}).get("summary")
        if not s:
            continue
        cells = []
        for k, fmt in [("test_r2", "{:.4f}"), ("test_rmse_avg", "{:.5f}"),
                       ("test_mae_avg", "{:.5f}"), ("test_nrmse_avg", "{:.5f}"),
                       ("test_freq_err_avg", "{:.5f}"), ("test_avg_abs_db_avg", "{:.4f}")]:
            v = s[k + "_mean_std"]
            cells.append((fmt.format(v[0]) + "+/-" + fmt.format(v[1])).rjust(18))
        print(f"{c['name']:<32}" + "".join(cells))


def main():
    seeds = [9] if SMOKE else SEEDS
    cfgs = [c for c in CONFIGS if c["tag"] in ("mse_fb2", "spectral_fb2")] if SMOKE else CONFIGS

    print(f"===== eval on additional test sets =====")
    print(f"seeds={seeds}  configs={[c['tag'] for c in cfgs]}")
    data = load_testsets()

    all_results = {}
    for ds in TESTSETS:
        key = ds["key"]
        test_input, test_output = data[key]
        per_cfg = {}
        for c in cfgs:
            rows = []
            for seed in seeds:
                mp = os.path.join(MODEL_DIR, c["ckpt"].format(seed=seed))
                if not os.path.exists(mp):
                    print(f"  [warn] missing: {mp}")
                    continue
                t0 = time.time()
                pred, true = predict_seq(mp, c["forget_bias"], test_input, test_output)
                r2, rmse, mae, nrmse, freq, avg_abs = calc_metrics(true, pred)
                rows.append({
                    "seed": seed,
                    "test_r2": float(r2),
                    "test_rmse_avg": float(rmse.mean()),
                    "test_mae_avg": float(mae.mean()),
                    "test_nrmse_avg": float(nrmse.mean()),
                    "test_freq_err_avg": float(freq.mean()),
                    "test_avg_abs_db_avg": float(avg_abs.mean()),
                })
                print(f"  [{key}][{c['tag']}][seed {seed}] R2={r2:.4f} "
                      f"RMSE={rmse.mean():.5f} MAE={mae.mean():.5f} "
                      f"NRMSE={nrmse.mean():.5f} AvgAbs={avg_abs.mean():.4f} "
                      f"| {time.time()-t0:.0f}s")
            if rows:
                per_cfg[c["tag"]] = {"name": c["name"], "forget_bias": c["forget_bias"],
                                     "ckpt": c["ckpt"], "seeds": rows, "summary": summarize(rows)}
        all_results[key] = per_cfg
        print_table(ds, per_cfg)

    os.makedirs("results", exist_ok=True)
    out = {
        "config": {"seeds": seeds, "hidden": HIDDEN, "num_layers": NUM_LAYERS,
                   "train_len": TRAIN_LEN,
                   "datasets": {d["key"]: d["file"] for d in TESTSETS}},
        "results": all_results,
    }
    out_path = os.path.join("results", "eval_new_tests_nolinear.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
