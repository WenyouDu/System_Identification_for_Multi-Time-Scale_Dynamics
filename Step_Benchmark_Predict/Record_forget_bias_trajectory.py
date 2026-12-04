"""
Forget-gate bias trajectory recorded every epoch on the step dataset, two initial biases (0 and 2) with five seeds each.
This JSON feeds Fig. 11.

Output: results/forget_bias_trajectory_nolinear.json
"""

import os
import sys
import json
import random
import numpy as np
import pandas as pd
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

from train import prepare_data, SpectralLoss
from Enhanced_LSTM import LSTMmodel

DATA_DIR = os.path.join(BASE_DIR, "Step_Dataset")
SEEDS = [9, 66, 108, 88, 52]
INIT_BIASES = [0.0, 2.0]
ALPHA = 0.85
HIDDEN = 256
NUM_LAYERS = 2
LR = 0.005
DROPOUT = 0.2
EPOCHS = 800
PATIENCE = 300
TRAIN_LEN = 8000
WEIGHT_DECAY = 1e-5
MAX_NORM = 3
BIAS_KEYS = ["bias_ih_l0", "bias_hh_l0", "bias_ih_l1", "bias_hh_l1"]


def load_data():
    train_data = pd.read_excel(os.path.join(DATA_DIR, "Step_Train_Data_Nolinear.xls")).values
    validata_data = pd.read_excel(os.path.join(DATA_DIR, "Step_Validata_Data_Nolinear.xls")).values
    return {
        "train_input": train_data[:TRAIN_LEN, 1:7],
        "train_output": train_data[:TRAIN_LEN, 7:10],
        "validata_input": validata_data[:TRAIN_LEN, 1:7],
        "validata_output": validata_data[:TRAIN_LEN, 7:10],
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def snapshot_bias(model):
    sd = model.state_dict()
    out = {}
    for k in range(NUM_LAYERS):
        out[f"bias_ih_l{k}"] = sd[f"lstm.bias_ih_l{k}"][HIDDEN:2 * HIDDEN].mean().item()
        out[f"bias_hh_l{k}"] = sd[f"lstm.bias_hh_l{k}"][HIDDEN:2 * HIDDEN].mean().item()
    return out


def empty_record():
    rec = {"epoch": [], "train_loss": [], "val_loss": [], "lr": []}
    for key in BIAS_KEYS:
        rec[key] = []
    return rec


def append_snapshot(rec, epoch, model, train_loss, val_loss, lr):
    rec["epoch"].append(epoch)
    rec["train_loss"].append(train_loss)
    rec["val_loss"].append(val_loss)
    rec["lr"].append(lr)
    bias = snapshot_bias(model)
    for key in BIAS_KEYS:
        rec[key].append(bias[key])


def run_one(init_bf, seed, data, max_epochs):
    set_seed(seed)
    inputs_tensor, outputs_tensor, input_scaler, output_scaler = prepare_data(data["train_input"], data["train_output"])
    val_inputs, val_outputs, _, _ = prepare_data(
        data["validata_input"], data["validata_output"],
        input_scaler=input_scaler, output_scaler=output_scaler)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs_tensor = inputs_tensor.to(device)
    outputs_tensor = outputs_tensor.to(device)
    val_inputs = val_inputs.to(device)
    val_outputs = val_outputs.to(device)

    model = LSTMmodel(input_size=inputs_tensor.shape[2], hidden_size=HIDDEN,
                      num_layers=NUM_LAYERS, output_size=outputs_tensor.shape[2],
                      dropout=DROPOUT, forget_bias=init_bf).to(device)
    criterion = SpectralLoss(alpha=ALPHA)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=50, min_lr=1e-6)

    rec = empty_record()
    append_snapshot(rec, 0, model, None, None, optimizer.param_groups[0]["lr"])

    best_loss = float("inf")
    best_epoch = 0
    no_improvement = 0
    stop_epoch = max_epochs

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(inputs_tensor), outputs_tensor)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)
        optimizer.step()
        train_loss = loss.item()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(val_inputs), val_outputs).item()
        scheduler.step(val_loss)
        append_snapshot(rec, epoch + 1, model, train_loss, val_loss,
                        optimizer.param_groups[0]["lr"])
        if (epoch + 1) % 100 == 0:
            cur = snapshot_bias(model)
            print(f"  epoch {epoch + 1}/{max_epochs} train={train_loss:.6f} "
                  f"val={val_loss:.6f} ih0={cur['bias_ih_l0']:.4f} "
                  f"hh0={cur['bias_hh_l0']:.4f} ih1={cur['bias_ih_l1']:.4f} "
                  f"hh1={cur['bias_hh_l1']:.4f}")

        if epoch == 0:
            best_loss = val_loss
            best_epoch = 1
        elif val_loss < best_loss * 0.99:
            best_loss = val_loss
            best_epoch = epoch + 1
            no_improvement = 0
        else:
            no_improvement += 1
            if no_improvement >= PATIENCE:
                stop_epoch = epoch + 1
                break

    final = snapshot_bias(model)
    print(f"[init_bf={init_bf} seed={seed}] stop={stop_epoch} best_epoch={best_epoch} "
          f"l0_ih={final['bias_ih_l0']:.4f} l0_hh={final['bias_hh_l0']:.4f} "
          f"l1_ih={final['bias_ih_l1']:.4f} l1_hh={final['bias_hh_l1']:.4f}")
    return rec


def main():
    smoke = "--smoke" in sys.argv
    seeds = [SEEDS[0]] if smoke else SEEDS
    max_epochs = 3 if smoke else EPOCHS

    data = load_data()
    out = {
        "config": {
            "seeds": seeds,
            "init_biases": INIT_BIASES,
            "alpha": ALPHA,
            "hidden_size": HIDDEN,
            "num_layers": NUM_LAYERS,
            "learning_rate": LR,
            "dropout": DROPOUT,
            "epochs": max_epochs,
            "patience": PATIENCE,
            "weight_decay": WEIGHT_DECAY,
            "max_norm": MAX_NORM,
        },
    }
    for init_bf in INIT_BIASES:
        tag = f"bf_{int(init_bf)}"
        out[tag] = {}
        for seed in seeds:
            out[tag][f"seed_{seed}"] = run_one(init_bf, seed, data, max_epochs)

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "forget_bias_trajectory_nolinear.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"saved: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
