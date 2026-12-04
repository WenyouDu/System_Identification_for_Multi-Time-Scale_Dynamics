# System Identification for Multi-Time-Scale Dynamics

Code accompanying the manuscript *"System Identification for Multi-Time-Scale Dynamics"* (submission ID ISATRANS-D-26-02897).

This repository implements an **Enhanced LSTM** for nonlinear system identification in the **simulation-error (free-run)** setting, targeting dynamic systems that exhibit both long-term (slow-transient) and short-term (transient) characteristics. It covers:

1. **STEP experiment** — a staircase-response simulation with saturation and dead-zone nonlinearities (6 inputs, 3 outputs, 8000-step sequences).
2. **Public benchmarks** — Cascaded Tanks (CT), Wiener–Hammerstein (WH), Silverbox (SB), and Coupled Electric Drives (CED) from the [nonlinear benchmark collection](https://www.nonlinearbenchmark.org/).

## Directory layout

```
.
├── hyperparameters.json              # Central network configuration registry
├── requirements.txt
├── Reproduce_Results.ipynb           # Runs every figure and table in paper order
├── Step_Benchmark_Predict/           # STEP staircase-response experiment
│   ├── run_baseline_multi_nolinear.py    # RNN / GRU / Baseline LSTM on STEP (5 seeds)
│   ├── run_sota_nolinear.py              # TCN/Transformer/PatchTST/Mamba/LRU/SUBNET/dynoNet on STEP
│   ├── run_ablation_lstm_nolinear.py     # Ablation study (4 configurations)
│   ├── eval_new_tests_nolinear.py        # Long-dwell / fast-switching test sets
│   ├── scan_forget_bias_nolinear.py      # Sensitivity of forget-gate bias b_f
│   ├── scan_alpha_seeds_nolinear.py      # Sensitivity of coupling coefficient alpha
│   ├── calc_val_r2_sensitivity.py        # Val/test R² and RMSE of the sensitivity checkpoints
│   ├── compute_significance.py           # Welch t-test + BH-FDR, baselines and ablation configs
│   ├── noise_robustness_nolinear.py      # Noise robustness test (SNR sweep)
│   ├── train.py                          # Enhanced LSTM trainer (SpectralLoss, free-run)
│   ├── Enhanced_LSTM.py                  # Enhanced LSTM model definition
│   ├── BaselineRNN.py / BaselineGRU.py / BaselineLSTM.py
│   ├── OfficialTCN.py                    # TCN model definition
│   ├── Plot_dataset_overview.py          # Fig. 2
│   ├── Plot_baseline_comparison.py       # Fig. 3
│   ├── Plot_mean_band.py                 # Figs. 4, 7, 9, 10
│   ├── Plot_memory_decay.py              # Fig. 6
│   ├── Plot_forget_gate_margin.py        # Fig. 8
│   ├── Plot_forget_bias_trajectory.py    # Fig. 11
│   ├── Record_forget_bias_trajectory.py  # Re-records the trajectory behind Fig. 11
│   ├── Extract_forget_gate_stats.py      # Trained bias and gate activation (Table 6)
│   ├── results/                          # JSON results, checkpoints and figures
│   └── Step_Dataset/                     # STEP data files
│       ├── Step_Train_Data_Nolinear.xls      # training (8000 steps)
│       ├── Step_Test_Data_Nolinear.xls       # test (first 8000 steps used)
│       ├── Step_Test1_Data_Nolinear.xls      # long-dwell test variant (6 x 1300)
│       ├── Step_Test2_Data_Nolinear.xls      # fast-switching test variant (16 x 500)
│       └── Step_Validata_Data_Nolinear.xls   # validation (8000 steps)
├── Nonlinea_Benchmark_Predict/       # Public benchmark experiments (CT / WH / SB / CED)
│   ├── run_benchmark_multi.py        # Enhanced LSTM (alpha=0.95) on benchmarks
│   ├── run_benchmark_sota.py         # TCN / Transformer / PatchTST on benchmarks
│   ├── eval_skip_init.py             # Skip-init re-evaluation (50 steps, 10 for CED)
│   ├── compute_significance.py      # Welch t-test + BH-FDR across baselines
│   ├── Option.py                     # Dataset loading, split, and per-dataset model hyperparameters
│   ├── train.py                      # Benchmark trainer
│   ├── Enhanced_LSTM.py              # Enhanced LSTM model definition
│   ├── BaselineRNN.py / BaselineGRU.py / BaselineLSTM.py
│   ├── OfficialTCN.py                # TCN model definition
│   ├── input_scaler.pkl              # Input scaler of the benchmark runs
│   ├── output_scaler.pkl             # Output scaler of the benchmark runs
│   ├── weights/                      # Recurrent-model checkpoints (run_benchmark_multi.py)
│   ├── results/                      # Benchmark JSON results and SOTA checkpoints
│   └── Nonlinear_Benchmark_Dataset/  # CT / WH / SB / CED CSV files (offline copies)
├── MatlabCode/                        # MATLAB baselines (SS + NARX)
│   ├── Data/                          # Preprocessed .mat data (STEP / CT / SB / WH / CED)
│   ├── SS/                            # State-space (n4sid) training & free-run test scripts
│   ├── NARX/                          # NARX (narxnet) training, grid search & free-run test scripts
│   └── results_matlab/                # CSV metrics of the SS and NARX runs
├── deepSI/                            # SUBNET
├── sysid-pytorch-lru/                 # LRU (cloned separately, see Installation)
└── Time-Series-Library/               # TCN / Transformer / PatchTST / Mamba blocks
```

`deepSI/` and `Time-Series-Library/` are copies of external projects. `sysid-pytorch-lru/` is not distributed with this repository (see Installation).

## Installation

```bash
pip install -r requirements.txt
```

Requires PyTorch (>= 2.0) with CUDA for GPU training. The Mamba entry of `run_sota_nolinear.py` additionally needs `mamba_ssm` and a CUDA build. The other models run without it.

The LRU baseline is not included in this repository. Clone it into the repository root to run the LRU entry of `run_sota_nolinear.py`.

```bash
git clone https://github.com/forgi86/sysid-pytorch-lru
```

## Data

- **STEP data** are provided as Excel files (`.xls`) in `Step_Benchmark_Predict/Step_Dataset/`. Each record contains 6 input channels and 3 output channels. All inputs/outputs are min-max normalized to `[0, 1]` using **training-set statistics only**. All reported metrics are computed in the normalized domain.
- **Benchmark data** (CT / SB / WH / CED) are loaded via `Option.py` from the `nonlinear_benchmarks` package, which downloads them on first use. The CSV files under `Nonlinea_Benchmark_Predict/Nonlinear_Benchmark_Dataset/` are offline copies for reference. The scripts read the package version.
- **MATLAB baseline data** (preprocessed `.mat` files for STEP / CT / SB / WH / CED) are provided under `MatlabCode/Data/`. Each MATLAB script resolves its inputs relative to its own directory.

## Experiments and paper tables

| Script | Description | Paper location |
|---|---|---|
| `Step_Benchmark_Predict/run_baseline_multi_nolinear.py` | RNN / GRU / Baseline LSTM, hidden=256, layers=2, dropout 0.2, 5 seeds | Table: STEP model comparison (RNN/GRU/Baseline LSTM rows) |
| `Step_Benchmark_Predict/run_sota_nolinear.py` | TCN / Transformer / PatchTST / Mamba / LRU / SUBNET / dynoNet, 5 seeds | Table: STEP model comparison (SOTA rows) |
| `Step_Benchmark_Predict/run_ablation_lstm_nolinear.py` | Configs (i)–(iv): MSE vs. Spectral loss × b_f = 0/2, hidden=256, layers=2 | Table: ablation study (four configurations) |
| `Step_Benchmark_Predict/eval_new_tests_nolinear.py` | Same trained weights on long-dwell (6×1300) and fast-switching (16×500) test sets | Table: realization robustness |
| `Step_Benchmark_Predict/scan_forget_bias_nolinear.py` | b_f sweep | Table: forget-gate bias sensitivity |
| `Step_Benchmark_Predict/scan_alpha_seeds_nolinear.py` | alpha sweep | Table: coupling coefficient sensitivity |
| `Step_Benchmark_Predict/calc_val_r2_sensitivity.py` | Validation- and test-set R² and RMSE of the checkpoints behind the b_f and alpha sweeps | Tables: forget-gate bias and coupling coefficient sensitivity (R² and RMSE columns) |
| `Step_Benchmark_Predict/compute_significance.py` | Welch t-test + Benjamini–Hochberg FDR (q=0.05), Enhanced vs every baseline, and config (iv) vs (i)-(iii) in the ablation, 5 seeds | Significance notes under the STEP comparison and ablation tables |
| `Step_Benchmark_Predict/noise_robustness_nolinear.py` | Additive Gaussian white noise on input+output, SNR ∈ {5,10,20,30,40} dB, 5 seeds (4 at 5 dB), retrained from scratch | Table: noise robustness |
| `Nonlinea_Benchmark_Predict/run_benchmark_multi.py` | Enhanced LSTM (alpha=0.95) on CT / WH / SB / CED, 5 seeds | Table: benchmark RMSE comparison |
| `Nonlinea_Benchmark_Predict/run_benchmark_sota.py` | TCN / Transformer / PatchTST on CT / WH / SB / CED | Table: benchmark SOTA rows |
| `Nonlinea_Benchmark_Predict/eval_skip_init.py` | Re-evaluate trained models skipping the first 50 steps (CT/SB/WH) or 10 steps (CED). Run it after `run_benchmark_multi.py` and `run_benchmark_sota.py` have written the checkpoints, which go to `weights/` for the recurrent models and `results/saved_models/<dataset>_<model>/` for the SOTA models. The final benchmark numbers in the paper come from these `benchmark_skipinit_*.json` files. `benchmark_sota_*.json` are the raw runs before the initialization window is dropped. | Benchmark results (skip-init protocol) |
| `Nonlinea_Benchmark_Predict/compute_significance.py` | Welch t-test + BH-FDR, Enhanced vs RNN/GRU/LSTM/TCN/Transformer/PatchTST/NARX, three metrics | Significance note under benchmark table |
| `MatlabCode/SS/{STEP,CT,SB,WH,CED}_SS_Train.m` | `n4sid` continuous SS models, order sweep (STEP 1-15, CT/SB/WH/CED 1-10) | Table: SS rows (all datasets) |
| `MatlabCode/SS/{STEP,CT,SB,WH,CED}_SS_Test.m` | Free-run simulation test (`c2d` + model initial state), normalized-domain metrics | Table: SS rows (all datasets) |
| `MatlabCode/NARX/STEP_NARX_Train.m` / `STEP_NARX_Grid_Search.m` | `narxnet(1:10,1:10,10)` + delay×hidden grid search, 5 seeds | Table: STEP NARX row |
| `MatlabCode/NARX/STEP_NARX_Grid_Test.m` | Free-run test of the grid-search models | Table: STEP NARX row |
| `MatlabCode/NARX/{CT,SB,WH,CED}_NARX_Train.m` | `narxnet` per dataset (CT/WH/CED: delays 1:10, SB: delays 1:2), 5 seeds | Table: benchmark NARX rows |
| `MatlabCode/NARX/*_NARX_Test.m` | Closed-loop (free-run) test, 5 seeds | Table: NARX rows (all datasets) |
| `Step_Benchmark_Predict/Extract_forget_gate_stats.py` | Trained bias and mean gate activation of the stored checkpoints | Table: trained forget-gate bias and activation |
| `hyperparameters.json` | Record of the configuration behind every reported number, not read at run time | Table: hyperparameters |

`eval_new_tests_nolinear.py` reuses stored checkpoints. Configurations (i)-(iii) read the weights written by `run_ablation_lstm_nolinear.py`, and configuration (iv) reads `alpha_0.85_seed_<seed>_bf2_nolinear.pt` written by `scan_alpha_seeds_nolinear.py`. Run both scripts first.

## Figures

Every figure is regenerated by its plotting script, with no retraining. Each script resolves its own directory and writes to `results/figures/`.

| Figure | Script | Input | Output |
|---|---|---|---|
| Fig. 2 | `Plot_dataset_overview.py` | `Step_Dataset/*.xls` | `combined_input_features_nolinear.png`, `combined_output_features_nolinear.png` |
| Fig. 3 | `Plot_baseline_comparison.py` | `results/multi_curve_data/*.npy` | `Channel_1_Test_Comparison.png` |
| Figs. 4, 7, 9, 10 | `Plot_mean_band.py` | `results/saved_models/` | `mean_band/test_mean_band_<tag>_{time,freq}.png` and `.pdf` |
| Fig. 6 | `Plot_memory_decay.py` | none | `Memory_Decay_Comparison.png` |
| Fig. 8 | `Plot_forget_gate_margin.py` | none | `Forget_Gate_Bias_Margin.png` |
| Fig. 11 | `Plot_forget_bias_trajectory.py` | `results/forget_bias_trajectory_nolinear.json` | `Forget_Bias_Trajectory.png` |

`Reproduce_Results.ipynb` runs this table in paper order, one cell per figure or table, and displays each output below its cell. Set `PROJECT_DIR_OVERRIDE` in the setup cell only if the kernel starts outside this repository.

## Configuration

Training hyperparameters for the benchmarks are set in `Option.py` (`MODEL_PARAMETERS`) for the recurrent baselines and the Enhanced LSTM, and in the `MODEL_CFG` dictionaries at the top of `run_benchmark_sota.py` and `eval_skip_init.py` for the SOTA models. Run-time switches (`DATASETS`, `MODELS`, `SEEDS`, `ALPHA`) sit at the top of each script, so set them to the full lists to reproduce the complete tables.

Key settings of the proposed method on the STEP dataset: two LSTM layers with 256 hidden units, dropout 0.2, Adam (lr 0.005, weight decay 1e-5), 800 epochs with early stopping, forget-gate bias initialization `b_f = 2.0`, and a joint time-frequency loss with coupling coefficient `alpha = 0.85`. The public benchmarks use per-dataset configurations, with the forget-gate bias at 0.2 and `alpha` at 0.95.

## MATLAB baselines

The state-space (SS) and NARX baselines are implemented in MATLAB:

- **SS** (requires System Identification Toolbox): continuous-time models estimated with `n4sid` (`n4sidOptions`, `Focus='simulation'`, `Form='free'`, `Ts=0`), sweeping the model order (STEP 1-15, CT/SB/WH/CED 1-10). The order is selected by the validation error for STEP (`STEP_SS_Val.m`). Testing discretizes each model with `c2d` to the dataset sampling interval (zero-order hold) and simulates it in free-run mode from the model initial state, following the System Identification app convention. Metrics are computed in the normalized domain with the same definitions as the Python pipeline.
- **NARX** (requires Deep Learning Toolbox): networks trained in open loop with `narxnet` + `trainlm` (Levenberg-Marquardt, 70/15/15 data division). `rng(seed)` fixes both weight initialization and data division so the five seeds `[9, 66, 108, 88, 52]` reproduce the reported results. STEP uses input/feedback delays 1:10 and 10 hidden units (`STEP_NARX_Grid_Search.m` additionally sweeps delay ∈ {5, 10, 20} and hidden ∈ {10, 20, 30}). CT, WH, and CED use delays 1:10, and SB uses delays 1:2 (all with 10 hidden units). Testing closes the loop (free-run simulation).

## Protocol notes

- **Free-run (simulation-error) training**: no teacher forcing. Each training sequence is unrolled over the full horizon and the error is back-propagated through the entire sequence.
- **Skip-initialization**: following the state-initialization protocol of the `nonlinear_benchmarks` library, the first 50 samples of each CT/SB/WH test sequence and the first 10 samples of each CED test sequence are discarded before computing metrics. The STEP experiment does **not** skip initial steps.
