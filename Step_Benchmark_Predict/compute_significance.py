"""
Welch's t-test of the Enhanced LSTM against every stochastic baseline on the staircase benchmark, five seeds each.
Benjamini-Hochberg FDR correction across the ten learned baselines plus NARX within each metric.
State-space models are excluded because they are trained once and have no seed spread.
NARX comes from ../MatlabCode/results_matlab/narx_STEP_metrics.csv and is skipped if absent.
The Table 4 ablation runs in the same pass and is written under the "ablation" key.

Outputs: results/significance_results.json (welch_p, cohens_d, bh_q and the q<0.05 flag per metric and baseline; the ablation block holds the same fields)
"""

import csv
import json
import math
import os
import numpy as np
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

RESULTS = os.path.join("results")
MAT_RESULTS = os.path.join("..", "MatlabCode", "results_matlab")

METRICS = [
    ("R2", "test_r2", "higher"),
    ("RMSE", "test_rmse_avg", "lower"),
    ("MAE", "test_mae_avg", "lower"),
    ("NRMSE", "test_nrmse_avg", "lower"),
    ("AvgAbs", "test_avg_abs_db_avg", "lower"),
]

PYTHON_BASELINES = [
    ("RNN", "baseline_multi_results_nolinear_RNN.json", "RNN"),
    ("GRU", "baseline_multi_results_nolinear_GRU.json", "GRU"),
    ("Baseline LSTM", "baseline_multi_results_nolinear_LSTM.json", "LSTM"),
    ("TCN", "sota_TCN_nolinear.json", "TCN"),
    ("Transformer", "sota_Transformer_nolinear.json", "Transformer"),
    ("PatchTST", "sota_PatchTST_nolinear.json", "PatchTST"),
    ("Mamba", "sota_Mamba_nolinear.json", "Mamba"),
    ("LRU", "sota_LRU_nolinear.json", "LRU"),
    ("SUBNET", "sota_SUBNET_nolinear.json", "SUBNET"),
    ("dynoNet", "sota_dynoNet_nolinear.json", "dynoNet"),
]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def per_seed_by_key(results_node, key):
    """Extract per-seed values for a metric from one results.{model} entry."""
    if isinstance(results_node, dict):
        return [float(rec[key]) for rec in results_node.values() if key in rec]
    if isinstance(results_node, list):
        return [float(rec[key]) for rec in results_node if key in rec]
    return []


def load_enhanced():
    """Enhanced LSTM per-seed metrics from the alpha sweep file."""
    data = load_json(os.path.join(RESULTS, "alpha_seeds_results_nolinear.json"))
    rows = [r for r in data["results"]
            if abs(r.get("alpha", 0.0) - 0.85) < 1e-9
            and abs(r.get("forget_bias", 0.0) - 2.0) < 1e-9]
    return {mkey: [float(r[mkey]) for r in rows] for _, mkey, _ in METRICS}


def load_python_baseline(fname, model_key, mkey):
    data = load_json(os.path.join(RESULTS, fname))
    node = data["results"].get(model_key, {})
    return per_seed_by_key(node, mkey)


def load_narx_step(mkey):
    """Read NARX per-seed metrics from the MATLAB CSV, if present."""
    path = os.path.join(MAT_RESULTS, "narx_STEP_metrics.csv")
    if not os.path.exists(path):
        return None
    col = {"R2": "R2", "RMSE": "RMSE", "MAE": "MAE",
           "NRMSE": "NRMSE", "AvgAbs": "AvgAbs"}[mkey]
    with open(path, encoding="utf-8") as f:
        return [float(row[col]) for row in csv.DictReader(f)]


def welch(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    n1, n2 = len(a), len(b)
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    sp = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else float("nan")
    return float(p), float(d)


def bh_fdr(pvals):
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    qs = np.zeros(m)
    for i in range(m - 1, -1, -1):
        qv = ranked[i] * m / (i + 1)
        qs[i] = qv if i == m - 1 else min(qv, qs[i + 1])
    out = np.zeros(m)
    out[order] = qs
    return out.tolist()


ABL_CONFIGS = [
    ("(i) mse_fb0", "mse_fb0"),
    ("(ii) mse_fb2", "mse_fb2"),
    ("(iii) spectral_fb0", "spectral_fb0"),
]
ABL_MAIN = "spectral_fb2"


def ablation_significance():
    """Table 4 ablation: config (iv) against (i)-(iii), five seeds per run."""
    path = os.path.join(RESULTS, "ablation_lstm_results_nolinear.json")
    if not os.path.exists(path):
        print("  [warn] ablation results not found, ablation test skipped")
        return None
    data = load_json(path)
    out = {"main": ABL_MAIN, "metrics": {}, "level": 0.05, "correction": "direct 0.05, BH q reported"}
    print("Significance: ablation, config (iv) vs (i)-(iii), n=5 seeds\n")

    for mname, mkey, direction in METRICS:
        a = per_seed_by_key(data["results"].get(ABL_MAIN, {}), mkey)
        if len(a) < 2:
            print(f"  [warn] config (iv): no per-seed data for {mname}, skipped")
            continue
        rows = []
        for label, tag in ABL_CONFIGS:
            b = per_seed_by_key(data["results"].get(tag, {}), mkey)
            if len(b) < 2:
                print(f"  [warn] {label}: no per-seed data for {mname}, skipped")
                continue
            p, d = welch(a, b)
            rows.append((label, p, d, float(np.mean(b))))

        qs = bh_fdr([r[1] for r in rows])
        out["metrics"][mname] = {"main_mean": float(np.mean(a)), "comparisons": {}}
        print(f"-- {mname} (config (iv) mean={np.mean(a):.4f}) --")
        for (label, p, d, bmean), q in zip(rows, qs):
            sig = p < 0.05
            out["metrics"][mname]["comparisons"][label] = {
                "baseline_mean": bmean,
                "welch_p": p,
                "cohens_d": d,
                "bh_q": q,
                "significant_p05": bool(sig),
            }
            print(f"  (iv) vs {label:18s} mean={bmean:.4f}  p={p:.4g}  d={d:+.2f}  q={q:.4g} {'*' if sig else ''}")
        allsig = all(r[1] < 0.05 for r in rows)
        print(f"  >>> {mname}: {'SIGNIFICANT vs every configuration (p<0.05)' if allsig else 'NOT significant vs every configuration'}")
        print()

    return out


def main():
    enhanced = load_enhanced()
    out = {}
    print("Significance: Enhanced LSTM (bf=2, alpha=0.85) vs baselines, n=5 seeds\n")

    for mname, mkey, direction in METRICS:
        a = enhanced[mkey]
        rows = []
        for label, fname, model_key in PYTHON_BASELINES:
            b = load_python_baseline(fname, model_key, mkey)
            if len(b) < 2:
                print(f"  [warn] {label}: no per-seed data for {mname}, skipped")
                continue
            p, d = welch(a, b)
            rows.append((label, p, d, float(np.mean(b))))
        narx = load_narx_step(mname)
        if narx is not None and len(narx) >= 2:
            p, d = welch(a, narx)
            rows.append(("NARX", p, d, float(np.mean(narx))))
        elif narx is None:
            print(f"  [warn] NARX STEP csv not found, skipped for {mname}")

        qs = bh_fdr([r[1] for r in rows])
        out[mname] = {
            "enhanced_mean": float(np.mean(a)),
            "baselines": {},
        }
        print(f"-- {mname} (Enhanced mean={np.mean(a):.4f}) --")
        for (label, p, d, bmean), q in zip(rows, qs):
            sig = q < 0.05
            out[mname]["baselines"][label] = {
                "baseline_mean": bmean,
                "welch_p": p,
                "cohens_d": d,
                "bh_q": q,
                "significant_q05": bool(sig),
            }
            print(f"  {label:14s} mean={bmean:.4f}  p={p:.4g}  d={d:+.2f}  q={q:.4g} {'*' if sig else ''}")
        allsig = all(q < 0.05 for q in qs)
        print(f"  >>> {mname}: {'ALL SIGNIFICANT (q<0.05 vs every baseline)' if allsig else 'NOT all baselines significant'}")
        print()

    abl = ablation_significance()
    if abl:
        out["ablation"] = abl

    path = os.path.join(RESULTS, "significance_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
