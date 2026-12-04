"""
Welch's t-test of the Enhanced LSTM against every stochastic baseline on the public nonlinear benchmarks (CT, WH, SB, CED), five seeds each.
Benjamini-Hochberg FDR correction across all baselines and test sets within each dataset and metric.
State-space models are excluded because they are trained once and have no seed spread.
NARX comes from ../MatlabCode/results_matlab/narx_<dataset>_metrics.csv.

Outputs: results/significance_results.json (welch_p, cohens_d, bh_q and the q<0.05 flag keyed by dataset, metric and baseline@subset)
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

DATASETS = ["CT", "WH", "SB", "CED"]
BASELINES = ["RNN", "GRU", "LSTM", "TCN", "Transformer", "PatchTST"]
METRICS = [
    ("scaled_rmse", "scaledRMSE"),
    ("mae", "MAE"),
    ("nrmse", "NRMSE"),
]

TEST_NAMES = {
    "CT": {0: "test"},
    "WH": {0: "test"},
    "SB": {0: "multisine", 1: "arrow(full)", 2: "arrow(no extrap.)"},
    "CED": {0: "test1", 1: "test2"},
}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def points_per_test(path, metric):
    data = load_json(path)
    out = {}
    for seed_rec in data["per_seed"]:
        for t in seed_rec["per_test"]:
            out.setdefault(t["test_set"], []).append(float(t[metric]))
    return out


def narx_points(ds, metric_col):
    if ds == "CED":
        out = {}
        for idx, suffix in [(0, "test0"), (1, "test1")]:
            p = os.path.join(MAT_RESULTS, f"narx_{ds}_{suffix}_metrics.csv")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    rr = list(csv.DictReader(f))
                out[idx] = [float(r[metric_col]) for r in rr]
        return out if out else None

    path = os.path.join(MAT_RESULTS, f"narx_{ds}_metrics.csv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if ds in ("CT", "WH"):
        return {0: [float(r[metric_col]) for r in rows]}
    if ds == "SB":
        out = {}
        for r in rows:
            idx = int(r["test_idx"])  # 1=arrow(full), 2=arrow(no extrap.), 3=multisine
            ts = {1: 1, 2: 2, 3: 0}[idx]
            out.setdefault(ts, []).append(float(r[metric_col]))
        return out
    return None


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


def main():
    report = {}
    for ds in DATASETS:
        enh_path = os.path.join(RESULTS, f"benchmark_skipinit_{ds}_EnhancedLSTM.json")
        if not os.path.exists(enh_path):
            print(f"[warn] missing {enh_path}, skipping {ds}")
            continue
        report[ds] = {}
        for metric, csv_col in METRICS:
            enh = points_per_test(enh_path, metric)
            test_sets = sorted(enh.keys())
            entries = []
            for base in BASELINES:
                p = os.path.join(RESULTS, f"benchmark_skipinit_{ds}_{base}.json")
                if not os.path.exists(p):
                    continue
                bp = points_per_test(p, metric)
                for ts in test_sets:
                    if ts in bp and len(bp[ts]) >= 2:
                        pv, dv = welch(enh[ts], bp[ts])
                        entries.append((base, ts, pv, dv, float(np.mean(bp[ts]))))
            np_pts = narx_points(ds, csv_col)
            if np_pts:
                for ts in test_sets:
                    if ts in np_pts and len(np_pts[ts]) >= 2:
                        pv, dv = welch(enh[ts], np_pts[ts])
                        entries.append(("NARX", ts, pv, dv, float(np.mean(np_pts[ts]))))
            else:
                note = " (needs test_idx column)" if ds == "SB" else ""
                print(f"  [warn] NARX {ds} csv not found{note}")

            qs = bh_fdr([e[2] for e in entries])
            report[ds][metric] = {}
            print(f"=== {ds} / {metric} ===")
            for (base, ts, pv, dv, bmean), q in zip(entries, qs):
                sig = q < 0.05
                label = TEST_NAMES[ds].get(ts, f"TS{ts}")
                report[ds][metric][f"{base}@{label}"] = {
                    "baseline_mean": bmean,
                    "welch_p": pv,
                    "cohens_d": dv,
                    "bh_q": q,
                    "significant_q05": bool(sig),
                }
                print(f"  {base:12s} {label:18s} mean={bmean:.4f}  p={pv:.3g}  q={q:.3g} {'*' if sig else ''}")
            for ts in test_sets:
                ts_qs = [q for (b, t, *_), q in zip(entries, qs) if t == ts]
                if ts_qs:
                    label = TEST_NAMES[ds].get(ts, f"TS{ts}")
                    allsig = all(q < 0.05 for q in ts_qs)
                    print(f"  >>> {label}: {'ALL SIGNIFICANT' if allsig else 'NOT all significant'} ({len(ts_qs)} baselines)")
            print()

    path = os.path.join(RESULTS, "significance_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
