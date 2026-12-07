"""Random forest grid search, runs locally on your laptop.

Sweeps n_estimators (10..500 step 10) x max_depth with repeated stratified
cross-validation and saves accuracy / F1 per combination to a CSV.

Setup:    pip install pandas scikit-learn
Run:      python rf_grid_local.py
Options:  python rf_grid_local.py --data my.csv --out results.csv --n_max 300 --n_step 10
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

CAT_FEATURES = ["design_name", "platform"]
NUM_FEATURES = ["core_utilization", "core_aspect_ratio", "core_margin", "place_density"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="aws_real_runs_comprehensive.csv")
    p.add_argument("--out", default="rf_grid_results.csv")
    p.add_argument("--target", default="timing_closure")
    p.add_argument("--n_min", type=int, default=10)
    p.add_argument("--n_max", type=int, default=500)
    p.add_argument("--n_step", type=int, default=10)
    p.add_argument("--max_depths", default="none,5,10")
    p.add_argument("--cv_folds", type=int, default=5)
    p.add_argument("--cv_repeats", type=int, default=3)
    p.add_argument("--include_failed", action="store_true",
                   help="also use runs with status != success (off by default)")
    p.add_argument("--n_jobs", type=int, default=-1, help="CPU cores to use (-1 = all)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.data)
    print(f"Loaded {args.data}: {df.shape}", flush=True)

    # Failed flow runs always have closure=False because the flow crashed, not because
    # timing was missed, so only completed runs are used unless --include_failed is set.
    if not args.include_failed:
        df = df[df["status"] == "success"].copy()
        print(f"Kept status == success: {df.shape}", flush=True)

    X = df[CAT_FEATURES + NUM_FEATURES]
    y = df[args.target].astype(int).values
    baseline = max(y.mean(), 1 - y.mean())
    print(f"Target '{args.target}': {y.sum()} positive / {len(y)} rows "
          f"(majority-class baseline accuracy {baseline:.4f})", flush=True)

    n_list = list(range(args.n_min, args.n_max + 1, args.n_step))
    depths = [None if d.strip().lower() == "none" else int(d) for d in args.max_depths.split(",")]
    n_fits = args.cv_folds * args.cv_repeats
    print(f"Grid: {len(n_list)} n_estimators x {len(depths)} max_depth = "
          f"{len(n_list) * len(depths)} combinations, {n_fits} CV fits each\n", flush=True)

    t0, rows = time.time(), []
    for depth in depths:
        depth_name = "none" if depth is None else depth
        accs = {n: [] for n in n_list}
        f1s = {n: [] for n in n_list}
        done = 0
        for rep in range(args.cv_repeats):
            skf = StratifiedKFold(args.cv_folds, shuffle=True, random_state=args.seed + rep)
            for tr, te in skf.split(X, y):
                pre = ColumnTransformer(
                    [("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)],
                    remainder="passthrough")
                Xtr, Xte = pre.fit_transform(X.iloc[tr]), pre.transform(X.iloc[te])
                # warm_start adds trees to the same forest, so one fit per fold covers
                # every n_estimators value (identical to refitting from scratch)
                rf = RandomForestClassifier(n_estimators=n_list[0], max_depth=depth,
                                            warm_start=True, random_state=args.seed,
                                            n_jobs=args.n_jobs)
                for n in n_list:
                    rf.set_params(n_estimators=n)
                    rf.fit(Xtr, y[tr])
                    pred = rf.predict(Xte)
                    accs[n].append(accuracy_score(y[te], pred))
                    f1s[n].append(f1_score(y[te], pred, zero_division=0))
                done += 1
                print(f"[max_depth={depth_name}] fold {done}/{n_fits} "
                      f"| elapsed {time.time() - t0:.0f}s", flush=True)
        for n in n_list:
            rows.append({
                "n_estimators": n, "max_depth": depth_name,
                "accuracy_mean": round(float(np.mean(accs[n])), 4),
                "accuracy_std": round(float(np.std(accs[n])), 4),
                "f1_mean": round(float(np.mean(f1s[n])), 4),
                "f1_std": round(float(np.std(f1s[n])), 4),
                "baseline_accuracy": round(float(baseline), 4),
                "n_rows": len(y),
                "cv": f"{args.cv_repeats}x{args.cv_folds}-fold",
            })
            print(f"RESULT max_depth={depth_name} n_estimators={n} "
                  f"acc={rows[-1]['accuracy_mean']:.4f} f1={rows[-1]['f1_mean']:.4f}", flush=True)

    results = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    results.to_csv(args.out, index=False)
    print(f"\nTop 10 by F1:\n{results.head(10).to_string(index=False)}")
    print(f"\nSaved {len(results)} rows to {args.out} (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
