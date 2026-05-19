#!/usr/bin/env python3
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from common_numpy import ensure_dir, write_csv, write_json


def as_float(value):
    if value in ("", None):
        return None
    return float(value)


def as_int(value):
    return int(float(value))


def read_rows(root):
    rows = []
    for path in sorted(Path(root).glob("*/*.csv")):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                row["_file"] = str(path)
                rows.append(row)
    return rows


def log_slope(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x > 0 and y is not None and y > 0]
    if len(pairs) < 2:
        return None
    lx = np.log([p[0] for p in pairs])
    ly = np.log([p[1] for p in pairs])
    return float(np.polyfit(lx, ly, 1)[0])


def condition_key(row):
    return (
        float(row["class_sep"]),
        float(row["label_noise"]),
        as_int(row["steps"]),
        row["experiment"],
        row["optimizer"],
    )


def final_step_rows(rows):
    out = []
    for row in rows:
        if row["analysis"] != "fixed_step" or row["step"] == "":
            continue
        if as_int(row["step"]) == as_int(row["steps"]):
            out.append(row)
    return out


def add_gap_fields(row, eps=1e-12):
    theta = as_float(row["D_theta"])
    skl = as_float(row["D_skl"])
    if theta is None or skl is None:
        return row
    row = dict(row)
    row["pf_sensitivity"] = skl / (theta + eps)
    row["pf_gap_log10"] = math.log10((theta + eps) / (skl + eps))
    return row


def summarize(final_rows, n_train=3000):
    by_condition = defaultdict(list)
    for row in final_rows:
        by_condition[condition_key(row)].append(add_gap_fields(row))

    condition_rows = []
    for key, rows in sorted(by_condition.items()):
        rows = sorted(rows, key=lambda r: as_int(r["batch_size"]))
        # Exclude the deterministic full-batch endpoint (B == n_train) from slope fits,
        # consistent with the paper. Using a single explicit condition avoids the
        # original double-filter bug (OR + redundant second filter).
        nonfull = [r for r in rows if as_int(r["batch_size"]) < n_train]
        xs = [as_int(r["batch_size"]) for r in nonfull]
        theta = [as_float(r["D_theta"]) for r in nonfull]
        skl = [as_float(r["D_skl"]) for r in nonfull]
        gap = [as_float(r["pf_gap_log10"]) for r in nonfull]

        by_batch = {as_int(r["batch_size"]): r for r in rows}
        b16 = by_batch.get(16)
        b256 = by_batch.get(256)
        bfull = by_batch.get(3000)

        out = {
            "class_sep": key[0],
            "label_noise": key[1],
            "steps": key[2],
            "experiment": key[3],
            "optimizer": key[4],
            "theta_slope": log_slope(xs, theta),
            "skl_slope": log_slope(xs, skl),
            "gap_slope": log_slope(xs, gap) if all(g and g > 0 for g in gap) else "",
            "gap_mean": float(np.mean(gap)) if gap else "",
            "gap_b16": as_float(b16.get("pf_gap_log10")) if b16 else "",
            "gap_b256": as_float(b256.get("pf_gap_log10")) if b256 else "",
            "theta_b16": as_float(b16["D_theta"]) if b16 else "",
            "theta_b256": as_float(b256["D_theta"]) if b256 else "",
            "skl_b16": as_float(b16["D_skl"]) if b16 else "",
            "skl_b256": as_float(b256["D_skl"]) if b256 else "",
            "disagree_b16": as_float(b16["D_disagree"]) if b16 else "",
            "disagree_b256": as_float(b256["D_disagree"]) if b256 else "",
            "acc_b16": as_float(b16["val_acc_mean"]) if b16 else "",
            "acc_full": as_float(bfull["val_acc_mean"]) if bfull else "",
            "interp_barrier_max": max(
                [as_float(r["interp_barrier_max"]) for r in rows if as_float(r["interp_barrier_max"]) is not None],
                default="",
            ),
        }
        if b16 and b256 and as_float(b256["D_theta"]) and as_float(b256["D_skl"]):
            out["theta_reduction_16_to_256"] = as_float(b16["D_theta"]) / as_float(b256["D_theta"])
            out["skl_reduction_16_to_256"] = as_float(b16["D_skl"]) / as_float(b256["D_skl"])
        else:
            out["theta_reduction_16_to_256"] = ""
            out["skl_reduction_16_to_256"] = ""
        condition_rows.append(out)

    by_model = defaultdict(list)
    for row in condition_rows:
        by_model[(row["experiment"], row["optimizer"])].append(row)

    optimizer_rows = []
    for key, rows in sorted(by_model.items()):
        theta_slopes = [r["theta_slope"] for r in rows if r["theta_slope"] not in ("", None)]
        skl_slopes = [r["skl_slope"] for r in rows if r["skl_slope"] not in ("", None)]
        gaps = [r["gap_mean"] for r in rows if r["gap_mean"] not in ("", None)]
        theta_factors = [r["theta_reduction_16_to_256"] for r in rows if r["theta_reduction_16_to_256"] not in ("", None)]
        skl_factors = [r["skl_reduction_16_to_256"] for r in rows if r["skl_reduction_16_to_256"] not in ("", None)]
        optimizer_rows.append({
            "experiment": key[0],
            "optimizer": key[1],
            "conditions": len(rows),
            "theta_slope_mean": float(np.mean(theta_slopes)) if theta_slopes else "",
            "theta_slope_min": float(np.min(theta_slopes)) if theta_slopes else "",
            "theta_slope_max": float(np.max(theta_slopes)) if theta_slopes else "",
            "skl_slope_mean": float(np.mean(skl_slopes)) if skl_slopes else "",
            "skl_slope_min": float(np.min(skl_slopes)) if skl_slopes else "",
            "skl_slope_max": float(np.max(skl_slopes)) if skl_slopes else "",
            "gap_mean": float(np.mean(gaps)) if gaps else "",
            "theta_reduction_median_16_to_256": float(np.median(theta_factors)) if theta_factors else "",
            "skl_reduction_median_16_to_256": float(np.median(skl_factors)) if skl_factors else "",
        })

    top_gap = sorted(
        [r for r in final_rows if as_int(r["batch_size"]) < n_train],
        key=lambda r: add_gap_fields(r).get("pf_gap_log10", -1),
        reverse=True,
    )[:50]
    top_gap = [add_gap_fields(r) for r in top_gap]
    return condition_rows, optimizer_rows, top_gap


def main(args):
    ensure_dir(args.out_dir)
    rows = read_rows(args.results_root)
    final_rows = [add_gap_fields(r) for r in final_step_rows(rows)]
    condition_rows, optimizer_rows, top_gap = summarize(final_rows, n_train=args.n_train)

    write_csv(str(Path(args.out_dir) / "parameter_function_gap_final.csv"), final_rows)
    write_csv(str(Path(args.out_dir) / "condition_summary.csv"), condition_rows)
    write_csv(str(Path(args.out_dir) / "optimizer_summary.csv"), optimizer_rows)
    write_csv(str(Path(args.out_dir) / "top_gap_cases.csv"), top_gap)
    write_json(str(Path(args.out_dir) / "summary.json"), {
        "results_root": args.results_root,
        "n_train": args.n_train,
        "n_rows": len(rows),
        "n_final_rows": len(final_rows),
        "optimizer_summary": optimizer_rows,
        "top_gap_cases": top_gap[:10],
    })
    print(f"Read {len(rows)} rows from {args.results_root}")
    print(f"Wrote analysis tables to {args.out_dir}")
    for row in optimizer_rows:
        print(row)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results_systematic")
    parser.add_argument("--out-dir", default="analysis")
    parser.add_argument("--n-train", type=int, default=3000,
                        help="Training set size; used to identify and exclude the "
                             "full-batch (B=n_train) endpoint from slope fits.")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
