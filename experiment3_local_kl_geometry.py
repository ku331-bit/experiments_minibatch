#!/usr/bin/env python3
import argparse
import os
from itertools import combinations

import numpy as np

from common_numpy import (
    batch_grid,
    ensure_dir,
    make_synthetic_classification,
    parse_float_list,
    symmetric_kl_from_probs,
    write_csv,
    write_json,
)
from experiment2_nonconvex_mlp import (
    flatten_params,
    forward,
    train_mlp,
)


def split_csv(text, cast=str):
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def unflatten_like(vec, template):
    out = {}
    pos = 0
    for key in ["w1", "b1", "w2", "b2"]:
        shape = template[key].shape
        size = int(np.prod(shape))
        out[key] = vec[pos:pos + size].reshape(shape)
        pos += size
    if pos != len(vec):
        raise ValueError("Flat vector has incompatible size")
    return out


def add_flat_direction(params, direction):
    base = flatten_params(params)
    return unflatten_like(base + direction, params)


def run_directional_kl(final_records, x_eval, scales, random_directions, rng):
    rows = []
    for i, j in combinations(range(len(final_records)), 2):
        left = final_records[i]
        right = final_records[j]
        base_params = left["raw"]
        base_probs = left["probs"]
        delta = right["params"] - left["params"]
        delta_norm = float(np.linalg.norm(delta))
        delta_norm_sq = float(delta_norm ** 2)
        if delta_norm == 0.0:
            continue

        for scale in scales:
            scaled_delta = scale * delta
            run_params = add_flat_direction(base_params, scaled_delta)
            _, _, _, run_probs = forward(run_params, x_eval)
            run_skl = symmetric_kl_from_probs(base_probs, run_probs)

            random_skls = []
            scaled_norm = float(np.linalg.norm(scaled_delta))
            for _ in range(random_directions):
                z = rng.normal(size=delta.shape)
                z_norm = float(np.linalg.norm(z))
                if z_norm == 0.0:
                    continue
                random_direction = z * (scaled_norm / z_norm)
                random_params = add_flat_direction(base_params, random_direction)
                _, _, _, random_probs = forward(random_params, x_eval)
                random_skls.append(symmetric_kl_from_probs(base_probs, random_probs))

            rows.append({
                "pair": f"{i}-{j}",
                "scale": scale,
                "delta_norm_sq": delta_norm_sq,
                "scaled_delta_norm_sq": float(scaled_norm ** 2),
                "run_direction_skl": run_skl,
                "run_direction_sensitivity": run_skl / (scaled_norm ** 2 + 1e-12),
                "random_direction_skl_mean": float(np.mean(random_skls)) if random_skls else "",
                "random_direction_skl_median": float(np.median(random_skls)) if random_skls else "",
                "random_direction_sensitivity_mean": (
                    float(np.mean(random_skls)) / (scaled_norm ** 2 + 1e-12)
                    if random_skls else ""
                ),
                # Stabilizer: use max(run_skl, 1e-8) rather than run_skl + 1e-12
                # to avoid ratio explosion when the run-to-run direction has near-zero
                # functional effect (common for Adam at large batch sizes).
                # 1e-8 is well above float64 noise and well below the smallest
                # non-trivial DSKL values observed in these experiments (~1e-6).
                "random_to_run_skl_ratio": (
                    float(np.mean(random_skls)) / max(run_skl, 1e-8)
                    if random_skls else ""
                ),
            })
    return rows


def aggregate(rows, base_row):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["scale"], []).append(row)
    out = []
    for scale, vals in sorted(grouped.items()):
        random_ratios = [v["random_to_run_skl_ratio"] for v in vals if v["random_to_run_skl_ratio"] != ""]
        out.append({
            **base_row,
            "scale": scale,
            "pair_count": len(vals),
            # ratio_description documents what random_to_run_skl_ratio_median means:
            # each pair's ratio = mean(random_SKLs over M directions) / max(run_SKL, 1e-8),
            # then we take the median and IQR over all C(seeds,2) run pairs.
            "ratio_description": "median_over_pairs_of_(mean_M_random_skl / max(run_skl,1e-8))",
            "delta_norm_sq_mean": float(np.mean([v["delta_norm_sq"] for v in vals])),
            "run_direction_skl_mean": float(np.mean([v["run_direction_skl"] for v in vals])),
            "random_direction_skl_mean": float(np.mean([v["random_direction_skl_mean"] for v in vals])),
            "run_direction_sensitivity_mean": float(np.mean([v["run_direction_sensitivity"] for v in vals])),
            "random_direction_sensitivity_mean": float(np.mean([v["random_direction_sensitivity_mean"] for v in vals])),
            "random_to_run_skl_ratio_median": float(np.median(random_ratios)) if random_ratios else "",
            "random_to_run_skl_ratio_q25": float(np.percentile(random_ratios, 25)) if random_ratios else "",
            "random_to_run_skl_ratio_q75": float(np.percentile(random_ratios, 75)) if random_ratios else "",
            "random_to_run_skl_ratio_mean": float(np.mean(random_ratios)) if random_ratios else "",
        })
    return out


def run_one(args, optimizer, batch_size, x_train, y_train, x_eval, y_eval):
    # train_mlp expects these attributes to exist.
    train_args = argparse.Namespace(**vars(args))
    train_args.optimizer = optimizer
    if optimizer in {"adam", "adam_noadapt"}:
        # Both adam variants use adam_lr so the ablation isolates preconditioning only.
        train_args.lr = args.adam_lr
    histories = []
    for k in range(args.seeds):
        histories.append(
            train_mlp(
                x_train,
                y_train,
                x_eval,
                y_eval,
                batch_size=batch_size,
                seed=args.run_seed_base + k,
                checkpoints=[args.steps],
                args=train_args,
            )
        )
    return [hist[args.steps] for hist in histories]


def main(args):
    ensure_dir(args.out_dir)
    x_train, y_train, x_eval, y_eval = make_synthetic_classification(
        n_train=args.n_train,
        n_eval=args.n_eval,
        dim=args.dim,
        classes=args.classes,
        seed=args.data_seed,
        class_sep=args.class_sep,
        label_noise=args.label_noise,
    )
    optimizers = split_csv(args.optimizers, str)
    batch_sizes = batch_grid(len(x_train), args.batch_sizes)
    scales = parse_float_list(args.scales)
    rng = np.random.default_rng(args.geometry_seed)

    pair_rows = []
    summary_rows = []
    for optimizer in optimizers:
        for batch_size in batch_sizes:
            final_records = run_one(args, optimizer, batch_size, x_train, y_train, x_eval, y_eval)
            rows = run_directional_kl(
                final_records,
                x_eval,
                scales=scales,
                random_directions=args.random_directions,
                rng=rng,
            )
            base = {
                "experiment": "local_kl_geometry",
                "class_sep": args.class_sep,
                "label_noise": args.label_noise,
                "steps": args.steps,
                "optimizer": optimizer,
                "batch_size": batch_size,
                "seeds": args.seeds,
                "hidden": args.hidden,
                "random_directions": args.random_directions,
            }
            for row in rows:
                pair_rows.append({**base, **row})
            summary_rows.extend(aggregate(rows, base))
            print(summary_rows[-len(scales):])

    pair_path = os.path.join(args.out_dir, "experiment3_local_kl_geometry_pairs.csv")
    summary_path = os.path.join(args.out_dir, "experiment3_local_kl_geometry_summary.csv")
    json_path = os.path.join(args.out_dir, "experiment3_local_kl_geometry_summary.json")
    write_csv(pair_path, pair_rows)
    write_csv(summary_path, summary_rows)
    write_json(json_path, {"config": vars(args), "summary": summary_rows})
    print(f"Saved {pair_path}")
    print(f"Saved {summary_path}")
    print(f"Saved {json_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="analysis_geometry")
    parser.add_argument("--n-train", type=int, default=3000)
    parser.add_argument("--n-eval", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=20)
    parser.add_argument("--classes", type=int, default=3)
    parser.add_argument("--class-sep", type=float, default=2.0)
    parser.add_argument("--label-noise", type=float, default=0.0)
    parser.add_argument("--data-seed", type=int, default=123)
    parser.add_argument("--run-seed-base", type=int, default=5000)
    parser.add_argument("--init-seed", type=int, default=42)
    parser.add_argument("--geometry-seed", type=int, default=2026)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-sizes", default="16,64,256")
    parser.add_argument("--optimizers", default="adam,momentum,sgd")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--adam-lr", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--scales", default="0.25,0.5,1.0")
    parser.add_argument("--random-directions", type=int, default=12)  # matches paper Section 4.5
    return parser.parse_args()


if __name__ == "__main__":
    parsed = parse_args()
    main(parsed)
