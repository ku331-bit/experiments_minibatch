#!/usr/bin/env python3
import argparse
import os
from itertools import combinations

import numpy as np

from common_numpy import (
    accuracy_from_probs,
    aggregate_run_metrics,
    batch_grid,
    checkpoint_grid,
    cross_entropy_from_probs,
    ensure_dir,
    make_synthetic_classification,
    matched_threshold_rows,
    minibatch_indices,
    parse_float_list,
    softmax,
    write_csv,
    write_json,
)


def evaluate_logreg(w, b, x_eval, y_eval):
    probs = softmax(x_eval @ w + b)
    flat_params = np.concatenate([w.ravel(), b.ravel()])
    return {
        "params": flat_params,
        "raw": {"w": w.copy(), "b": b.copy()},
        "probs": probs,
        "loss": cross_entropy_from_probs(probs, y_eval),
        "acc": accuracy_from_probs(probs, y_eval),
    }


def train_logreg(x_train, y_train, x_eval, y_eval, batch_size, seed, checkpoints, args):
    n, dim = x_train.shape
    classes = int(np.max(y_train)) + 1
    w = np.zeros((dim, classes), dtype=np.float64)
    b = np.zeros(classes, dtype=np.float64)
    eye = np.eye(classes)
    checkpoints = set(checkpoints)
    history = {}

    if 0 in checkpoints:
        history[0] = evaluate_logreg(w, b, x_eval, y_eval)

    for step, idx in enumerate(minibatch_indices(n, batch_size, args.steps, seed), start=1):
        xb = x_train[idx]
        yb = y_train[idx]
        probs = softmax(xb @ w + b)
        grad_logits = (probs - eye[yb]) / len(idx)
        grad_w = xb.T @ grad_logits + args.weight_decay * w
        grad_b = grad_logits.sum(axis=0)
        w -= args.lr * grad_w
        b -= args.lr * grad_b

        if step in checkpoints:
            history[step] = evaluate_logreg(w, b, x_eval, y_eval)

    if args.steps not in history:
        history[args.steps] = evaluate_logreg(w, b, x_eval, y_eval)
    return history


def empty_metric_fields():
    return {
        "D_theta": "",
        "D_skl": "",
        "D_disagree": "",
        "D_conf": "",
        "val_loss_mean": "",
        "val_loss_std": "",
        "val_acc_mean": "",
        "val_acc_std": "",
        "interp_alpha_grid": "",
        "interp_loss_mean": "",
        "interp_loss_max": "",
        "interp_barrier_mean": "",
        "interp_barrier_max": "",
    }


def base_row(args, batch_size, analysis, step="", loss_threshold="", hit_count="", mean_hit_step=""):
    row = {
        "experiment": "convex_logreg",
        "analysis": analysis,
        "class_sep": args.class_sep,
        "label_noise": args.label_noise,
        "batch_size": batch_size,
        "effective_batch_size": batch_size,
        "steps": args.steps,
        "step": step,
        "seeds": args.seeds,
        "dim": args.dim,
        "classes": args.classes,
        "optimizer": "gd",
        "hidden": "",
        "loss_threshold": loss_threshold,
        "hit_count": hit_count,
        "mean_hit_step": mean_hit_step,
    }
    row.update(empty_metric_fields())
    return row


def interpolation_metrics(final_records, x_eval, y_eval, alphas):
    max_losses = []
    barriers = []
    for i, j in combinations(range(len(final_records)), 2):
        left = final_records[i]
        right = final_records[j]
        pair_losses = []
        for alpha in alphas:
            w = (1.0 - alpha) * left["raw"]["w"] + alpha * right["raw"]["w"]
            b = (1.0 - alpha) * left["raw"]["b"] + alpha * right["raw"]["b"]
            probs = softmax(x_eval @ w + b)
            pair_losses.append(cross_entropy_from_probs(probs, y_eval))
        max_loss = float(np.max(pair_losses))
        endpoint_loss = max(left["loss"], right["loss"])
        max_losses.append(max_loss)
        barriers.append(max_loss - endpoint_loss)

    return {
        "interp_alpha_grid": ",".join(str(a) for a in alphas),
        "interp_loss_mean": float(np.mean(max_losses)) if max_losses else 0.0,
        "interp_loss_max": float(np.max(max_losses)) if max_losses else 0.0,
        "interp_barrier_mean": float(np.mean(barriers)) if barriers else 0.0,
        "interp_barrier_max": float(np.max(barriers)) if barriers else 0.0,
    }


def run(args):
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
    checkpoints = set(checkpoint_grid(args.steps, args.checkpoints))
    if args.eval_every > 0:
        checkpoints.update(range(0, args.steps + 1, args.eval_every))
    checkpoints = sorted(checkpoints)

    batch_sizes = batch_grid(len(x_train), args.batch_sizes)
    loss_thresholds = parse_float_list(args.loss_thresholds)
    alphas = parse_float_list(args.alphas)
    rows = []
    full = {"config": vars(args), "checkpoints": checkpoints, "results": []}

    for batch_size in batch_sizes:
        histories = []
        for k in range(args.seeds):
            histories.append(
                train_logreg(
                    x_train,
                    y_train,
                    x_eval,
                    y_eval,
                    batch_size=batch_size,
                    seed=args.run_seed_base + k,
                    checkpoints=checkpoints,
                    args=args,
                )
            )

        final_records = [hist[args.steps] for hist in histories]
        interp = interpolation_metrics(final_records, x_eval, y_eval, alphas)

        for step in checkpoints:
            if any(step not in hist for hist in histories):
                continue
            row = base_row(args, batch_size, "fixed_step", step=step)
            row.update(aggregate_run_metrics([hist[step] for hist in histories]))
            if step == args.steps:
                row.update(interp)
            rows.append(row)
            print(row)

        matched_base = base_row(args, batch_size, "matched_loss")
        matched_rows = matched_threshold_rows(histories, loss_thresholds, matched_base)
        rows.extend(matched_rows)
        for row in matched_rows:
            print(row)

    full["results"] = rows
    csv_path = os.path.join(args.out_dir, "experiment1_convex_logreg.csv")
    json_path = os.path.join(args.out_dir, "experiment1_convex_logreg.json")
    write_csv(csv_path, rows)
    write_json(json_path, full)
    print(f"Saved {csv_path}")
    print(f"Saved {json_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--n-train", type=int, default=3000)
    parser.add_argument("--n-eval", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=20)
    parser.add_argument("--classes", type=int, default=3)
    parser.add_argument("--class-sep", type=float, default=2.0)
    parser.add_argument("--label-noise", type=float, default=0.0)
    parser.add_argument("--data-seed", type=int, default=123)
    parser.add_argument("--run-seed-base", type=int, default=5000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--checkpoints", default="")
    parser.add_argument("--batch-sizes", default="")
    parser.add_argument("--loss-thresholds", default="0.2,0.1,0.05,0.02,0.01,0.005")
    parser.add_argument("--alphas", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
