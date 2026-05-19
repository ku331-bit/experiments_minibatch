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


def init_mlp(dim, hidden, classes, seed):
    rng = np.random.default_rng(seed)
    return {
        "w1": rng.normal(0.0, np.sqrt(2.0 / dim), size=(dim, hidden)),
        "b1": np.zeros(hidden),
        "w2": rng.normal(0.0, np.sqrt(2.0 / hidden), size=(hidden, classes)),
        "b2": np.zeros(classes),
    }


def copy_params(p):
    return {k: v.copy() for k, v in p.items()}


def flatten_params(p):
    return np.concatenate([p["w1"].ravel(), p["b1"], p["w2"].ravel(), p["b2"]])


def forward(p, x):
    pre = x @ p["w1"] + p["b1"]
    h = np.maximum(pre, 0.0)
    logits = h @ p["w2"] + p["b2"]
    return pre, h, logits, softmax(logits)


def evaluate_mlp(p, x_eval, y_eval):
    _, _, _, probs = forward(p, x_eval)
    return {
        "params": flatten_params(p),
        "raw": copy_params(p),
        "probs": probs,
        "loss": cross_entropy_from_probs(probs, y_eval),
        "acc": accuracy_from_probs(probs, y_eval),
    }


def grads(p, x, y, weight_decay):
    n = len(y)
    classes = p["b2"].shape[0]
    eye = np.eye(classes)
    pre, h, _, probs = forward(p, x)
    dlogits = (probs - eye[y]) / n
    gw2 = h.T @ dlogits + weight_decay * p["w2"]
    gb2 = dlogits.sum(axis=0)
    dh = dlogits @ p["w2"].T
    dpre = dh * (pre > 0.0)
    gw1 = x.T @ dpre + weight_decay * p["w1"]
    gb1 = dpre.sum(axis=0)
    return {"w1": gw1, "b1": gb1, "w2": gw2, "b2": gb2}


def zeros_like_params(p):
    return {k: np.zeros_like(v) for k, v in p.items()}


def train_mlp(x_train, y_train, x_eval, y_eval, batch_size, seed, checkpoints, args):
    n, dim = x_train.shape
    classes = int(np.max(y_train)) + 1
    p = init_mlp(dim, args.hidden, classes, seed=args.init_seed)
    velocity = zeros_like_params(p)
    adam_m = zeros_like_params(p)
    adam_v = zeros_like_params(p)
    adam_t = 0
    checkpoints = set(checkpoints)
    history = {}

    if 0 in checkpoints:
        history[0] = evaluate_mlp(p, x_eval, y_eval)

    for step, idx in enumerate(minibatch_indices(n, batch_size, args.steps, seed), start=1):
        xb = x_train[idx]
        yb = y_train[idx]

        if args.optimizer == "nesterov":
            lookahead = {k: p[k] + args.momentum * velocity[k] for k in p}
            g = grads(lookahead, xb, yb, args.weight_decay)
        else:
            g = grads(p, xb, yb, args.weight_decay)

        if args.optimizer == "sgd":
            for k in p:
                p[k] -= args.lr * g[k]
        elif args.optimizer in {"momentum", "nesterov"}:
            for k in p:
                velocity[k] = args.momentum * velocity[k] - args.lr * g[k]
                p[k] += velocity[k]
        elif args.optimizer == "adam":
            adam_t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            for k in p:
                adam_m[k] = beta1 * adam_m[k] + (1.0 - beta1) * g[k]
                adam_v[k] = beta2 * adam_v[k] + (1.0 - beta2) * (g[k] * g[k])
                m_hat = adam_m[k] / (1.0 - beta1 ** adam_t)
                v_hat = adam_v[k] / (1.0 - beta2 ** adam_t)
                p[k] -= args.lr * m_hat / (np.sqrt(v_hat) + eps)
        elif args.optimizer == "adam_noadapt":
            # Ablation: Adam with β1=β2=0 (no exponential averaging).
            # Reduces to per-coordinate sign-normalized SGD:
            #   p[k] -= lr * g[k] / (|g[k]| + eps)
            # This retains the ε-smoothed gradient scaling (same denominator
            # structure as Adam) but removes the adaptive memory that accumulates
            # across steps. Comparing adam vs adam_noadapt isolates whether the
            # parameter-function gap is caused by adaptive preconditioning
            # (history-dependent effective step size) rather than by the nominal
            # learning rate difference alone.
            eps = 1e-8
            for k in p:
                # β1=0 → m = g; β2=0 → v = g²; no bias correction needed
                v_inst = g[k] * g[k]
                p[k] -= args.lr * g[k] / (np.sqrt(v_inst) + eps)
        else:
            raise ValueError(f"Unknown optimizer: {args.optimizer}")

        if step in checkpoints:
            history[step] = evaluate_mlp(p, x_eval, y_eval)

    if args.steps not in history:
        history[args.steps] = evaluate_mlp(p, x_eval, y_eval)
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
        "experiment": "nonconvex_mlp",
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
        "optimizer": args.optimizer,
        "hidden": args.hidden,
        "loss_threshold": loss_threshold,
        "hit_count": hit_count,
        "mean_hit_step": mean_hit_step,
    }
    row.update(empty_metric_fields())
    return row


def interpolate_params(left, right, alpha):
    return {k: (1.0 - alpha) * left[k] + alpha * right[k] for k in left}


def interpolation_metrics(final_records, x_eval, y_eval, alphas):
    max_losses = []
    barriers = []
    for i, j in combinations(range(len(final_records)), 2):
        left = final_records[i]
        right = final_records[j]
        pair_losses = []
        for alpha in alphas:
            p = interpolate_params(left["raw"], right["raw"], alpha)
            _, _, _, probs = forward(p, x_eval)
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
                train_mlp(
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
    tag = f"experiment2_nonconvex_mlp_{args.optimizer}"
    csv_path = os.path.join(args.out_dir, f"{tag}.csv")
    json_path = os.path.join(args.out_dir, f"{tag}.json")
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
    parser.add_argument("--init-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--checkpoints", default="")
    parser.add_argument("--batch-sizes", default="")
    parser.add_argument("--loss-thresholds", default="0.2,0.1,0.05,0.02,0.01,0.005")
    # 11-point interpolation grid catches sharper loss barriers than the original 5-point grid.
    parser.add_argument("--alphas", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument(
        "--optimizer",
        # adam_noadapt: ablation with β1=β2=0, isolates adaptive preconditioning effect.
        choices=["sgd", "momentum", "nesterov", "adam", "adam_noadapt"],
        default="momentum",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
