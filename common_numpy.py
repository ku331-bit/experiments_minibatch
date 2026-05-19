import csv
import json
import os
from itertools import combinations

import numpy as np


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def cross_entropy_from_probs(probs, y):
    eps = 1e-12
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + eps)))


def accuracy_from_probs(probs, y):
    return float(np.mean(np.argmax(probs, axis=1) == y))


def symmetric_kl_from_probs(p, q):
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    kl_pq = np.sum(p * (np.log(p) - np.log(q)), axis=1)
    kl_qp = np.sum(q * (np.log(q) - np.log(p)), axis=1)
    return float(np.mean(0.5 * (kl_pq + kl_qp)))


def pairwise_parameter_divergence(params):
    values = []
    for i, j in combinations(range(len(params)), 2):
        diff = params[i] - params[j]
        values.append(float(np.sum(diff * diff)))
    return float(np.mean(values)) if values else 0.0


def pairwise_symmetric_kl(prob_list):
    values = []
    for i, j in combinations(range(len(prob_list)), 2):
        values.append(symmetric_kl_from_probs(prob_list[i], prob_list[j]))
    return float(np.mean(values)) if values else 0.0


def pairwise_disagreement(prob_list):
    preds = [np.argmax(p, axis=1) for p in prob_list]
    values = []
    for i, j in combinations(range(len(preds)), 2):
        values.append(float(np.mean(preds[i] != preds[j])))
    return float(np.mean(values)) if values else 0.0


def pairwise_confidence_gap(prob_list):
    """Mean absolute difference in max predicted probability."""
    confs = [np.max(p, axis=1) for p in prob_list]
    values = []
    for i, j in combinations(range(len(confs)), 2):
        values.append(float(np.mean(np.abs(confs[i] - confs[j]))))
    return float(np.mean(values)) if values else 0.0


def aggregate_run_metrics(runs):
    params = [r["params"] for r in runs]
    probs = [r["probs"] for r in runs]
    return {
        "D_theta": pairwise_parameter_divergence(params),
        "D_skl": pairwise_symmetric_kl(probs),
        "D_disagree": pairwise_disagreement(probs),
        "D_conf": pairwise_confidence_gap(probs),
        "val_loss_mean": float(np.mean([r["loss"] for r in runs])),
        "val_loss_std": float(np.std([r["loss"] for r in runs])),
        "val_acc_mean": float(np.mean([r["acc"] for r in runs])),
        "val_acc_std": float(np.std([r["acc"] for r in runs])),
    }


def make_synthetic_classification(
    n_train=3000,
    n_eval=1000,
    dim=20,
    classes=3,
    seed=123,
    class_sep=2.0,
    label_noise=0.0,
):
    """Generate a fixed multiclass classification problem.

    The train/eval split is deterministic. Labels are sampled from
    class-dependent Gaussian clusters, so no external dataset is needed.
    """
    rng = np.random.default_rng(seed)
    means = rng.normal(0.0, class_sep, size=(classes, dim))

    def sample(n):
        y = rng.integers(0, classes, size=n)
        x = means[y] + rng.normal(0.0, 1.0, size=(n, dim))
        if label_noise > 0:
            flip = rng.random(n) < label_noise
            if np.any(flip):
                replacement = rng.integers(0, classes - 1, size=int(np.sum(flip)))
                y_flip = y[flip]
                y[flip] = replacement + (replacement >= y_flip)
        return x.astype(np.float64), y.astype(np.int64)

    x_train, y_train = sample(n_train)
    x_eval, y_eval = sample(n_eval)

    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1e-8
    x_train = (x_train - mean) / std
    x_eval = (x_eval - mean) / std
    return x_train, y_train, x_eval, y_eval


def minibatch_indices(n, batch_size, steps, seed):
    rng = np.random.default_rng(seed)
    if batch_size >= n:
        for _ in range(steps):
            yield np.arange(n)
        return

    order = rng.permutation(n)
    pos = 0
    for _ in range(steps):
        if pos + batch_size > n:
            order = rng.permutation(n)
            pos = 0
        idx = order[pos:pos + batch_size]
        pos += batch_size
        yield idx


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_int_list(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_float_list(text):
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def batch_grid(n_train, text=None):
    if text:
        values = parse_int_list(text)
    else:
        values = [16, 32, 64, 128, 256, n_train]
    values = [min(v, n_train) for v in values]
    deduped = []
    for v in values:
        if v not in deduped:
            deduped.append(v)
    return deduped


def checkpoint_grid(steps, text=None):
    if text:
        values = parse_int_list(text)
    else:
        values = [0, 25, 50, 100, 200, 400, 800, steps]
    values = [v for v in values if 0 <= v <= steps]
    if steps not in values:
        values.append(steps)
    values = sorted(set(values))
    return values


def matched_threshold_rows(histories, thresholds, base_row):
    rows = []
    for threshold in thresholds:
        selected = []
        hit_steps = []
        for hist in histories:
            hit = None
            for step in sorted(hist):
                if hist[step]["loss"] <= threshold:
                    hit = hist[step]
                    hit_steps.append(step)
                    break
            if hit is not None:
                selected.append(hit)
        row = dict(base_row)
        row.update({
            "analysis": "matched_loss",
            "step": "",
            "loss_threshold": threshold,
            "hit_count": len(selected),
            "mean_hit_step": float(np.mean(hit_steps)) if hit_steps else "",
        })
        if len(selected) == len(histories):
            row.update(aggregate_run_metrics(selected))
            rows.append(row)
        else:
            row.update({
                "D_theta": "",
                "D_skl": "",
                "D_disagree": "",
                "D_conf": "",
                "val_loss_mean": "",
                "val_loss_std": "",
                "val_acc_mean": "",
                "val_acc_std": "",
            })
            rows.append(row)
    return rows
