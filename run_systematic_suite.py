#!/usr/bin/env python3
import argparse
import subprocess
import sys
from pathlib import Path


def split_values(text, cast=str):
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def run_cmd(cmd, cwd):
    print("\n$ " + " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main(args):
    root = Path(__file__).resolve().parent
    out_root = root / args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    class_seps = split_values(args.class_seps, float)
    label_noises = split_values(args.label_noises, float)
    steps_grid = split_values(args.steps_grid, int)
    optimizers = split_values(args.optimizers, str)

    for class_sep in class_seps:
        for label_noise in label_noises:
            for steps in steps_grid:
                tag = f"sep{class_sep:g}_noise{label_noise:g}_steps{steps}"
                out_dir = out_root / tag
                common = [
                    "--out-dir", str(out_dir),
                    "--n-train", str(args.n_train),
                    "--n-eval", str(args.n_eval),
                    "--dim", str(args.dim),
                    "--classes", str(args.classes),
                    "--class-sep", str(class_sep),
                    "--label-noise", str(label_noise),
                    "--seeds", str(args.seeds),
                    "--steps", str(steps),
                    "--eval-every", str(args.eval_every),
                    "--batch-sizes", args.batch_sizes,
                    "--loss-thresholds", args.loss_thresholds,
                ]

                run_cmd(
                    [
                        sys.executable,
                        "experiment1_convex_logreg.py",
                        *common,
                        "--lr", str(args.logreg_lr),
                    ],
                    cwd=root,
                )

                for optimizer in optimizers:
                    # adam and adam_noadapt both use the smaller adam_lr to ensure
                    # a fair comparison; the ablation isolates adaptive preconditioning,
                    # not the learning rate magnitude.
                    lr = args.adam_lr if optimizer in {"adam", "adam_noadapt"} else args.mlp_lr
                    run_cmd(
                        [
                            sys.executable,
                            "experiment2_nonconvex_mlp.py",
                            *common,
                            "--optimizer", optimizer,
                            "--hidden", str(args.hidden),
                            "--lr", str(lr),
                        ],
                        cwd=root,
                    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_systematic")
    parser.add_argument("--n-train", type=int, default=3000)
    parser.add_argument("--n-eval", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=20)
    parser.add_argument("--classes", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--class-seps", default="2.0,1.0,0.8")
    parser.add_argument("--label-noises", default="0.0,0.05")
    parser.add_argument("--steps-grid", default="200,800")
    parser.add_argument("--optimizers", default="sgd,momentum,nesterov,adam")
    parser.add_argument("--batch-sizes", default="16,32,64,128,256,3000")
    parser.add_argument("--loss-thresholds", default="0.5,0.2,0.1,0.05,0.02,0.01")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--logreg-lr", type=float, default=0.2)
    parser.add_argument("--mlp-lr", type=float, default=0.03)
    parser.add_argument("--adam-lr", type=float, default=0.003)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
