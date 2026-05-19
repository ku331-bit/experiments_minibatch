# Mini-batch Stochasticity Experiments

These scripts are the revised empirical core of the project. They do
not use NF4, Mistral, or low-precision quantization. The goal is to
isolate mini-batch stochasticity while keeping initialization, data,
model architecture, and training horizon fixed.

## Experiments

1. `experiment1_convex_logreg.py`
   - Convex multinomial logistic regression.
   - Tests whether increasing batch size reduces parameter and
     function divergence in an identifiable model.

2. `experiment2_nonconvex_mlp.py`
   - Two-layer ReLU network.
   - Tests whether parameter divergence and function-space divergence
     can disagree in a non-convex, overparameterized model.

Both scripts report:

- `D_theta`: mean pairwise squared parameter distance.
- `D_skl`: mean pairwise symmetric KL divergence on a fixed evaluation set.
- `D_disagree`: mean pairwise prediction disagreement rate.
- `D_conf`: mean pairwise difference in prediction confidence.
- validation loss and accuracy for each run.
- fixed-step rows and matched-loss rows.
- final-step linear interpolation loss barriers between independently
  trained runs.

3. `analyze_parameter_function_gap.py`
   - Reads the systematic grid output.
   - Computes log-log batch-size slopes for `D_theta` and `D_skl`.
   - Computes the parameter-function gap
     `log10((D_theta + eps) / (D_skl + eps))`.
   - Writes condition-level, optimizer-level, and top-gap summaries.

4. `experiment3_local_kl_geometry.py`
   - Re-trains selected MLP conditions.
   - For each pair of runs, compares symmetric KL along the actual
     run-to-run parameter displacement with random directions of the
     same Euclidean norm.
   - Reports `random_to_run_skl_ratio`; values above one mean that the
     observed run-to-run direction is less function-sensitive than a
     random same-norm perturbation.

## Running

The scripts only require `numpy`. Example:

```bash
python experiment1_convex_logreg.py --steps 600 --seeds 5 --class-sep 1.0 --label-noise 0.05
python experiment2_nonconvex_mlp.py --steps 800 --seeds 5 --optimizer momentum --class-sep 1.0 --label-noise 0.05
```

Outputs are written to `results/` as JSON and CSV files.

For a systematic grid, use:

```bash
python run_systematic_suite.py \
  --class-seps 2.0,1.0,0.8 \
  --label-noises 0.0,0.05 \
  --steps-grid 200,800 \
  --optimizers sgd,momentum,nesterov,adam
```

Then summarize the parameter-function gap:

```bash
python analyze_parameter_function_gap.py \
  --results-root results_systematic \
  --out-dir analysis
```

Run the local KL geometry diagnostic on the two conditions used in the
paper draft:

```bash
python experiment3_local_kl_geometry.py \
  --out-dir analysis_geometry_sep2_clean \
  --class-sep 2.0 \
  --label-noise 0.0 \
  --steps 800 \
  --batch-sizes 16,64,256 \
  --optimizers adam,momentum,sgd \
  --seeds 5 \
  --random-directions 12 \
  --scales 0.25,0.5,1.0

python experiment3_local_kl_geometry.py \
  --out-dir analysis_geometry_sep1_noisy \
  --class-sep 1.0 \
  --label-noise 0.05 \
  --steps 800 \
  --batch-sizes 16,64,256 \
  --optimizers adam,momentum,sgd \
  --seeds 5 \
  --random-directions 12 \
  --scales 0.25,0.5,1.0
```

The systematic suite follows the paper outline:

1. fixed-step reproducibility, close to the raw trajectory-spread question;
2. matched-loss reproducibility, closer to target-performance comparisons;
3. convex logistic regression as an identifiable baseline;
4. non-convex MLP training as the setting where parameter and function
   divergence can disagree;
5. interpolation barriers as a simple diagnostic for whether separated
   parameter vectors are functionally connected by low-loss paths.

The current paper claim is deliberately narrower than the original
NF4/NAG direction: variance reduction usually reduces finite-horizon
spread, but in non-convex MLP training the improvement can be much
stronger in function space than in parameter space, especially for
Adam. The local KL geometry diagnostic tests whether observed
run-to-run parameter differences lie in directions that are relatively
insensitive for the predictive distribution.
