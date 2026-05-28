# STE Torch

Torch-parallel source term estimation (STE) experiments for 2D gas plume source localization.

This repository contains a vectorized gas-source environment, particle-filter/SVGD baselines, learned source estimators, and active mobile sensing experiments. The implementation was built to reproduce and extend the source-generation and particle-filter assumptions used in `gym_ste_v2`, while making large batched experiments practical on CPU or a selected CUDA device.

## What Is Included

- Torch vectorized gas plume simulator with noisy point observations.
- Parallel particle filter and SVGD source estimators.
- Learned estimators:
  - sparse raster ResNet
  - set transformer over unordered observations
  - GRU prefix model over accumulating observations
  - ResNet diffusion decoder
  - RSSM-style recurrent stochastic estimator
- Active mobile search policies:
  - learned posterior, learned uncertainty, utility policy
  - PF posterior, PF predictive-uncertainty, PF utility
  - estimator-free local gradient follower
- Scenario sweeps for noise mismatch, wind mismatch, prior-parameter error, random sensing, and per-source GIF visualization.

## Repository Layout

```text
ste_torch/
  core/        gas model, vectorized environment, metrics, CSV helpers
  data/        synthetic observation generation and rasterization
  models/      ResNet, set transformer, GRU, diffusion, RSSM, inference helpers
  inference/   particle filter and SVGD implementations
  training/    model training entrypoints
  evaluation/  random-sensing and estimator comparison scripts
  active/      mobile active-search scripts and GUI/GIF writers

gym_ste_v2_analysis.md      notes on the upstream model/PF assumptions
ste_torch/README.md         extended command cookbook and experiment notes
```

Generated results are written under `runs/` by default. Checkpoints, CSVs, plots, GIFs, local papers, cache directories, and the local `gym_ste_v2/` reference clone are ignored by git.

## Setup

Use the existing conda environment if available:

```bash
conda activate ste-svgd
```

For a fresh environment, install PyTorch for your CUDA/CPU platform first, then install the package in editable mode:

```bash
pip install -e .
```

If CUDA is available, every main script accepts either `--device cuda:1` or `--gpu 1` so experiments can be pinned to a specific GPU.

## Quick Smoke Test

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.evaluation.compare_pf_svgd \
  --device cpu \
  --num-envs 8 --particles 128 --steps 5 \
  --svgd-iters 2 \
  --out-dir runs/smoke_pf_svgd
```

## Train The ResNet Estimator

This is the current main learned baseline. It trains on sparse gas observations rasterized into image channels, with randomized wind/noise and auxiliary wind-direction prediction.

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.training.train_image_source_resnet \
  --device cuda:1 \
  --grid-size 64 \
  --source-margin-frac 0.0 \
  --obs-counts 5,10,20,30,50,100,200,300 \
  --epochs 400 --steps-per-epoch 250 --batch-size 256 \
  --random-wind --random-noise \
  --wind-dir-weight 0.02 \
  --plot --sample-plot --log-every 25 \
  --out-dir runs/image_source_resnet_wind_noise
```

## Random Sensing: ResNet vs PF

This accumulates random point observations and writes aggregate plots plus per-source GIFs.

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.evaluation.random_sensing_scenarios \
  --checkpoint runs/image_source_resnet_wind_noise/best.pt \
  --device cuda:1 \
  --scenarios pf_ideal,pf_noise_x2,pf_noise_x3,pf_wind_30deg,pf_wind_60deg,pf_noise_x2_wind_30deg,pf_noise_x3_wind_60deg \
  --gif-scenarios pf_ideal,pf_noise_x2,pf_noise_x3,pf_wind_30deg,pf_wind_60deg,pf_noise_x2_wind_30deg,pf_noise_x3_wind_60deg \
  --num-envs 32 --steps 150 --obs-per-step 1 \
  --models resnet,pf \
  --base-env-sig 0.4 --base-sensor-sig-m 0.2 \
  --pf-env-sig 0.4 --pf-sensor-sig-m 0.2 \
  --pf-wind-mode scenario \
  --particles 512 \
  --plot --gif --gif-all-envs --gif-every 3 \
  --out-dir runs/image_source_resnet_wind_noise_eval_pf
```

## Active Mobile Search: ResNet vs PF vs Gradient

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.active.active_resnet_pf_stress \
  --checkpoint runs/image_source_resnet_wind_noise/best.pt \
  --device cuda:1 \
  --scenarios pf_ideal,pf_noise_x2,pf_noise_x3,pf_wind_30deg,pf_wind_60deg,pf_noise_x2_wind_30deg,pf_noise_x3_wind_60deg \
  --num-envs 32 --steps 150 --step-size 3 \
  --policies resnet_utility,pf_utility,gradient \
  --base-env-sig 0.4 --base-sensor-sig-m 0.2 \
  --pf-env-sig 0.4 --pf-sensor-sig-m 0.2 \
  --pf-wind-mode scenario \
  --particles 512 --pf-utility-chunk-size 512 \
  --plot --gif --gif-all-envs --gif-every 3 \
  --out-dir runs/active_resnet_pf_gradient_stress
```

## Important Implementation Notes

- Hidden source state is `(x, y, q)`.
- The simulator samples nuisance parameters `gas_d`, `gas_t`, wind direction/speed, source strength, and measurement noise.
- Learned estimators do not receive the true wind as input. Wind-randomized training uses an auxiliary wind-direction decoder to shape the latent representation.
- Learned source localization defaults to posterior peak/MAP (`--neural-estimator map`). Use `--neural-estimator expected` for posterior mean.
- ResNet active-search uncertainty uses the learned concentration-field log-variance `conc_logvar`.
- PF utility uses particle predictive measurement variance, so its uncertainty is not identical to the learned model uncertainty.
- PF stress scenarios keep an ideal PF case and progressively break PF assumptions with noise and wind mismatch.

See [ste_torch/README.md](ste_torch/README.md) for the full command cookbook, model variants, and experiment notes.

## GitHub Hygiene

The repository intentionally ignores:

- `runs/` experiment outputs
- model checkpoints (`*.pt`, `*.pth`, `*.ckpt`)
- generated figures/GIFs/CSVs/zips
- local paper PDFs and the upstream `gym_ste_v2/` clone
- Python caches and local editor/agent state

Before pushing, keep only code, documentation, and small configuration files tracked. Publish trained checkpoints and large result bundles as GitHub Releases, cloud links, or separate artifacts.
