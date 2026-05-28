# Torch Parallel STE

This folder contains a Torch implementation of the gas source model from
`gym_ste_v2`, plus parallel particle filter and SVGD estimators.

## Layout

The implementation is split by responsibility:

- `core/`: gas model, vectorized environment, metrics, CSV helpers
- `data/`: synthetic sparse-observation batch generation and rasterization
- `models/`: ResNet, set-transformer, checkpoint loading and posterior utilities
- `inference/`: particle filter and SVGD estimators
- `training/`: model training entrypoints
- `evaluation/`: comparison, sweep, and test entrypoints
- `active/`: active mobile sensing/search entrypoints

Use the subpackage module paths in commands, for example
`ste_torch.active.active_search_image` or
`ste_torch.evaluation.compare_pf_svgd`.

Run a smoke test:

```bash
conda run -n ste-svgd python -m ste_torch.evaluation.compare_pf_svgd --num-envs 8 --particles 128 --steps 5 --svgd-iters 2
```

Run a larger CPU comparison:

```bash
conda run -n ste-svgd python -m ste_torch.evaluation.compare_pf_svgd --num-envs 32 --particles 512 --steps 60 --svgd-iters 5 --svgd-lr 0.005 --plot
```

Run with a persistent 4x4 sensor grid:

```bash
conda run -n ste-svgd python -m ste_torch.evaluation.compare_pf_svgd --sensor-mode grid --grid-size 4 --num-envs 32 --particles 512 --steps 30 --svgd-iters 5 --svgd-lr 0.005 --plot --out-dir runs/pf_svgd_grid4
```

Run on a specific GPU:

```bash
conda run -n ste-svgd python -m ste_torch.evaluation.compare_pf_svgd --gpu 1 --sensor-mode grid --grid-size 4 --num-envs 32 --particles 512 --steps 30
```

Equivalent forms are `--device cuda:1` or `--device 1`.

Sweep gas-model prior error:

```bash
conda run -n ste-svgd python -m ste_torch.evaluation.sweep_prior_error --device cuda:1 --sensor-mode grid --grid-size 4 --num-envs 32 --particles 512 --steps 120 --svgd-iters 5 --levels 0,0.1,0.25,0.5,0.75,1.0 --plot --out-dir runs/prior_error_grid4_gym
```

Visualize why noisy gas-source estimation is hard by rendering a 3D GIF with
the deterministic concentration surface on the left and a fresh noisy
measurement realization on the right:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.evaluation.visualize_gas_noise_surface \
  --device cuda:1 \
  --grid-size 80 \
  --frames 90 --fps 10 --dpi 110 \
  --source-x 30 --source-y 30 --source-q 2000 \
  --gas-d 10 --gas-t 1000 \
  --env-sig 0.4 --sensor-sig-m 0.2 \
  --height-scale log \
  --out-dir runs/gas_noise_surface
```

Train the image-based source estimator:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.training.train_image_source_resnet \
  --device cuda:1 \
  --grid-size 64 \
  --source-margin-frac 0.2 \
  --obs-counts 5,10,15,20,25,30 \
  --epochs 40 --steps-per-epoch 250 --batch-size 256 \
  --random-wind --wind-dir-weight 0.02 \
  --plot --sample-plot --log-every 25 \
  --out-dir runs/image_source_resnet
```

Train the set-transformer source estimator, which consumes sparse observations
as an unordered set before decoding dense source/concentration maps:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.training.train_set_source_transformer \
  --device cuda:1 \
  --grid-size 64 \
  --source-margin-frac 0.2 \
  --obs-counts 5,10,20,30,50,100,200,300 \
  --epochs 40 --steps-per-epoch 250 --batch-size 256 \
  --d-model 128 --num-layers 4 --num-heads 4 \
  --random-wind --wind-dir-weight 0.02 \
  --plot --sample-plot \
  --out-dir runs/set_source_transformer
```

Train the ResNet-compressed diffusion estimator. It uses the same synthetic
observation batches, source posterior target, log-concentration target, and
`log(q)` strength target as the direct learned estimators, but reconstructs the
dense maps through a conditional diffusion decoder:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.training.train_resnet_diffusion_source \
  --device cuda:1 \
  --grid-size 64 \
  --source-margin-frac 0.0 \
  --obs-counts 5,10,20,30,50,100,200,300 \
  --epochs 400 --steps-per-epoch 250 --batch-size 128 \
  --base-channels 32 --timesteps 100 --sample-steps 25 --eval-samples 1 \
  --plot --sample-plot \
  --out-dir runs/resnet_diffusion_source_full
```

Train the GRU-prefix estimator. This consumes the accumulating observation
sequence in arrival order, trains on prefix lengths from 1 upward, and decodes
the GRU hidden state through CNN heads:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.training.train_gru_source \
  --device cuda:1 \
  --grid-size 64 \
  --source-margin-frac 0.0 \
  --obs-counts 1:300 \
  --val-obs-counts 1,2,3,5,10,20,30,50,100,150,200,300 \
  --epochs 400 --steps-per-epoch 250 --batch-size 256 \
  --hidden-size 128 --num-layers 2 --base-channels 32 \
  --random-wind --wind-dir-weight 0.02 \
  --plot --sample-plot \
  --out-dir runs/gru_source_full
```

Train the RSSM-prefix estimator. This keeps the GRU-style accumulating
deterministic state, adds a stochastic latent state with prior/posterior KL,
and decodes the resulting belief state through the same CNN heads:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.training.train_rssm_source \
  --device cuda:1 \
  --grid-size 64 \
  --source-margin-frac 0.0 \
  --obs-counts 1:300 \
  --val-obs-counts 1,2,3,5,10,20,30,50,100,150,200,300 \
  --epochs 400 --steps-per-epoch 250 --batch-size 128 \
  --deter-size 192 --stoch-size 32 --hidden-size 192 --base-channels 32 \
  --prefix-samples 8 --kl-weight 0.1 --free-nats 1.0 \
  --eval-samples 4 \
  --plot --sample-plot \
  --out-dir runs/rssm_source_full
```

Compare image-CNN and set-transformer training metrics:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.evaluation.compare_source_model_metrics \
  --run image=runs/image_source_resnet/metrics.csv \
  --run set=runs/set_source_transformer/metrics.csv \
  --out-dir runs/source_model_comparison
```

Compare direct ResNet, set-transformer, ResNet-diffusion, GRU-prefix, and
RSSM-prefix estimators on shared random observation streams:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.evaluation.compare_resnet_set_diffusion \
  --resnet-checkpoint runs/image_source_resnet_full/best.pt \
  --set-checkpoint runs/set_source_transformer_full/best.pt \
  --diffusion-checkpoint runs/resnet_diffusion_source_full/best.pt \
  --gru-checkpoint runs/gru_source_full/best.pt \
  --rssm-checkpoint runs/rssm_source_full/best.pt \
  --models resnet,set_transformer,resnet_diffusion,gru,rssm \
  --device cuda:1 \
  --obs-counts 5,10,20,30,50,100,150,200,300 \
  --scenarios nominal,edge,center,low_q,high_q,low_diff,high_diff,short_t,long_t,high_noise \
  --batches 30 --batch-size 256 \
  --success-radius 2.0 --entropy-threshold 0.4 \
  --diffusion-sample-steps 25 --diffusion-samples 1 \
  --rssm-samples 4 \
  --plot --gif \
  --gif-scenarios nominal,edge,high_noise \
  --gif-samples 3 --gif-max-observations 150 --gif-every 3 \
  --gif-dpi 100 --gif-fps 8 \
  --out-dir runs/resnet_set_diffusion_compare_full
```

Compare the trained image estimator with PF and SVGD while random
observations accumulate one by one:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.evaluation.compare_image_pf_svgd \
  --checkpoint runs/image_source_resnet_gn/best.pt \
  --device cuda:1 \
  --num-envs 32 --particles 512 --steps 100 \
  --svgd-iters 5 --svgd-lr 0.005 \
  --plot --gif --gif-every 1 \
  --out-dir runs/image_pf_svgd_compare
```

Sweep PF/SVGD prior mismatch while keeping the learned image estimator on the
same observation stream:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.evaluation.sweep_prior_error_image_pf_svgd \
  --checkpoint runs/image_source_resnet_gn/best.pt \
  --device cuda:1 \
  --num-envs 32 --particles 512 --steps 100 \
  --svgd-iters 5 --svgd-lr 0.005 \
  --levels 0,0.1,0.25,0.5,0.75,1.0 \
  --perturb gas_d,gas_t,env_sig \
  --repeats 3 --plot \
  --out-dir runs/prior_error_image_pf_svgd
```

Run active mobile sensing from `(0, 0)` and compare learned policies with
PF-driven policies:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.active.active_search_image \
  --checkpoint runs/image_source_resnet_full/best.pt \
  --device cuda:1 \
  --num-envs 32 --steps 80 --step-size 3 \
  --policies uncertainty,posterior,random,gradient,pf_posterior,pf_uncertainty \
  --particles 512 \
  --plot --no-gui --gif \
  --out-dir runs/active_search_image_full_pf
```

Compare ResNet, set-transformer, GRU, PF, and the estimator-free gradient
follower with utility-based action selection. The utility mixes source-posterior
exploitation, uncertainty-driven exploration, and travel cost:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.active.active_search_image \
  --checkpoint runs/image_source_resnet_full/best.pt \
  --set-checkpoint runs/set_source_transformer_full/best.pt \
  --gru-checkpoint runs/gru_source_full/best.pt \
  --device cuda:1 \
  --num-envs 32 --steps 150 --step-size 3 \
  --policies resnet_utility,transformer_utility,gru_utility,pf_utility,gradient \
  --source-weight 1.0 --uncertainty-weight 1.0 --distance-weight 2.0 \
  --particles 512 --pf-utility-chunk-size 512 \
  --plot --no-gui --gif \
  --out-dir runs/active_search_utility_four_models
```

Run the same utility comparison across multiple source/noise/wind
difficulty scenarios. The true simulator noise changes by scenario, while the
PF likelihood noise stays fixed at the nominal values. Wind scenarios include
expected wind, known rotated wind, and rotated wind that PF still interprets as
the checkpoint wind. A separate GIF is saved for every scenario under `gifs/`;
with `--gif-all-envs`, each environment/source also gets its own GIF whose lower
plot is the shown source error:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.active.active_search_scenarios \
  --checkpoint runs/image_source_resnet_full/best.pt \
  --set-checkpoint runs/set_source_transformer_full/best.pt \
  --gru-checkpoint runs/gru_source_full/best.pt \
  --device cuda:1 \
  --scenarios all \
  --num-envs 32 --steps 150 --step-size 3 \
  --policies resnet_utility,transformer_utility,gru_utility,pf_utility,gradient \
  --source-weight 1.0 --uncertainty-weight 1.0 --distance-weight 2.0 \
  --base-env-sig 0.4 --base-sensor-sig-m 0.2 \
  --pf-env-sig 0.4 --pf-sensor-sig-m 0.2 \
  --pf-wind-mode scenario \
  --particles 512 --pf-utility-chunk-size 512 \
  --plot --gif --gif-every 3 \
  --out-dir runs/active_search_scenarios_four_models
```

For a wind-only comparison:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.active.active_search_scenarios \
  --checkpoint runs/image_source_resnet_full/best.pt \
  --set-checkpoint runs/set_source_transformer_full/best.pt \
  --gru-checkpoint runs/gru_source_full/best.pt \
  --device cuda:1 \
  --scenarios wind_expected,wind_known_30deg,wind_mismatch_30deg,wind_mismatch_60deg \
  --num-envs 32 --steps 150 --step-size 3 \
  --policies resnet_utility,transformer_utility,gru_utility,pf_utility,gradient \
  --base-env-sig 0.4 --base-sensor-sig-m 0.2 \
  --pf-env-sig 0.4 --pf-sensor-sig-m 0.2 \
  --pf-wind-mode scenario \
  --particles 512 --pf-utility-chunk-size 512 \
  --plot --gif --gif-all-envs --gif-every 3 \
  --out-dir runs/active_search_wind_four_models
```

Run the same ResNet, set-transformer, GRU, and PF comparison without mobile
robot motion. This version simply adds random sensor locations over time, then
plots and animates how each estimator converges as observations accumulate:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.evaluation.random_sensing_scenarios \
  --checkpoint runs/image_source_resnet_full/best.pt \
  --set-checkpoint runs/set_source_transformer_full/best.pt \
  --gru-checkpoint runs/gru_source_full/best.pt \
  --device cuda:1 \
  --scenarios wind_expected,wind_known_30deg,wind_mismatch_30deg,wind_mismatch_60deg \
  --gif-scenarios wind_expected,wind_mismatch_30deg,wind_mismatch_60deg \
  --num-envs 32 --steps 150 --obs-per-step 1 \
  --models resnet,set_transformer,gru,pf \
  --base-env-sig 0.4 --base-sensor-sig-m 0.2 \
  --pf-env-sig 0.4 --pf-sensor-sig-m 0.2 \
  --pf-wind-mode scenario \
  --particles 512 \
  --plot --gif --gif-all-envs --gif-every 3 \
  --out-dir runs/random_sensing_wind_four_models
```

Run a focused ResNet-vs-PF stress suite for active mobile sensing, with the
estimator-free gradient follower as a sanity-check baseline. This keeps PF
ideal as one case, then adds noise mismatch, wind mismatch, and combined
noise+wind mismatch cases where PF's assumed likelihood/wind stay nominal:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.active.active_resnet_pf_stress \
  --checkpoint runs/image_source_resnet_wind/best.pt \
  --device cuda:1 \
  --scenarios pf_ideal,pf_noise_x2,pf_noise_x3,pf_wind_30deg,pf_wind_60deg,pf_noise_x2_wind_30deg,pf_noise_x3_wind_60deg \
  --num-envs 32 --steps 150 --step-size 3 \
  --policies resnet_utility,pf_utility,gradient \
  --base-env-sig 0.4 --base-sensor-sig-m 0.2 \
  --pf-env-sig 0.4 --pf-sensor-sig-m 0.2 \
  --pf-wind-mode scenario \
  --particles 512 --pf-utility-chunk-size 512 \
  --plot --gif --gif-every 3 \
  --out-dir runs/active_resnet_pf_stress
```

Run the same stress suite for random sensing accumulation, without robot motion
or action selection:

```bash
conda run --no-capture-output -n ste-svgd python -m ste_torch.evaluation.random_resnet_pf_stress \
  --checkpoint runs/image_source_resnet_wind/best.pt \
  --device cuda:1 \
  --scenarios pf_ideal,pf_noise_x2,pf_noise_x3,pf_wind_30deg,pf_wind_60deg,pf_noise_x2_wind_30deg,pf_noise_x3_wind_60deg \
  --gif-scenarios pf_ideal,pf_noise_x3,pf_wind_60deg,pf_noise_x3_wind_60deg \
  --num-envs 32 --steps 150 --obs-per-step 1 \
  --models resnet,pf \
  --base-env-sig 0.4 --base-sensor-sig-m 0.2 \
  --pf-env-sig 0.4 --pf-sensor-sig-m 0.2 \
  --pf-wind-mode scenario \
  --particles 512 \
  --plot --gif --gif-every 3 \
  --out-dir runs/random_resnet_pf_stress
```

PF/SVGD outputs are written to `runs/pf_svgd/metrics.csv` and, with
`--plot`, `runs/pf_svgd/metrics.png`. Image training writes `metrics.csv`,
`best.pt`, `last.pt`, and optional PNG plots under its `--out-dir`.

Notes:

- The hidden source is `(x, y, q)`. The nuisance parameters `gas_d`, `gas_t`,
  and wind statistics are generated by the environment and given to the
  estimators, matching the original `gym_ste_v2` particle filter assumption.
- `--sensor-mode random` samples random sensing coordinates every step.
- `--sensor-mode grid --grid-size 4` observes a persistent 4x4 sensor grid
  every step, giving 16 simultaneous measurements per environment. By default
  sensors are placed at the original-style edge-inclusive coordinates. Use
  `--grid-layout centers` for cell-center sensors.
- The default `--compat gym` keeps the original `gym_ste_v2` PF likelihood:
  particle plume prediction has no `conc_eps` clipping and the Gaussian
  prefactor uses `sigma^2`. Use `--compat matched` for a standard Gaussian
  likelihood matched to the measurement model.
- Grid mode shares one wind sensor reading across the 16 simultaneous sensors
  by default. Pass `--grid-independent-wind` to sample wind noise per sensor.
- PF and SVGD use the same Torch likelihood so the comparison is mostly about
  estimator behavior.
- SVGD runs in an unconstrained logit parameterization with Adam-style adaptive
  SVGD steps and reports a posterior-weighted particle estimate by default.
  `svgd_mean_*`, `svgd_map_*`, and `svgd_weighted_*` columns are also logged.
- By default SVGD analytically updates `q` from the observation history for each
  `(x, y)` particle using the plume model's near-linear dependence on source
  strength. In this mode SVGD transports only `(x, y)` so the irrelevant
  auxiliary `q` coordinate does not distort the kernel. Pass `--svgd-sample-q`
  to transport `q` as a normal SVGD dimension.
- SVGD updates use average log likelihood by default to keep gradient scale
  stable as observations accumulate. Pass `--svgd-sum-logp` to use the raw
  summed log posterior gradient.
- `train_image_source_resnet` follows the DSTE paper's sparse raster input
  convention for gas observations: negative readings are clipped, measurements
  become `log(raw + 1)`, and unobserved cells are set to `-1`. Because the wind
  is fixed in this project, wind channels are omitted; the input channels are
  gas log image, observed-cell mask, and valid-region mask.
- `--source-margin-frac` controls the source prior used for synthetic training
  and evaluation environments. The historical/default value `0.2` restricts the
  source to the central 60% of the 60x60 domain, i.e. roughly `[12, 48]` meters
  in both axes. Use `--source-margin-frac 0.0` and retrain if edge/corner
  sources should be possible.
- The model uses a ResNet-style encoder with dense decoders. It keeps the
  paper's stabilizing auxiliary structure by predicting the log concentration
  field with Gaussian log-variance, then predicts a categorical source
  posterior over grid cells and `log(q)` with Gaussian log-variance. Pass
  `--no-conc-aux` to train the direct source-only variant.
- `train_set_source_transformer` uses the same output heads and loss, but its
  input is the unordered observation set `(x, y, log measurement)` rather than a
  rasterized observation image. The transformer embeds the set and a dense
  decoder reconstructs source posterior and concentration uncertainty maps.
- `train_image_source_resnet`, `train_set_source_transformer`, and
  `train_gru_source` now support randomized wind during synthetic training.
  By default `--random-wind` samples wind direction over
  `--wind-phi-min-deg` to `--wind-phi-max-deg` and wind speed over
  `--wind-speed-min` to `--wind-speed-max`. The models still do not receive
  wind as an input; instead they have an auxiliary wind-direction decoder
  trained with `--wind-dir-weight`, predicting `[cos(phi), sin(phi)]` from the
  learned latent representation. Metrics include wind direction MAE/RMSE in
  degrees when that target is present.
- The CNN uses GroupNorm rather than BatchNorm because sparse observation
  counts change the input statistics heavily between batches and validation
  modes.
- `metrics.csv` and the plots include localization/strength errors and
  uncertainty proxies such as normalized source-posterior entropy, predicted
  log-q sigma, and concentration NLL.
- The paper samples sensor counts uniformly from `{5, 10, ..., 300}`. This
  repo defaults to the requested sparse curriculum `{5, 10, ..., 30}` and plots
  performance by observation count; extend `--obs-counts` if you want to test
  the paper's larger-count regime.
- `compare_image_pf_svgd` fixes the simulator wind to the checkpoint's image
  config by default, because the image model has no wind input channel. Pass
  `--random-wind` only when intentionally testing that out-of-distribution case.
  It writes `metrics.csv`, `metrics.png`, and `convergence.gif`. This script
  uses the summed SVGD log posterior by default so the particle approximation
  can concentrate as observations accumulate; pass `--svgd-average-logp` to
  recover the tempered/older behavior.
- `sweep_prior_error_image_pf_svgd` perturbs only the model assumptions used by
  PF/SVGD (`gas_d`, `gas_t`, `env_sig`, optionally `wind_phi` and
  `wind_speed`). The true simulator and the learned image model see the same
  observations at every error level, so the image curve visualizes robustness
  to these unavailable prior parameters.
- `active_search_image` supports learned policies (`uncertainty`,
  `posterior`, `utility`, `random`) and model-prefixed forms such as
  `resnet_utility`, `transformer_utility`, and `gru_utility`, plus PF-driven
  policies (`pf_posterior`, `pf_uncertainty`, `pf_utility`) and an
  estimator-free `gradient` baseline. The gradient baseline follows a local
  concentration-gradient estimate fit from recent noisy observations and uses
  the highest measured point as its display-only source estimate. The `utility`
  policies mix exploitation toward the source posterior, exploration toward
  uncertain/informative regions, and travel-cost penalties. PF utility uses
  particle predictive measurement variance as the information proxy. The PF
  policies use true `gas_d/gas_t` and fixed known wind by default, so they are a
  model-based baseline for action selection.
- Learned source locations default to the posterior peak/MAP grid cell
  (`--neural-estimator map`) rather than the posterior mean. Pass
  `--neural-estimator expected` when you intentionally want the probability
  weighted average.
- `active_search_scenarios` logs both true and PF-assumed wind direction.
  `--pf-wind-mode scenario` uses the encoded wind assumption for each scenario,
  so `wind_known_30deg` gives PF the rotated wind while
  `wind_mismatch_30deg` and `wind_mismatch_60deg` keep PF at the expected
  checkpoint wind. It writes `active_scenario_wind_mismatch.png` in addition to
  the general and noise plots.
- `random_sensing_scenarios` uses the same source/noise/wind scenarios as the
  active-search sweep, but there is no action policy or robot trajectory. Every
  step adds `--obs-per-step` random sensing locations to the same hidden source.
  GIF lower panels show the displayed source's error, not the batch RMSE.
- `active_resnet_pf_stress` is a focused active-search stress suite for the
  wind-trained ResNet, PF, and the estimator-free gradient follower.
  `random_resnet_pf_stress` is the corresponding random-sensing suite for
  ResNet and PF. The `pf_ideal`
  scenario gives PF matching noise/wind assumptions; `pf_noise_*`,
  `pf_wind_*`, and `pf_noise_*_wind_*` progressively break those assumptions
  while keeping the learned estimator on the same observations.
