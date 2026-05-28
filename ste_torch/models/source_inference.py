from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from typing import Any

import torch

from ..core.gas import GasModelConfig
from ..core.io_utils import checkpoint_args
from ..data.image_data import ImageObservationConfig, parse_obs_counts, rasterize_observation_image
from .diffusion_source import ResNetDiffusionSource
from .gru_source import GRUSourceEstimator
from .resnet_source import SourcePrediction, SourceResNet
from .rssm_source import RSSMSourceEstimator
from .set_transformer_source import SetSourceTransformer


DEFAULT_ENTROPY_THRESHOLD = 0.4


@contextmanager
def _legacy_checkpoint_modules():
    """Temporarily expose old module names used by pre-refactor checkpoints."""
    from ..core import env as core_env
    from ..core import gas as core_gas
    from ..core import io_utils as core_io_utils
    from ..core import metrics as core_metrics
    from ..data import image_data as data_image_data
    from ..inference import estimators as inference_estimators
    from . import diffusion_source as model_diffusion_source
    from . import gru_source as model_gru_source
    from . import resnet_source as model_resnet_source
    from . import rssm_source as model_rssm_source
    from . import set_transformer_source as model_set_transformer_source

    aliases = {
        "ste_torch.env": core_env,
        "ste_torch.gas": core_gas,
        "ste_torch.io_utils": core_io_utils,
        "ste_torch.metrics": core_metrics,
        "ste_torch.image_data": data_image_data,
        "ste_torch.estimators": inference_estimators,
        "ste_torch.diffusion_source": model_diffusion_source,
        "ste_torch.gru_source": model_gru_source,
        "ste_torch.resnet_source": model_resnet_source,
        "ste_torch.rssm_source": model_rssm_source,
        "ste_torch.set_transformer_source": model_set_transformer_source,
    }
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in aliases}
    sys.modules.update(aliases)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    with _legacy_checkpoint_modules():
        return torch.load(path, map_location=device, weights_only=False)


def _load_with_optional_wind_head(model: torch.nn.Module, state_dict: dict[str, torch.Tensor], *, label: str) -> None:
    result = model.load_state_dict(state_dict, strict=False)
    missing = [key for key in result.missing_keys if not key.startswith("wind_head.")]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"Could not load checkpoint into {label}. "
            f"missing={missing}, unexpected={list(result.unexpected_keys)}"
        )


def load_image_model(path: Path, device: torch.device) -> tuple[SourceResNet, ImageObservationConfig, dict[str, Any]]:
    checkpoint = _load_checkpoint(path, device)
    args = checkpoint_args(checkpoint)
    image_cfg = checkpoint.get("image_config")
    if not isinstance(image_cfg, ImageObservationConfig):
        image_cfg = ImageObservationConfig(grid_size=int(args.get("grid_size", 64)))
    model = SourceResNet(
        in_channels=image_cfg.channels,
        base_channels=int(args.get("base_channels", 32)),
    ).to(device)
    try:
        _load_with_optional_wind_head(model, checkpoint["model"], label="SourceResNet")
    except RuntimeError as exc:
        raise RuntimeError(
            "Could not load checkpoint into SourceResNet. "
            "If this is an older BatchNorm checkpoint, retrain with the current GroupNorm model."
        ) from exc
    model.eval()
    return model, image_cfg, args


def load_resnet_gas_config(path: Path, image_cfg: ImageObservationConfig, device: torch.device) -> GasModelConfig:
    checkpoint = _load_checkpoint(path, device)
    gas_cfg = checkpoint.get("gas_config")
    if isinstance(gas_cfg, GasModelConfig):
        return gas_cfg
    return GasModelConfig(
        court_lx=image_cfg.court_lx,
        court_ly=image_cfg.court_ly,
        source_margin_frac=image_cfg.source_margin_frac,
    )


def load_set_model(
    path: Path,
    device: torch.device,
) -> tuple[SetSourceTransformer, ImageObservationConfig, GasModelConfig, list[int], dict[str, Any]]:
    checkpoint = _load_checkpoint(path, device)
    args = checkpoint_args(checkpoint)
    image_cfg = checkpoint.get("image_config")
    if not isinstance(image_cfg, ImageObservationConfig):
        image_cfg = ImageObservationConfig(
            grid_size=int(args.get("grid_size", 64)),
            source_margin_frac=float(args.get("source_margin_frac", 0.2)),
        )
    gas_cfg = checkpoint.get("gas_config")
    if not isinstance(gas_cfg, GasModelConfig):
        gas_cfg = GasModelConfig(source_margin_frac=image_cfg.source_margin_frac)
    obs_counts = parse_obs_counts(checkpoint.get("obs_counts", args.get("obs_counts", "5,10,20,30,50,100,200,300")))
    model = SetSourceTransformer(
        grid_size=image_cfg.grid_size,
        court_lx=image_cfg.court_lx,
        court_ly=image_cfg.court_ly,
        d_model=int(args.get("d_model", 128)),
        num_layers=int(args.get("num_layers", 4)),
        num_heads=int(args.get("num_heads", 4)),
        base_channels=int(args.get("base_channels", 32)),
        dropout=float(args.get("dropout", 0.1)),
        log_measure_scale=float(args.get("log_measure_scale", 8.0)),
    ).to(device)
    _load_with_optional_wind_head(model, checkpoint["model"], label="SetSourceTransformer")
    model.eval()
    return model, image_cfg, gas_cfg, obs_counts, args


def load_diffusion_model(
    path: Path,
    device: torch.device,
) -> tuple[ResNetDiffusionSource, ImageObservationConfig, GasModelConfig, list[int], dict[str, Any]]:
    checkpoint = _load_checkpoint(path, device)
    args = checkpoint_args(checkpoint)
    image_cfg = checkpoint.get("image_config")
    if not isinstance(image_cfg, ImageObservationConfig):
        image_cfg = ImageObservationConfig(
            grid_size=int(args.get("grid_size", 64)),
            source_margin_frac=float(args.get("source_margin_frac", 0.2)),
        )
    gas_cfg = checkpoint.get("gas_config")
    if not isinstance(gas_cfg, GasModelConfig):
        gas_cfg = GasModelConfig(source_margin_frac=image_cfg.source_margin_frac)
    obs_counts = parse_obs_counts(checkpoint.get("obs_counts", args.get("obs_counts", "5,10,20,30,50,100,200,300")))
    model = ResNetDiffusionSource(
        in_channels=image_cfg.channels,
        grid_size=image_cfg.grid_size,
        base_channels=int(args.get("base_channels", 32)),
        timesteps=int(args.get("timesteps", 100)),
        heatmap_sigma_cells=float(args.get("heatmap_sigma_cells", 1.5)),
        conc_scale=float(args.get("conc_scale", 8.0)),
        loc_logit_scale=float(args.get("loc_logit_scale", 10.0)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, image_cfg, gas_cfg, obs_counts, args


def load_gru_model(
    path: Path,
    device: torch.device,
) -> tuple[GRUSourceEstimator, ImageObservationConfig, GasModelConfig, list[int], dict[str, Any]]:
    checkpoint = _load_checkpoint(path, device)
    args = checkpoint_args(checkpoint)
    image_cfg = checkpoint.get("image_config")
    if not isinstance(image_cfg, ImageObservationConfig):
        image_cfg = ImageObservationConfig(
            grid_size=int(args.get("grid_size", 64)),
            source_margin_frac=float(args.get("source_margin_frac", 0.2)),
        )
    gas_cfg = checkpoint.get("gas_config")
    if not isinstance(gas_cfg, GasModelConfig):
        gas_cfg = GasModelConfig(source_margin_frac=image_cfg.source_margin_frac)
    obs_counts = parse_obs_counts(checkpoint.get("obs_counts", args.get("obs_counts", "1:300")))
    model = GRUSourceEstimator(
        grid_size=image_cfg.grid_size,
        court_lx=image_cfg.court_lx,
        court_ly=image_cfg.court_ly,
        hidden_size=int(args.get("hidden_size", 128)),
        num_layers=int(args.get("num_layers", 2)),
        base_channels=int(args.get("base_channels", 32)),
        dropout=float(args.get("dropout", 0.1)),
        log_measure_scale=float(args.get("log_measure_scale", 8.0)),
        bidirectional=bool(args.get("bidirectional", False)),
    ).to(device)
    _load_with_optional_wind_head(model, checkpoint["model"], label="GRUSourceEstimator")
    model.eval()
    return model, image_cfg, gas_cfg, obs_counts, args


def load_rssm_model(
    path: Path,
    device: torch.device,
) -> tuple[RSSMSourceEstimator, ImageObservationConfig, GasModelConfig, list[int], dict[str, Any]]:
    checkpoint = _load_checkpoint(path, device)
    args = checkpoint_args(checkpoint)
    image_cfg = checkpoint.get("image_config")
    if not isinstance(image_cfg, ImageObservationConfig):
        image_cfg = ImageObservationConfig(
            grid_size=int(args.get("grid_size", 64)),
            source_margin_frac=float(args.get("source_margin_frac", 0.2)),
        )
    gas_cfg = checkpoint.get("gas_config")
    if not isinstance(gas_cfg, GasModelConfig):
        gas_cfg = GasModelConfig(source_margin_frac=image_cfg.source_margin_frac)
    obs_counts = parse_obs_counts(checkpoint.get("obs_counts", args.get("obs_counts", "1:300")))
    model = RSSMSourceEstimator(
        grid_size=image_cfg.grid_size,
        court_lx=image_cfg.court_lx,
        court_ly=image_cfg.court_ly,
        deter_size=int(args.get("deter_size", 192)),
        stoch_size=int(args.get("stoch_size", 32)),
        hidden_size=int(args.get("hidden_size", 192)),
        base_channels=int(args.get("base_channels", 32)),
        dropout=float(args.get("dropout", 0.1)),
        min_std=float(args.get("min_std", 0.1)),
        log_measure_scale=float(args.get("log_measure_scale", 8.0)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, image_cfg, gas_cfg, obs_counts, args


@torch.no_grad()
def neural_estimate(
    pred: SourcePrediction,
    cfg: ImageObservationConfig,
    *,
    mode: str = "map",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, height, width = pred.loc_logits.shape
    probs = pred.loc_logits.flatten(1).softmax(dim=1)
    idx = torch.arange(height * width, device=pred.loc_logits.device, dtype=pred.loc_logits.dtype)
    if mode == "map":
        map_idx = probs.argmax(dim=1)
        x = (torch.remainder(map_idx, width).to(pred.loc_logits.dtype) + 0.5) * cfg.court_lx / width
        y = (torch.div(map_idx, width, rounding_mode="floor").to(pred.loc_logits.dtype) + 0.5) * cfg.court_ly / height
    else:
        xs = (torch.remainder(idx, width) + 0.5) * cfg.court_lx / width
        ys = (torch.div(idx, width, rounding_mode="floor") + 0.5) * cfg.court_ly / height
        x = torch.sum(probs * xs[None, :], dim=1)
        y = torch.sum(probs * ys[None, :], dim=1)
    q = torch.exp(pred.log_q_mu).clamp_max(1e6) - 1.0
    estimate = torch.stack([x, y, q], dim=-1)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
    norm_entropy = entropy / torch.log(torch.as_tensor(float(height * width), device=pred.loc_logits.device))
    return estimate, probs.view(batch_size, height, width), norm_entropy


@torch.no_grad()
def posterior_spatial_sigma(probs: torch.Tensor, cfg: ImageObservationConfig) -> torch.Tensor:
    _, height, width = probs.shape
    idx = torch.arange(height * width, device=probs.device, dtype=probs.dtype)
    xs = (torch.remainder(idx, width) + 0.5) * cfg.court_lx / width
    ys = (torch.div(idx, width, rounding_mode="floor") + 0.5) * cfg.court_ly / height
    flat = probs.flatten(1)
    mean_x = torch.sum(flat * xs[None, :], dim=1)
    mean_y = torch.sum(flat * ys[None, :], dim=1)
    var = torch.sum(flat * ((xs[None, :] - mean_x[:, None]).square() + (ys[None, :] - mean_y[:, None]).square()), dim=1)
    return torch.sqrt(var.clamp_min(0.0))


@torch.no_grad()
def predict_image_model(
    model: SourceResNet,
    cfg: ImageObservationConfig,
    sensor_xy: torch.Tensor,
    measurement: torch.Tensor,
    *,
    mode: str = "map",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image = rasterize_observation_image(cfg, sensor_xy, measurement)
    return neural_estimate(model(image), cfg, mode=mode)


@torch.no_grad()
def predict_set_model(
    model: SetSourceTransformer,
    cfg: ImageObservationConfig,
    sensor_xy: torch.Tensor,
    measurement: torch.Tensor,
    *,
    mode: str = "map",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return neural_estimate(model(sensor_xy, measurement), cfg, mode=mode)


@torch.no_grad()
def predict_diffusion_model(
    model: ResNetDiffusionSource,
    cfg: ImageObservationConfig,
    sensor_xy: torch.Tensor,
    measurement: torch.Tensor,
    *,
    mode: str = "map",
    sample_steps: int = 25,
    samples: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image = rasterize_observation_image(cfg, sensor_xy, measurement)
    pred = model.predict(image, sample_steps=sample_steps, samples=samples)
    return neural_estimate(pred, cfg, mode=mode)


@torch.no_grad()
def predict_gru_model(
    model: GRUSourceEstimator,
    cfg: ImageObservationConfig,
    sensor_xy: torch.Tensor,
    measurement: torch.Tensor,
    *,
    mode: str = "map",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return neural_estimate(model(sensor_xy, measurement), cfg, mode=mode)


@torch.no_grad()
def predict_rssm_model(
    model: RSSMSourceEstimator,
    cfg: ImageObservationConfig,
    sensor_xy: torch.Tensor,
    measurement: torch.Tensor,
    *,
    mode: str = "map",
    samples: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return neural_estimate(model.predict(sensor_xy, measurement, samples=samples), cfg, mode=mode)
