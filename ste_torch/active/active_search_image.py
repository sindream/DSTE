from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from ..core.env import ParallelGasSourceEnv
from ..core.gas import GasModelConfig, gas_concentration
from ..core.io_utils import write_rows
from ..core.metrics import estimator_metrics
from ..data.image_data import ImageObservationConfig, rasterize_observation_image
from ..evaluation.compare_pf_svgd import resolve_device
from ..inference.estimators import TorchParticleFilter
from ..models.source_inference import DEFAULT_ENTROPY_THRESHOLD, load_gru_model, load_image_model, load_set_model, neural_estimate


def parse_policies(text: str) -> list[str]:
    policies = [item.strip() for item in text.split(",") if item.strip()]
    learned_actions = {"uncertainty", "posterior", "utility", "random"}
    learned_prefixes = {"resnet", "image", "transformer", "set", "gru"}
    valid = set(learned_actions) | {"gradient", "pf_posterior", "pf_uncertainty", "pf_utility"}
    valid.update(f"{prefix}_{action}" for prefix in learned_prefixes for action in learned_actions)
    unknown = set(policies) - valid
    if unknown:
        raise ValueError(f"unknown policies: {sorted(unknown)}")
    if not policies:
        raise ValueError("at least one policy is required")
    return policies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Active mobile sensing with the learned image source estimator."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/image_source_resnet_gn/best.pt"))
    parser.add_argument("--set-checkpoint", type=Path, default=Path("runs/set_source_transformer_full/best.pt"))
    parser.add_argument("--gru-checkpoint", type=Path, default=Path("runs/gru_source_full/best.pt"))
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--step-size", type=float, default=2.0)
    parser.add_argument("--start-x", type=float, default=0.0)
    parser.add_argument("--start-y", type=float, default=0.0)
    parser.add_argument("--policies", type=parse_policies, default=parse_policies("uncertainty,posterior,random,gradient"))
    parser.add_argument("--neural-estimator", choices=["expected", "map"], default="map")
    parser.add_argument("--source-weight", type=float, default=1.0)
    parser.add_argument("--uncertainty-weight", type=float, default=1.0)
    parser.add_argument("--distance-weight", type=float, default=2.0)
    parser.add_argument("--observed-penalty", type=float, default=0.25)
    parser.add_argument(
        "--gradient-window",
        type=int,
        default=30,
        help="Recent observations used by the estimator-free gradient-following baseline.",
    )
    parser.add_argument(
        "--gradient-density-sigma",
        type=float,
        default=5.0,
        help="Gaussian width in meters for the gradient baseline's display-only pseudo posterior.",
    )
    parser.add_argument(
        "--gradient-softmax-temp",
        type=float,
        default=3.0,
        help="Temperature applied to log measurements when fitting the gradient baseline.",
    )
    parser.add_argument(
        "--pf-utility-chunk-size",
        type=int,
        default=512,
        help="Number of candidate grid cells evaluated per chunk for PF predictive-variance utility.",
    )
    parser.add_argument("--success-radius", type=float, default=2.0)
    parser.add_argument(
        "--entropy-terminate",
        action="store_true",
        help="Terminate learned-estimator searches when normalized source posterior entropy falls below --entropy-threshold.",
    )
    parser.add_argument(
        "--pf-entropy-terminate",
        action="store_true",
        help="Also apply entropy termination to PF policies. Off by default because sparse particle grids are not calibrated like learned source maps.",
    )
    parser.add_argument(
        "--entropy-threshold",
        type=float,
        default=DEFAULT_ENTROPY_THRESHOLD,
        help="Normalized entropy threshold eta from the paper; terminate when H(pi_s) / log(N) <= eta.",
    )
    parser.add_argument(
        "--min-observations",
        type=int,
        default=1,
        help="Minimum observations before entropy termination is allowed.",
    )
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--pf-resample-fraction", type=float, default=0.5)
    parser.add_argument("--pf-jitter-scale", type=float, default=0.15)
    parser.add_argument("--compat", choices=["gym", "matched"], default="gym")
    parser.add_argument(
        "--random-wind",
        action="store_true",
        help="Keep simulator wind random instead of fixing it to the checkpoint wind. This is OOD for wind-free learned models.",
    )
    parser.add_argument(
        "--pf-wind-phi-deg",
        type=float,
        default=None,
        help="Override the PF assumed wind direction in degrees. By default PF uses the simulator wind.",
    )
    parser.add_argument(
        "--pf-wind-speed",
        type=float,
        default=None,
        help="Override the PF assumed wind speed. By default PF uses the simulator wind speed.",
    )
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/active_search_image"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--gui", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gui-env", type=int, default=0)
    parser.add_argument("--gui-every", type=int, default=1)
    parser.add_argument("--gui-stride", type=int, default=1)
    parser.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--gif-all-envs",
        action="store_true",
        help="Also write one multi-policy GIF per environment/source.",
    )
    parser.add_argument("--gif-fps", type=int, default=8)
    parser.add_argument("--gif-dpi", type=int, default=110)
    return parser.parse_args()


def policy_backend(policy: str) -> str:
    if policy == "gradient":
        return "gradient"
    if policy.startswith("pf_"):
        return "pf"
    if policy.startswith(("resnet_", "image_")):
        return "resnet"
    if policy.startswith(("transformer_", "set_")):
        return "set_transformer"
    if policy.startswith("gru_"):
        return "gru"
    return "resnet"


def policy_action(policy: str) -> str:
    for prefix in ("resnet_", "image_", "transformer_", "set_", "gru_"):
        if policy.startswith(prefix):
            return policy[len(prefix) :]
    return policy


def load_active_models(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, tuple[Any, ImageObservationConfig]], ImageObservationConfig]:
    models: dict[str, tuple[Any, ImageObservationConfig]] = {}
    resnet_model, image_cfg, _ = load_image_model(args.checkpoint, device)
    models["resnet"] = (resnet_model, image_cfg)
    backends = {policy_backend(policy) for policy in args.policies}
    if "set_transformer" in backends:
        set_model, set_cfg, _, _, _ = load_set_model(args.set_checkpoint, device)
        models["set_transformer"] = (set_model, set_cfg)
    if "gru" in backends:
        gru_model, gru_cfg, _, _, _ = load_gru_model(args.gru_checkpoint, device)
        models["gru"] = (gru_model, gru_cfg)
    return models, image_cfg


def grid_centers(cfg: ImageObservationConfig, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    xs = (torch.arange(cfg.grid_size, device=device, dtype=dtype) + 0.5) * (cfg.court_lx / cfg.grid_size)
    ys = (torch.arange(cfg.grid_size, device=device, dtype=dtype) + 0.5) * (cfg.court_ly / cfg.grid_size)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1)


def normalize_map(values: torch.Tensor) -> torch.Tensor:
    flat = values.flatten(1)
    v_min = flat.min(dim=1).values[:, None, None]
    v_max = flat.max(dim=1).values[:, None, None]
    return (values - v_min) / (v_max - v_min).clamp_min(1e-9)


def choose_targets(
    *,
    policy: str,
    pred,
    probs: torch.Tensor,
    obs_mask: torch.Tensor,
    robot_xy: torch.Tensor,
    centers: torch.Tensor,
    cfg: ImageObservationConfig,
    args: argparse.Namespace,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, height, width = probs.shape
    if policy == "random":
        target = torch.stack(
            [
                torch.rand(batch_size, device=robot_xy.device, dtype=robot_xy.dtype, generator=generator) * cfg.court_lx,
                torch.rand(batch_size, device=robot_xy.device, dtype=robot_xy.dtype, generator=generator) * cfg.court_ly,
            ],
            dim=-1,
        )
        score = torch.zeros_like(probs)
        return target, score

    posterior_score = probs / probs.flatten(1).max(dim=1).values[:, None, None].clamp_min(1e-12)
    conc_sigma = torch.exp(0.5 * pred.conc_logvar).clamp_max(1e6)
    sigma_score = normalize_map(conc_sigma)
    dist = torch.linalg.norm(centers[None, :, :, :] - robot_xy[:, None, None, :], dim=-1)
    court_diag = (cfg.court_lx**2 + cfg.court_ly**2) ** 0.5
    dist_norm = dist / court_diag

    if policy == "posterior":
        score = posterior_score
    elif policy == "utility":
        score = (
            args.source_weight * posterior_score
            + args.uncertainty_weight * sigma_score
            - args.distance_weight * dist_norm
        )
        score = torch.where(obs_mask > 0, score - args.observed_penalty, score)
        target_idx = score.flatten(1).argmax(dim=1)
        target_y = torch.div(target_idx, width, rounding_mode="floor")
        target_x = torch.remainder(target_idx, width)
        target = centers[target_y, target_x]
        return target, score
    else:
        score = args.uncertainty_weight * sigma_score + args.source_weight * posterior_score

    score = score * torch.exp(-args.distance_weight * dist_norm)
    score = torch.where(obs_mask > 0, score * args.observed_penalty, score)
    target_idx = score.flatten(1).argmax(dim=1)
    target_y = torch.div(target_idx, width, rounding_mode="floor")
    target_x = torch.remainder(target_idx, width)
    target = centers[target_y, target_x]
    return target, score


@torch.no_grad()
def pf_predictive_uncertainty_map(
    *,
    pf: TorchParticleFilter,
    centers: torch.Tensor,
    wind_phi: torch.Tensor,
    wind_speed: torch.Tensor,
    cfg: ImageObservationConfig,
    chunk_size: int,
) -> torch.Tensor:
    weights = torch.softmax(pf.log_weights, dim=1)
    particles = pf.particles
    batch_size = particles.shape[0]
    flat_centers = centers.reshape(-1, 2)
    values: list[torch.Tensor] = []
    chunk_size = max(1, int(chunk_size))
    for start in range(0, flat_centers.shape[0], chunk_size):
        xy = flat_centers[start : start + chunk_size]
        xy = xy[None, :, None, :].expand(batch_size, -1, 1, -1)
        pred = gas_concentration(
            xy,
            particles[:, None, :, :2],
            particles[:, None, :, 2],
            pf.gas_d[:, None, None],
            pf.gas_t[:, None, None],
            wind_phi[:, None, None],
            wind_speed[:, None, None],
            conc_eps=0.0 if pf.gym_compat else pf.config.conc_eps,
            clip=False if pf.gym_compat else True,
        )
        mean = (weights[:, None, :] * pred).sum(dim=-1)
        var = (weights[:, None, :] * (pred - mean[:, :, None]).square()).sum(dim=-1)
        values.append(torch.sqrt(var.clamp_min(0.0)))
    uncertainty = torch.cat(values, dim=1).view(batch_size, cfg.grid_size, cfg.grid_size)
    return normalize_map(torch.log1p(uncertainty))


@torch.no_grad()
def particle_density_map(particles_xy: torch.Tensor, weights: torch.Tensor, cfg: ImageObservationConfig) -> torch.Tensor:
    batch_size, particle_count, _ = particles_xy.shape
    grid_size = cfg.grid_size
    ix = torch.clamp((particles_xy[..., 0] / cfg.court_lx * grid_size).long(), 0, grid_size - 1)
    iy = torch.clamp((particles_xy[..., 1] / cfg.court_ly * grid_size).long(), 0, grid_size - 1)
    batch_idx = torch.arange(batch_size, device=particles_xy.device)[:, None].expand(batch_size, particle_count)
    flat_idx = batch_idx * grid_size * grid_size + iy * grid_size + ix
    flat_density = torch.zeros(batch_size * grid_size * grid_size, device=particles_xy.device, dtype=particles_xy.dtype)
    flat_density.scatter_add_(0, flat_idx.reshape(-1), weights.to(particles_xy.dtype).reshape(-1))
    density = flat_density.view(batch_size, grid_size, grid_size)
    return density / density.flatten(1).sum(dim=1).clamp_min(1e-12)[:, None, None]


@torch.no_grad()
def choose_pf_target(
    *,
    policy: str,
    pf: TorchParticleFilter,
    robot_xy: torch.Tensor,
    centers: torch.Tensor,
    wind_phi: torch.Tensor,
    wind_speed: torch.Tensor,
    cfg: ImageObservationConfig,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weights = torch.softmax(pf.log_weights, dim=1)
    particles_xy = pf.particles[:, :, :2]
    density = particle_density_map(particles_xy, weights, cfg)
    if policy == "pf_posterior":
        target = pf.estimate()[:, :2]
        return target, density, density

    if policy == "pf_utility":
        posterior_score = density / density.flatten(1).max(dim=1).values[:, None, None].clamp_min(1e-12)
        uncertainty_score = pf_predictive_uncertainty_map(
            pf=pf,
            centers=centers,
            wind_phi=wind_phi,
            wind_speed=wind_speed,
            cfg=cfg,
            chunk_size=args.pf_utility_chunk_size,
        )
        dist = torch.linalg.norm(centers[None, :, :, :] - robot_xy[:, None, None, :], dim=-1)
        court_diag = (cfg.court_lx**2 + cfg.court_ly**2) ** 0.5
        score = (
            args.source_weight * posterior_score
            + args.uncertainty_weight * uncertainty_score
            - args.distance_weight * dist / court_diag
        )
        target_idx = score.flatten(1).argmax(dim=1)
        target_y = torch.div(target_idx, cfg.grid_size, rounding_mode="floor")
        target_x = torch.remainder(target_idx, cfg.grid_size)
        target = centers[target_y, target_x]
        return target, density, score

    mean_xy = (weights[:, :, None] * particles_xy).sum(dim=1)
    court_diag = (cfg.court_lx**2 + cfg.court_ly**2) ** 0.5
    spread = torch.linalg.norm(particles_xy - mean_xy[:, None, :], dim=-1) / court_diag
    travel = torch.linalg.norm(particles_xy - robot_xy[:, None, :], dim=-1) / court_diag
    weight_score = weights / weights.max(dim=1).values[:, None].clamp_min(1e-12)
    particle_score = weight_score * (0.2 + spread) * torch.exp(-args.distance_weight * travel)
    idx = particle_score.argmax(dim=1)
    target = particles_xy[torch.arange(particles_xy.shape[0], device=particles_xy.device), idx]
    score_map = particle_density_map(particles_xy, particle_score.clamp_min(0.0), cfg)
    return target, density, score_map


@torch.no_grad()
def choose_gradient_target(
    *,
    hist_xy: torch.Tensor,
    hist_measurement: torch.Tensor,
    robot_xy: torch.Tensor,
    centers: torch.Tensor,
    cfg: ImageObservationConfig,
    args: argparse.Namespace,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, obs_count, _ = hist_xy.shape
    device = hist_xy.device
    dtype = hist_xy.dtype
    window = max(1, int(getattr(args, "gradient_window", 30)))
    local_xy = hist_xy[:, -window:]
    local_log_m = torch.log1p(hist_measurement[:, -window:].clamp_min(0.0))
    full_log_m = torch.log1p(hist_measurement.clamp_min(0.0))

    best_idx = full_log_m.argmax(dim=1)
    batch_idx = torch.arange(batch_size, device=device)
    best_xy = hist_xy[batch_idx, best_idx]
    best_measurement = hist_measurement[batch_idx, best_idx]

    temp = float(getattr(args, "gradient_softmax_temp", 3.0))
    weights = torch.softmax(local_log_m * temp, dim=1)
    mean_xy = (weights[:, :, None] * local_xy).sum(dim=1)
    mean_z = (weights * local_log_m).sum(dim=1)
    dx = local_xy - mean_xy[:, None, :]
    dz = local_log_m - mean_z[:, None]

    sxx = (weights * dx[..., 0].square()).sum(dim=1) + 1e-3
    syy = (weights * dx[..., 1].square()).sum(dim=1) + 1e-3
    sxy = (weights * dx[..., 0] * dx[..., 1]).sum(dim=1)
    sxz = (weights * dx[..., 0] * dz).sum(dim=1)
    syz = (weights * dx[..., 1] * dz).sum(dim=1)
    det = (sxx * syy - sxy.square()).clamp_min(1e-6)
    grad = torch.stack(
        [
            (sxz * syy - syz * sxy) / det,
            (syz * sxx - sxz * sxy) / det,
        ],
        dim=-1,
    )

    recent_delta = torch.zeros_like(robot_xy)
    recent_gain = torch.zeros(batch_size, device=device, dtype=dtype)
    if obs_count >= 2:
        recent_delta = hist_xy[:, -1] - hist_xy[:, -2]
        recent_gain = full_log_m[:, -1] - full_log_m[:, -2]
    climb_dir = torch.where(recent_gain[:, None] >= 0.0, recent_delta, -recent_delta)
    to_best = best_xy - robot_xy
    climb_norm = torch.linalg.norm(climb_dir, dim=-1)
    fallback_dir = torch.where(climb_norm[:, None] > 1e-4, climb_dir, to_best)

    grad_norm = torch.linalg.norm(grad, dim=-1)
    use_fallback = grad_norm < 1e-4
    if obs_count < 3:
        use_fallback = torch.ones_like(use_fallback)
    direction = torch.where(use_fallback[:, None], fallback_dir, grad)

    direction_norm = torch.linalg.norm(direction, dim=-1, keepdim=True)
    random_angle = 2.0 * torch.pi * torch.rand(batch_size, device=device, dtype=dtype, generator=generator)
    random_dir = torch.stack([torch.cos(random_angle), torch.sin(random_angle)], dim=-1)
    direction = torch.where(direction_norm > 1e-5, direction, random_dir)
    direction_norm = torch.linalg.norm(direction, dim=-1, keepdim=True).clamp_min(1e-6)
    unit_direction = direction / direction_norm
    target = robot_xy + unit_direction * float(args.step_size)
    target = torch.stack([target[:, 0].clamp(0.0, cfg.court_lx), target[:, 1].clamp(0.0, cfg.court_ly)], dim=-1)

    sigma = max(float(getattr(args, "gradient_density_sigma", 5.0)), 1e-3)
    dist2 = (centers[None, :, :, :] - best_xy[:, None, None, :]).square().sum(dim=-1)
    probs = torch.exp(-0.5 * dist2 / (sigma * sigma))
    probs = probs / probs.flatten(1).sum(dim=1).clamp_min(1e-12)[:, None, None]
    entropy = -(probs.flatten(1) * probs.flatten(1).clamp_min(1e-12).log()).sum(dim=1)
    entropy = entropy / torch.log(torch.as_tensor(float(cfg.grid_size * cfg.grid_size), device=device))

    court_diag = (cfg.court_lx**2 + cfg.court_ly**2) ** 0.5
    projection = ((centers[None, :, :, :] - robot_xy[:, None, None, :]) * unit_direction[:, None, None, :]).sum(dim=-1)
    projection = projection / court_diag
    best_bump = probs / probs.flatten(1).max(dim=1).values[:, None, None].clamp_min(1e-12)
    score = normalize_map(projection + 0.5 * best_bump)
    estimate = torch.stack([best_xy[:, 0], best_xy[:, 1], best_measurement], dim=-1)
    return estimate, probs, entropy, target, score


def move_toward(robot_xy: torch.Tensor, target_xy: torch.Tensor, step_size: float, cfg: ImageObservationConfig) -> torch.Tensor:
    delta = target_xy - robot_xy
    dist = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-9)
    step = torch.clamp(dist, max=step_size)
    robot_xy = robot_xy + delta / dist * step
    robot_xy = torch.stack(
        [
            robot_xy[:, 0].clamp(0.0, cfg.court_lx),
            robot_xy[:, 1].clamp(0.0, cfg.court_ly),
        ],
        dim=-1,
    )
    return robot_xy


def row_with_policy(policy: str, step: int, observations: int, metrics: dict[str, float], entropy: float, hit_rate: float) -> dict[str, float | int | str]:
    return {
        "policy": policy,
        "step": step,
        "observations": observations,
        "pos_rmse": metrics["pos_rmse"],
        "pos_mae": metrics["pos_mae"],
        "pos_median": metrics["pos_median"],
        "q_rmse": metrics["q_rmse"],
        "q_mae": metrics["q_mae"],
        "norm_entropy": entropy,
        "hit_rate": hit_rate,
    }


def add_termination_fields(
    row: dict[str, float | int | str],
    *,
    active_count: int,
    terminated_count: int,
    mean_observations: float,
) -> dict[str, float | int | str]:
    row["active_count"] = active_count
    row["terminated_count"] = terminated_count
    row["mean_observations"] = mean_observations
    return row


def downsample_map(values: torch.Tensor, stride: int) -> list[list[float]]:
    stride = max(1, int(stride))
    sampled = values[::stride, ::stride].detach().cpu()
    return [[round(float(v), 6) for v in row] for row in sampled]


def to_pairs(values: torch.Tensor) -> list[list[float]]:
    values = values.detach().cpu()
    return [[round(float(x), 4), round(float(y), 4)] for x, y in values]


def make_gui_frame(
    *,
    step: int,
    policy: str,
    cfg: ImageObservationConfig,
    gui_env: int,
    hist_xy: torch.Tensor,
    hist_measurement: torch.Tensor,
    robot_xy: torch.Tensor,
    target_xy: torch.Tensor,
    estimate: torch.Tensor,
    state: dict[str, torch.Tensor],
    probs: torch.Tensor,
    score: torch.Tensor,
    entropy: torch.Tensor,
    metrics: dict[str, float],
    stride: int,
    obs_counts: torch.Tensor | None = None,
    terminated: torch.Tensor | None = None,
    terminate_steps: torch.Tensor | None = None,
) -> dict[str, Any]:
    obs_count = int(hist_xy.shape[1])
    if obs_counts is not None:
        obs_count = max(0, min(obs_count, int(obs_counts[gui_env].detach().cpu())))
    obs_xy = hist_xy[gui_env, :obs_count]
    obs_measurement = hist_measurement[gui_env, :obs_count]
    obs = [
        [round(float(x), 4), round(float(y), 4), round(float(torch.log1p(m)), 5)]
        for (x, y), m in zip(obs_xy.detach().cpu(), obs_measurement.detach().cpu())
    ]
    is_terminated = bool(terminated[gui_env].detach().cpu()) if terminated is not None else False
    terminate_step = int(terminate_steps[gui_env].detach().cpu()) if terminate_steps is not None else 0
    return {
        "policy": policy,
        "step": step,
        "observations": obs_count,
        "terminated": is_terminated,
        "terminate_step": terminate_step if is_terminated else None,
        "robot": [round(float(v), 4) for v in robot_xy[gui_env].detach().cpu()],
        "target": [round(float(v), 4) for v in target_xy[gui_env].detach().cpu()],
        "estimate": [round(float(v), 4) for v in estimate[gui_env, :2].detach().cpu()],
        "true": [round(float(v), 4) for v in state["source_xy"][gui_env].detach().cpu()],
        "true_q": round(float(state["source_q"][gui_env].detach().cpu()), 4),
        "pred_q": round(float(estimate[gui_env, 2].detach().cpu()), 4),
        "gas_d": round(float(state["gas_d"][gui_env].detach().cpu()), 4),
        "gas_t": round(float(state["gas_t"][gui_env].detach().cpu()), 4),
        "pos_error": round(float(torch.linalg.norm(estimate[gui_env, :2] - state["source_xy"][gui_env]).detach().cpu()), 6),
        "q_abs_error": round(float((estimate[gui_env, 2] - state["source_q"][gui_env]).abs().detach().cpu()), 6),
        "entropy": round(float(entropy[gui_env].detach().cpu()), 6),
        "pos_rmse": round(float(metrics["pos_rmse"]), 6),
        "q_rmse": round(float(metrics["q_rmse"]), 6),
        "observations_xy_log": obs,
        "posterior": downsample_map(probs[gui_env], stride),
        "score": downsample_map(normalize_map(score)[gui_env], stride),
    }


def run_policy(
    *,
    args: argparse.Namespace,
    model,
    image_cfg: ImageObservationConfig,
    policy: str,
    device: torch.device,
    models: dict[str, tuple[Any, ImageObservationConfig]] | None = None,
    env_config: GasModelConfig | None = None,
    pf_config: GasModelConfig | None = None,
    env_modifier: Any | None = None,
    pf_wind_phi: float | torch.Tensor | None = None,
    pf_wind_speed: float | torch.Tensor | None = None,
) -> tuple[
    list[dict[str, float | int | str]],
    list[dict[str, Any]],
    dict[str, float | int | str],
    list[dict[str, float | int | str]],
    dict[int, list[dict[str, Any]]],
]:
    gas_cfg = env_config or GasModelConfig(
        court_lx=image_cfg.court_lx,
        court_ly=image_cfg.court_ly,
        source_margin_frac=image_cfg.source_margin_frac,
    )
    pf_gas_cfg = pf_config or gas_cfg
    env = ParallelGasSourceEnv(args.num_envs, config=gas_cfg, device=device, seed=args.seed)
    if not args.random_wind:
        env.wind_mean_phi = torch.full_like(env.wind_mean_phi, float(image_cfg.wind_phi))
        env.wind_mean_speed = torch.full_like(env.wind_mean_speed, float(image_cfg.wind_speed))
    if env_modifier is not None:
        env_modifier(env)
    state = env.true_state()
    dtype = state["source_xy"].dtype
    if pf_wind_phi is None:
        pf_assumed_wind_phi = env.wind_mean_phi.clone()
    else:
        pf_assumed_wind_phi = torch.as_tensor(pf_wind_phi, device=device, dtype=dtype)
        if pf_assumed_wind_phi.ndim == 0:
            phi_value = float(pf_assumed_wind_phi.detach().cpu())
            pf_assumed_wind_phi = torch.full_like(env.wind_mean_phi, phi_value)
        else:
            pf_assumed_wind_phi = pf_assumed_wind_phi.expand_as(env.wind_mean_phi).clone()
    pf_assumed_wind_phi = torch.remainder(pf_assumed_wind_phi, 2.0 * torch.pi)
    if pf_wind_speed is None:
        pf_assumed_wind_speed = env.wind_mean_speed.clone()
    else:
        pf_assumed_wind_speed = torch.as_tensor(pf_wind_speed, device=device, dtype=dtype)
        if pf_assumed_wind_speed.ndim == 0:
            speed_value = float(pf_assumed_wind_speed.detach().cpu())
            pf_assumed_wind_speed = torch.full_like(env.wind_mean_speed, speed_value)
        else:
            pf_assumed_wind_speed = pf_assumed_wind_speed.expand_as(env.wind_mean_speed).clone()
    pf_assumed_wind_speed = pf_assumed_wind_speed.clamp_min(0.0)
    centers = grid_centers(image_cfg, device, dtype)
    target_generator = torch.Generator(device=device)
    target_generator.manual_seed(args.seed + 5003)
    robot_xy = torch.tensor([args.start_x, args.start_y], device=device, dtype=dtype)[None, :].expand(args.num_envs, 2).clone()
    active = torch.ones(args.num_envs, device=device, dtype=torch.bool)
    terminated = torch.zeros(args.num_envs, device=device, dtype=torch.bool)
    obs_counts = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    terminate_steps = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    declared_estimate = torch.zeros(args.num_envs, 3, device=device, dtype=dtype)
    declared_entropy = torch.zeros(args.num_envs, device=device, dtype=dtype)
    declared_robot_xy = robot_xy.clone()

    rows: list[dict[str, float | int | str]] = []
    frames: list[dict[str, Any]] = []
    frames_by_env: dict[int, list[dict[str, Any]]] = (
        {env_index: [] for env_index in range(args.num_envs)} if args.gif_all_envs else {}
    )
    hist_xy: list[torch.Tensor] = []
    hist_measurement: list[torch.Tensor] = []
    gui_env = min(max(0, args.gui_env), args.num_envs - 1)
    backend = policy_backend(policy)
    action_policy = policy_action(policy)
    use_pf = backend == "pf"
    use_gradient = backend == "gradient"
    use_entropy_termination = args.entropy_terminate and (not use_gradient) and (not use_pf or args.pf_entropy_terminate)
    model_table = models or {"resnet": (model, image_cfg)}
    pf = None
    if use_pf:
        pf = TorchParticleFilter(
            args.num_envs,
            args.particles,
            state["gas_d"],
            state["gas_t"],
            config=pf_gas_cfg,
            seed=args.seed + 7001,
            gym_compat=args.compat == "gym",
            resample_fraction=args.pf_resample_fraction,
            jitter_scale=args.pf_jitter_scale,
        )
    last_estimate: torch.Tensor | None = None
    last_entropy: torch.Tensor | None = None
    last_robot_xy: torch.Tensor | None = None
    last_probs: torch.Tensor | None = None
    last_score: torch.Tensor | None = None

    for step in range(1, args.steps + 1):
        active_at_step = active.clone()
        xy = robot_xy[:, None, :]
        measurement = env.measure_at(xy)
        hist_xy.append(xy)
        hist_measurement.append(measurement)
        obs_counts = obs_counts + active_at_step.to(torch.long)
        hist_xy_tensor = torch.cat(hist_xy, dim=1)
        hist_measurement_tensor = torch.cat(hist_measurement, dim=1)
        if use_pf:
            assert pf is not None
            wind_phi = pf_assumed_wind_phi
            wind_speed = pf_assumed_wind_speed
            pf.update(xy, measurement, wind_phi[:, None], wind_speed[:, None])
            estimate = pf.estimate()
            target_xy, probs, score = choose_pf_target(
                policy=policy,
                pf=pf,
                robot_xy=robot_xy,
                centers=centers,
                wind_phi=wind_phi,
                wind_speed=wind_speed,
                cfg=image_cfg,
                args=args,
            )
            entropy = -(probs.flatten(1) * probs.flatten(1).clamp_min(1e-12).log()).sum(dim=1)
            entropy = entropy / torch.log(torch.as_tensor(float(image_cfg.grid_size * image_cfg.grid_size), device=device))
        elif use_gradient:
            estimate, probs, entropy, target_xy, score = choose_gradient_target(
                hist_xy=hist_xy_tensor,
                hist_measurement=hist_measurement_tensor,
                robot_xy=robot_xy,
                centers=centers,
                cfg=image_cfg,
                args=args,
                generator=target_generator,
            )
        else:
            active_model, active_cfg = model_table[backend]
            active_centers = centers if active_cfg.grid_size == image_cfg.grid_size else grid_centers(active_cfg, device, dtype)
            image = rasterize_observation_image(active_cfg, hist_xy_tensor, hist_measurement_tensor)
            obs_mask = image[:, 1]

            with torch.no_grad():
                if backend == "resnet":
                    pred = active_model(image)
                else:
                    pred = active_model(hist_xy_tensor, hist_measurement_tensor)
                estimate, probs, entropy = neural_estimate(pred, active_cfg, mode=args.neural_estimator)
                target_xy, score = choose_targets(
                    policy=action_policy,
                    pred=pred,
                    probs=probs,
                    obs_mask=obs_mask,
                    robot_xy=robot_xy,
                    centers=active_centers,
                    cfg=active_cfg,
                    args=args,
                    generator=target_generator,
                )

        if terminated.any() and last_probs is not None and last_score is not None:
            done_mask = terminated[:, None]
            estimate = torch.where(done_mask, declared_estimate, estimate)
            entropy = torch.where(terminated, declared_entropy, entropy)
            probs = torch.where(done_mask[:, :, None], last_probs, probs)
            score = torch.where(done_mask[:, :, None], last_score, score)
            target_xy = torch.where(done_mask, robot_xy, target_xy)

        if use_entropy_termination:
            can_terminate = active_at_step & (obs_counts >= args.min_observations)
            newly_terminated = can_terminate & (entropy <= args.entropy_threshold)
            if newly_terminated.any():
                declared_estimate[newly_terminated] = estimate[newly_terminated].detach()
                declared_entropy[newly_terminated] = entropy[newly_terminated].detach()
                declared_robot_xy[newly_terminated] = robot_xy[newly_terminated].detach()
                terminate_steps[newly_terminated] = step
                terminated = terminated | newly_terminated
                active = ~terminated

        eval_estimate = torch.where(terminated[:, None], declared_estimate, estimate)
        eval_entropy = torch.where(terminated, declared_entropy, entropy)
        display_target_xy = torch.where(terminated[:, None], robot_xy, target_xy)
        metrics = estimator_metrics(eval_estimate, state["source_xy"], state["source_q"])
        pos_err = torch.linalg.norm(eval_estimate[:, :2] - state["source_xy"], dim=-1)
        hit_rate = float((pos_err <= args.success_radius).to(dtype).mean().cpu())
        row = row_with_policy(
            policy,
            step,
            int(round(float(obs_counts.to(dtype).mean().cpu()))),
            metrics,
            float(eval_entropy.mean().cpu()),
            hit_rate,
        )
        rows.append(
            add_termination_fields(
                row,
                active_count=int(active.sum().cpu()),
                terminated_count=int(terminated.sum().cpu()),
                mean_observations=float(obs_counts.to(dtype).mean().cpu()),
            )
        )
        last_estimate = eval_estimate.detach()
        last_entropy = eval_entropy.detach()
        last_robot_xy = robot_xy.detach()
        last_probs = probs.detach()
        last_score = score.detach()

        should_store_frame = (args.gui or args.gif) and (step == 1 or step % args.gui_every == 0 or step == args.steps)
        if should_store_frame:
            frames.append(
                make_gui_frame(
                    step=step,
                    policy=policy,
                    cfg=image_cfg,
                    gui_env=gui_env,
                    hist_xy=hist_xy_tensor,
                    hist_measurement=hist_measurement_tensor,
                    robot_xy=robot_xy,
                    target_xy=display_target_xy,
                    estimate=eval_estimate,
                    state=state,
                    probs=probs,
                    score=score,
                    entropy=eval_entropy,
                    metrics=metrics,
                    stride=args.gui_stride,
                    obs_counts=obs_counts,
                    terminated=terminated,
                    terminate_steps=terminate_steps,
                )
            )
            if args.gif_all_envs:
                for env_index in range(args.num_envs):
                    frames_by_env[env_index].append(
                        make_gui_frame(
                            step=step,
                            policy=policy,
                            cfg=image_cfg,
                            gui_env=env_index,
                            hist_xy=hist_xy_tensor,
                            hist_measurement=hist_measurement_tensor,
                            robot_xy=robot_xy,
                            target_xy=display_target_xy,
                            estimate=eval_estimate,
                            state=state,
                            probs=probs,
                            score=score,
                            entropy=eval_entropy,
                            metrics=metrics,
                            stride=args.gui_stride,
                            obs_counts=obs_counts,
                            terminated=terminated,
                            terminate_steps=terminate_steps,
                        )
                    )

        if use_entropy_termination and not bool(active.any().cpu()):
            break

        next_robot_xy = move_toward(robot_xy, target_xy, args.step_size, image_cfg)
        robot_xy = torch.where(active[:, None], next_robot_xy, robot_xy)

    final = dict(rows[-1])
    path_len = args.step_size * max(0, args.steps - 1)
    final["path_length_nominal"] = path_len
    final["entropy_terminate"] = int(use_entropy_termination)
    final["entropy_threshold"] = args.entropy_threshold
    final["terminated_rate"] = float(terminated.to(dtype).mean().cpu()) if use_entropy_termination else 0.0
    final["timeout_count"] = int((~terminated).sum().cpu()) if use_entropy_termination else 0
    final["mean_terminate_step"] = float(
        torch.where(terminated, terminate_steps, torch.full_like(terminate_steps, args.steps)).to(dtype).mean().cpu()
    )
    if last_estimate is None or last_entropy is None or last_robot_xy is None:
        per_env_rows: list[dict[str, float | int | str]] = []
    else:
        pos_err = torch.linalg.norm(last_estimate[:, :2] - state["source_xy"], dim=-1)
        q_err = (last_estimate[:, 2] - state["source_q"]).abs()
        robot_err = torch.linalg.norm(last_robot_xy - state["source_xy"], dim=-1)
        per_env_rows = []
        for env_index in range(args.num_envs):
            env_terminated = bool(terminated[env_index].cpu())
            per_env_rows.append(
                {
                    "policy": policy,
                    "env_index": env_index,
                    "terminated": int(env_terminated),
                    "terminate_step": int(terminate_steps[env_index].cpu()) if env_terminated else args.steps,
                    "termination_reason": "entropy" if env_terminated else ("timeout" if use_entropy_termination else "budget"),
                    "observations": int(obs_counts[env_index].cpu()),
                    "true_x": float(state["source_xy"][env_index, 0].cpu()),
                    "true_y": float(state["source_xy"][env_index, 1].cpu()),
                    "true_q": float(state["source_q"][env_index].cpu()),
                    "gas_d": float(state["gas_d"][env_index].cpu()),
                    "gas_t": float(state["gas_t"][env_index].cpu()),
                    "wind_phi_deg": float(torch.rad2deg(state["wind_mean_phi"][env_index]).cpu()),
                    "wind_speed": float(state["wind_mean_speed"][env_index].cpu()),
                    "pf_assumed_wind_phi_deg": float(torch.rad2deg(pf_assumed_wind_phi[env_index]).cpu()),
                    "pf_assumed_wind_speed": float(pf_assumed_wind_speed[env_index].cpu()),
                    "pf_wind_phi_error_deg": float(
                        torch.rad2deg(
                            torch.atan2(
                                torch.sin(state["wind_mean_phi"][env_index] - pf_assumed_wind_phi[env_index]),
                                torch.cos(state["wind_mean_phi"][env_index] - pf_assumed_wind_phi[env_index]),
                            ).abs()
                        ).cpu()
                    ),
                    "estimate_x": float(last_estimate[env_index, 0].cpu()),
                    "estimate_y": float(last_estimate[env_index, 1].cpu()),
                    "estimate_q": float(last_estimate[env_index, 2].cpu()),
                    "robot_x": float(last_robot_xy[env_index, 0].cpu()),
                    "robot_y": float(last_robot_xy[env_index, 1].cpu()),
                    "pos_error": float(pos_err[env_index].cpu()),
                    "robot_pos_error": float(robot_err[env_index].cpu()),
                    "q_abs_error": float(q_err[env_index].cpu()),
                    "norm_entropy": float(last_entropy[env_index].cpu()),
                    "success": int(pos_err[env_index] <= args.success_radius),
                }
            )
    return rows, frames, final, per_env_rows, frames_by_env


def maybe_plot(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return

    policies = list(dict.fromkeys(str(row["policy"]) for row in rows))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for policy in policies:
        prs = [row for row in rows if row["policy"] == policy]
        steps = [int(row["step"]) for row in prs]
        final = prs[-1]
        label = policy
        if "terminated_count" in final:
            label += f" hit={float(final['hit_rate']):.2f}, term={int(final['terminated_count'])}"
        pos_values = [float(row["pos_rmse"]) for row in prs]
        q_values = [float(row["q_rmse"]) for row in prs]
        hit_values = [float(row["hit_rate"]) for row in prs]
        (line,) = axes[0].plot(steps, pos_values, label=label)
        color = line.get_color()
        axes[1].plot(steps, q_values, color=color, label=label)
        axes[2].plot(steps, hit_values, color=color, label=label)
        if "terminated_count" in prs[0]:
            prev_count = 0
            for idx, row in enumerate(prs):
                count = int(row["terminated_count"])
                if count > prev_count:
                    for ax, values in zip(axes, [pos_values, q_values, hit_values]):
                        ax.scatter(
                            [steps[idx]],
                            [values[idx]],
                            marker="x",
                            s=52,
                            color=color,
                            linewidths=1.8,
                            zorder=5,
                        )
                    prev_count = count
    axes[0].set_title("Localization")
    axes[0].set_ylabel("position RMSE (m)")
    axes[1].set_title("Strength")
    axes[1].set_ylabel("q RMSE")
    axes[2].set_title("Success")
    axes[2].set_ylabel("hit rate")
    for ax in axes:
        ax.set_xlabel("observations")
        ax.grid(True, alpha=0.25)
        ax.legend()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def maybe_plot_per_env(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"per-source plot skipped: {exc}")
        return

    policies = list(dict.fromkeys(str(row["policy"]) for row in rows))
    env_indices = sorted({int(row["env_index"]) for row in rows})
    fig, axes = plt.subplots(1, 3, figsize=(18, 4), constrained_layout=True)
    for policy_idx, policy in enumerate(policies):
        policy_rows = {int(row["env_index"]): row for row in rows if row["policy"] == policy}
        axes[0].plot(
            env_indices,
            [float(policy_rows[idx]["pos_error"]) for idx in env_indices],
            marker="o",
            label=policy,
        )
        axes[1].plot(
            env_indices,
            [float(policy_rows[idx]["q_abs_error"]) for idx in env_indices],
            marker="o",
            label=policy,
        )
        term_steps = [float(policy_rows[idx].get("terminate_step", policy_rows[idx].get("observations", 0))) for idx in env_indices]
        success = [int(policy_rows[idx].get("success", 0)) for idx in env_indices]
        colors = ["tab:green" if item else "tab:red" for item in success]
        offset = (policy_idx - (len(policies) - 1) / 2.0) * 0.12
        plot_x = [idx + offset for idx in env_indices]
        axes[2].scatter(
            plot_x,
            term_steps,
            c=colors,
            s=52,
            marker="o",
            edgecolors="black",
            linewidths=0.4,
            label=policy,
        )
        for idx, term_step, ok in zip(plot_x, term_steps, success):
            axes[2].text(
                idx,
                term_step,
                "S" if ok else "F",
                fontsize=7,
                ha="center",
                va="center",
                color="white",
            )
    axes[0].set_title("Final localization error per source")
    axes[0].set_ylabel("position error (m)")
    axes[1].set_title("Final strength error per source")
    axes[1].set_ylabel("|q error|")
    axes[2].set_title("Termination step and success")
    axes[2].set_ylabel("step")
    for ax in axes:
        ax.set_xlabel("source/env index")
        ax.set_xticks(env_indices)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


HTML_TEMPLATE = r"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Active Search Image Estimator</title>
  <style>
    body { margin: 0; font-family: Inter, Arial, sans-serif; background: #101214; color: #e8ecef; }
    header { padding: 14px 18px; border-bottom: 1px solid #2b3137; background: #15191d; }
    main { display: grid; grid-template-columns: 660px 1fr; gap: 16px; padding: 16px; }
    canvas { background: #0b0d0f; border: 1px solid #2b3137; }
    .panel { background: #15191d; border: 1px solid #2b3137; padding: 12px; }
    .controls { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    select, input, button { background: #22272e; color: #e8ecef; border: 1px solid #3a424c; padding: 6px 8px; }
    .stats { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 12px; }
    .stat { background: #0f1215; padding: 8px; border: 1px solid #2b3137; }
    .legend { display: flex; gap: 14px; font-size: 13px; color: #b8c0c8; margin-top: 8px; }
  </style>
</head>
<body>
<header>
  <div class="controls">
    <strong>Active Search GUI</strong>
    <label>Policy <select id="policy"></select></label>
    <label>Step <input id="step" type="range" min="0" max="0" value="0" /></label>
    <button id="play">Play</button>
    <span id="stepLabel"></span>
  </div>
</header>
<main>
  <section class="panel">
    <canvas id="map" width="620" height="620"></canvas>
    <div class="legend">
      <span style="color:#ff5555">x true source</span>
      <span style="color:#ffffff">+ estimate</span>
      <span style="color:#48a5ff">line robot path</span>
      <span style="color:#ffd166">circle next target</span>
    </div>
  </section>
  <section class="panel">
    <canvas id="curve" width="700" height="260"></canvas>
    <div class="stats" id="stats"></div>
  </section>
</main>
<script>
const DATA = __DATA__;
const policySelect = document.getElementById('policy');
const stepInput = document.getElementById('step');
const stepLabel = document.getElementById('stepLabel');
const playBtn = document.getElementById('play');
const map = document.getElementById('map');
const mctx = map.getContext('2d');
const curve = document.getElementById('curve');
const cctx = curve.getContext('2d');
let playing = false;
let timer = null;

for (const p of Object.keys(DATA.policies)) {
  const opt = document.createElement('option');
  opt.value = p;
  opt.textContent = p;
  policySelect.appendChild(opt);
}

function frames() { return DATA.policies[policySelect.value].frames; }
function sx(x) { return x / DATA.court_lx * map.width; }
function sy(y) { return map.height - y / DATA.court_ly * map.height; }
function colorHeat(v) {
  v = Math.max(0, Math.min(1, v));
  const r = Math.floor(35 + 220 * v);
  const g = Math.floor(45 + 130 * Math.sqrt(v));
  const b = Math.floor(80 + 80 * (1 - v));
  return `rgb(${r},${g},${b})`;
}
function drawMap(f) {
  mctx.clearRect(0, 0, map.width, map.height);
  const grid = f.posterior;
  const h = grid.length, w = grid[0].length;
  const maxv = Math.max(...grid.flat(), 1e-12);
  for (let iy = 0; iy < h; iy++) {
    for (let ix = 0; ix < w; ix++) {
      mctx.fillStyle = colorHeat(grid[iy][ix] / maxv);
      const x = ix / w * map.width;
      const y = map.height - (iy + 1) / h * map.height;
      mctx.fillRect(x, y, Math.ceil(map.width / w), Math.ceil(map.height / h));
    }
  }
  const obs = f.observations_xy_log;
  mctx.lineWidth = 2;
  mctx.strokeStyle = '#48a5ff';
  mctx.beginPath();
  obs.forEach((o, i) => { if (i === 0) mctx.moveTo(sx(o[0]), sy(o[1])); else mctx.lineTo(sx(o[0]), sy(o[1])); });
  mctx.stroke();
  for (const o of obs) {
    const v = Math.min(1, o[2] / 4);
    mctx.fillStyle = `rgb(${Math.floor(80 + 175*v)},${Math.floor(100 + 120*v)},40)`;
    mctx.beginPath(); mctx.arc(sx(o[0]), sy(o[1]), 4, 0, 2 * Math.PI); mctx.fill();
  }
  mctx.strokeStyle = '#ff5555';
  mctx.lineWidth = 3;
  mctx.beginPath();
  mctx.moveTo(sx(f.true[0]) - 8, sy(f.true[1]) - 8); mctx.lineTo(sx(f.true[0]) + 8, sy(f.true[1]) + 8);
  mctx.moveTo(sx(f.true[0]) + 8, sy(f.true[1]) - 8); mctx.lineTo(sx(f.true[0]) - 8, sy(f.true[1]) + 8);
  mctx.stroke();
  mctx.strokeStyle = '#ffffff';
  mctx.lineWidth = 3;
  mctx.beginPath();
  mctx.moveTo(sx(f.estimate[0]) - 9, sy(f.estimate[1])); mctx.lineTo(sx(f.estimate[0]) + 9, sy(f.estimate[1]));
  mctx.moveTo(sx(f.estimate[0]), sy(f.estimate[1]) - 9); mctx.lineTo(sx(f.estimate[0]), sy(f.estimate[1]) + 9);
  mctx.stroke();
  mctx.strokeStyle = '#ffd166';
  mctx.lineWidth = 2;
  mctx.beginPath(); mctx.arc(sx(f.target[0]), sy(f.target[1]), 8, 0, 2 * Math.PI); mctx.stroke();
  mctx.fillStyle = '#e8ecef';
  mctx.fillText(`${f.policy} step ${f.step}`, 12, 20);
}
function drawCurve() {
  cctx.clearRect(0, 0, curve.width, curve.height);
  const colors = {
    uncertainty: '#d77cff',
    posterior: '#48a5ff',
    utility: '#ffb347',
    random: '#8fd14f',
    gradient: '#f4d35e',
    pf_posterior: '#ff8c42',
    pf_uncertainty: '#ff5c8a',
    pf_utility: '#e84a5f',
    resnet_utility: '#ffb347',
    transformer_utility: '#5bc0eb',
    set_utility: '#5bc0eb',
    gru_utility: '#9b5de5'
  };
  const pad = 38, w = curve.width - 2 * pad, h = curve.height - 2 * pad;
  const all = Object.values(DATA.policies).flatMap(p => p.frames);
  const maxStep = Math.max(...all.map(f => f.step));
  const maxErr = Math.max(...all.map(f => f.pos_rmse), 1);
  cctx.strokeStyle = '#3a424c'; cctx.strokeRect(pad, pad, w, h);
  for (const [name, obj] of Object.entries(DATA.policies)) {
    cctx.strokeStyle = colors[name] || '#ffffff'; cctx.lineWidth = 2; cctx.beginPath();
    obj.frames.forEach((f, i) => {
      const x = pad + (f.step - 1) / Math.max(1, maxStep - 1) * w;
      const y = pad + h - f.pos_rmse / maxErr * h;
      if (i === 0) cctx.moveTo(x, y); else cctx.lineTo(x, y);
    });
    cctx.stroke();
  }
  cctx.fillStyle = '#e8ecef';
  cctx.fillText('position RMSE', pad, 18);
}
function update() {
  const fs = frames();
  const idx = Math.min(Number(stepInput.value), fs.length - 1);
  const f = fs[idx];
  stepLabel.textContent = `frame ${idx + 1}/${fs.length}, obs ${f.observations}`;
  drawMap(f); drawCurve();
  document.getElementById('stats').innerHTML = `
    <div class="stat">Policy<br><strong>${f.policy}</strong></div>
    <div class="stat">Shown source error<br><strong>${f.pos_error.toFixed(3)} m</strong></div>
    <div class="stat">Batch RMSE<br><strong>${f.pos_rmse.toFixed(3)} m</strong></div>
    <div class="stat">q RMSE<br><strong>${f.q_rmse.toFixed(1)}</strong></div>
    <div class="stat">Entropy<br><strong>${f.entropy.toFixed(3)}</strong></div>
    <div class="stat">True q<br><strong>${f.true_q.toFixed(1)}</strong></div>
    <div class="stat">Pred q<br><strong>${f.pred_q.toFixed(1)}</strong></div>`;
}
policySelect.addEventListener('change', () => { stepInput.max = frames().length - 1; stepInput.value = 0; update(); });
stepInput.addEventListener('input', update);
playBtn.addEventListener('click', () => {
  playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play';
  if (timer) clearInterval(timer);
  if (playing) timer = setInterval(() => {
    let v = Number(stepInput.value) + 1;
    if (v > Number(stepInput.max)) v = 0;
    stepInput.value = v; update();
  }, 250);
});
stepInput.max = frames().length - 1;
update();
</script>
</body>
</html>
"""


def write_gui(path: Path, cfg: ImageObservationConfig, frames_by_policy: dict[str, list[dict[str, Any]]]) -> None:
    data = {
        "court_lx": cfg.court_lx,
        "court_ly": cfg.court_ly,
        "policies": {policy: {"frames": frames} for policy, frames in frames_by_policy.items()},
    }
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(data))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def write_gif(
    path: Path,
    cfg: ImageObservationConfig,
    frames_by_policy: dict[str, list[dict[str, Any]]],
    *,
    fps: int,
    dpi: int,
    metric_key: str = "pos_error",
) -> None:
    if not frames_by_policy:
        return
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import PillowWriter
    except Exception as exc:
        print(f"gif skipped: {exc}")
        return

    policies = list(frames_by_policy)
    frame_count = max(len(frames) for frames in frames_by_policy.values())
    max_err = max(
        max(float(frame.get(metric_key, frame["pos_rmse"])) for frame in frames)
        for frames in frames_by_policy.values()
        if frames
    )
    max_err = max(max_err, 1.0)
    colors = {
        "uncertainty": "tab:purple",
        "posterior": "tab:blue",
        "utility": "tab:brown",
        "random": "tab:green",
        "gradient": "gold",
        "pf_posterior": "tab:orange",
        "pf_uncertainty": "tab:red",
        "pf_utility": "tab:pink",
        "resnet_utility": "tab:brown",
        "transformer_utility": "tab:cyan",
        "set_utility": "tab:cyan",
        "gru_utility": "tab:purple",
    }
    fig, axes = plt.subplots(2, len(policies), figsize=(4.2 * len(policies), 7.0), constrained_layout=True)
    if len(policies) == 1:
        map_axes = [axes[0]]
        curve_axes = [axes[1]]
    else:
        map_axes = list(axes[0])
        curve_axes = list(axes[1])

    writer = PillowWriter(fps=fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    curve_label = "shown error" if metric_key == "pos_error" else "batch position RMSE"
    with writer.saving(fig, str(path), dpi=dpi):
        for frame_idx in range(frame_count):
            for policy, map_ax, curve_ax in zip(policies, map_axes, curve_axes):
                frames = frames_by_policy[policy]
                frame = frames[min(frame_idx, len(frames) - 1)]
                map_ax.clear()
                curve_ax.clear()

                extent = [0, cfg.court_lx, 0, cfg.court_ly]
                map_ax.imshow(frame["posterior"], origin="lower", extent=extent, cmap="viridis")
                obs = frame["observations_xy_log"]
                if obs:
                    xs = [item[0] for item in obs]
                    ys = [item[1] for item in obs]
                    logs = [item[2] for item in obs]
                    map_ax.plot(xs, ys, color="#55a8ff", linewidth=1.8, alpha=0.8)
                    map_ax.scatter(xs, ys, c=logs, cmap="magma", s=13, edgecolors="none")
                map_ax.scatter([frame["true"][0]], [frame["true"][1]], c="red", marker="x", s=80, label="true")
                map_ax.scatter([frame["estimate"][0]], [frame["estimate"][1]], c="white", marker="+", s=95, label="estimate")
                map_ax.scatter([frame["robot"][0]], [frame["robot"][1]], c="#55a8ff", marker="o", s=36, label="robot")
                map_ax.scatter([frame["target"][0]], [frame["target"][1]], facecolors="none", edgecolors="#ffd166", marker="o", s=80, label="target")
                env_error = float(frame["pos_error"])
                batch_rmse = float(frame["pos_rmse"])
                done_text = f" | done@{frame['terminate_step']}" if frame.get("terminated") else ""
                if metric_key == "pos_error":
                    title_metric = f"shown error {env_error:.2f}m"
                else:
                    title_metric = f"shown err {env_error:.2f}m | batch RMSE {batch_rmse:.2f}m"
                map_ax.set_title(f"{policy} | step {frame['step']} | {title_metric}{done_text}", fontsize=10)
                map_ax.set_xlim(0, cfg.court_lx)
                map_ax.set_ylim(0, cfg.court_ly)
                map_ax.set_aspect("equal", adjustable="box")
                map_ax.legend(loc="upper right", fontsize=6)

                upto = frames[: min(frame_idx + 1, len(frames))]
                curve_ax.plot(
                    [item["step"] for item in upto],
                    [float(item.get(metric_key, item["pos_rmse"])) for item in upto],
                    color=colors.get(policy, "white"),
                    label=curve_label,
                )
                curve_ax.set_xlim(1, frames[-1]["step"])
                curve_ax.set_ylim(0, max_err * 1.05)
                curve_ax.set_xlabel("observation step")
                curve_ax.set_ylabel(curve_label + " (m)")
                curve_ax.grid(True, alpha=0.25)
                curve_ax.legend(fontsize=7)
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    models, image_cfg = load_active_models(args, device)
    model = models["resnet"][0]
    rows: list[dict[str, float | int | str]] = []
    summary_rows: list[dict[str, float | int | str]] = []
    per_env_rows: list[dict[str, float | int | str]] = []
    frames_by_policy: dict[str, list[dict[str, Any]]] = {}
    frames_by_env_policy: dict[int, dict[str, list[dict[str, Any]]]] = {}
    started = time.perf_counter()
    print(
        "active search: "
        f"checkpoint={args.checkpoint}, policies={args.policies}, envs={args.num_envs}, "
        f"steps={args.steps}, step_size={args.step_size}",
        flush=True,
    )
    for policy in args.policies:
        pf_wind_phi = math.radians(args.pf_wind_phi_deg) if args.pf_wind_phi_deg is not None else None
        policy_rows, frames, final, policy_per_env, policy_frames_by_env = run_policy(
            args=args,
            model=model,
            image_cfg=image_cfg,
            policy=policy,
            device=device,
            models=models,
            pf_wind_phi=pf_wind_phi,
            pf_wind_speed=args.pf_wind_speed,
        )
        rows.extend(policy_rows)
        summary_rows.append(final)
        per_env_rows.extend(policy_per_env)
        frames_by_policy[policy] = frames
        for env_index, env_frames in policy_frames_by_env.items():
            frames_by_env_policy.setdefault(env_index, {})[policy] = env_frames
        print(
            f"{policy:>11s} | final pos {final['pos_rmse']:.3f}m, "
            f"q {final['q_rmse']:.1f}, hit {final['hit_rate']:.3f}, entropy {final['norm_entropy']:.3f}",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = args.out_dir / "active_search_trajectory.csv"
    summary_path = args.out_dir / "active_search_summary.csv"
    per_env_path = args.out_dir / "active_search_per_source.csv"
    write_rows(trajectory_path, rows)
    write_rows(summary_path, summary_rows)
    write_rows(per_env_path, per_env_rows)
    if args.plot:
        maybe_plot(args.out_dir / "active_search_metrics.png", rows)
        maybe_plot_per_env(args.out_dir / "active_search_per_source.png", per_env_rows)
    if args.gui:
        write_gui(args.out_dir / "active_search_gui.html", image_cfg, frames_by_policy)
    if args.gif:
        write_gif(
            args.out_dir / "active_search.gif",
            image_cfg,
            frames_by_policy,
            fps=args.gif_fps,
            dpi=args.gif_dpi,
        )
        if args.gif_all_envs:
            gif_dir = args.out_dir / "per_source_gifs"
            for env_index, env_frames_by_policy in sorted(frames_by_env_policy.items()):
                write_gif(
                    gif_dir / f"source_{env_index:02d}.gif",
                    image_cfg,
                    env_frames_by_policy,
                    fps=args.gif_fps,
                    dpi=args.gif_dpi,
                    metric_key="pos_error",
                )
    print(f"\ncompleted in {time.perf_counter() - started:.2f}s")
    print(f"summary: {summary_path}")
    print(f"trajectory: {trajectory_path}")
    print(f"per-source: {per_env_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'active_search_metrics.png'}")
        print(f"plot: {args.out_dir / 'active_search_per_source.png'}")
    if args.gui:
        print(f"gui: {args.out_dir / 'active_search_gui.html'}")
    if args.gif:
        print(f"gif: {args.out_dir / 'active_search.gif'}")
        if args.gif_all_envs:
            print(f"per-source gifs: {args.out_dir / 'per_source_gifs'}")


if __name__ == "__main__":
    main()
