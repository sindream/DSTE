from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable

import torch

from ..active.active_search_image import particle_density_map
from ..active.active_search_scenarios import (
    SCENARIOS,
    angular_error_deg,
    gas_config_for_noise,
    make_env_modifier,
    parse_names,
    scenario_pf_wind_phi,
    scenario_true_wind_phi,
)
from ..core.env import ParallelGasSourceEnv
from ..core.gas import GasModelConfig
from ..core.io_utils import write_rows
from ..core.metrics import estimator_metrics
from ..data.image_data import ImageObservationConfig
from ..inference.estimators import TorchParticleFilter
from ..models.source_inference import (
    DEFAULT_ENTROPY_THRESHOLD,
    load_gru_model,
    load_image_model,
    load_set_model,
    predict_gru_model,
    predict_image_model,
    predict_set_model,
)
from .compare_pf_svgd import resolve_device


MODEL_NAMES = {"resnet", "set_transformer", "gru", "pf"}
MODEL_COLORS = {
    "resnet": "tab:brown",
    "set_transformer": "tab:cyan",
    "gru": "tab:purple",
    "pf": "tab:pink",
}


@dataclass
class LoadedEstimator:
    name: str
    cfg: ImageObservationConfig
    predict: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def parse_model_names(text: str) -> list[str]:
    names = [part.strip() for part in text.split(",") if part.strip()]
    if names == ["all"]:
        return ["resnet", "set_transformer", "gru", "pf"]
    unknown = set(names) - MODEL_NAMES
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}; valid={sorted(MODEL_NAMES)}")
    if not names:
        raise ValueError("at least one model is required")
    return names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare learned estimators and PF as random sensing observations accumulate."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/image_source_resnet_full/best.pt"))
    parser.add_argument("--set-checkpoint", type=Path, default=Path("runs/set_source_transformer_full/best.pt"))
    parser.add_argument("--gru-checkpoint", type=Path, default=Path("runs/gru_source_full/best.pt"))
    parser.add_argument("--models", type=parse_model_names, default=parse_model_names("resnet,set_transformer,gru,pf"))
    parser.add_argument("--scenarios", type=lambda text: parse_names(text, set(SCENARIOS)), default=list(SCENARIOS))
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument(
        "--obs-per-step",
        type=int,
        default=1,
        help="Number of random sensor locations added per environment at each step.",
    )
    parser.add_argument("--neural-estimator", choices=["expected", "map"], default="map")
    parser.add_argument("--success-radius", type=float, default=2.0)
    parser.add_argument("--entropy-threshold", type=float, default=DEFAULT_ENTROPY_THRESHOLD)
    parser.add_argument("--min-observations", type=int, default=1)
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--pf-resample-fraction", type=float, default=0.5)
    parser.add_argument("--pf-jitter-scale", type=float, default=0.15)
    parser.add_argument("--compat", choices=["gym", "matched"], default="gym")
    parser.add_argument("--base-env-sig", type=float, default=0.4)
    parser.add_argument("--base-sensor-sig-m", type=float, default=0.2)
    parser.add_argument(
        "--pf-env-sig",
        type=float,
        default=0.4,
        help="PF assumed environment noise. Kept fixed while true scenario noise changes.",
    )
    parser.add_argument(
        "--pf-sensor-sig-m",
        type=float,
        default=0.2,
        help="PF assumed multiplicative sensor noise. Kept fixed while true scenario noise changes.",
    )
    parser.add_argument(
        "--pf-wind-mode",
        choices=["scenario", "true", "expected"],
        default="scenario",
        help=(
            "PF wind assumption. scenario uses each scenario's encoded PF wind, "
            "true gives PF the simulator wind, expected keeps PF at the checkpoint wind."
        ),
    )
    parser.add_argument("--random-wind", action="store_true")
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/random_sensing_scenarios"))
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--gif-all-envs",
        action="store_true",
        help="Also write one GIF per environment/source for every GIF scenario.",
    )
    parser.add_argument(
        "--gif-scenarios",
        type=lambda text: parse_names(text, set(SCENARIOS)),
        default=parse_names("wind_expected,wind_mismatch_30deg,nominal", set(SCENARIOS)),
    )
    parser.add_argument("--gif-env", type=int, default=0)
    parser.add_argument("--gif-every", type=int, default=3)
    parser.add_argument("--gif-stride", type=int, default=2)
    parser.add_argument("--gif-fps", type=int, default=8)
    parser.add_argument("--gif-dpi", type=int, default=100)
    return parser.parse_args()


def load_estimators(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[LoadedEstimator], ImageObservationConfig]:
    estimators: list[LoadedEstimator] = []
    sample_cfg: ImageObservationConfig | None = None
    mode = args.neural_estimator

    if "resnet" in args.models:
        model, cfg, _ = load_image_model(args.checkpoint, device)
        sample_cfg = sample_cfg or cfg
        estimators.append(
            LoadedEstimator(
                "resnet",
                cfg,
                lambda xy, meas, model=model, cfg=cfg: predict_image_model(model, cfg, xy, meas, mode=mode),
            )
        )

    if "set_transformer" in args.models:
        model, cfg, _, _, _ = load_set_model(args.set_checkpoint, device)
        sample_cfg = sample_cfg or cfg
        estimators.append(
            LoadedEstimator(
                "set_transformer",
                cfg,
                lambda xy, meas, model=model, cfg=cfg: predict_set_model(model, cfg, xy, meas, mode=mode),
            )
        )

    if "gru" in args.models:
        model, cfg, _, _, _ = load_gru_model(args.gru_checkpoint, device)
        sample_cfg = sample_cfg or cfg
        estimators.append(
            LoadedEstimator(
                "gru",
                cfg,
                lambda xy, meas, model=model, cfg=cfg: predict_gru_model(model, cfg, xy, meas, mode=mode),
            )
        )

    if "pf" in args.models and sample_cfg is None:
        _, sample_cfg, _ = load_image_model(args.checkpoint, device)

    if sample_cfg is None:
        raise ValueError("could not determine image configuration")
    return estimators, sample_cfg


def assumed_wind_tensors(
    *,
    env: ParallelGasSourceEnv,
    pf_wind_phi: float | None,
    pf_wind_speed: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pf_wind_phi is None:
        phi = env.wind_mean_phi.clone()
    else:
        phi = torch.full_like(env.wind_mean_phi, float(pf_wind_phi))
    if pf_wind_speed is None:
        speed = env.wind_mean_speed.clone()
    else:
        speed = torch.full_like(env.wind_mean_speed, float(pf_wind_speed))
    return torch.remainder(phi, 2.0 * torch.pi), speed.clamp_min(0.0)


def normalized_entropy(probs: torch.Tensor) -> torch.Tensor:
    flat = probs.flatten(1)
    entropy = -(flat * flat.clamp_min(1e-12).log()).sum(dim=1)
    return entropy / torch.log(torch.as_tensor(float(flat.shape[1]), device=probs.device, dtype=probs.dtype))


def row_with_metrics(
    *,
    scenario_name: str,
    difficulty: int,
    description: str,
    model_name: str,
    step: int,
    observations: int,
    metrics: dict[str, float],
    entropy: torch.Tensor,
    hit_rate: float,
    terminated_steps: torch.Tensor,
    terminated_success: torch.Tensor,
    args: argparse.Namespace,
    true_env_sig: float,
    true_sensor_sig_m: float,
    true_wind_phi_deg: float,
    pf_wind_phi_deg: float | None,
    pf_wind_phi_error_deg: float,
) -> dict[str, float | int | str]:
    terminated = terminated_steps > 0
    terminated_count = int(terminated.sum().cpu())
    false_terminated = terminated & ~terminated_success
    mean_terminate = torch.where(
        terminated,
        terminated_steps,
        torch.full_like(terminated_steps, int(step)),
    ).to(torch.float32)
    return {
        "scenario": scenario_name,
        "difficulty": difficulty,
        "description": description,
        "model": model_name,
        "step": step,
        "observations": observations,
        "true_env_sig": true_env_sig,
        "true_sensor_sig_m": true_sensor_sig_m,
        "pf_env_sig": args.pf_env_sig,
        "pf_sensor_sig_m": args.pf_sensor_sig_m,
        "pf_wind_mode": args.pf_wind_mode,
        "scenario_true_wind_phi_deg": true_wind_phi_deg,
        "scenario_pf_wind_phi_deg": "true" if pf_wind_phi_deg is None else pf_wind_phi_deg,
        "scenario_pf_wind_phi_error_deg": pf_wind_phi_error_deg,
        "pos_rmse": metrics["pos_rmse"],
        "pos_mae": metrics["pos_mae"],
        "pos_median": metrics["pos_median"],
        "q_rmse": metrics["q_rmse"],
        "q_mae": metrics["q_mae"],
        "norm_entropy": float(entropy.mean().cpu()),
        "hit_rate": hit_rate,
        "terminated_count": terminated_count,
        "terminated_rate": terminated_count / max(1, args.num_envs),
        "terminated_success_rate": float((terminated & terminated_success).to(torch.float32).sum().cpu())
        / max(1, terminated_count),
        "false_terminate_rate": float(false_terminated.to(torch.float32).mean().cpu()),
        "mean_terminate_step": float(mean_terminate.mean().cpu()),
        "entropy_threshold": args.entropy_threshold,
        "success_radius": args.success_radius,
    }


def make_frame(
    *,
    model_name: str,
    step: int,
    observations: int,
    env_index: int,
    hist_xy: torch.Tensor,
    hist_measurement: torch.Tensor,
    estimate: torch.Tensor,
    probs: torch.Tensor,
    entropy: torch.Tensor,
    state: dict[str, torch.Tensor],
    batch_metrics: dict[str, float],
    terminated_steps: torch.Tensor,
) -> dict[str, Any]:
    pos_error = torch.linalg.norm(estimate[env_index, :2] - state["source_xy"][env_index]).item()
    q_error = abs(float(estimate[env_index, 2].cpu()) - float(state["source_q"][env_index].cpu()))
    obs_log = torch.log1p(hist_measurement[env_index].clamp_min(0.0))
    obs = torch.cat([hist_xy[env_index], obs_log[:, None]], dim=1)
    term_step = int(terminated_steps[env_index].cpu())
    return {
        "model": model_name,
        "step": step,
        "observations": observations,
        "posterior": probs[env_index].detach().cpu(),
        "observations_xy_log": obs.detach().cpu().tolist(),
        "true": [
            float(state["source_xy"][env_index, 0].cpu()),
            float(state["source_xy"][env_index, 1].cpu()),
            float(state["source_q"][env_index].cpu()),
        ],
        "estimate": [
            float(estimate[env_index, 0].cpu()),
            float(estimate[env_index, 1].cpu()),
            float(estimate[env_index, 2].cpu()),
        ],
        "pos_error": pos_error,
        "pos_rmse": float(batch_metrics["pos_rmse"]),
        "q_abs_error": q_error,
        "entropy": float(entropy[env_index].cpu()),
        "terminated": int(term_step > 0),
        "terminate_step": term_step,
    }


def update_termination(
    *,
    model_name: str,
    step: int,
    observations: int,
    estimate: torch.Tensor,
    entropy: torch.Tensor,
    state: dict[str, torch.Tensor],
    term_steps: dict[str, torch.Tensor],
    term_success: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> None:
    can_terminate = observations >= args.min_observations
    if not can_terminate:
        return
    pos_err = torch.linalg.norm(estimate[:, :2] - state["source_xy"], dim=1)
    newly = (term_steps[model_name] == 0) & (entropy <= args.entropy_threshold)
    if newly.any():
        term_steps[model_name][newly] = step
        term_success[model_name][newly] = pos_err[newly] <= args.success_radius


def plot_by_observation(path: Path, rows: list[dict[str, float | int | str]], scenarios: list[str], models: list[str]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return
    if not rows:
        return
    metrics = [
        ("pos_rmse", "Localization RMSE (m)", None),
        ("hit_rate", "Success rate", (0.0, 1.0)),
        ("norm_entropy", "Normalized entropy", (0.0, 1.03)),
        ("q_rmse", "Strength RMSE", None),
    ]
    fig, axes = plt.subplots(
        len(scenarios),
        len(metrics),
        figsize=(4.7 * len(metrics), 2.7 * len(scenarios)),
        squeeze=False,
        constrained_layout=True,
    )
    eta = float(rows[0].get("entropy_threshold", DEFAULT_ENTROPY_THRESHOLD))
    for row_idx, scenario_name in enumerate(scenarios):
        scenario_rows = [row for row in rows if row["scenario"] == scenario_name]
        for col_idx, (metric, title, ylim) in enumerate(metrics):
            ax = axes[row_idx][col_idx]
            for model_name in models:
                model_rows = sorted(
                    [row for row in scenario_rows if row["model"] == model_name],
                    key=lambda row: int(row["observations"]),
                )
                if not model_rows:
                    continue
                ax.plot(
                    [int(row["observations"]) for row in model_rows],
                    [float(row[metric]) for row in model_rows],
                    marker="o",
                    markersize=2.8,
                    linewidth=1.5,
                    color=MODEL_COLORS.get(model_name),
                    label=model_name,
                )
            if metric == "norm_entropy":
                ax.axhline(eta, color="tab:red", linestyle="--", linewidth=1.0, alpha=0.8)
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.set_title(title if row_idx == 0 else "")
            ax.set_xlabel("random observations")
            ax.grid(True, alpha=0.25)
            if col_idx == 0:
                ax.set_ylabel(scenario_name)
            if row_idx == 0 and col_idx == len(metrics) - 1:
                ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_summary(path: Path, summary_rows: list[dict[str, float | int | str]], models: list[str]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"summary plot skipped: {exc}")
        return
    if not summary_rows:
        return
    scenarios = list(dict.fromkeys(str(row["scenario"]) for row in summary_rows))
    metrics = [
        ("pos_rmse", "Final localization RMSE (m)", False),
        ("hit_rate", "Final success rate", True),
        ("q_rmse", "Final strength RMSE", False),
        ("terminated_rate", "Entropy threshold rate", True),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16, 8), constrained_layout=True)
    width = min(0.8 / max(len(models), 1), 0.28)
    xs = torch.arange(len(scenarios)).tolist()
    center = (len(models) - 1) / 2.0
    for ax, (metric, title, is_rate) in zip(axes.flat, metrics):
        for model_idx, model_name in enumerate(models):
            values = []
            for scenario_name in scenarios:
                match = [row for row in summary_rows if row["scenario"] == scenario_name and row["model"] == model_name]
                values.append(float(match[0][metric]) if match else 0.0)
            ax.bar(
                [x + (model_idx - center) * width for x in xs],
                values,
                width=width,
                color=MODEL_COLORS.get(model_name),
                label=model_name,
            )
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(scenarios, rotation=35, ha="right")
        if is_rate:
            ax.set_ylim(0.0, 1.0)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_wind(path: Path, summary_rows: list[dict[str, float | int | str]], models: list[str]) -> None:
    wind_rows = [row for row in summary_rows if str(row["scenario"]).startswith("wind_")]
    if not wind_rows:
        return
    plot_summary(path, wind_rows, models)


def write_random_sensing_gif(
    path: Path,
    cfg: ImageObservationConfig,
    frames_by_model: dict[str, list[dict[str, Any]]],
    *,
    fps: int,
    dpi: int,
) -> None:
    if not frames_by_model:
        return
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import PillowWriter
    except Exception as exc:
        print(f"gif skipped: {exc}")
        return

    models = list(frames_by_model)
    frame_count = max(len(frames) for frames in frames_by_model.values())
    max_err = max(
        max(float(frame["pos_error"]) for frame in frames)
        for frames in frames_by_model.values()
        if frames
    )
    max_err = max(max_err, 1.0)
    fig, axes = plt.subplots(2, len(models), figsize=(4.2 * len(models), 7.0), constrained_layout=True)
    if len(models) == 1:
        map_axes = [axes[0]]
        curve_axes = [axes[1]]
    else:
        map_axes = list(axes[0])
        curve_axes = list(axes[1])

    writer = PillowWriter(fps=fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(path), dpi=dpi):
        for frame_idx in range(frame_count):
            for model_name, map_ax, curve_ax in zip(models, map_axes, curve_axes):
                frames = frames_by_model[model_name]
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
                    map_ax.scatter(xs, ys, c=logs, cmap="magma", s=13, edgecolors="none", alpha=0.9)
                map_ax.scatter([frame["true"][0]], [frame["true"][1]], c="red", marker="x", s=85, label="true")
                map_ax.scatter([frame["estimate"][0]], [frame["estimate"][1]], c="white", marker="+", s=100, label="estimate")
                done_text = f" | eta@{frame['terminate_step']}" if frame.get("terminated") else ""
                map_ax.set_title(
                    f"{model_name} | obs {frame['observations']} | shown error {frame['pos_error']:.2f}m{done_text}",
                    fontsize=10,
                )
                map_ax.set_xlim(0, cfg.court_lx)
                map_ax.set_ylim(0, cfg.court_ly)
                map_ax.set_aspect("equal", adjustable="box")
                map_ax.legend(loc="upper right", fontsize=7)

                upto = frames[: min(frame_idx + 1, len(frames))]
                curve_ax.plot(
                    [item["observations"] for item in upto],
                    [float(item["pos_error"]) for item in upto],
                    color=MODEL_COLORS.get(model_name, "black"),
                    label="shown error",
                )
                x_max = max(2, int(frames[-1]["observations"]))
                curve_ax.set_xlim(1, x_max)
                curve_ax.set_ylim(0, max_err * 1.05)
                curve_ax.set_xlabel("random observations")
                curve_ax.set_ylabel("shown error (m)")
                curve_ax.grid(True, alpha=0.25)
                curve_ax.legend(fontsize=7)
            writer.grab_frame()
    plt.close(fig)


@torch.no_grad()
def run_scenario(
    *,
    args: argparse.Namespace,
    scenario_name: str,
    scenario_idx: int,
    estimators: list[LoadedEstimator],
    sample_cfg: ImageObservationConfig,
    device: torch.device,
) -> tuple[
    list[dict[str, float | int | str]],
    list[dict[str, float | int | str]],
    list[dict[str, float | int | str]],
    dict[str, list[dict[str, Any]]],
    dict[int, dict[str, list[dict[str, Any]]]],
]:
    scenario = SCENARIOS[scenario_name]
    true_env_sig = args.base_env_sig * scenario.noise_scale
    true_sensor_sig_m = args.base_sensor_sig_m * scenario.noise_scale
    env_config = gas_config_for_noise(image_cfg=sample_cfg, env_sig=true_env_sig, sensor_sig_m=true_sensor_sig_m)
    pf_config = gas_config_for_noise(image_cfg=sample_cfg, env_sig=args.pf_env_sig, sensor_sig_m=args.pf_sensor_sig_m)
    env = ParallelGasSourceEnv(
        args.num_envs,
        config=env_config,
        device=device,
        seed=args.seed + scenario_idx * 10007,
    )
    if not args.random_wind:
        env.wind_mean_phi = torch.full_like(env.wind_mean_phi, float(sample_cfg.wind_phi))
        env.wind_mean_speed = torch.full_like(env.wind_mean_speed, float(sample_cfg.wind_speed))
    env_modifier = make_env_modifier(scenario, sample_cfg, random_wind=args.random_wind)
    env_modifier(env)
    state = env.true_state()

    true_wind_phi = scenario_true_wind_phi(sample_cfg, scenario)
    pf_wind_phi = scenario_pf_wind_phi(image_cfg=sample_cfg, scenario=scenario, mode=args.pf_wind_mode)
    pf_wind_speed = None if args.pf_wind_mode == "true" else float(sample_cfg.wind_speed)
    pf_phi_tensor, pf_speed_tensor = assumed_wind_tensors(env=env, pf_wind_phi=pf_wind_phi, pf_wind_speed=pf_wind_speed)
    true_wind_phi_deg = math.degrees(true_wind_phi)
    pf_wind_phi_deg = None if pf_wind_phi is None else math.degrees(pf_wind_phi)
    pf_wind_phi_error_deg = 0.0 if pf_wind_phi is None else angular_error_deg(true_wind_phi, pf_wind_phi)

    pf: TorchParticleFilter | None = None
    if "pf" in args.models:
        pf = TorchParticleFilter(
            args.num_envs,
            args.particles,
            state["gas_d"],
            state["gas_t"],
            config=pf_config,
            seed=args.seed + scenario_idx * 10007 + 7001,
            gym_compat=args.compat == "gym",
            resample_fraction=args.pf_resample_fraction,
            jitter_scale=args.pf_jitter_scale,
        )

    model_names = [est.name for est in estimators] + (["pf"] if pf is not None else [])
    term_steps = {
        model_name: torch.zeros(args.num_envs, device=device, dtype=torch.long)
        for model_name in model_names
    }
    term_success = {
        model_name: torch.zeros(args.num_envs, device=device, dtype=torch.bool)
        for model_name in model_names
    }
    hist_xy: list[torch.Tensor] = []
    hist_measurement: list[torch.Tensor] = []
    rows: list[dict[str, float | int | str]] = []
    summary_rows: list[dict[str, float | int | str]] = []
    per_source_rows: list[dict[str, float | int | str]] = []
    scenario_frames: dict[str, list[dict[str, Any]]] = {model_name: [] for model_name in model_names}
    scenario_frames_by_env: dict[int, dict[str, list[dict[str, Any]]]] = (
        {env_idx: {model_name: [] for model_name in model_names} for env_idx in range(args.num_envs)}
        if args.gif_all_envs and scenario_name in args.gif_scenarios
        else {}
    )
    gui_env = min(max(0, args.gif_env), args.num_envs - 1)
    should_capture_scenario = bool(args.gif) and scenario_name in args.gif_scenarios

    pf_wind_label = "true" if pf_wind_phi_deg is None else f"{pf_wind_phi_deg:.1f}deg"
    print(
        f"\nscenario={scenario.name} difficulty={scenario.difficulty} "
        f"true_noise=({true_env_sig:.3g},{true_sensor_sig_m:.3g}) "
        f"pf_noise=({args.pf_env_sig:.3g},{args.pf_sensor_sig_m:.3g}) "
        f"true_wind={true_wind_phi_deg:.1f}deg pf_wind={pf_wind_label} "
        f"wind_err={pf_wind_phi_error_deg:.1f}deg",
        flush=True,
    )

    last_estimates: dict[str, torch.Tensor] = {}
    last_entropy: dict[str, torch.Tensor] = {}
    last_metrics: dict[str, dict[str, float]] = {}
    for step in range(1, args.steps + 1):
        obs = env.step(args.obs_per_step)
        hist_xy.append(obs.xy)
        hist_measurement.append(obs.measurement)
        hist_xy_tensor = torch.cat(hist_xy, dim=1)
        hist_measurement_tensor = torch.cat(hist_measurement, dim=1)
        observations = int(hist_measurement_tensor.shape[1])
        step_outputs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        for est in estimators:
            estimate, probs, entropy = est.predict(hist_xy_tensor, hist_measurement_tensor)
            step_outputs[est.name] = (estimate, probs, entropy)

        if pf is not None:
            wind_phi = pf_phi_tensor[:, None].expand(-1, args.obs_per_step)
            wind_speed = pf_speed_tensor[:, None].expand(-1, args.obs_per_step)
            pf.update(obs.xy, obs.measurement, wind_phi, wind_speed)
            pf_estimate = pf.estimate()
            pf_weights = torch.softmax(pf.log_weights, dim=1)
            pf_probs = particle_density_map(pf.particles[:, :, :2], pf_weights, sample_cfg)
            pf_entropy = normalized_entropy(pf_probs)
            step_outputs["pf"] = (pf_estimate, pf_probs, pf_entropy)

        for model_name in model_names:
            estimate, probs, entropy = step_outputs[model_name]
            metrics = estimator_metrics(estimate, state["source_xy"], state["source_q"])
            pos_err = torch.linalg.norm(estimate[:, :2] - state["source_xy"], dim=1)
            hit_rate = float((pos_err <= args.success_radius).to(torch.float32).mean().cpu())
            update_termination(
                model_name=model_name,
                step=step,
                observations=observations,
                estimate=estimate,
                entropy=entropy,
                state=state,
                term_steps=term_steps,
                term_success=term_success,
                args=args,
            )
            row = row_with_metrics(
                scenario_name=scenario.name,
                difficulty=scenario.difficulty,
                description=scenario.description,
                model_name=model_name,
                step=step,
                observations=observations,
                metrics=metrics,
                entropy=entropy,
                hit_rate=hit_rate,
                terminated_steps=term_steps[model_name],
                terminated_success=term_success[model_name],
                args=args,
                true_env_sig=true_env_sig,
                true_sensor_sig_m=true_sensor_sig_m,
                true_wind_phi_deg=true_wind_phi_deg,
                pf_wind_phi_deg=pf_wind_phi_deg,
                pf_wind_phi_error_deg=pf_wind_phi_error_deg,
            )
            rows.append(row)
            last_estimates[model_name] = estimate.detach()
            last_entropy[model_name] = entropy.detach()
            last_metrics[model_name] = metrics

            if should_capture_scenario and (step == 1 or step % args.gif_every == 0 or step == args.steps):
                scenario_frames[model_name].append(
                    make_frame(
                        model_name=model_name,
                        step=step,
                        observations=observations,
                        env_index=gui_env,
                        hist_xy=hist_xy_tensor,
                        hist_measurement=hist_measurement_tensor,
                        estimate=estimate,
                        probs=probs,
                        entropy=entropy,
                        state=state,
                        batch_metrics=metrics,
                        terminated_steps=term_steps[model_name],
                    )
                )
                if args.gif_all_envs:
                    for env_index in range(args.num_envs):
                        scenario_frames_by_env[env_index][model_name].append(
                            make_frame(
                                model_name=model_name,
                                step=step,
                                observations=observations,
                                env_index=env_index,
                                hist_xy=hist_xy_tensor,
                                hist_measurement=hist_measurement_tensor,
                                estimate=estimate,
                                probs=probs,
                                entropy=entropy,
                                state=state,
                                batch_metrics=metrics,
                                terminated_steps=term_steps[model_name],
                            )
                        )

        if step == 1 or step % max(1, args.steps // 5) == 0 or step == args.steps:
            finalish = [
                f"{model_name}={last_metrics[model_name]['pos_rmse']:.2f}m"
                for model_name in model_names
            ]
            print(f"  obs={observations:4d} | " + ", ".join(finalish), flush=True)

    for model_name in model_names:
        final_row = [row for row in rows if row["model"] == model_name][-1]
        summary_rows.append(dict(final_row))
        estimate = last_estimates[model_name]
        entropy = last_entropy[model_name]
        pos_err = torch.linalg.norm(estimate[:, :2] - state["source_xy"], dim=1)
        q_err = (estimate[:, 2] - state["source_q"]).abs()
        for env_index in range(args.num_envs):
            term_step = int(term_steps[model_name][env_index].cpu())
            per_source_rows.append(
                {
                    "scenario": scenario.name,
                    "difficulty": scenario.difficulty,
                    "description": scenario.description,
                    "model": model_name,
                    "env_index": env_index,
                    "observations": args.steps * args.obs_per_step,
                    "terminated": int(term_step > 0),
                    "terminate_step": term_step if term_step > 0 else args.steps,
                    "termination_success": int(term_success[model_name][env_index].cpu()) if term_step > 0 else 0,
                    "true_x": float(state["source_xy"][env_index, 0].cpu()),
                    "true_y": float(state["source_xy"][env_index, 1].cpu()),
                    "true_q": float(state["source_q"][env_index].cpu()),
                    "gas_d": float(state["gas_d"][env_index].cpu()),
                    "gas_t": float(state["gas_t"][env_index].cpu()),
                    "wind_phi_deg": float(torch.rad2deg(state["wind_mean_phi"][env_index]).cpu()),
                    "wind_speed": float(state["wind_mean_speed"][env_index].cpu()),
                    "pf_assumed_wind_phi_deg": float(torch.rad2deg(pf_phi_tensor[env_index]).cpu()),
                    "pf_assumed_wind_speed": float(pf_speed_tensor[env_index].cpu()),
                    "pf_wind_phi_error_deg": float(
                        torch.rad2deg(
                            torch.atan2(
                                torch.sin(state["wind_mean_phi"][env_index] - pf_phi_tensor[env_index]),
                                torch.cos(state["wind_mean_phi"][env_index] - pf_phi_tensor[env_index]),
                            ).abs()
                        ).cpu()
                    ),
                    "estimate_x": float(estimate[env_index, 0].cpu()),
                    "estimate_y": float(estimate[env_index, 1].cpu()),
                    "estimate_q": float(estimate[env_index, 2].cpu()),
                    "pos_error": float(pos_err[env_index].cpu()),
                    "q_abs_error": float(q_err[env_index].cpu()),
                    "norm_entropy": float(entropy[env_index].cpu()),
                    "success": int(pos_err[env_index] <= args.success_radius),
                }
            )

    return rows, summary_rows, per_source_rows, scenario_frames, scenario_frames_by_env


def main() -> None:
    args = parse_args()
    if args.obs_per_step < 1:
        raise ValueError("--obs-per-step must be positive")
    device = resolve_device(args)
    estimators, sample_cfg = load_estimators(args, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_names = [est.name for est in estimators] + (["pf"] if "pf" in args.models else [])
    started = time.perf_counter()
    print(
        "random sensing scenario sweep: "
        f"models={model_names}, scenarios={args.scenarios}, envs={args.num_envs}, "
        f"steps={args.steps}, obs_per_step={args.obs_per_step}, device={device}, "
        f"pf_wind_mode={args.pf_wind_mode}",
        flush=True,
    )

    trajectory_rows: list[dict[str, float | int | str]] = []
    summary_rows: list[dict[str, float | int | str]] = []
    per_source_rows: list[dict[str, float | int | str]] = []
    for scenario_idx, scenario_name in enumerate(args.scenarios):
        rows, final_rows, source_rows, frames, frames_by_env = run_scenario(
            args=args,
            scenario_name=scenario_name,
            scenario_idx=scenario_idx,
            estimators=estimators,
            sample_cfg=sample_cfg,
            device=device,
        )
        trajectory_rows.extend(rows)
        summary_rows.extend(final_rows)
        per_source_rows.extend(source_rows)
        if args.gif and scenario_name in args.gif_scenarios:
            gif_dir = args.out_dir / "gifs"
            write_random_sensing_gif(
                gif_dir / f"{scenario_name}.gif",
                sample_cfg,
                frames,
                fps=args.gif_fps,
                dpi=args.gif_dpi,
            )
            if args.gif_all_envs:
                per_env_dir = args.out_dir / "per_source_gifs" / scenario_name
                for env_index, env_frames in sorted(frames_by_env.items()):
                    write_random_sensing_gif(
                        per_env_dir / f"source_{env_index:02d}.gif",
                        sample_cfg,
                        env_frames,
                        fps=args.gif_fps,
                        dpi=args.gif_dpi,
                    )

    trajectory_path = args.out_dir / "random_sensing_trajectory.csv"
    summary_path = args.out_dir / "random_sensing_summary.csv"
    per_source_path = args.out_dir / "random_sensing_per_source.csv"
    write_rows(trajectory_path, trajectory_rows)
    write_rows(summary_path, summary_rows)
    write_rows(per_source_path, per_source_rows)
    if args.plot:
        plot_by_observation(args.out_dir / "random_sensing_by_observations.png", trajectory_rows, args.scenarios, model_names)
        plot_summary(args.out_dir / "random_sensing_summary.png", summary_rows, model_names)
        plot_wind(args.out_dir / "random_sensing_wind_mismatch.png", summary_rows, model_names)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"\ncompleted in {time.perf_counter() - started:.2f}s")
    print(f"summary: {summary_path}")
    print(f"trajectory: {trajectory_path}")
    print(f"per-source: {per_source_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'random_sensing_by_observations.png'}")
        print(f"plot: {args.out_dir / 'random_sensing_summary.png'}")
        print(f"plot: {args.out_dir / 'random_sensing_wind_mismatch.png'}")
    if args.gif:
        print(f"gifs: {args.out_dir / 'gifs'}")
        if args.gif_all_envs:
            print(f"per-source gifs: {args.out_dir / 'per_source_gifs'}")


if __name__ == "__main__":
    main()
