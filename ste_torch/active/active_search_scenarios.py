from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import torch

from .active_search_image import load_active_models, parse_policies, run_policy, write_gif
from ..core.env import ParallelGasSourceEnv
from ..core.gas import GasModelConfig
from ..core.io_utils import write_rows
from ..data.image_data import ImageObservationConfig
from ..evaluation.compare_pf_svgd import resolve_device
from ..models.source_inference import DEFAULT_ENTROPY_THRESHOLD


@dataclass(frozen=True)
class ActiveScenario:
    name: str
    difficulty: int
    description: str
    source_mode: str = "nominal"
    q_range: tuple[float, float] | None = None
    gas_d_range: tuple[float, float] | None = None
    gas_t_range: tuple[float, float] | None = None
    noise_scale: float = 1.0
    wind_offset_deg: float = 0.0
    pf_wind_offset_deg: float | None = 0.0


SCENARIOS: dict[str, ActiveScenario] = {
    "easy_center": ActiveScenario(
        "easy_center",
        1,
        "center source, strong signal, low noise",
        source_mode="center",
        q_range=(2200.0, 3000.0),
        noise_scale=0.5,
    ),
    "nominal": ActiveScenario("nominal", 2, "training-like random source and nominal noise"),
    "edge": ActiveScenario("edge", 3, "source near court boundary", source_mode="edge"),
    "weak_source": ActiveScenario("weak_source", 3, "low source strength", q_range=(600.0, 1200.0)),
    "diffuse": ActiveScenario("diffuse", 3, "broad diffuse plume", gas_d_range=(13.0, 15.0), gas_t_range=(1300.0, 1500.0)),
    "short_plume": ActiveScenario("short_plume", 3, "short-lived plume", gas_t_range=(500.0, 700.0)),
    "noise_x2": ActiveScenario("noise_x2", 4, "true measurement noise is 2x but PF assumes nominal", noise_scale=2.0),
    "noise_x3": ActiveScenario("noise_x3", 5, "true measurement noise is 3x but PF assumes nominal", noise_scale=3.0),
    "pf_ideal": ActiveScenario(
        "pf_ideal",
        1,
        "PF ideal baseline: true noise and true wind match PF assumptions",
        noise_scale=1.0,
        wind_offset_deg=0.0,
        pf_wind_offset_deg=0.0,
    ),
    "pf_noise_x2": ActiveScenario(
        "pf_noise_x2",
        3,
        "PF stress: true measurement noise is 2x but PF assumes nominal noise",
        noise_scale=2.0,
        wind_offset_deg=0.0,
        pf_wind_offset_deg=0.0,
    ),
    "pf_noise_x3": ActiveScenario(
        "pf_noise_x3",
        4,
        "PF stress: true measurement noise is 3x but PF assumes nominal noise",
        noise_scale=3.0,
        wind_offset_deg=0.0,
        pf_wind_offset_deg=0.0,
    ),
    "pf_wind_30deg": ActiveScenario(
        "pf_wind_30deg",
        3,
        "PF stress: true wind is rotated +30 degrees but PF assumes expected wind",
        noise_scale=1.0,
        wind_offset_deg=30.0,
        pf_wind_offset_deg=0.0,
    ),
    "pf_wind_60deg": ActiveScenario(
        "pf_wind_60deg",
        4,
        "PF stress: true wind is rotated +60 degrees but PF assumes expected wind",
        noise_scale=1.0,
        wind_offset_deg=60.0,
        pf_wind_offset_deg=0.0,
    ),
    "pf_noise_x2_wind_30deg": ActiveScenario(
        "pf_noise_x2_wind_30deg",
        5,
        "PF stress: true noise is 2x and true wind is +30 degrees while PF assumes nominal/expected",
        noise_scale=2.0,
        wind_offset_deg=30.0,
        pf_wind_offset_deg=0.0,
    ),
    "pf_noise_x3_wind_60deg": ActiveScenario(
        "pf_noise_x3_wind_60deg",
        6,
        "PF stress: true noise is 3x and true wind is +60 degrees while PF assumes nominal/expected",
        noise_scale=3.0,
        wind_offset_deg=60.0,
        pf_wind_offset_deg=0.0,
    ),
    "wind_expected": ActiveScenario(
        "wind_expected",
        2,
        "true wind matches the checkpoint/expected wind and PF assumes that same wind",
        wind_offset_deg=0.0,
        pf_wind_offset_deg=0.0,
    ),
    "wind_known_30deg": ActiveScenario(
        "wind_known_30deg",
        3,
        "true wind is rotated +30 degrees and PF is told the rotated wind",
        wind_offset_deg=30.0,
        pf_wind_offset_deg=30.0,
    ),
    "wind_mismatch_30deg": ActiveScenario(
        "wind_mismatch_30deg",
        4,
        "true wind is rotated +30 degrees but PF assumes the checkpoint/expected wind",
        wind_offset_deg=30.0,
        pf_wind_offset_deg=0.0,
    ),
    "wind_mismatch_60deg": ActiveScenario(
        "wind_mismatch_60deg",
        5,
        "true wind is rotated +60 degrees but PF assumes the checkpoint/expected wind",
        wind_offset_deg=60.0,
        pf_wind_offset_deg=0.0,
    ),
    "edge_weak_noisy": ActiveScenario(
        "edge_weak_noisy",
        5,
        "edge source with weak signal and 2x true noise",
        source_mode="edge",
        q_range=(600.0, 1400.0),
        noise_scale=2.0,
    ),
}


def parse_names(text: str, valid: set[str]) -> list[str]:
    names = [item.strip() for item in text.split(",") if item.strip()]
    if names == ["all"]:
        return list(SCENARIOS)
    unknown = set(names) - valid
    if unknown:
        raise ValueError(f"unknown scenarios: {sorted(unknown)}; valid={sorted(valid)}")
    if not names:
        raise ValueError("at least one scenario is required")
    return names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare learned, PF, and estimator-free gradient active-search policies across scenarios and difficulties."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/image_source_resnet_full/best.pt"))
    parser.add_argument("--set-checkpoint", type=Path, default=Path("runs/set_source_transformer_full/best.pt"))
    parser.add_argument("--gru-checkpoint", type=Path, default=Path("runs/gru_source_full/best.pt"))
    parser.add_argument("--scenarios", type=lambda text: parse_names(text, set(SCENARIOS)), default=list(SCENARIOS))
    parser.add_argument("--policies", type=parse_policies, default=parse_policies("utility,pf_utility,gradient"))
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--step-size", type=float, default=3.0)
    parser.add_argument("--start-x", type=float, default=0.0)
    parser.add_argument("--start-y", type=float, default=0.0)
    parser.add_argument("--neural-estimator", choices=["expected", "map"], default="map")
    parser.add_argument("--source-weight", type=float, default=1.0)
    parser.add_argument("--uncertainty-weight", type=float, default=1.0)
    parser.add_argument("--distance-weight", type=float, default=2.0)
    parser.add_argument("--observed-penalty", type=float, default=0.25)
    parser.add_argument("--gradient-window", type=int, default=30)
    parser.add_argument("--gradient-density-sigma", type=float, default=5.0)
    parser.add_argument("--gradient-softmax-temp", type=float, default=3.0)
    parser.add_argument("--success-radius", type=float, default=2.0)
    parser.add_argument("--entropy-terminate", action="store_true")
    parser.add_argument("--pf-entropy-terminate", action="store_true")
    parser.add_argument("--entropy-threshold", type=float, default=DEFAULT_ENTROPY_THRESHOLD)
    parser.add_argument("--min-observations", type=int, default=1)
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--pf-resample-fraction", type=float, default=0.5)
    parser.add_argument("--pf-jitter-scale", type=float, default=0.15)
    parser.add_argument("--pf-utility-chunk-size", type=int, default=512)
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
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/active_search_scenarios"))
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--gif-all-envs",
        action="store_true",
        help="Also write one GIF per source/env for every scenario.",
    )
    parser.add_argument("--gif-every", type=int, default=3)
    parser.add_argument("--gif-stride", type=int, default=2)
    parser.add_argument("--gif-fps", type=int, default=8)
    parser.add_argument("--gif-dpi", type=int, default=100)
    return parser.parse_args()


def gas_config_for_noise(
    *,
    image_cfg: ImageObservationConfig,
    env_sig: float,
    sensor_sig_m: float,
) -> GasModelConfig:
    return GasModelConfig(
        court_lx=image_cfg.court_lx,
        court_ly=image_cfg.court_ly,
        source_margin_frac=image_cfg.source_margin_frac,
        env_sig=env_sig,
        sensor_sig_m=sensor_sig_m,
        measure_env_sig=env_sig,
        measure_sensor_sig_m=sensor_sig_m,
    )


def uniform(env: ParallelGasSourceEnv, shape: tuple[int, ...], low: float, high: float) -> torch.Tensor:
    return low + (high - low) * env.rand(*shape)


def sample_source_xy(env: ParallelGasSourceEnv, scenario: ActiveScenario) -> torch.Tensor:
    cfg = env.config
    if scenario.source_mode == "edge":
        edge_width = 10.0
        x = uniform(env, (env.num_envs,), 0.0, cfg.court_lx)
        y = uniform(env, (env.num_envs,), 0.0, cfg.court_ly)
        side = torch.randint(0, 4, (env.num_envs,), device=env.device, generator=env.generator)
        edge_x = uniform(env, (env.num_envs,), 0.0, edge_width)
        edge_y = uniform(env, (env.num_envs,), 0.0, edge_width)
        x = torch.where(side == 0, edge_x, x)
        x = torch.where(side == 1, cfg.court_lx - edge_x, x)
        y = torch.where(side == 2, edge_y, y)
        y = torch.where(side == 3, cfg.court_ly - edge_y, y)
        return torch.stack([x, y], dim=-1)
    if scenario.source_mode == "center":
        x = uniform(env, (env.num_envs,), 0.35 * cfg.court_lx, 0.65 * cfg.court_lx)
        y = uniform(env, (env.num_envs,), 0.35 * cfg.court_ly, 0.65 * cfg.court_ly)
        return torch.stack([x, y], dim=-1)
    margin = cfg.source_margin_frac
    x = uniform(env, (env.num_envs,), margin * cfg.court_lx, (1.0 - margin) * cfg.court_lx)
    y = uniform(env, (env.num_envs,), margin * cfg.court_ly, (1.0 - margin) * cfg.court_ly)
    return torch.stack([x, y], dim=-1)


def make_env_modifier(scenario: ActiveScenario, image_cfg: ImageObservationConfig, *, random_wind: bool):
    def modifier(env: ParallelGasSourceEnv) -> None:
        env.source_xy = sample_source_xy(env, scenario)
        if scenario.q_range is not None:
            env.source_q = uniform(env, (env.num_envs,), *scenario.q_range)
        if scenario.gas_d_range is not None:
            env.gas_d = uniform(env, (env.num_envs,), *scenario.gas_d_range)
        if scenario.gas_t_range is not None:
            env.gas_t = uniform(env, (env.num_envs,), *scenario.gas_t_range)
        if scenario.wind_offset_deg:
            offset = torch.deg2rad(torch.as_tensor(float(scenario.wind_offset_deg), device=env.device, dtype=env.dtype))
            env.wind_mean_phi = torch.remainder(env.wind_mean_phi + offset, 2.0 * torch.pi)
        if not random_wind and not scenario.wind_offset_deg:
            env.wind_mean_phi = torch.full_like(env.wind_mean_phi, float(image_cfg.wind_phi))
            env.wind_mean_speed = torch.full_like(env.wind_mean_speed, float(image_cfg.wind_speed))

    return modifier


def wrap_angle_rad(value: float) -> float:
    return float(value % (2.0 * math.pi))


def angular_error_deg(a_rad: float, b_rad: float) -> float:
    return abs(math.degrees(math.atan2(math.sin(a_rad - b_rad), math.cos(a_rad - b_rad))))


def scenario_true_wind_phi(image_cfg: ImageObservationConfig, scenario: ActiveScenario) -> float:
    return wrap_angle_rad(float(image_cfg.wind_phi) + math.radians(float(scenario.wind_offset_deg)))


def scenario_pf_wind_phi(
    *,
    image_cfg: ImageObservationConfig,
    scenario: ActiveScenario,
    mode: str,
) -> float | None:
    if mode == "true":
        return None
    if mode == "expected":
        return wrap_angle_rad(float(image_cfg.wind_phi))
    if scenario.pf_wind_offset_deg is None:
        return None
    return wrap_angle_rad(float(image_cfg.wind_phi) + math.radians(float(scenario.pf_wind_offset_deg)))


def annotate_rows(
    rows: list[dict[str, float | int | str]],
    *,
    scenario: ActiveScenario,
    true_env_sig: float,
    true_sensor_sig_m: float,
    pf_env_sig: float,
    pf_sensor_sig_m: float,
    pf_wind_mode: str,
    true_wind_phi_deg: float,
    pf_wind_phi_deg: float | None,
    pf_wind_phi_error_deg: float,
) -> list[dict[str, float | int | str]]:
    annotated = []
    for row in rows:
        new = {
            "scenario": scenario.name,
            "difficulty": scenario.difficulty,
            "description": scenario.description,
            "true_env_sig": true_env_sig,
            "true_sensor_sig_m": true_sensor_sig_m,
            "pf_env_sig": pf_env_sig,
            "pf_sensor_sig_m": pf_sensor_sig_m,
            "noise_scale": scenario.noise_scale,
            "pf_noise_mismatch_env": true_env_sig / max(pf_env_sig, 1e-12),
            "pf_noise_mismatch_sensor": true_sensor_sig_m / max(pf_sensor_sig_m, 1e-12),
            "pf_wind_mode": pf_wind_mode,
            "true_wind_offset_deg": scenario.wind_offset_deg,
            "encoded_pf_wind_offset_deg": "true" if scenario.pf_wind_offset_deg is None else scenario.pf_wind_offset_deg,
            "scenario_true_wind_phi_deg": true_wind_phi_deg,
            "scenario_pf_wind_phi_deg": "true" if pf_wind_phi_deg is None else pf_wind_phi_deg,
            "scenario_pf_wind_phi_error_deg": pf_wind_phi_error_deg,
            **row,
        }
        annotated.append(new)
    return annotated


def maybe_plot(path: Path, summary_rows: list[dict[str, float | int | str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"scenario plot skipped: {exc}")
        return
    if not summary_rows:
        return

    scenarios = list(dict.fromkeys(str(row["scenario"]) for row in summary_rows))
    policies = list(dict.fromkeys(str(row["policy"]) for row in summary_rows))
    metrics = [
        ("pos_rmse", "Final localization RMSE (m)", False),
        ("hit_rate", "Success rate", True),
        ("q_rmse", "Strength RMSE", False),
        ("mean_observations", "Mean observations", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16, 8), constrained_layout=True)
    width = min(0.8 / max(len(policies), 1), 0.32)
    xs = torch.arange(len(scenarios)).tolist()
    center = (len(policies) - 1) / 2.0
    for ax, (metric, title, is_rate) in zip(axes.flat, metrics):
        for policy_idx, policy in enumerate(policies):
            values = []
            for scenario in scenarios:
                match = [row for row in summary_rows if row["scenario"] == scenario and row["policy"] == policy]
                values.append(float(match[0][metric]) if match else 0.0)
            ax.bar([x + (policy_idx - center) * width for x in xs], values, width=width, label=policy)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(scenarios, rotation=35, ha="right")
        if is_rate:
            ax.set_ylim(0.0, 1.0)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def maybe_plot_noise(path: Path, summary_rows: list[dict[str, float | int | str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"noise plot skipped: {exc}")
        return
    noise_rows = [
        row
        for row in summary_rows
        if str(row["scenario"]) in {"easy_center", "nominal", "noise_x2", "noise_x3"}
    ]
    if not noise_rows:
        return
    policies = list(dict.fromkeys(str(row["policy"]) for row in noise_rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for policy in policies:
        rows = sorted([row for row in noise_rows if row["policy"] == policy], key=lambda row: float(row["noise_scale"]))
        axes[0].plot([float(row["noise_scale"]) for row in rows], [float(row["pos_rmse"]) for row in rows], marker="o", label=policy)
        axes[1].plot([float(row["noise_scale"]) for row in rows], [float(row["hit_rate"]) for row in rows], marker="o", label=policy)
    axes[0].set_title("Noise mismatch difficulty")
    axes[0].set_xlabel("true noise scale (PF assumption fixed at 1x)")
    axes[0].set_ylabel("position RMSE (m)")
    axes[1].set_title("Success under changing true noise")
    axes[1].set_xlabel("true noise scale (PF assumption fixed at 1x)")
    axes[1].set_ylabel("hit rate")
    axes[1].set_ylim(0.0, 1.0)
    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.legend()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def maybe_plot_wind(path: Path, summary_rows: list[dict[str, float | int | str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"wind plot skipped: {exc}")
        return
    wind_rows = [row for row in summary_rows if str(row["scenario"]).startswith("wind_")]
    if not wind_rows:
        return
    scenarios = list(dict.fromkeys(str(row["scenario"]) for row in wind_rows))
    policies = list(dict.fromkeys(str(row["policy"]) for row in wind_rows))
    metrics = [
        ("pos_rmse", "Localization RMSE (m)", None),
        ("hit_rate", "Success rate", (0.0, 1.0)),
        ("mean_observations", "Mean observations", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), constrained_layout=True)
    width = min(0.8 / max(len(policies), 1), 0.28)
    xs = torch.arange(len(scenarios)).tolist()
    center = (len(policies) - 1) / 2.0
    for ax, (metric, title, ylim) in zip(axes, metrics):
        for policy_idx, policy in enumerate(policies):
            values = []
            for scenario in scenarios:
                match = [row for row in wind_rows if row["scenario"] == scenario and row["policy"] == policy]
                values.append(float(match[0][metric]) if match else 0.0)
            ax.bar([x + (policy_idx - center) * width for x in xs], values, width=width, label=policy)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(scenarios, rotation=25, ha="right")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Expected wind vs. rotated known/mismatched wind")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    models, image_cfg = load_active_models(args, device)
    model = models["resnet"][0]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, float | int | str]] = []
    trajectory_rows: list[dict[str, float | int | str]] = []
    per_source_rows: list[dict[str, float | int | str]] = []

    print(
        "active scenario sweep: "
        f"scenarios={args.scenarios}, policies={args.policies}, envs={args.num_envs}, "
        f"steps={args.steps}, true_base_noise=({args.base_env_sig},{args.base_sensor_sig_m}), "
        f"pf_fixed_noise=({args.pf_env_sig},{args.pf_sensor_sig_m}), "
        f"pf_wind_mode={args.pf_wind_mode}",
        flush=True,
    )

    for scenario_idx, scenario_name in enumerate(args.scenarios):
        scenario = SCENARIOS[scenario_name]
        true_env_sig = args.base_env_sig * scenario.noise_scale
        true_sensor_sig_m = args.base_sensor_sig_m * scenario.noise_scale
        env_config = gas_config_for_noise(image_cfg=image_cfg, env_sig=true_env_sig, sensor_sig_m=true_sensor_sig_m)
        pf_config = gas_config_for_noise(image_cfg=image_cfg, env_sig=args.pf_env_sig, sensor_sig_m=args.pf_sensor_sig_m)
        env_modifier = make_env_modifier(scenario, image_cfg, random_wind=args.random_wind)
        true_wind_phi = scenario_true_wind_phi(image_cfg, scenario)
        pf_wind_phi = scenario_pf_wind_phi(image_cfg=image_cfg, scenario=scenario, mode=args.pf_wind_mode)
        pf_wind_speed = None if args.pf_wind_mode == "true" else float(image_cfg.wind_speed)
        true_wind_phi_deg = math.degrees(true_wind_phi)
        pf_wind_phi_deg = None if pf_wind_phi is None else math.degrees(pf_wind_phi)
        pf_wind_phi_error_deg = 0.0 if pf_wind_phi is None else angular_error_deg(true_wind_phi, pf_wind_phi)
        pf_wind_label = "true" if pf_wind_phi_deg is None else f"{pf_wind_phi_deg:.1f}deg"
        scenario_frames: dict[str, list[dict[str, Any]]] = {}
        scenario_frames_by_env: dict[int, dict[str, list[dict[str, Any]]]] = {}

        run_args = copy.copy(args)
        run_args.seed = args.seed + scenario_idx * 10007
        run_args.gui = False
        run_args.gui_env = 0
        run_args.gif = bool(args.gif)
        run_args.gui_every = max(1, int(args.gif_every))
        run_args.gui_stride = max(1, int(args.gif_stride))
        run_args.gif_all_envs = bool(args.gif_all_envs)

        print(
            f"\nscenario={scenario.name} difficulty={scenario.difficulty} "
            f"true_noise=({true_env_sig:.3g},{true_sensor_sig_m:.3g}) "
            f"pf_noise=({args.pf_env_sig:.3g},{args.pf_sensor_sig_m:.3g}) "
            f"true_wind={true_wind_phi_deg:.1f}deg "
            f"pf_wind={pf_wind_label} "
            f"wind_err={pf_wind_phi_error_deg:.1f}deg",
            flush=True,
        )

        for policy in args.policies:
            policy_rows, frames, final, policy_per_env, policy_frames_by_env = run_policy(
                args=run_args,
                model=model,
                image_cfg=image_cfg,
                policy=policy,
                device=device,
                models=models,
                env_config=env_config,
                pf_config=pf_config,
                env_modifier=env_modifier,
                pf_wind_phi=pf_wind_phi,
                pf_wind_speed=pf_wind_speed,
            )
            annotated_policy_rows = annotate_rows(
                policy_rows,
                scenario=scenario,
                true_env_sig=true_env_sig,
                true_sensor_sig_m=true_sensor_sig_m,
                pf_env_sig=args.pf_env_sig,
                pf_sensor_sig_m=args.pf_sensor_sig_m,
                pf_wind_mode=args.pf_wind_mode,
                true_wind_phi_deg=true_wind_phi_deg,
                pf_wind_phi_deg=pf_wind_phi_deg,
                pf_wind_phi_error_deg=pf_wind_phi_error_deg,
            )
            annotated_final = annotate_rows(
                [final],
                scenario=scenario,
                true_env_sig=true_env_sig,
                true_sensor_sig_m=true_sensor_sig_m,
                pf_env_sig=args.pf_env_sig,
                pf_sensor_sig_m=args.pf_sensor_sig_m,
                pf_wind_mode=args.pf_wind_mode,
                true_wind_phi_deg=true_wind_phi_deg,
                pf_wind_phi_deg=pf_wind_phi_deg,
                pf_wind_phi_error_deg=pf_wind_phi_error_deg,
            )[0]
            annotated_per_env = annotate_rows(
                policy_per_env,
                scenario=scenario,
                true_env_sig=true_env_sig,
                true_sensor_sig_m=true_sensor_sig_m,
                pf_env_sig=args.pf_env_sig,
                pf_sensor_sig_m=args.pf_sensor_sig_m,
                pf_wind_mode=args.pf_wind_mode,
                true_wind_phi_deg=true_wind_phi_deg,
                pf_wind_phi_deg=pf_wind_phi_deg,
                pf_wind_phi_error_deg=pf_wind_phi_error_deg,
            )
            trajectory_rows.extend(annotated_policy_rows)
            summary_rows.append(annotated_final)
            per_source_rows.extend(annotated_per_env)
            scenario_frames[policy] = frames
            for env_index, env_frames in policy_frames_by_env.items():
                scenario_frames_by_env.setdefault(env_index, {})[policy] = env_frames
            print(
                f"{policy:>11s} | pos={float(final['pos_rmse']):.3f}m "
                f"hit={float(final['hit_rate']):.3f} q={float(final['q_rmse']):.1f}",
                flush=True,
            )

        if args.gif:
            gif_dir = args.out_dir / "gifs"
            write_gif(
                gif_dir / f"{scenario.name}.gif",
                image_cfg,
                scenario_frames,
                fps=args.gif_fps,
                dpi=args.gif_dpi,
            )
            if args.gif_all_envs:
                per_env_dir = args.out_dir / "per_source_gifs" / scenario.name
                for env_index, frames_by_policy in sorted(scenario_frames_by_env.items()):
                    write_gif(
                        per_env_dir / f"source_{env_index:02d}.gif",
                        image_cfg,
                        frames_by_policy,
                        fps=args.gif_fps,
                        dpi=args.gif_dpi,
                        metric_key="pos_error",
                    )

    summary_path = args.out_dir / "active_scenario_summary.csv"
    trajectory_path = args.out_dir / "active_scenario_trajectory.csv"
    per_source_path = args.out_dir / "active_scenario_per_source.csv"
    write_rows(summary_path, summary_rows)
    write_rows(trajectory_path, trajectory_rows)
    write_rows(per_source_path, per_source_rows)
    if args.plot:
        maybe_plot(args.out_dir / "active_scenario_summary.png", summary_rows)
        maybe_plot_noise(args.out_dir / "active_scenario_noise_mismatch.png", summary_rows)
        maybe_plot_wind(args.out_dir / "active_scenario_wind_mismatch.png", summary_rows)

    print(f"\nsummary: {summary_path}")
    print(f"trajectory: {trajectory_path}")
    print(f"per-source: {per_source_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'active_scenario_summary.png'}")
        print(f"plot: {args.out_dir / 'active_scenario_noise_mismatch.png'}")
        print(f"plot: {args.out_dir / 'active_scenario_wind_mismatch.png'}")
    if args.gif:
        print(f"gifs: {args.out_dir / 'gifs'}")
        if args.gif_all_envs:
            print(f"per-source gifs: {args.out_dir / 'per_source_gifs'}")


if __name__ == "__main__":
    main()
