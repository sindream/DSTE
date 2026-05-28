from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Any

import torch

from .active_search_image import load_active_models, parse_policies, run_policy, write_gif
from .active_search_scenarios import (
    SCENARIOS,
    angular_error_deg,
    annotate_rows,
    gas_config_for_noise,
    make_env_modifier,
    parse_names,
    scenario_pf_wind_phi,
    scenario_true_wind_phi,
)
from ..core.io_utils import write_rows
from ..evaluation.compare_pf_svgd import resolve_device
from ..models.source_inference import DEFAULT_ENTROPY_THRESHOLD


STRESS_SCENARIOS = [
    "pf_ideal",
    "pf_noise_x2",
    "pf_noise_x3",
    "pf_wind_30deg",
    "pf_wind_60deg",
    "pf_noise_x2_wind_30deg",
    "pf_noise_x3_wind_60deg",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Active-search stress test: wind-trained ResNet utility policy, PF utility policy, and gradient baseline."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/image_source_resnet_wind/best.pt"))
    parser.add_argument("--set-checkpoint", type=Path, default=Path("runs/set_source_transformer_full/best.pt"))
    parser.add_argument("--gru-checkpoint", type=Path, default=Path("runs/gru_source_full/best.pt"))
    parser.add_argument(
        "--scenarios",
        type=lambda text: parse_names(text, set(SCENARIOS)),
        default=list(STRESS_SCENARIOS),
    )
    parser.add_argument("--policies", type=parse_policies, default=parse_policies("resnet_utility,pf_utility,gradient"))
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
    parser.add_argument("--pf-env-sig", type=float, default=0.4)
    parser.add_argument("--pf-sensor-sig-m", type=float, default=0.2)
    parser.add_argument(
        "--pf-wind-mode",
        choices=["scenario", "true", "expected"],
        default="scenario",
        help="scenario applies each stress case's PF assumption; true makes PF ideal for wind; expected fixes PF to checkpoint wind.",
    )
    parser.add_argument("--random-wind", action="store_true")
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/active_resnet_pf_stress"))
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gif-all-envs", action="store_true")
    parser.add_argument("--gif-every", type=int, default=3)
    parser.add_argument("--gif-stride", type=int, default=2)
    parser.add_argument("--gif-fps", type=int, default=8)
    parser.add_argument("--gif-dpi", type=int, default=100)
    return parser.parse_args()


def plot_stress_summary(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"stress plot skipped: {exc}")
        return
    if not rows:
        return
    scenarios = list(dict.fromkeys(str(row["scenario"]) for row in rows))
    policies = list(dict.fromkeys(str(row["policy"]) for row in rows))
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
                match = [row for row in rows if row["scenario"] == scenario and row["policy"] == policy]
                values.append(float(match[0][metric]) if match else 0.0)
            ax.bar([x + (policy_idx - center) * width for x in xs], values, width=width, label=policy)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(scenarios, rotation=30, ha="right")
        if is_rate:
            ax.set_ylim(0.0, 1.0)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Active search under PF assumption stress")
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
        "active ResNet/PF/gradient stress: "
        f"checkpoint={args.checkpoint}, scenarios={args.scenarios}, policies={args.policies}, "
        f"envs={args.num_envs}, steps={args.steps}, pf_noise=({args.pf_env_sig},{args.pf_sensor_sig_m}), "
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

        run_args = copy.copy(args)
        run_args.seed = args.seed + scenario_idx * 10007
        run_args.gui = False
        run_args.gui_env = 0
        run_args.gif = bool(args.gif)
        run_args.gui_every = max(1, int(args.gif_every))
        run_args.gui_stride = max(1, int(args.gif_stride))
        run_args.gif_all_envs = bool(args.gif_all_envs)

        scenario_frames: dict[str, list[dict[str, Any]]] = {}
        scenario_frames_by_env: dict[int, dict[str, list[dict[str, Any]]]] = {}
        print(
            f"\nscenario={scenario.name} difficulty={scenario.difficulty} "
            f"true_noise=({true_env_sig:.3g},{true_sensor_sig_m:.3g}) "
            f"pf_noise=({args.pf_env_sig:.3g},{args.pf_sensor_sig_m:.3g}) "
            f"true_wind={true_wind_phi_deg:.1f}deg pf_wind={pf_wind_label} "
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
                f"{policy:>14s} | pos={float(final['pos_rmse']):.3f}m "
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
                    )

    summary_path = args.out_dir / "active_resnet_pf_stress_summary.csv"
    trajectory_path = args.out_dir / "active_resnet_pf_stress_trajectory.csv"
    per_source_path = args.out_dir / "active_resnet_pf_stress_per_source.csv"
    write_rows(summary_path, summary_rows)
    write_rows(trajectory_path, trajectory_rows)
    write_rows(per_source_path, per_source_rows)
    if args.plot:
        plot_stress_summary(args.out_dir / "active_resnet_pf_stress_summary.png", summary_rows)

    print(f"\nsummary: {summary_path}")
    print(f"trajectory: {trajectory_path}")
    print(f"per-source: {per_source_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'active_resnet_pf_stress_summary.png'}")
    if args.gif:
        print(f"gifs: {args.out_dir / 'gifs'}")
        if args.gif_all_envs:
            print(f"per-source gifs: {args.out_dir / 'per_source_gifs'}")


if __name__ == "__main__":
    main()
