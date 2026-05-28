from __future__ import annotations

import argparse
from pathlib import Path
import time

from ..active.active_search_scenarios import SCENARIOS, parse_names
from ..evaluation.compare_pf_svgd import resolve_device
from ..models.source_inference import DEFAULT_ENTROPY_THRESHOLD
from ..core.io_utils import write_rows
from .random_sensing_scenarios import (
    load_estimators,
    parse_model_names,
    plot_by_observation,
    plot_summary,
    run_scenario,
    write_random_sensing_gif,
)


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
        description="Random-sensing stress test: wind-trained ResNet estimator vs PF as observations accumulate."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/image_source_resnet_wind/best.pt"))
    parser.add_argument("--set-checkpoint", type=Path, default=Path("runs/set_source_transformer_full/best.pt"))
    parser.add_argument("--gru-checkpoint", type=Path, default=Path("runs/gru_source_full/best.pt"))
    parser.add_argument("--models", type=parse_model_names, default=parse_model_names("resnet,pf"))
    parser.add_argument(
        "--scenarios",
        type=lambda text: parse_names(text, set(SCENARIOS)),
        default=list(STRESS_SCENARIOS),
    )
    parser.add_argument(
        "--gif-scenarios",
        type=lambda text: parse_names(text, set(SCENARIOS)),
        default=list(STRESS_SCENARIOS),
    )
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--obs-per-step", type=int, default=1)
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
    parser.add_argument("--pf-env-sig", type=float, default=0.4)
    parser.add_argument("--pf-sensor-sig-m", type=float, default=0.2)
    parser.add_argument(
        "--pf-wind-mode",
        choices=["scenario", "true", "expected"],
        default="scenario",
        help="scenario applies each stress case's PF assumption; true makes PF ideal for wind; expected fixes PF to checkpoint wind.",
    )
    parser.add_argument("--random-wind", action="store_true")
    parser.add_argument("--seed", type=int, default=191)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/random_resnet_pf_stress"))
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gif-all-envs", action="store_true")
    parser.add_argument("--gif-env", type=int, default=0)
    parser.add_argument("--gif-every", type=int, default=3)
    parser.add_argument("--gif-stride", type=int, default=2)
    parser.add_argument("--gif-fps", type=int, default=8)
    parser.add_argument("--gif-dpi", type=int, default=100)
    return parser.parse_args()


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
        "random ResNet/PF stress: "
        f"checkpoint={args.checkpoint}, models={model_names}, scenarios={args.scenarios}, "
        f"envs={args.num_envs}, steps={args.steps}, obs_per_step={args.obs_per_step}, "
        f"pf_noise=({args.pf_env_sig},{args.pf_sensor_sig_m}), pf_wind_mode={args.pf_wind_mode}",
        flush=True,
    )

    trajectory_rows = []
    summary_rows = []
    per_source_rows = []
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

    trajectory_path = args.out_dir / "random_resnet_pf_stress_trajectory.csv"
    summary_path = args.out_dir / "random_resnet_pf_stress_summary.csv"
    per_source_path = args.out_dir / "random_resnet_pf_stress_per_source.csv"
    write_rows(trajectory_path, trajectory_rows)
    write_rows(summary_path, summary_rows)
    write_rows(per_source_path, per_source_rows)
    if args.plot:
        plot_by_observation(
            args.out_dir / "random_resnet_pf_stress_by_observations.png",
            trajectory_rows,
            args.scenarios,
            model_names,
        )
        plot_summary(args.out_dir / "random_resnet_pf_stress_summary.png", summary_rows, model_names)

    print(f"\ncompleted in {time.perf_counter() - started:.2f}s")
    print(f"summary: {summary_path}")
    print(f"trajectory: {trajectory_path}")
    print(f"per-source: {per_source_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'random_resnet_pf_stress_by_observations.png'}")
        print(f"plot: {args.out_dir / 'random_resnet_pf_stress_summary.png'}")
    if args.gif:
        print(f"gifs: {args.out_dir / 'gifs'}")
        if args.gif_all_envs:
            print(f"per-source gifs: {args.out_dir / 'per_source_gifs'}")


if __name__ == "__main__":
    main()
