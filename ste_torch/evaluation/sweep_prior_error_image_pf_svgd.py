from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time
from typing import Any

import torch

from .compare_pf_svgd import resolve_device
from ..core.env import ParallelGasSourceEnv
from ..core.gas import GasModelConfig
from ..core.io_utils import write_rows
from ..core.metrics import estimator_metrics
from ..data.image_data import rasterize_observation_image
from ..inference.estimators import TorchParticleFilter, TorchSVGD
from ..models.source_inference import load_image_model, neural_estimate


def parse_levels(text: str) -> list[float]:
    levels = [float(item) for item in text.split(",") if item.strip()]
    if not levels:
        raise ValueError("at least one error level is required")
    return levels


def parse_params(text: str) -> set[str]:
    params = {item.strip() for item in text.split(",") if item.strip()}
    valid = {"gas_d", "gas_t", "env_sig", "wind_phi", "wind_speed"}
    unknown = params - valid
    if unknown:
        raise ValueError(f"unknown perturbation parameter(s): {sorted(unknown)}")
    return params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Show that PF/SVGD degrade under wrong gas-model priors while the image model, "
            "which only consumes observations, stays comparatively robust."
        )
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/image_source_resnet_gn/best.pt"))
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--obs-per-step", type=int, default=1)
    parser.add_argument("--compat", choices=["gym", "matched"], default="gym")
    parser.add_argument("--svgd-iters", type=int, default=5)
    parser.add_argument("--svgd-lr", type=float, default=0.005)
    parser.add_argument(
        "--svgd-average-logp",
        action="store_true",
        help="Use average per-observation log likelihood. Default uses summed posterior concentration.",
    )
    parser.add_argument("--svgd-sample-q", action="store_true")
    parser.add_argument("--neural-estimator", choices=["expected", "map"], default="map")
    parser.add_argument("--levels", type=parse_levels, default=parse_levels("0,0.1,0.25,0.5,0.75,1.0"))
    parser.add_argument("--perturb", type=parse_params, default=parse_params("gas_d,gas_t,env_sig"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--wind-phi-std-deg",
        type=float,
        default=45.0,
        help="Std-dev at error level 1.0 when perturbing wind_phi.",
    )
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/prior_error_image_pf_svgd"))
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def multiplicative_noise_like(base: torch.Tensor, level: float, generator: torch.Generator) -> torch.Tensor:
    if level == 0:
        return torch.ones_like(base)
    eps = torch.randn(base.shape, device=base.device, dtype=base.dtype, generator=generator)
    return torch.exp(eps * level).clamp(0.05, 20.0)


def scalar_multiplicative_noise(device: torch.device, dtype: torch.dtype, level: float, generator: torch.Generator) -> float:
    if level == 0:
        return 1.0
    eps = torch.randn((), device=device, dtype=dtype, generator=generator)
    return float(torch.exp(eps * level).clamp(0.05, 20.0).cpu())


def wind_phi_bias_like(base: torch.Tensor, level: float, std_deg_at_level1: float, generator: torch.Generator) -> torch.Tensor:
    if level == 0:
        return torch.zeros_like(base)
    std = torch.deg2rad(torch.as_tensor(std_deg_at_level1 * level, device=base.device, dtype=base.dtype))
    return torch.randn(base.shape, device=base.device, dtype=base.dtype, generator=generator) * std


def mean_by_level(rows: list[dict[str, float | int | str]], key: str, level: float) -> float:
    vals = torch.tensor([float(row[key]) for row in rows if float(row["error_level"]) == level])
    return float(vals.mean()) if vals.numel() else float("nan")


def maybe_plot(
    out_dir: Path,
    summary_rows: list[dict[str, float | int | str]],
    trajectory_rows: list[dict[str, float | int | str]],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return

    levels = sorted({float(row["error_level"]) for row in summary_rows})
    x = [level * 100.0 for level in levels]
    methods = [("image", "Image", "purple"), ("pf", "PF", "tab:blue"), ("svgd", "SVGD", "tab:green")]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for prefix, label, color in methods:
        pos = [mean_by_level(summary_rows, f"{prefix}_pos_rmse", level) for level in levels]
        q = [mean_by_level(summary_rows, f"{prefix}_q_rmse", level) for level in levels]
        axes[0, 0].plot(x, pos, marker="o", label=label, color=color)
        axes[0, 1].plot(x, q, marker="o", label=label, color=color)

        pos0 = max(pos[0], 1e-9)
        q0 = max(q[0], 1e-9)
        axes[1, 0].plot(x, [v / pos0 for v in pos], marker="o", label=label, color=color)
        axes[1, 1].plot(x, [v / q0 for v in q], marker="o", label=label, color=color)

    axes[0, 0].set_title("Location error under wrong priors")
    axes[0, 0].set_ylabel("position RMSE (m)")
    axes[0, 1].set_title("Strength error under wrong priors")
    axes[0, 1].set_ylabel("q RMSE")
    axes[1, 0].set_title("Relative location degradation")
    axes[1, 0].set_ylabel("RMSE / level-0 RMSE")
    axes[1, 1].set_title("Relative strength degradation")
    axes[1, 1].set_ylabel("RMSE / level-0 RMSE")
    for ax in axes.flat:
        ax.set_xlabel("prior error level, lognormal sigma (%)")
        ax.grid(True, alpha=0.25)
        ax.legend()
    fig.savefig(out_dir / "prior_error_robustness.png", dpi=170)
    plt.close(fig)

    if trajectory_rows:
        selected = [levels[0], levels[-1]]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        for level in selected:
            level_rows = [row for row in trajectory_rows if float(row["error_level"]) == level and int(row["repeat"]) == 0]
            level_rows.sort(key=lambda row: int(row["step"]))
            obs = [int(row["observations"]) for row in level_rows]
            suffix = f"level {level:g}"
            for prefix, label, color in methods:
                line_style = "-" if level == selected[0] else "--"
                axes[0].plot(
                    obs,
                    [float(row[f"{prefix}_pos_rmse"]) for row in level_rows],
                    linestyle=line_style,
                    color=color,
                    label=f"{label}, {suffix}",
                )
                axes[1].plot(
                    obs,
                    [float(row[f"{prefix}_q_rmse"]) for row in level_rows],
                    linestyle=line_style,
                    color=color,
                    label=f"{label}, {suffix}",
                )
        axes[0].set_title("Convergence: location")
        axes[0].set_xlabel("observations")
        axes[0].set_ylabel("position RMSE (m)")
        axes[1].set_title("Convergence: strength")
        axes[1].set_xlabel("observations")
        axes[1].set_ylabel("q RMSE")
        for ax in axes:
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)
        fig.savefig(out_dir / "prior_error_convergence_examples.png", dpi=170)
        plt.close(fig)


def _svgd_estimates(svgd: TorchSVGD) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return svgd.estimate_weighted(), svgd.estimate_map(), svgd.estimate()


@torch.no_grad()
def _image_estimate(model, image_cfg, hist_xy: torch.Tensor, hist_measurement: torch.Tensor, mode: str) -> tuple[torch.Tensor, float]:
    image = rasterize_observation_image(image_cfg, hist_xy, hist_measurement)
    pred = model(image)
    estimate, _, entropy = neural_estimate(pred, image_cfg, mode=mode)
    return estimate, float(entropy.mean().cpu())


def run_trial(
    args: argparse.Namespace,
    *,
    device: torch.device,
    model,
    image_cfg,
    level: float,
    repeat: int,
) -> tuple[dict[str, float | int | str], list[dict[str, float | int | str]]]:
    config = GasModelConfig(
        court_lx=image_cfg.court_lx,
        court_ly=image_cfg.court_ly,
        source_margin_frac=image_cfg.source_margin_frac,
    )
    seed = args.seed + repeat * 1009
    env = ParallelGasSourceEnv(args.num_envs, config=config, device=device, seed=seed)
    env.wind_mean_phi = torch.full_like(env.wind_mean_phi, float(image_cfg.wind_phi))
    env.wind_mean_speed = torch.full_like(env.wind_mean_speed, float(image_cfg.wind_speed))
    state = env.true_state()
    dtype = state["gas_d"].dtype

    perturb_generator = torch.Generator(device=device)
    # Use the same base perturbation for all levels within a repeat, then scale
    # it by `level`. This makes the x-axis an actual increasing error severity
    # instead of a fresh random draw at every point.
    perturb_generator.manual_seed(args.seed + 7919 * repeat)
    gas_d_factor = (
        multiplicative_noise_like(state["gas_d"], level, perturb_generator)
        if "gas_d" in args.perturb
        else torch.ones_like(state["gas_d"])
    )
    gas_t_factor = (
        multiplicative_noise_like(state["gas_t"], level, perturb_generator)
        if "gas_t" in args.perturb
        else torch.ones_like(state["gas_t"])
    )
    env_sig_factor = (
        scalar_multiplicative_noise(device, dtype, level, perturb_generator) if "env_sig" in args.perturb else 1.0
    )
    wind_phi_bias = (
        wind_phi_bias_like(state["wind_mean_phi"], level, args.wind_phi_std_deg, perturb_generator)
        if "wind_phi" in args.perturb
        else torch.zeros_like(state["wind_mean_phi"])
    )
    wind_speed_factor = (
        multiplicative_noise_like(state["wind_mean_speed"].clamp_min(1e-6), level, perturb_generator)
        if "wind_speed" in args.perturb
        else torch.ones_like(state["wind_mean_speed"])
    )

    assumed_gas_d = state["gas_d"] * gas_d_factor
    assumed_gas_t = state["gas_t"] * gas_t_factor
    assumed_config = replace(config, env_sig=config.env_sig * env_sig_factor)

    pf = TorchParticleFilter(
        args.num_envs,
        args.particles,
        assumed_gas_d,
        assumed_gas_t,
        config=assumed_config,
        seed=seed + 11,
        gym_compat=args.compat == "gym",
    )
    svgd = TorchSVGD(
        args.num_envs,
        args.particles,
        assumed_gas_d,
        assumed_gas_t,
        config=assumed_config,
        seed=seed + 23,
        gym_compat=args.compat == "gym",
        lr=args.svgd_lr,
        average_log_likelihood=args.svgd_average_logp,
        analytic_q=not args.svgd_sample_q,
    )

    hist_xy: list[torch.Tensor] = []
    hist_measurement: list[torch.Tensor] = []
    trajectory_rows: list[dict[str, float | int | str]] = []

    for step in range(1, args.steps + 1):
        obs = env.step(args.obs_per_step)
        hist_xy.append(obs.xy)
        hist_measurement.append(obs.measurement)

        assumed_phi = torch.remainder(obs.wind_phi + wind_phi_bias[:, None], 2.0 * torch.pi)
        assumed_speed = (obs.wind_speed * wind_speed_factor[:, None]).clamp_min(0.0)
        pf.update(obs.xy, obs.measurement, assumed_phi, assumed_speed)
        svgd.update(obs.xy, obs.measurement, assumed_phi, assumed_speed, iters=args.svgd_iters)

        hist_xy_tensor = torch.cat(hist_xy, dim=1)
        hist_measurement_tensor = torch.cat(hist_measurement, dim=1)
        image_est, image_entropy = _image_estimate(
            model,
            image_cfg,
            hist_xy_tensor,
            hist_measurement_tensor,
            args.neural_estimator,
        )
        pf_est = pf.estimate()
        svgd_weighted, svgd_map, svgd_mean = _svgd_estimates(svgd)

        image_metrics = estimator_metrics(image_est, state["source_xy"], state["source_q"])
        pf_metrics = estimator_metrics(pf_est, state["source_xy"], state["source_q"])
        svgd_metrics = estimator_metrics(svgd_weighted, state["source_xy"], state["source_q"])
        svgd_map_metrics = estimator_metrics(svgd_map, state["source_xy"], state["source_q"])
        svgd_mean_metrics = estimator_metrics(svgd_mean, state["source_xy"], state["source_q"])

        trajectory_rows.append(
            {
                "error_level": level,
                "repeat": repeat,
                "step": step,
                "observations": step * args.obs_per_step,
                "image_pos_rmse": image_metrics["pos_rmse"],
                "image_q_rmse": image_metrics["q_rmse"],
                "pf_pos_rmse": pf_metrics["pos_rmse"],
                "pf_q_rmse": pf_metrics["q_rmse"],
                "svgd_pos_rmse": svgd_metrics["pos_rmse"],
                "svgd_q_rmse": svgd_metrics["q_rmse"],
                "svgd_map_pos_rmse": svgd_map_metrics["pos_rmse"],
                "svgd_map_q_rmse": svgd_map_metrics["q_rmse"],
                "svgd_mean_pos_rmse": svgd_mean_metrics["pos_rmse"],
                "svgd_mean_q_rmse": svgd_mean_metrics["q_rmse"],
                "image_norm_entropy": image_entropy,
                "pf_ess_mean": float(pf.effective_sample_size().mean().cpu()),
            }
        )

    final = trajectory_rows[-1]
    summary = {
        "error_level": level,
        "repeat": repeat,
        "perturb": ",".join(sorted(args.perturb)),
        "compat": args.compat,
        "observations": args.steps * args.obs_per_step,
        "gas_d_mare": float(((assumed_gas_d / state["gas_d"]) - 1.0).abs().mean().cpu()),
        "gas_t_mare": float(((assumed_gas_t / state["gas_t"]) - 1.0).abs().mean().cpu()),
        "env_sig_rel_error": abs(env_sig_factor - 1.0),
        "wind_phi_mae_deg": float(torch.rad2deg(wind_phi_bias.abs()).mean().cpu()),
        "wind_speed_mare": float((wind_speed_factor - 1.0).abs().mean().cpu()),
        "image_pos_rmse": final["image_pos_rmse"],
        "image_q_rmse": final["image_q_rmse"],
        "pf_pos_rmse": final["pf_pos_rmse"],
        "pf_q_rmse": final["pf_q_rmse"],
        "svgd_pos_rmse": final["svgd_pos_rmse"],
        "svgd_q_rmse": final["svgd_q_rmse"],
        "svgd_map_pos_rmse": final["svgd_map_pos_rmse"],
        "svgd_map_q_rmse": final["svgd_map_q_rmse"],
        "svgd_mean_pos_rmse": final["svgd_mean_pos_rmse"],
        "svgd_mean_q_rmse": final["svgd_mean_q_rmse"],
        "image_norm_entropy": final["image_norm_entropy"],
        "pf_ess_mean": final["pf_ess_mean"],
    }
    return summary, trajectory_rows


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    model, image_cfg, _ = load_image_model(args.checkpoint, device)
    rows: list[dict[str, float | int | str]] = []
    trajectory_rows: list[dict[str, float | int | str]] = []
    started = time.perf_counter()
    total = len(args.levels) * args.repeats
    count = 0
    print(
        "sweeping prior mismatch: "
        f"checkpoint={args.checkpoint}, perturb={sorted(args.perturb)}, levels={args.levels}, repeats={args.repeats}",
        flush=True,
    )
    for level in args.levels:
        for repeat in range(args.repeats):
            count += 1
            summary, trajectory = run_trial(args, device=device, model=model, image_cfg=image_cfg, level=level, repeat=repeat)
            rows.append(summary)
            trajectory_rows.extend(trajectory)
            print(
                f"[{count}/{total}] level={level:.3f} repeat={repeat} | "
                f"Image {summary['image_pos_rmse']:.3f}m q {summary['image_q_rmse']:.1f} | "
                f"PF {summary['pf_pos_rmse']:.3f}m q {summary['pf_q_rmse']:.1f} | "
                f"SVGD {summary['svgd_pos_rmse']:.3f}m q {summary['svgd_q_rmse']:.1f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "prior_error_summary.csv"
    trajectory_path = args.out_dir / "prior_error_trajectory.csv"
    write_rows(summary_path, rows)
    write_rows(trajectory_path, trajectory_rows)
    if args.plot:
        maybe_plot(args.out_dir, rows, trajectory_rows)
    print(f"\ncompleted in {time.perf_counter() - started:.2f}s")
    print(f"summary: {summary_path}")
    print(f"trajectory: {trajectory_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'prior_error_robustness.png'}")
        print(f"plot: {args.out_dir / 'prior_error_convergence_examples.png'}")


if __name__ == "__main__":
    main()
