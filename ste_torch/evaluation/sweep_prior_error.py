from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time

import torch

from ..core.env import ParallelGasSourceEnv
from ..core.gas import GasModelConfig
from ..core.io_utils import write_rows
from ..core.metrics import estimator_metrics
from ..inference.estimators import TorchParticleFilter, TorchSVGD
from .compare_pf_svgd import resolve_device


def parse_levels(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item.strip()]


def parse_params(text: str) -> set[str]:
    params = {item.strip() for item in text.split(",") if item.strip()}
    valid = {"gas_d", "gas_t", "env_sig"}
    unknown = params - valid
    if unknown:
        raise ValueError(f"unknown perturbation parameter(s): {sorted(unknown)}")
    return params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep assumed gas-model prior error and compare PF/SVGD degradation.")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--sensor-mode", choices=["random", "grid"], default="grid")
    parser.add_argument("--obs-per-step", type=int, default=1)
    parser.add_argument("--grid-size", type=int, default=4)
    parser.add_argument("--grid-layout", choices=["edges", "centers"], default="edges")
    parser.add_argument("--grid-margin", type=float, default=None)
    parser.add_argument("--grid-independent-wind", action="store_true")
    parser.add_argument("--compat", choices=["gym", "matched"], default="gym")
    parser.add_argument("--svgd-iters", type=int, default=5)
    parser.add_argument("--svgd-lr", type=float, default=0.005)
    parser.add_argument("--svgd-sum-logp", action="store_true")
    parser.add_argument("--svgd-sample-q", action="store_true")
    parser.add_argument("--levels", type=parse_levels, default=parse_levels("0,0.1,0.25,0.5,0.75,1.0"))
    parser.add_argument("--perturb", type=parse_params, default=parse_params("gas_d,gas_t,env_sig"))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/prior_error_sweep"))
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


def maybe_plot(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return

    levels = sorted({float(row["error_level"]) for row in rows})
    series: dict[str, list[float]] = {key: [] for key in ["pf_pos_rmse", "svgd_pos_rmse", "pf_q_rmse", "svgd_q_rmse"]}
    for level in levels:
        level_rows = [row for row in rows if float(row["error_level"]) == level]
        for key in series:
            vals = torch.tensor([float(row[key]) for row in level_rows])
            series[key].append(float(vals.mean()))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    x = [level * 100.0 for level in levels]
    axes[0].plot(x, series["pf_pos_rmse"], marker="o", label="PF")
    axes[0].plot(x, series["svgd_pos_rmse"], marker="o", label="SVGD")
    axes[0].set_xlabel("lognormal prior error scale (%)")
    axes[0].set_ylabel("position RMSE")
    axes[0].set_title("Source location degradation")
    axes[0].legend()
    axes[1].plot(x, series["pf_q_rmse"], marker="o", label="PF")
    axes[1].plot(x, series["svgd_q_rmse"], marker="o", label="SVGD")
    axes[1].set_xlabel("lognormal prior error scale (%)")
    axes[1].set_ylabel("q RMSE")
    axes[1].set_title("Source strength degradation")
    axes[1].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_trial(args: argparse.Namespace, device: torch.device, level: float, repeat: int) -> dict[str, float | int | str]:
    config = GasModelConfig()
    seed = args.seed + repeat * 1009
    env = ParallelGasSourceEnv(args.num_envs, config=config, device=device, seed=seed)
    state = env.true_state()
    dtype = state["gas_d"].dtype
    perturb_generator = torch.Generator(device=device)
    perturb_generator.manual_seed(args.seed + 7919 * repeat + int(level * 10000))

    gas_d_factor = multiplicative_noise_like(state["gas_d"], level, perturb_generator) if "gas_d" in args.perturb else torch.ones_like(state["gas_d"])
    gas_t_factor = multiplicative_noise_like(state["gas_t"], level, perturb_generator) if "gas_t" in args.perturb else torch.ones_like(state["gas_t"])
    env_sig_factor = scalar_multiplicative_noise(device, dtype, level, perturb_generator) if "env_sig" in args.perturb else 1.0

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
        average_log_likelihood=not args.svgd_sum_logp,
        analytic_q=not args.svgd_sample_q,
    )

    for _ in range(args.steps):
        if args.sensor_mode == "grid":
            obs = env.observe_grid(
                args.grid_size,
                margin=args.grid_margin,
                layout=args.grid_layout,
                shared_wind=not args.grid_independent_wind,
            )
        else:
            obs = env.step(args.obs_per_step)
        pf.update(obs.xy, obs.measurement, obs.wind_phi, obs.wind_speed)
        svgd.update(obs.xy, obs.measurement, obs.wind_phi, obs.wind_speed, iters=args.svgd_iters)

    pf_metrics = estimator_metrics(pf.estimate(), state["source_xy"], state["source_q"])
    svgd_metrics = estimator_metrics(svgd.estimate_weighted(), state["source_xy"], state["source_q"])
    return {
        "error_level": level,
        "repeat": repeat,
        "perturb": ",".join(sorted(args.perturb)),
        "compat": args.compat,
        "sensor_mode": args.sensor_mode,
        "gas_d_mare": float(((assumed_gas_d / state["gas_d"]) - 1.0).abs().mean().cpu()),
        "gas_t_mare": float(((assumed_gas_t / state["gas_t"]) - 1.0).abs().mean().cpu()),
        "env_sig_rel_error": abs(env_sig_factor - 1.0),
        "pf_pos_rmse": pf_metrics["pos_rmse"],
        "pf_q_rmse": pf_metrics["q_rmse"],
        "svgd_pos_rmse": svgd_metrics["pos_rmse"],
        "svgd_q_rmse": svgd_metrics["q_rmse"],
    }


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    rows: list[dict[str, float | int | str]] = []
    started = time.perf_counter()
    total = len(args.levels) * args.repeats
    count = 0
    for level in args.levels:
        for repeat in range(args.repeats):
            count += 1
            row = run_trial(args, device, level, repeat)
            rows.append(row)
            print(
                f"[{count}/{total}] level={level:.3f} repeat={repeat} | "
                f"PF pos {row['pf_pos_rmse']:.3f}, q {row['pf_q_rmse']:.1f} | "
                f"SVGD pos {row['svgd_pos_rmse']:.3f}, q {row['svgd_q_rmse']:.1f}"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "prior_error_metrics.csv"
    write_rows(csv_path, rows)
    if args.plot:
        maybe_plot(args.out_dir / "prior_error_degradation.png", rows)
    print(f"\ncompleted in {time.perf_counter() - started:.2f}s")
    print(f"metrics: {csv_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'prior_error_degradation.png'}")


if __name__ == "__main__":
    main()
