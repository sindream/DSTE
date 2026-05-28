from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from ..core.env import ParallelGasSourceEnv
from ..core.gas import GasModelConfig
from ..core.io_utils import write_rows
from ..core.metrics import estimator_metrics
from ..inference.estimators import TorchParticleFilter, TorchSVGD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Torch-parallel PF and SVGD for gas source estimation.")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--obs-per-step", type=int, default=1)
    parser.add_argument("--sensor-mode", choices=["random", "grid"], default="random")
    parser.add_argument("--grid-size", type=int, default=4)
    parser.add_argument("--grid-layout", choices=["edges", "centers"], default="edges")
    parser.add_argument("--grid-margin", type=float, default=None)
    parser.add_argument("--grid-independent-wind", action="store_true")
    parser.add_argument("--compat", choices=["gym", "matched"], default="gym")
    parser.add_argument("--svgd-iters", type=int, default=5)
    parser.add_argument("--svgd-lr", type=float, default=0.005)
    parser.add_argument("--svgd-sum-logp", action="store_true")
    parser.add_argument("--svgd-estimator", choices=["weighted", "mean", "map"], default="weighted")
    parser.add_argument("--svgd-no-adam", action="store_true")
    parser.add_argument("--svgd-sample-q", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", type=str, default="cuda:1", help="Torch device, e.g. cpu, cuda, cuda:0, cuda:1, or 1.")
    parser.add_argument("--gpu", type=int, default=None, help="Shortcut for --device cuda:<index>.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/pf_svgd"))
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def resolve_device(args: argparse.Namespace) -> torch.device:
    if args.gpu is not None:
        device_text = f"cuda:{args.gpu}"
    else:
        device_text = str(args.device)
        if device_text.isdigit():
            device_text = f"cuda:{device_text}"

    device = torch.device(device_text)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"requested {device}, but this PyTorch build cannot use CUDA "
                f"(torch version: {torch.__version__})"
            )
        index = 0 if device.index is None else device.index
        count = torch.cuda.device_count()
        if index < 0 or index >= count:
            raise RuntimeError(f"requested cuda:{index}, but only {count} CUDA device(s) are visible")
        torch.cuda.set_device(index)
        name = torch.cuda.get_device_name(index)
        print(f"device: cuda:{index} ({name})")
        return torch.device(f"cuda:{index}")

    print(f"device: {device}")
    return device


def maybe_plot(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return

    steps = [r["step"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(steps, [r["pf_pos_rmse"] for r in rows], label="PF")
    axes[0].plot(steps, [r["svgd_pos_rmse"] for r in rows], label="SVGD")
    axes[0].set_title("Source location RMSE")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("meters")
    axes[0].legend()
    axes[1].plot(steps, [r["pf_q_rmse"] for r in rows], label="PF")
    axes[1].plot(steps, [r["svgd_q_rmse"] for r in rows], label="SVGD")
    axes[1].set_title("Source strength RMSE")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("q")
    axes[1].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def svgd_estimate(svgd: TorchSVGD, mode: str) -> torch.Tensor:
    if mode == "weighted":
        return svgd.estimate_weighted()
    if mode == "map":
        return svgd.estimate_map()
    return svgd.estimate()


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    config = GasModelConfig()
    env = ParallelGasSourceEnv(args.num_envs, config=config, device=device, seed=args.seed)
    state = env.true_state()

    pf = TorchParticleFilter(
        args.num_envs,
        args.particles,
        state["gas_d"],
        state["gas_t"],
        config=config,
        seed=args.seed + 11,
        gym_compat=args.compat == "gym",
    )
    svgd = TorchSVGD(
        args.num_envs,
        args.particles,
        state["gas_d"],
        state["gas_t"],
        config=config,
        seed=args.seed + 23,
        gym_compat=args.compat == "gym",
        lr=args.svgd_lr,
        average_log_likelihood=not args.svgd_sum_logp,
        adam=not args.svgd_no_adam,
        analytic_q=not args.svgd_sample_q,
    )

    rows: list[dict[str, float | int | str]] = []
    obs_per_step = args.obs_per_step if args.sensor_mode == "random" else args.grid_size * args.grid_size
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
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
        pf_mean_metrics = estimator_metrics(pf.estimate_mean(), state["source_xy"], state["source_q"])
        pf_map_metrics = estimator_metrics(pf.estimate_map(), state["source_xy"], state["source_q"])
        svgd_metrics = estimator_metrics(svgd_estimate(svgd, args.svgd_estimator), state["source_xy"], state["source_q"])
        svgd_mean_metrics = estimator_metrics(svgd.estimate(), state["source_xy"], state["source_q"])
        svgd_map_metrics = estimator_metrics(svgd.estimate_map(), state["source_xy"], state["source_q"])
        svgd_weighted_metrics = estimator_metrics(svgd.estimate_weighted(), state["source_xy"], state["source_q"])
        row = {
            "step": step,
            "observations": step * obs_per_step,
            "sensor_mode": args.sensor_mode,
            "compat": args.compat,
            "pf_pos_rmse": pf_metrics["pos_rmse"],
            "pf_pos_mae": pf_metrics["pos_mae"],
            "pf_pos_median": pf_metrics["pos_median"],
            "pf_q_rmse": pf_metrics["q_rmse"],
            "pf_q_mae": pf_metrics["q_mae"],
            "pf_mean_pos_rmse": pf_mean_metrics["pos_rmse"],
            "pf_mean_q_rmse": pf_mean_metrics["q_rmse"],
            "pf_map_pos_rmse": pf_map_metrics["pos_rmse"],
            "pf_map_q_rmse": pf_map_metrics["q_rmse"],
            "svgd_estimator": args.svgd_estimator,
            "svgd_pos_rmse": svgd_metrics["pos_rmse"],
            "svgd_pos_mae": svgd_metrics["pos_mae"],
            "svgd_pos_median": svgd_metrics["pos_median"],
            "svgd_q_rmse": svgd_metrics["q_rmse"],
            "svgd_q_mae": svgd_metrics["q_mae"],
            "svgd_mean_pos_rmse": svgd_mean_metrics["pos_rmse"],
            "svgd_mean_q_rmse": svgd_mean_metrics["q_rmse"],
            "svgd_map_pos_rmse": svgd_map_metrics["pos_rmse"],
            "svgd_map_q_rmse": svgd_map_metrics["q_rmse"],
            "svgd_weighted_pos_rmse": svgd_weighted_metrics["pos_rmse"],
            "svgd_weighted_q_rmse": svgd_weighted_metrics["q_rmse"],
            "pf_ess_mean": float(pf.effective_sample_size().mean().cpu()),
        }
        rows.append(row)
        if step == 1 or step % max(1, args.steps // 10) == 0:
            print(
                f"step {step:4d}/{args.steps} | "
                f"PF pos RMSE {row['pf_pos_rmse']:.3f}, q RMSE {row['pf_q_rmse']:.1f} | "
                f"SVGD pos RMSE {row['svgd_pos_rmse']:.3f}, q RMSE {row['svgd_q_rmse']:.1f}"
            )

    elapsed = time.perf_counter() - started
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "metrics.csv"
    write_rows(csv_path, rows)
    if args.plot:
        maybe_plot(args.out_dir / "metrics.png", rows)

    final = rows[-1]
    print(f"\ncompleted in {elapsed:.2f}s")
    print(f"metrics: {csv_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'metrics.png'}")
    print(
        "final: "
        f"PF pos RMSE {final['pf_pos_rmse']:.3f}, q RMSE {final['pf_q_rmse']:.1f}; "
        f"SVGD pos RMSE {final['svgd_pos_rmse']:.3f}, q RMSE {final['svgd_q_rmse']:.1f}"
    )


if __name__ == "__main__":
    main()
