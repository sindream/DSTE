from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import torch

from .compare_pf_svgd import resolve_device
from ..core.env import ParallelGasSourceEnv
from ..core.gas import GasModelConfig
from ..core.io_utils import write_rows
from ..core.metrics import estimator_metrics
from ..data.image_data import ImageObservationConfig, rasterize_observation_image
from ..inference.estimators import TorchParticleFilter, TorchSVGD
from ..models.source_inference import load_image_model, neural_estimate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare image source network, particle filter, and SVGD as random observations accumulate."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/image_source_resnet_gn/best.pt"))
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--compat", choices=["gym", "matched"], default="gym")
    parser.add_argument("--svgd-iters", type=int, default=5)
    parser.add_argument("--svgd-lr", type=float, default=0.005)
    parser.add_argument("--svgd-estimator", choices=["weighted", "mean", "map"], default="weighted")
    parser.add_argument(
        "--svgd-average-logp",
        action="store_true",
        help="Use average per-observation log likelihood. Default uses the summed posterior so SVGD can concentrate.",
    )
    parser.add_argument("--svgd-no-adam", action="store_true")
    parser.add_argument("--svgd-sample-q", action="store_true")
    parser.add_argument("--neural-estimator", choices=["expected", "map"], default="map")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", type=str, default="cuda:1", help="Torch device, e.g. cpu, cuda, cuda:0, cuda:1, or 1.")
    parser.add_argument("--gpu", type=int, default=None, help="Shortcut for --device cuda:<index>.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/image_pf_svgd_compare"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gif-env", type=int, default=0)
    parser.add_argument("--gif-every", type=int, default=1)
    parser.add_argument("--gif-fps", type=int, default=6)
    parser.add_argument("--gif-dpi", type=int, default=120)
    parser.add_argument("--gif-max-particles", type=int, default=300)
    parser.add_argument(
        "--random-wind",
        action="store_true",
        help="Use random environment wind. By default the environment wind is fixed to the checkpoint image config.",
    )
    return parser.parse_args()


def svgd_estimate(svgd: TorchSVGD, mode: str) -> torch.Tensor:
    if mode == "weighted":
        return svgd.estimate_weighted()
    if mode == "map":
        return svgd.estimate_map()
    return svgd.estimate()


def row_with_prefix(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def maybe_plot(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return

    obs = [int(r["observations"]) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    axes[0].plot(obs, [float(r["image_pos_rmse"]) for r in rows], label="Image")
    axes[0].plot(obs, [float(r["pf_pos_rmse"]) for r in rows], label="PF")
    axes[0].plot(obs, [float(r["svgd_pos_rmse"]) for r in rows], label="SVGD")
    axes[0].set_title("Source location RMSE")
    axes[0].set_xlabel("observations")
    axes[0].set_ylabel("m")
    axes[0].legend()

    axes[1].plot(obs, [float(r["image_q_rmse"]) for r in rows], label="Image")
    axes[1].plot(obs, [float(r["pf_q_rmse"]) for r in rows], label="PF")
    axes[1].plot(obs, [float(r["svgd_q_rmse"]) for r in rows], label="SVGD")
    axes[1].set_title("Source strength RMSE")
    axes[1].set_xlabel("observations")
    axes[1].set_ylabel("q")
    axes[1].legend()

    axes[2].plot(obs, [float(r["image_norm_entropy"]) for r in rows], label="Image entropy")
    axes[2].plot(obs, [float(r["pf_ess_mean"]) for r in rows], label="PF ESS")
    axes[2].set_title("Uncertainty proxies")
    axes[2].set_xlabel("observations")
    axes[2].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _subsample_particles_and_weights(
    particles: torch.Tensor,
    weights: torch.Tensor,
    max_particles: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if particles.shape[0] <= max_particles:
        return particles, weights
    idx = torch.linspace(0, particles.shape[0] - 1, max_particles, device=particles.device).long()
    return particles[idx], weights[idx]


@torch.no_grad()
def capture_gif_frame(
    *,
    step: int,
    cfg: ImageObservationConfig,
    env_index: int,
    hist_xy: torch.Tensor,
    hist_measurement: torch.Tensor,
    state: dict[str, torch.Tensor],
    neural_probs: torch.Tensor,
    neural_est: torch.Tensor,
    pf: TorchParticleFilter,
    pf_est: torch.Tensor,
    svgd: TorchSVGD,
    svgd_est: torch.Tensor,
    max_particles: int,
) -> dict[str, Any]:
    pf_weights_all = torch.softmax(pf.log_weights[env_index], dim=0)
    pf_particles, pf_weights = _subsample_particles_and_weights(
        pf.particles[env_index, :, :2].detach(),
        pf_weights_all.detach(),
        max_particles,
    )
    svgd_particles_all = svgd._history_particles()
    hist_x, hist_m, hist_phi, hist_speed = svgd.history.tensors()
    svgd_logp = svgd._log_likelihood(svgd_particles_all, hist_x, hist_m, hist_phi, hist_speed)
    svgd_weights_all = torch.softmax(svgd_logp[env_index], dim=0)
    svgd_particles, svgd_weights = _subsample_particles_and_weights(
        svgd_particles_all[env_index, :, :2].detach(),
        svgd_weights_all.detach(),
        max_particles,
    )
    return {
        "step": step,
        "xy": hist_xy[env_index].detach().cpu(),
        "measurement": hist_measurement[env_index].detach().cpu(),
        "true_xy": state["source_xy"][env_index].detach().cpu(),
        "neural_probs": neural_probs[env_index].detach().cpu(),
        "neural_est": neural_est[env_index, :2].detach().cpu(),
        "pf_particles": pf_particles.cpu(),
        "pf_weights": pf_weights.cpu(),
        "pf_est": pf_est[env_index, :2].detach().cpu(),
        "svgd_particles": svgd_particles.cpu(),
        "svgd_weights": svgd_weights.cpu(),
        "svgd_est": svgd_est[env_index, :2].detach().cpu(),
        "court_lx": cfg.court_lx,
        "court_ly": cfg.court_ly,
    }


def write_gif(
    path: Path,
    frames: list[dict[str, Any]],
    rows: list[dict[str, float | int | str]],
    *,
    fps: int,
    dpi: int,
) -> None:
    if not frames:
        return
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import PillowWriter
    except Exception as exc:
        print(f"gif skipped: {exc}")
        return

    fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
    writer = PillowWriter(fps=fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(path), dpi=dpi):
        for frame in frames:
            for ax in axes.flat:
                ax.clear()
            extent = [0, frame["court_lx"], 0, frame["court_ly"]]
            obs_xy = frame["xy"]
            obs_measurement = frame["measurement"]
            true_xy = frame["true_xy"]

            ax = axes[0, 0]
            im = ax.imshow(frame["neural_probs"], origin="lower", extent=extent, cmap="viridis")
            if obs_xy.numel():
                ax.scatter(obs_xy[:, 0], obs_xy[:, 1], c=torch.log1p(obs_measurement), s=12, cmap="magma", edgecolors="none")
            ax.scatter([true_xy[0]], [true_xy[1]], c="red", marker="x", s=80, label="true")
            ax.scatter([frame["neural_est"][0]], [frame["neural_est"][1]], c="white", marker="+", s=90, label="image")
            ax.set_title(f"Image posterior, obs={frame['step']}")
            ax.legend(loc="upper right", fontsize=7)

            ax = axes[0, 1]
            if frame["pf_particles"].numel():
                pf_w = frame["pf_weights"]
                pf_s = 4.0 + 100.0 * pf_w / pf_w.max().clamp_min(1e-12)
                ax.scatter(frame["pf_particles"][:, 0], frame["pf_particles"][:, 1], c="tab:blue", s=pf_s, alpha=0.2)
            ax.scatter(obs_xy[:, 0], obs_xy[:, 1], c="black", s=8, alpha=0.35)
            ax.scatter([true_xy[0]], [true_xy[1]], c="red", marker="x", s=80)
            ax.scatter([frame["pf_est"][0]], [frame["pf_est"][1]], c="tab:blue", marker="+", s=100)
            ax.set_title("Particle filter")

            ax = axes[1, 0]
            if frame["svgd_particles"].numel():
                svgd_w = frame["svgd_weights"]
                svgd_s = 4.0 + 100.0 * svgd_w / svgd_w.max().clamp_min(1e-12)
                ax.scatter(frame["svgd_particles"][:, 0], frame["svgd_particles"][:, 1], c="tab:green", s=svgd_s, alpha=0.25)
            ax.scatter(obs_xy[:, 0], obs_xy[:, 1], c="black", s=8, alpha=0.35)
            ax.scatter([true_xy[0]], [true_xy[1]], c="red", marker="x", s=80)
            ax.scatter([frame["svgd_est"][0]], [frame["svgd_est"][1]], c="tab:green", marker="+", s=100)
            ax.set_title("SVGD")

            ax = axes[1, 1]
            upto = [r for r in rows if int(r["step"]) <= int(frame["step"])]
            x = [int(r["observations"]) for r in upto]
            ax.plot(x, [float(r["image_pos_rmse"]) for r in upto], label="Image", color="purple")
            ax.plot(x, [float(r["pf_pos_rmse"]) for r in upto], label="PF", color="tab:blue")
            ax.plot(x, [float(r["svgd_pos_rmse"]) for r in upto], label="SVGD", color="tab:green")
            ax.set_title("Location RMSE")
            ax.set_xlabel("observations")
            ax.set_ylabel("m")
            ax.legend(fontsize=7)

            for ax in list(axes.flat)[:3]:
                ax.set_xlim(0, frame["court_lx"])
                ax.set_ylim(0, frame["court_ly"])
                ax.set_aspect("equal", adjustable="box")
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    model, image_cfg, ckpt_args = load_image_model(args.checkpoint, device)
    gas_cfg = GasModelConfig(
        court_lx=image_cfg.court_lx,
        court_ly=image_cfg.court_ly,
        source_margin_frac=image_cfg.source_margin_frac,
    )

    env = ParallelGasSourceEnv(args.num_envs, config=gas_cfg, device=device, seed=args.seed)
    if not args.random_wind:
        env.wind_mean_phi = torch.full_like(env.wind_mean_phi, float(image_cfg.wind_phi))
        env.wind_mean_speed = torch.full_like(env.wind_mean_speed, float(image_cfg.wind_speed))
    state = env.true_state()

    pf = TorchParticleFilter(
        args.num_envs,
        args.particles,
        state["gas_d"],
        state["gas_t"],
        config=gas_cfg,
        seed=args.seed + 101,
        gym_compat=args.compat == "gym",
    )
    svgd = TorchSVGD(
        args.num_envs,
        args.particles,
        state["gas_d"],
        state["gas_t"],
        config=gas_cfg,
        seed=args.seed + 202,
        gym_compat=args.compat == "gym",
        lr=args.svgd_lr,
        adam=not args.svgd_no_adam,
        analytic_q=not args.svgd_sample_q,
        average_log_likelihood=args.svgd_average_logp,
    )

    rows: list[dict[str, float | int | str]] = []
    gif_frames: list[dict[str, Any]] = []
    hist_xy: list[torch.Tensor] = []
    hist_measurement: list[torch.Tensor] = []
    hist_phi: list[torch.Tensor] = []
    hist_speed: list[torch.Tensor] = []

    print(
        "comparing image/PF/SVGD: "
        f"checkpoint={args.checkpoint}, envs={args.num_envs}, particles={args.particles}, steps={args.steps}, "
        f"fixed_wind={not args.random_wind}, image_grid={image_cfg.grid_size}",
        flush=True,
    )
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        obs = env.step(1)
        hist_xy.append(obs.xy)
        hist_measurement.append(obs.measurement)
        hist_phi.append(obs.wind_phi)
        hist_speed.append(obs.wind_speed)

        pf.update(obs.xy, obs.measurement, obs.wind_phi, obs.wind_speed)
        svgd.update(obs.xy, obs.measurement, obs.wind_phi, obs.wind_speed, iters=args.svgd_iters)

        xy_all = torch.cat(hist_xy, dim=1)
        measurement_all = torch.cat(hist_measurement, dim=1)
        image = rasterize_observation_image(image_cfg, xy_all, measurement_all)
        with torch.no_grad():
            pred = model(image)
            image_est, image_probs, image_entropy = neural_estimate(pred, image_cfg, mode=args.neural_estimator)

        pf_est = pf.estimate()
        svgd_mean_est = svgd.estimate()
        svgd_map_est = svgd.estimate_map()
        svgd_weighted_est = svgd.estimate_weighted()
        svgd_est = {
            "mean": svgd_mean_est,
            "map": svgd_map_est,
            "weighted": svgd_weighted_est,
        }[args.svgd_estimator]
        image_metrics = estimator_metrics(image_est, state["source_xy"], state["source_q"])
        pf_metrics = estimator_metrics(pf_est, state["source_xy"], state["source_q"])
        svgd_metrics = estimator_metrics(svgd_est, state["source_xy"], state["source_q"])
        svgd_mean_metrics = estimator_metrics(svgd_mean_est, state["source_xy"], state["source_q"])
        svgd_map_metrics = estimator_metrics(svgd_map_est, state["source_xy"], state["source_q"])
        svgd_weighted_metrics = estimator_metrics(svgd_weighted_est, state["source_xy"], state["source_q"])
        row = {
            "step": step,
            "observations": step,
            "checkpoint": str(args.checkpoint),
            "compat": args.compat,
            "neural_estimator": args.neural_estimator,
            "svgd_estimator": args.svgd_estimator,
            **row_with_prefix("image", image_metrics),
            **row_with_prefix("pf", pf_metrics),
            **row_with_prefix("svgd", svgd_metrics),
            **row_with_prefix("svgd_mean", svgd_mean_metrics),
            **row_with_prefix("svgd_map", svgd_map_metrics),
            **row_with_prefix("svgd_weighted", svgd_weighted_metrics),
            "image_norm_entropy": float(image_entropy.mean().cpu()),
            "pf_ess_mean": float(pf.effective_sample_size().mean().cpu()),
        }
        rows.append(row)

        if args.gif and (step == 1 or step % args.gif_every == 0 or step == args.steps):
            gif_frames.append(
                capture_gif_frame(
                    step=step,
                    cfg=image_cfg,
                    env_index=min(max(0, args.gif_env), args.num_envs - 1),
                    hist_xy=xy_all,
                    hist_measurement=measurement_all,
                    state=state,
                    neural_probs=image_probs,
                    neural_est=image_est,
                    pf=pf,
                    pf_est=pf_est,
                    svgd=svgd,
                    svgd_est=svgd_est,
                    max_particles=args.gif_max_particles,
                )
            )

        if step == 1 or step % max(1, args.steps // 10) == 0:
            print(
                f"step {step:4d}/{args.steps} | "
                f"Image {row['image_pos_rmse']:.3f}m q {row['image_q_rmse']:.1f} | "
                f"PF {row['pf_pos_rmse']:.3f}m q {row['pf_q_rmse']:.1f} | "
                f"SVGD {row['svgd_pos_rmse']:.3f}m q {row['svgd_q_rmse']:.1f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "metrics.csv"
    write_rows(csv_path, rows)
    if args.plot:
        maybe_plot(args.out_dir / "metrics.png", rows)
    if args.gif:
        write_gif(args.out_dir / "convergence.gif", gif_frames, rows, fps=args.gif_fps, dpi=args.gif_dpi)

    final = rows[-1]
    print(f"\ncompleted in {elapsed:.2f}s")
    print(f"metrics: {csv_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'metrics.png'}")
    if args.gif:
        print(f"gif: {args.out_dir / 'convergence.gif'}")
    print(
        "final: "
        f"Image {final['image_pos_rmse']:.3f}m / q {final['image_q_rmse']:.1f}; "
        f"PF {final['pf_pos_rmse']:.3f}m / q {final['pf_q_rmse']:.1f}; "
        f"SVGD {final['svgd_pos_rmse']:.3f}m / q {final['svgd_q_rmse']:.1f}"
    )


if __name__ == "__main__":
    main()
