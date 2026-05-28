from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from .compare_pf_svgd import resolve_device
from ..core.gas import GasModelConfig
from ..core.io_utils import write_rows
from ..data.image_data import ImageObservationConfig, SyntheticGasImageBatcher, parse_obs_counts
from ..models.resnet_source import prediction_metrics, source_loss
from ..models.set_transformer_source import SetSourceTransformer
from ..models.source_inference import DEFAULT_ENTROPY_THRESHOLD, load_set_model, neural_estimate, posterior_spatial_sigma


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a trained set-transformer source estimator.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/set_source_transformer_full/best.pt"))
    parser.add_argument("--obs-counts", type=str, default=None)
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--success-radius", type=float, default=2.0)
    parser.add_argument("--entropy-threshold", type=float, default=DEFAULT_ENTROPY_THRESHOLD)
    parser.add_argument("--neural-estimator", choices=["expected", "map"], default="map")
    parser.add_argument("--source-margin-frac", type=float, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/set_source_transformer_test"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--sample-plot", action="store_true")
    parser.add_argument("--sample-count", type=int, default=6)
    return parser.parse_args()


def mean_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(float(row[key]) for row in rows) / len(rows) for key in keys}


@torch.no_grad()
def evaluate_obs_count(
    *,
    model: SetSourceTransformer,
    batcher: SyntheticGasImageBatcher,
    obs_count: int,
    batches: int,
    batch_size: int,
    success_radius: float,
    entropy_threshold: float,
    neural_estimator: str,
    loss_weights: dict[str, float],
    use_conc_aux: bool,
) -> dict[str, float | int]:
    cfg = batcher.image_config
    rows: list[dict[str, float]] = []
    for _ in range(batches):
        batch = batcher.make_batch(batch_size, obs_count)
        pred = model(batch.sensor_xy, batch.measurement)
        losses = source_loss(
            pred,
            batch.loc_index,
            batch.log_source_q,
            conc_log_field=batch.conc_log_field if use_conc_aux else None,
            conc_weight=loss_weights["conc_weight"],
            loc_weight=loss_weights["loc_weight"],
            strength_weight=loss_weights["strength_weight"],
        )
        metrics = prediction_metrics(
            pred,
            batch.loc_index,
            batch.source_xy,
            batch.source_q,
            court_lx=cfg.court_lx,
            court_ly=cfg.court_ly,
        )
        estimate, probs, entropy = neural_estimate(pred, cfg, mode=neural_estimator)
        pos_err = torch.linalg.norm(estimate[:, :2] - batch.source_xy, dim=1)
        q_abs_err = (estimate[:, 2] - batch.source_q).abs()
        success = pos_err <= success_radius
        terminated = entropy <= entropy_threshold
        sigma = posterior_spatial_sigma(probs, cfg)
        row = {
            "loss": float(losses["loss"].detach().cpu()),
            "loc_ce": float(losses["loc_loss"].cpu()),
            "strength_nll": float(losses["strength_nll"].cpu()),
            "conc_nll": float(losses["conc_nll"].cpu()),
            "loc_rmse": float(metrics["loc_rmse"].cpu()),
            "argmax_loc_rmse": float(metrics["argmax_loc_rmse"].cpu()),
            "cell_acc": float(metrics["cell_acc"].cpu()),
            "q_rmse": float(metrics["q_rmse"].cpu()),
            "q_mae": float(metrics["q_mae"].cpu()),
            "norm_entropy": float(entropy.mean().cpu()),
            "loc_sigma_m": float(sigma.mean().cpu()),
            "success_rate": float(success.to(torch.float32).mean().cpu()),
            "pos_mae": float(pos_err.mean().cpu()),
            "pos_median": float(pos_err.median().cpu()),
            "q_abs_median": float(q_abs_err.median().cpu()),
            "terminated_rate": float(terminated.to(torch.float32).mean().cpu()),
            "terminated_success_rate": float((success & terminated).to(torch.float32).sum().cpu() / terminated.to(torch.float32).sum().clamp_min(1).cpu()),
            "false_terminate_rate": float(((~success) & terminated).to(torch.float32).mean().cpu()),
            "entropy_threshold": entropy_threshold,
        }
        rows.append(row)
    mean = mean_rows(rows)
    mean["obs_count"] = obs_count
    mean["samples"] = batches * batch_size
    return mean


def maybe_plot(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return
    rows = sorted(rows, key=lambda row: int(row["obs_count"]))
    entropy_threshold = float(rows[0].get("entropy_threshold", 0.4))
    obs = [int(row["obs_count"]) for row in rows]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    axes[0, 0].plot(obs, [float(row["loc_rmse"]) for row in rows], marker="o")
    axes[0, 0].set_title("Localization")
    axes[0, 0].set_ylabel("RMSE (m)")
    axes[0, 1].plot(obs, [float(row["q_rmse"]) for row in rows], marker="o")
    axes[0, 1].set_title("Strength")
    axes[0, 1].set_ylabel("q RMSE")
    axes[0, 2].plot(obs, [float(row["norm_entropy"]) for row in rows], marker="o", label="entropy")
    axes[0, 2].axhline(
        entropy_threshold,
        color="tab:red",
        linestyle="--",
        linewidth=1.2,
        label=f"eta={entropy_threshold:g}",
    )
    axes[0, 2].set_title("Source Posterior Entropy")
    axes[0, 2].set_ylabel("H(pi_s) / log N")
    axes[0, 2].legend()
    axes[1, 0].plot(obs, [float(row["loc_sigma_m"]) for row in rows], marker="o")
    axes[1, 0].set_title("Posterior Spatial Sigma")
    axes[1, 0].set_ylabel("m")
    axes[1, 1].plot(obs, [float(row["success_rate"]) for row in rows], marker="o", label="success")
    axes[1, 1].plot(obs, [float(row["terminated_rate"]) for row in rows], marker="o", label="entropy terminated")
    axes[1, 1].set_title("Success / Termination")
    axes[1, 1].set_ylabel("rate")
    axes[1, 1].set_ylim(-0.03, 1.03)
    axes[1, 1].legend()
    axes[1, 2].plot(obs, [float(row["terminated_success_rate"]) for row in rows], marker="o", label="success among terminated")
    axes[1, 2].plot(obs, [float(row["false_terminate_rate"]) for row in rows], marker="o", label="false terminate")
    axes[1, 2].set_title("Termination Quality")
    axes[1, 2].set_ylabel("rate")
    axes[1, 2].set_ylim(-0.03, 1.03)
    axes[1, 2].legend()
    for ax in axes.flat:
        ax.set_xlabel("observations")
        ax.grid(True, alpha=0.25)
    fig.savefig(path, dpi=170)
    plt.close(fig)


@torch.no_grad()
def maybe_sample_plot(
    path: Path,
    *,
    model: SetSourceTransformer,
    batcher: SyntheticGasImageBatcher,
    obs_count: int,
    sample_count: int,
    neural_estimator: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"sample plot skipped: {exc}")
        return
    sample_count = max(1, int(sample_count))
    batch = batcher.make_batch(sample_count, obs_count)
    pred = model(batch.sensor_xy, batch.measurement)
    estimate, probs, entropy = neural_estimate(pred, batcher.image_config, mode=neural_estimator)
    cfg = batcher.image_config
    cols = min(3, sample_count)
    rows = math.ceil(sample_count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 4.1 * rows), constrained_layout=True)
    if sample_count == 1:
        flat_axes = [axes]
    else:
        flat_axes = list(axes.flat)
    extent = [0, cfg.court_lx, 0, cfg.court_ly]
    for idx, ax in enumerate(flat_axes):
        if idx >= sample_count:
            ax.axis("off")
            continue
        ax.imshow(probs[idx].detach().cpu(), origin="lower", extent=extent, cmap="viridis")
        sensor_xy = batch.sensor_xy[idx].detach().cpu()
        measurement = batch.measurement[idx].detach().cpu()
        ax.scatter(sensor_xy[:, 0], sensor_xy[:, 1], c=torch.log1p(measurement), cmap="magma", s=13)
        true_xy = batch.source_xy[idx].detach().cpu()
        pred_xy = estimate[idx, :2].detach().cpu()
        pos_err = torch.linalg.norm(pred_xy - true_xy).item()
        ax.scatter([true_xy[0]], [true_xy[1]], c="red", marker="x", s=90, label="true")
        ax.scatter([pred_xy[0]], [pred_xy[1]], c="white", marker="+", s=110, label="pred")
        ax.set_xlim(0, cfg.court_lx)
        ax.set_ylim(0, cfg.court_ly)
        ax.set_title(f"obs={obs_count} err={pos_err:.2f}m H={float(entropy[idx]):.2f}")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    model, image_cfg, gas_cfg, ckpt_counts, ckpt_args = load_set_model(args.checkpoint, device)
    if args.source_margin_frac is not None:
        image_cfg = ImageObservationConfig(
            grid_size=image_cfg.grid_size,
            court_lx=image_cfg.court_lx,
            court_ly=image_cfg.court_ly,
            source_margin_frac=args.source_margin_frac,
            wind_phi=image_cfg.wind_phi,
            wind_speed=image_cfg.wind_speed,
        )
        gas_cfg = GasModelConfig(source_margin_frac=args.source_margin_frac)
    obs_counts = parse_obs_counts(args.obs_counts) if args.obs_counts else ckpt_counts
    args.out_dir.mkdir(parents=True, exist_ok=True)
    batcher = SyntheticGasImageBatcher(image_config=image_cfg, gas_config=gas_cfg, device=device, seed=args.seed)
    loss_weights = {
        "conc_weight": float(ckpt_args.get("conc_weight", 1.0)),
        "loc_weight": float(ckpt_args.get("loc_weight", 0.05)),
        "strength_weight": float(ckpt_args.get("strength_weight", 0.05)),
    }
    use_conc_aux = not bool(ckpt_args.get("no_conc_aux", False))

    print(
        "testing set-transformer: "
        f"checkpoint={args.checkpoint}, obs_counts={obs_counts}, batches={args.batches}, "
        f"batch_size={args.batch_size}, device={device}",
        flush=True,
    )
    rows: list[dict[str, float | int | str]] = []
    for obs_count in obs_counts:
        row = evaluate_obs_count(
            model=model,
            batcher=batcher,
            obs_count=obs_count,
            batches=args.batches,
            batch_size=args.batch_size,
            success_radius=args.success_radius,
            entropy_threshold=args.entropy_threshold,
            neural_estimator=args.neural_estimator,
            loss_weights=loss_weights,
            use_conc_aux=use_conc_aux,
        )
        rows.append(row)
        print(
            f"obs={obs_count:>3d} loc_rmse={row['loc_rmse']:.3f}m "
            f"success={row['success_rate']:.3f} entropy={row['norm_entropy']:.3f} "
            f"term={row['terminated_rate']:.3f} term_success={row['terminated_success_rate']:.3f}",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    metrics_path = args.out_dir / "set_source_test_metrics.csv"
    write_rows(metrics_path, rows)
    if args.plot:
        maybe_plot(args.out_dir / "set_source_test_metrics.png", rows)
    if args.sample_plot:
        maybe_sample_plot(
            args.out_dir / "set_source_test_samples.png",
            model=model,
            batcher=batcher,
            obs_count=max(obs_counts),
            sample_count=args.sample_count,
            neural_estimator=args.neural_estimator,
        )
    print(f"metrics: {metrics_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'set_source_test_metrics.png'}")
    if args.sample_plot:
        print(f"samples: {args.out_dir / 'set_source_test_samples.png'}")


if __name__ == "__main__":
    main()
