from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from tqdm import tqdm, trange

from ..core.gas import GasModelConfig
from ..data.image_data import ImageObservationConfig, SyntheticGasImageBatcher, parse_obs_counts
from ..evaluation.compare_pf_svgd import resolve_device
from ..models.resnet_source import prediction_metrics, source_loss
from ..models.set_transformer_source import SetSourceTransformer
from .train_image_source_resnet import allowed_counts_for_epoch, mean_dict, plot_training, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a set-transformer source estimator from sparse gas observation sets."
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--source-margin-frac", type=float, default=0.2)
    parser.add_argument("--obs-counts", type=str, default="5,10,20,30,50,100,200,300")
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--log-measure-scale", type=float, default=8.0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--conc-weight", type=float, default=1.0)
    parser.add_argument("--loc-weight", type=float, default=0.05)
    parser.add_argument("--strength-weight", type=float, default=0.05)
    parser.add_argument("--wind-dir-weight", type=float, default=0.02)
    parser.add_argument("--random-wind", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wind-phi-min-deg", type=float, default=0.0)
    parser.add_argument("--wind-phi-max-deg", type=float, default=360.0)
    parser.add_argument("--wind-speed-min", type=float, default=0.5)
    parser.add_argument("--wind-speed-max", type=float, default=4.0)
    parser.add_argument("--random-noise", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--noise-scale-min", type=float, default=0.5)
    parser.add_argument("--noise-scale-max", type=float, default=3.0)
    parser.add_argument("--no-conc-aux", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/set_source_transformer"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--sample-plot", action="store_true")
    return parser.parse_args()


def build_model(args: argparse.Namespace, image_cfg: ImageObservationConfig) -> SetSourceTransformer:
    return SetSourceTransformer(
        grid_size=image_cfg.grid_size,
        court_lx=image_cfg.court_lx,
        court_ly=image_cfg.court_ly,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        base_channels=args.base_channels,
        dropout=args.dropout,
        log_measure_scale=args.log_measure_scale,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    batcher: SyntheticGasImageBatcher,
    *,
    obs_counts: list[int],
    batch_size: int,
    val_batches: int,
    conc_weight: float,
    loc_weight: float,
    strength_weight: float,
    wind_dir_weight: float,
    use_conc_aux: bool,
) -> tuple[dict[int, dict[str, float]], dict[str, float]]:
    model.eval()
    cfg = batcher.image_config
    per_count: dict[int, dict[str, float]] = {}
    all_rows: list[dict[str, float]] = []
    for obs_count in obs_counts:
        rows: list[dict[str, float]] = []
        for _ in range(val_batches):
            batch = batcher.make_batch(batch_size, obs_count)
            pred = model(batch.sensor_xy, batch.measurement)
            losses = source_loss(
                pred,
                batch.loc_index,
                batch.log_source_q,
                conc_log_field=batch.conc_log_field if use_conc_aux else None,
                conc_weight=conc_weight,
                loc_weight=loc_weight,
                strength_weight=strength_weight,
                wind_phi=batch.wind_phi,
                wind_dir_weight=wind_dir_weight,
            )
            metrics = prediction_metrics(
                pred,
                batch.loc_index,
                batch.source_xy,
                batch.source_q,
                wind_phi=batch.wind_phi,
                court_lx=cfg.court_lx,
                court_ly=cfg.court_ly,
            )
            row = {
                "loss": float(losses["loss"].detach().cpu()),
                "loc_loss": float(losses["loc_loss"].cpu()),
                "strength_nll": float(losses["strength_nll"].cpu()),
                "conc_nll": float(losses["conc_nll"].cpu()),
                "wind_dir_loss": float(losses["wind_dir_loss"].cpu()),
            }
            row.update({key: float(value.cpu()) for key, value in metrics.items()})
            rows.append(row)
            all_rows.append(row)
        per_count[obs_count] = mean_dict(rows)
    return per_count, mean_dict(all_rows)


@torch.no_grad()
def plot_sample_prediction(out_dir: Path, model: nn.Module, batcher: SyntheticGasImageBatcher, obs_count: int) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"sample plot skipped: {exc}")
        return

    model.eval()
    batch = batcher.make_batch(1, obs_count)
    pred = model(batch.sensor_xy, batch.measurement)
    probs = pred.loc_logits.flatten(1).softmax(dim=1).view_as(pred.loc_logits)[0].detach().cpu()
    cfg = batcher.image_config
    source_xy = batch.source_xy[0].detach().cpu()
    sensor_xy = batch.sensor_xy[0].detach().cpu()
    measurement = batch.measurement[0].detach().cpu()
    pred_idx = probs.argmax()
    pred_x = (int(pred_idx % cfg.grid_size) + 0.5) * cfg.court_lx / cfg.grid_size
    pred_y = (int(pred_idx // cfg.grid_size) + 0.5) * cfg.court_ly / cfg.grid_size

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    extent = [0, cfg.court_lx, 0, cfg.court_ly]
    axes[0].scatter(sensor_xy[:, 0], sensor_xy[:, 1], c=torch.log1p(measurement), cmap="magma", s=18)
    axes[0].scatter([source_xy[0]], [source_xy[1]], c="red", marker="x", label="true")
    axes[0].set_title("Observation set")
    axes[1].imshow(probs, origin="lower", extent=extent)
    axes[1].scatter([source_xy[0]], [source_xy[1]], c="red", marker="x")
    axes[1].scatter([pred_x], [pred_y], c="white", marker="+")
    axes[1].set_title("Predicted source posterior")
    sigma = torch.exp(0.5 * pred.log_q_logvar[0]).item()
    q_pred = torch.exp(pred.log_q_mu[0]).item() - 1.0
    if pred.wind_vec is not None:
        pred_wind = torch.rad2deg(torch.atan2(pred.wind_vec[0, 1], pred.wind_vec[0, 0])).item() % 360.0
    else:
        pred_wind = float("nan")
    true_wind = torch.rad2deg(batch.wind_phi[0]).item() % 360.0
    axes[2].axis("off")
    axes[2].text(
        0.05,
        0.65,
        "\n".join(
            [
                f"observations: {obs_count}",
                f"true q: {batch.source_q[0].item():.1f}",
                f"pred q: {q_pred:.1f}",
                f"log q sigma: {sigma:.3f}",
                f"true wind: {true_wind:.1f} deg",
                f"pred wind: {pred_wind:.1f} deg",
            ]
        ),
        fontsize=11,
    )
    for ax in axes[:2]:
        ax.set_xlim(0, cfg.court_lx)
        ax.set_ylim(0, cfg.court_ly)
    fig.savefig(out_dir / "sample_prediction.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    obs_counts = parse_obs_counts(args.obs_counts)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    image_cfg = ImageObservationConfig(
        grid_size=args.grid_size,
        source_margin_frac=args.source_margin_frac,
        wind_phi_min=math.radians(args.wind_phi_min_deg),
        wind_phi_max=math.radians(args.wind_phi_max_deg),
        wind_speed_min=args.wind_speed_min,
        wind_speed_max=args.wind_speed_max,
        noise_scale_min=args.noise_scale_min,
        noise_scale_max=args.noise_scale_max,
    )
    gas_cfg = GasModelConfig(source_margin_frac=args.source_margin_frac)
    train_batcher = SyntheticGasImageBatcher(
        image_config=image_cfg,
        gas_config=gas_cfg,
        device=device,
        seed=args.seed,
        random_wind=args.random_wind,
        random_noise=args.random_noise,
    )
    val_batcher = SyntheticGasImageBatcher(
        image_config=image_cfg,
        gas_config=gas_cfg,
        device=device,
        seed=args.seed + 1009,
        random_wind=args.random_wind,
        random_noise=args.random_noise,
    )
    model = build_model(args, image_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best_loc_rmse = float("inf")
    rows: list[dict[str, float | int | str]] = []

    print(
        "training set-transformer source model: "
        f"grid={args.grid_size}, obs_counts={obs_counts}, d_model={args.d_model}, layers={args.num_layers}, "
        f"device={device}, epochs={args.epochs}, steps_per_epoch={args.steps_per_epoch}, "
        f"random_wind={args.random_wind}, random_noise={args.random_noise}, "
        f"noise_scale=({args.noise_scale_min},{args.noise_scale_max}), wind_dir_weight={args.wind_dir_weight}",
        flush=True,
    )
    epoch_bar = trange(1, args.epochs + 1, desc="epochs", unit="ep", dynamic_ncols=True)
    for epoch in epoch_bar:
        model.train()
        epoch_start = time.perf_counter()
        allowed_counts = allowed_counts_for_epoch(obs_counts, epoch, args.epochs, not args.no_curriculum)
        train_accum: list[dict[str, float]] = []
        step_bar = tqdm(range(args.steps_per_epoch), desc=f"ep{epoch:03d}", leave=False, unit="step", dynamic_ncols=True)
        for _ in step_bar:
            obs_count = random.choice(allowed_counts)
            batch = train_batcher.make_batch(args.batch_size, obs_count)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = model(batch.sensor_xy, batch.measurement)
                losses = source_loss(
                    pred,
                    batch.loc_index,
                    batch.log_source_q,
                    conc_log_field=batch.conc_log_field if not args.no_conc_aux else None,
                    conc_weight=args.conc_weight,
                    loc_weight=args.loc_weight,
                    strength_weight=args.strength_weight,
                    wind_phi=batch.wind_phi,
                    wind_dir_weight=args.wind_dir_weight,
                )
            scaler.scale(losses["loss"]).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            cur = {
                "loss": float(losses["loss"].detach().cpu()),
                "loc_loss": float(losses["loc_loss"].cpu()),
                "strength_nll": float(losses["strength_nll"].cpu()),
                "conc_nll": float(losses["conc_nll"].cpu()),
                "wind_dir_loss": float(losses["wind_dir_loss"].cpu()),
            }
            with torch.no_grad():
                metrics = prediction_metrics(
                    pred,
                    batch.loc_index,
                    batch.source_xy,
                    batch.source_q,
                    wind_phi=batch.wind_phi,
                    court_lx=image_cfg.court_lx,
                    court_ly=image_cfg.court_ly,
                )
                cur.update({key: float(value.cpu()) for key, value in metrics.items()})
            train_accum.append(cur)
            step_bar.set_postfix(loss=f"{cur['loss']:.3f}", loc_ce=f"{cur['loc_loss']:.3f}", conc=f"{cur['conc_nll']:.3f}")
        step_bar.close()

        train_mean = mean_dict(train_accum)
        epoch_bar.write(f"epoch {epoch:03d}/{args.epochs} validating...")
        val_by_count, val_mean = evaluate(
            model,
            val_batcher,
            obs_counts=obs_counts,
            batch_size=args.batch_size,
            val_batches=args.val_batches,
            conc_weight=args.conc_weight,
            loc_weight=args.loc_weight,
            strength_weight=args.strength_weight,
            wind_dir_weight=args.wind_dir_weight,
            use_conc_aux=not args.no_conc_aux,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - epoch_start
        rows.append({"epoch": epoch, "split": "train", "obs_count": ",".join(map(str, allowed_counts)), **train_mean, "seconds": elapsed})
        rows.append({"epoch": epoch, "split": "val_mean", "obs_count": "all", **val_mean, "seconds": elapsed})
        for count, metrics in val_by_count.items():
            rows.append({"epoch": epoch, "split": "val_count", "obs_count": count, **metrics, "seconds": elapsed})
        write_csv(args.out_dir / "metrics.csv", rows)

        if val_mean["loc_rmse"] < best_loc_rmse:
            best_loc_rmse = val_mean["loc_rmse"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "model_type": "set_transformer",
                    "image_config": image_cfg,
                    "gas_config": gas_cfg,
                    "obs_counts": obs_counts,
                    "epoch": epoch,
                    "val_mean": val_mean,
                },
                args.out_dir / "best.pt",
            )

        epoch_bar.write(
            f"epoch {epoch:03d}/{args.epochs} counts={allowed_counts} "
            f"train_loss={train_mean['loss']:.3f} val_loc={val_mean['loc_rmse']:.3f}m "
            f"val_q={val_mean['q_rmse']:.1f} wind={val_mean.get('wind_angle_mae_deg', 0.0):.1f}deg "
            f"entropy={val_mean['norm_entropy']:.3f} {elapsed:.1f}s"
        )
        epoch_bar.set_postfix(val_loc=f"{val_mean['loc_rmse']:.3f}", train_loss=f"{train_mean['loss']:.3f}")

    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "model_type": "set_transformer",
            "image_config": image_cfg,
            "gas_config": gas_cfg,
            "obs_counts": obs_counts,
            "epoch": args.epochs,
        },
        args.out_dir / "last.pt",
    )
    if args.plot:
        plot_training(args.out_dir, rows, obs_counts)
    if args.sample_plot:
        plot_sample_prediction(args.out_dir, model, val_batcher, max(obs_counts))
    tqdm.write(f"wrote metrics/checkpoints to {args.out_dir}")


if __name__ == "__main__":
    main()
