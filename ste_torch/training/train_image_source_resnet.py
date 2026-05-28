from __future__ import annotations

import argparse
import csv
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
from ..models.resnet_source import SourceResNet, prediction_metrics, source_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a ResNet-style image source estimator from sparse gas observations."
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument(
        "--source-margin-frac",
        type=float,
        default=0.2,
        help="Source sampling margin as a fraction of court size. Use 0.0 to allow edge/corner sources.",
    )
    parser.add_argument("--obs-counts", type=str, default="5,10,20,30,50,100,200,300")
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--conc-weight", type=float, default=1.0)
    parser.add_argument("--loc-weight", type=float, default=0.05)
    parser.add_argument("--strength-weight", type=float, default=0.05)
    parser.add_argument(
        "--wind-dir-weight",
        type=float,
        default=0.02,
        help="Auxiliary supervised loss weight for predicting wind direction as [cos(phi), sin(phi)].",
    )
    parser.add_argument("--random-wind", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wind-phi-min-deg", type=float, default=0.0)
    parser.add_argument("--wind-phi-max-deg", type=float, default=360.0)
    parser.add_argument("--wind-speed-min", type=float, default=0.5)
    parser.add_argument("--wind-speed-max", type=float, default=4.0)
    parser.add_argument("--random-noise", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--noise-scale-min", type=float, default=0.5)
    parser.add_argument("--noise-scale-max", type=float, default=3.0)
    parser.add_argument("--no-conc-aux", action="store_true", help="Disable paper-style concentration field auxiliary loss.")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", type=str, default="cuda:1", help="Torch device, e.g. cpu, cuda, cuda:0, cuda:1, or 1.")
    parser.add_argument("--gpu", type=int, default=None, help="Shortcut for --device cuda:<index>.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/image_source_resnet"))
    parser.add_argument("--plot", action="store_true", help="Write PNG learning/performance plots.")
    parser.add_argument("--sample-plot", action="store_true", help="Write a prediction visualization PNG.")
    parser.add_argument("--log-every", type=int, default=25, help="Print training progress every N steps; use 0 to disable.")
    parser.add_argument("--num-workers", type=int, default=0, help="Reserved for compatibility; batches are generated on device.")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def allowed_counts_for_epoch(counts: list[int], epoch: int, epochs: int, curriculum: bool) -> list[int]:
    if not curriculum:
        return counts
    if len(counts) == 1:
        return counts
    stage = min(len(counts), 1 + (epoch - 1) * len(counts) // max(1, epochs))
    return counts[:stage]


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
            pred = model(batch.image)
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


def plot_training(out_dir: Path, rows: list[dict[str, float | int | str]], obs_counts: list[int]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val_mean"]
    has_wind = any("wind_angle_mae_deg" in r for r in val_rows)
    cols = 4 if has_wind else 3
    fig, axes = plt.subplots(1, cols, figsize=(4.7 * cols, 4), constrained_layout=True)
    axes[0].plot([r["epoch"] for r in train_rows], [r["loss"] for r in train_rows], label="train")
    axes[0].plot([r["epoch"] for r in val_rows], [r["loss"] for r in val_rows], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot([r["epoch"] for r in val_rows], [r["loc_rmse"] for r in val_rows])
    axes[1].set_title("Validation location RMSE")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("m")

    axes[2].plot([r["epoch"] for r in val_rows], [r["q_rmse"] for r in val_rows])
    axes[2].set_title("Validation strength RMSE")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("q")
    if has_wind:
        axes[3].plot([r["epoch"] for r in val_rows], [r["wind_angle_mae_deg"] for r in val_rows])
        axes[3].set_title("Validation wind MAE")
        axes[3].set_xlabel("epoch")
        axes[3].set_ylabel("deg")
    fig.savefig(out_dir / "training_curves.png", dpi=160)
    plt.close(fig)

    final_epoch = max(int(r["epoch"]) for r in rows)
    final_rows = [r for r in rows if r["split"] == "val_count" and int(r["epoch"]) == final_epoch]
    final_rows = sorted(final_rows, key=lambda r: int(r["obs_count"]))
    if not final_rows:
        return
    has_wind_final = any("wind_angle_mae_deg" in r for r in final_rows)
    cols = 4 if has_wind_final else 3
    fig, axes = plt.subplots(1, cols, figsize=(4.7 * cols, 4), constrained_layout=True)
    xs = [int(r["obs_count"]) for r in final_rows]
    axes[0].plot(xs, [r["loc_rmse"] for r in final_rows], marker="o")
    axes[0].set_title("Location RMSE by observations")
    axes[0].set_xlabel("observations")
    axes[0].set_ylabel("m")
    axes[1].plot(xs, [r["q_rmse"] for r in final_rows], marker="o")
    axes[1].set_title("Strength RMSE by observations")
    axes[1].set_xlabel("observations")
    axes[1].set_ylabel("q")
    axes[2].plot(xs, [r["norm_entropy"] for r in final_rows], marker="o")
    axes[2].set_title("Location uncertainty")
    axes[2].set_xlabel("observations")
    axes[2].set_ylabel("normalized entropy")
    if has_wind_final:
        axes[3].plot(xs, [r["wind_angle_mae_deg"] for r in final_rows], marker="o")
        axes[3].set_title("Wind direction MAE")
        axes[3].set_xlabel("observations")
        axes[3].set_ylabel("deg")
    for ax in axes:
        ax.set_xticks(obs_counts)
    fig.savefig(out_dir / "obs_count_performance.png", dpi=160)
    plt.close(fig)


@torch.no_grad()
def plot_sample_prediction(out_dir: Path, model: nn.Module, batcher: SyntheticGasImageBatcher, obs_count: int) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"sample plot skipped: {exc}")
        return

    model.eval()
    batch = batcher.make_batch(1, obs_count)
    pred = model(batch.image)
    probs = pred.loc_logits.flatten(1).softmax(dim=1).view_as(pred.loc_logits)[0].detach().cpu()
    gas_img = batch.image[0, 0].detach().cpu()
    mask_img = batch.image[0, 1].detach().cpu()
    cfg = batcher.image_config
    source_xy = batch.source_xy[0].detach().cpu()
    pred_idx = probs.argmax()
    pred_x = (int(pred_idx % cfg.grid_size) + 0.5) * cfg.court_lx / cfg.grid_size
    pred_y = (int(pred_idx // cfg.grid_size) + 0.5) * cfg.court_ly / cfg.grid_size

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    extent = [0, cfg.court_lx, 0, cfg.court_ly]
    axes[0].imshow(gas_img, origin="lower", extent=extent)
    axes[0].contour(mask_img, levels=[0.5], colors="white", linewidths=0.5, origin="lower", extent=extent)
    axes[0].scatter([source_xy[0]], [source_xy[1]], c="red", marker="x", label="true")
    axes[0].set_title("Log gas observations")
    axes[1].imshow(probs, origin="lower", extent=extent)
    axes[1].scatter([source_xy[0]], [source_xy[1]], c="red", marker="x", label="true")
    axes[1].scatter([pred_x], [pred_y], c="white", marker="+", label="pred")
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
    print("starting...", flush=True)
    device = resolve_device(args)
    print(f"device: {device}", flush=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = device.type == "cuda"
    obs_counts = parse_obs_counts(args.obs_counts)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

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
    print("building train batcher...", flush=True)
    train_batcher = SyntheticGasImageBatcher(
        image_config=image_cfg,
        gas_config=gas_cfg,
        device=device,
        seed=args.seed,
        random_wind=args.random_wind,
        random_noise=args.random_noise,
    )
    print("building val batcher...", flush=True)
    val_batcher = SyntheticGasImageBatcher(
        image_config=image_cfg,
        gas_config=gas_cfg,
        device=device,
        seed=args.seed + 1009,
        random_wind=args.random_wind,
        random_noise=args.random_noise,
    )

    print("building model...", flush=True)
    model = SourceResNet(in_channels=image_cfg.channels, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best_loc_rmse = float("inf")
    rows: list[dict[str, float | int | str]] = []

    print(
        "training image source model: "
        f"grid={args.grid_size}, obs_counts={obs_counts}, max_obs={max(obs_counts)}, device={device}"
        f", epochs={args.epochs}, steps_per_epoch={args.steps_per_epoch}, batch_size={args.batch_size}, "
        f"random_wind={args.random_wind}, random_noise={args.random_noise}, "
        f"noise_scale=({args.noise_scale_min},{args.noise_scale_max}), wind_dir_weight={args.wind_dir_weight}",
        flush=True,
    )
    print(
        "paper note: DSTE trains randomized sensor configurations; this script defaults to the sparse 5..30 regime.",
        flush=True,
    )

    epoch_bar = trange(1, args.epochs + 1, desc="epochs", unit="ep", dynamic_ncols=True, disable=False)
    for epoch in epoch_bar:
        model.train()
        epoch_start = time.perf_counter()
        allowed_counts = allowed_counts_for_epoch(obs_counts, epoch, args.epochs, not args.no_curriculum)
        train_accum: list[dict[str, float]] = []
        step_bar = tqdm(range(args.steps_per_epoch), desc=f"ep{epoch:03d}", leave=False, unit="step", dynamic_ncols=True, disable=False)
        for _ in step_bar:
            obs_count = random.choice(allowed_counts)
            batch = train_batcher.make_batch(args.batch_size, obs_count)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = model(batch.image)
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
        rows.append(
            {
                "epoch": epoch,
                "split": "train",
                "obs_count": ",".join(map(str, allowed_counts)),
                **train_mean,
                "seconds": elapsed,
            }
        )
        rows.append({"epoch": epoch, "split": "val_mean", "obs_count": "all", **val_mean, "seconds": elapsed})
        for count, metrics in val_by_count.items():
            rows.append({"epoch": epoch, "split": "val_count", "obs_count": count, **metrics, "seconds": elapsed})
        write_csv(out_dir / "metrics.csv", rows)

        if val_mean["loc_rmse"] < best_loc_rmse:
            best_loc_rmse = val_mean["loc_rmse"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "image_config": image_cfg,
                    "gas_config": gas_cfg,
                    "obs_counts": obs_counts,
                    "epoch": epoch,
                    "val_mean": val_mean,
                },
                out_dir / "best.pt",
            )

        epoch_bar.write(
            f"epoch {epoch:03d}/{args.epochs} "
            f"counts={allowed_counts} "
            f"train_loss={train_mean['loss']:.3f} "
            f"val_loc={val_mean['loc_rmse']:.3f}m "
            f"val_q={val_mean['q_rmse']:.1f} "
            f"wind={val_mean.get('wind_angle_mae_deg', 0.0):.1f}deg "
            f"entropy={val_mean['norm_entropy']:.3f} "
            f"{elapsed:.1f}s"
        )
        epoch_bar.set_postfix(val_loc=f"{val_mean['loc_rmse']:.3f}", train_loss=f"{train_mean['loss']:.3f}")

    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "image_config": image_cfg,
            "gas_config": gas_cfg,
            "obs_counts": obs_counts,
            "epoch": args.epochs,
        },
        out_dir / "last.pt",
    )
    if args.plot:
        plot_training(out_dir, rows, obs_counts)
    if args.sample_plot:
        plot_sample_prediction(out_dir, model, val_batcher, max(obs_counts))
    tqdm.write(f"wrote metrics/checkpoints to {out_dir}")


if __name__ == "__main__":
    main()
