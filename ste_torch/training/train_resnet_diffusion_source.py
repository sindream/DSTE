from __future__ import annotations

import argparse
from pathlib import Path
import random
import time

import torch
from torch import nn
from tqdm import tqdm, trange

from ..core.gas import GasModelConfig
from ..data.image_data import ImageObservationConfig, SyntheticGasImageBatcher, parse_obs_counts
from ..evaluation.compare_pf_svgd import resolve_device
from ..models.diffusion_source import DiffusionLossWeights, ResNetDiffusionSource
from ..models.resnet_source import prediction_metrics
from .train_image_source_resnet import allowed_counts_for_epoch, mean_dict, plot_training, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a ResNet-compressed conditional diffusion source estimator."
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--source-margin-frac", type=float, default=0.2)
    parser.add_argument("--obs-counts", type=str, default="5,10,20,30,50,100,200,300")
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument("--sample-steps", type=int, default=25)
    parser.add_argument("--eval-samples", type=int, default=1)
    parser.add_argument("--heatmap-sigma-cells", type=float, default=1.5)
    parser.add_argument("--conc-scale", type=float, default=8.0)
    parser.add_argument("--loc-logit-scale", type=float, default=10.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--diffusion-weight", type=float, default=1.0)
    parser.add_argument("--conc-weight", type=float, default=1.0)
    parser.add_argument("--loc-weight", type=float, default=0.05)
    parser.add_argument("--strength-weight", type=float, default=0.05)
    parser.add_argument("--no-conc-aux", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/resnet_diffusion_source"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--sample-plot", action="store_true")
    return parser.parse_args()


def build_model(args: argparse.Namespace, image_cfg: ImageObservationConfig) -> ResNetDiffusionSource:
    return ResNetDiffusionSource(
        in_channels=image_cfg.channels,
        grid_size=image_cfg.grid_size,
        base_channels=args.base_channels,
        timesteps=args.timesteps,
        heatmap_sigma_cells=args.heatmap_sigma_cells,
        conc_scale=args.conc_scale,
        loc_logit_scale=args.loc_logit_scale,
    )


def loss_weights(args: argparse.Namespace) -> DiffusionLossWeights:
    return DiffusionLossWeights(
        diffusion_weight=args.diffusion_weight,
        conc_weight=args.conc_weight,
        loc_weight=args.loc_weight,
        strength_weight=args.strength_weight,
    )


@torch.no_grad()
def evaluate(
    model: ResNetDiffusionSource,
    batcher: SyntheticGasImageBatcher,
    *,
    obs_counts: list[int],
    batch_size: int,
    val_batches: int,
    sample_steps: int,
    eval_samples: int,
    weights: DiffusionLossWeights,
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
            train_losses = model.training_losses(
                batch.image,
                batch.loc_index,
                batch.conc_log_field,
                batch.log_source_q,
                weights=weights,
                use_conc_aux=use_conc_aux,
            )
            pred = model.predict(batch.image, sample_steps=sample_steps, samples=eval_samples)
            metrics = prediction_metrics(
                pred,
                batch.loc_index,
                batch.source_xy,
                batch.source_q,
                court_lx=cfg.court_lx,
                court_ly=cfg.court_ly,
            )
            row = {
                "loss": float(train_losses["loss"].detach().cpu()),
                "diffusion_mse": float(train_losses["diffusion_mse"].cpu()),
                "loc_loss": float(train_losses["loc_loss"].cpu()),
                "strength_nll": float(train_losses["strength_nll"].cpu()),
                "conc_nll": float(train_losses["conc_nll"].cpu()),
            }
            row.update({key: float(value.cpu()) for key, value in metrics.items()})
            rows.append(row)
            all_rows.append(row)
        per_count[obs_count] = mean_dict(rows)
    return per_count, mean_dict(all_rows)


@torch.no_grad()
def plot_sample_prediction(
    out_dir: Path,
    model: ResNetDiffusionSource,
    batcher: SyntheticGasImageBatcher,
    obs_count: int,
    *,
    sample_steps: int,
    samples: int,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"sample plot skipped: {exc}")
        return

    model.eval()
    batch = batcher.make_batch(1, obs_count)
    pred = model.predict(batch.image, sample_steps=sample_steps, samples=samples)
    probs = pred.loc_logits.flatten(1).softmax(dim=1).view_as(pred.loc_logits)[0].detach().cpu()
    gas_img = batch.image[0, 0].detach().cpu()
    mask_img = batch.image[0, 1].detach().cpu()
    cfg = batcher.image_config
    source_xy = batch.source_xy[0].detach().cpu()
    pred_idx = probs.argmax()
    pred_x = (int(pred_idx % cfg.grid_size) + 0.5) * cfg.court_lx / cfg.grid_size
    pred_y = (int(pred_idx // cfg.grid_size) + 0.5) * cfg.court_ly / cfg.grid_size

    fig, axes = plt.subplots(1, 4, figsize=(15, 4), constrained_layout=True)
    extent = [0, cfg.court_lx, 0, cfg.court_ly]
    axes[0].imshow(gas_img, origin="lower", extent=extent)
    axes[0].contour(mask_img, levels=[0.5], colors="white", linewidths=0.5, origin="lower", extent=extent)
    axes[0].scatter([source_xy[0]], [source_xy[1]], c="red", marker="x")
    axes[0].set_title("Log gas observations")
    axes[1].imshow(probs, origin="lower", extent=extent)
    axes[1].scatter([source_xy[0]], [source_xy[1]], c="red", marker="x")
    axes[1].scatter([pred_x], [pred_y], c="white", marker="+")
    axes[1].set_title("Diffusion posterior")
    axes[2].imshow(pred.conc_mu[0].detach().cpu(), origin="lower", extent=extent)
    axes[2].scatter([source_xy[0]], [source_xy[1]], c="red", marker="x")
    axes[2].set_title("Decoded log concentration")
    sigma = torch.exp(0.5 * pred.log_q_logvar[0]).item()
    q_pred = torch.exp(pred.log_q_mu[0]).item() - 1.0
    axes[3].axis("off")
    axes[3].text(
        0.05,
        0.65,
        "\n".join(
            [
                f"observations: {obs_count}",
                f"samples: {samples}",
                f"sample steps: {sample_steps}",
                f"true q: {batch.source_q[0].item():.1f}",
                f"pred q: {q_pred:.1f}",
                f"log q sigma: {sigma:.3f}",
            ]
        ),
        fontsize=11,
    )
    for ax in axes[:3]:
        ax.set_xlim(0, cfg.court_lx)
        ax.set_ylim(0, cfg.court_ly)
    fig.savefig(out_dir / "sample_prediction.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    print("starting diffusion training...", flush=True)
    device = resolve_device(args)
    print(f"device: {device}", flush=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = device.type == "cuda"
    obs_counts = parse_obs_counts(args.obs_counts)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    image_cfg = ImageObservationConfig(grid_size=args.grid_size, source_margin_frac=args.source_margin_frac)
    gas_cfg = GasModelConfig(source_margin_frac=args.source_margin_frac)
    train_batcher = SyntheticGasImageBatcher(image_config=image_cfg, gas_config=gas_cfg, device=device, seed=args.seed)
    val_batcher = SyntheticGasImageBatcher(image_config=image_cfg, gas_config=gas_cfg, device=device, seed=args.seed + 1009)
    model = build_model(args, image_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    weights = loss_weights(args)
    best_loc_rmse = float("inf")
    rows: list[dict[str, float | int | str]] = []

    print(
        "training ResNet diffusion source model: "
        f"grid={args.grid_size}, obs_counts={obs_counts}, timesteps={args.timesteps}, "
        f"sample_steps={args.sample_steps}, eval_samples={args.eval_samples}, device={device}, "
        f"epochs={args.epochs}, steps_per_epoch={args.steps_per_epoch}, batch_size={args.batch_size}",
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
                losses = model.training_losses(
                    batch.image,
                    batch.loc_index,
                    batch.conc_log_field,
                    batch.log_source_q,
                    weights=weights,
                    use_conc_aux=not args.no_conc_aux,
                )
            scaler.scale(losses["loss"]).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            pred = losses["prediction"]
            cur = {
                "loss": float(losses["loss"].detach().cpu()),
                "diffusion_mse": float(losses["diffusion_mse"].cpu()),
                "loc_loss": float(losses["loc_loss"].cpu()),
                "strength_nll": float(losses["strength_nll"].cpu()),
                "conc_nll": float(losses["conc_nll"].cpu()),
            }
            with torch.no_grad():
                metrics = prediction_metrics(
                    pred,
                    batch.loc_index,
                    batch.source_xy,
                    batch.source_q,
                    court_lx=image_cfg.court_lx,
                    court_ly=image_cfg.court_ly,
                )
                cur.update({key: float(value.cpu()) for key, value in metrics.items()})
            train_accum.append(cur)
            step_bar.set_postfix(loss=f"{cur['loss']:.3f}", diff=f"{cur['diffusion_mse']:.3f}", loc=f"{cur['loc_loss']:.3f}")
        step_bar.close()

        train_mean = mean_dict(train_accum)
        epoch_bar.write(f"epoch {epoch:03d}/{args.epochs} validating...")
        val_by_count, val_mean = evaluate(
            model,
            val_batcher,
            obs_counts=obs_counts,
            batch_size=args.batch_size,
            val_batches=args.val_batches,
            sample_steps=args.sample_steps,
            eval_samples=args.eval_samples,
            weights=weights,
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
                    "model_type": "resnet_diffusion",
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
            f"val_q={val_mean['q_rmse']:.1f} entropy={val_mean['norm_entropy']:.3f} {elapsed:.1f}s"
        )
        epoch_bar.set_postfix(val_loc=f"{val_mean['loc_rmse']:.3f}", train_loss=f"{train_mean['loss']:.3f}")

    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "model_type": "resnet_diffusion",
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
        plot_sample_prediction(
            args.out_dir,
            model,
            val_batcher,
            max(obs_counts),
            sample_steps=args.sample_steps,
            samples=max(1, args.eval_samples),
        )
    tqdm.write(f"wrote metrics/checkpoints to {args.out_dir}")


if __name__ == "__main__":
    main()
