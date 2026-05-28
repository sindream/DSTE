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
from ..models.resnet_source import prediction_metrics
from ..models.rssm_source import RSSMSourceEstimator
from .train_gru_source import default_val_counts, summarize_counts
from .train_image_source_resnet import allowed_counts_for_epoch, mean_dict, plot_training, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an RSSM-lite stochastic belief source estimator from accumulating gas observations."
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--source-margin-frac", type=float, default=0.2)
    parser.add_argument("--obs-counts", type=str, default="1:300")
    parser.add_argument("--val-obs-counts", type=str, default=None)
    parser.add_argument("--prefix-samples", type=int, default=8, help="Number of prefix times decoded per training sequence.")
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--deter-size", type=int, default=192)
    parser.add_argument("--stoch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--min-std", type=float, default=0.1)
    parser.add_argument("--log-measure-scale", type=float, default=8.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=0.1)
    parser.add_argument("--free-nats", type=float, default=1.0)
    parser.add_argument("--conc-weight", type=float, default=1.0)
    parser.add_argument("--loc-weight", type=float, default=0.05)
    parser.add_argument("--strength-weight", type=float, default=0.05)
    parser.add_argument("--no-conc-aux", action="store_true")
    parser.add_argument("--eval-samples", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rssm_source"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--sample-plot", action="store_true")
    return parser.parse_args()


def build_model(args: argparse.Namespace, image_cfg: ImageObservationConfig) -> RSSMSourceEstimator:
    return RSSMSourceEstimator(
        grid_size=image_cfg.grid_size,
        court_lx=image_cfg.court_lx,
        court_ly=image_cfg.court_ly,
        deter_size=args.deter_size,
        stoch_size=args.stoch_size,
        hidden_size=args.hidden_size,
        base_channels=args.base_channels,
        dropout=args.dropout,
        min_std=args.min_std,
        log_measure_scale=args.log_measure_scale,
    )


def sample_prefix_counts(counts: list[int], sample_count: int) -> list[int]:
    if sample_count <= 0 or sample_count >= len(counts):
        return counts
    if sample_count == 1:
        return [random.choice(counts)]
    max_count = max(counts)
    pool = [count for count in counts if count != max_count]
    chosen = random.sample(pool, k=min(len(pool), sample_count - 1))
    chosen.append(max_count)
    return sorted(set(chosen))


@torch.no_grad()
def evaluate(
    model: RSSMSourceEstimator,
    batcher: SyntheticGasImageBatcher,
    *,
    obs_counts: list[int],
    batch_size: int,
    val_batches: int,
    kl_weight: float,
    free_nats: float,
    conc_weight: float,
    loc_weight: float,
    strength_weight: float,
    use_conc_aux: bool,
    eval_samples: int,
) -> tuple[dict[int, dict[str, float]], dict[str, float]]:
    model.eval()
    cfg = batcher.image_config
    per_count: dict[int, dict[str, float]] = {}
    all_rows: list[dict[str, float]] = []
    for obs_count in obs_counts:
        rows: list[dict[str, float]] = []
        prefix_counts = torch.tensor([obs_count], device=batcher.device, dtype=torch.long)
        for _ in range(val_batches):
            batch = batcher.make_batch(batch_size, obs_count)
            losses = model.sequence_loss(
                batch.sensor_xy,
                batch.measurement,
                prefix_counts,
                batch.loc_index,
                batch.conc_log_field,
                batch.log_source_q,
                kl_weight=kl_weight,
                free_nats=free_nats,
                conc_weight=conc_weight,
                loc_weight=loc_weight,
                strength_weight=strength_weight,
                use_conc_aux=use_conc_aux,
                sample=False,
            )
            pred = model.predict(batch.sensor_xy, batch.measurement, samples=eval_samples)
            metrics = prediction_metrics(
                pred,
                batch.loc_index,
                batch.source_xy,
                batch.source_q,
                court_lx=cfg.court_lx,
                court_ly=cfg.court_ly,
            )
            row = {
                "loss": float(losses["loss"].detach().cpu()),
                "source_loss": float(losses["source_loss"].cpu()),
                "loc_loss": float(losses["loc_loss"].cpu()),
                "strength_nll": float(losses["strength_nll"].cpu()),
                "conc_nll": float(losses["conc_nll"].cpu()),
                "kl_loss": float(losses["kl_loss"].cpu()),
                "kl": float(losses["kl"].cpu()),
            }
            row.update({key: float(value.cpu()) for key, value in metrics.items()})
            rows.append(row)
            all_rows.append(row)
        per_count[obs_count] = mean_dict(rows)
    return per_count, mean_dict(all_rows)


@torch.no_grad()
def plot_sample_prediction(
    out_dir: Path,
    model: RSSMSourceEstimator,
    batcher: SyntheticGasImageBatcher,
    obs_count: int,
    *,
    samples: int,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"sample plot skipped: {exc}")
        return

    model.eval()
    batch = batcher.make_batch(1, obs_count)
    pred = model.predict(batch.sensor_xy, batch.measurement, samples=samples)
    probs = pred.loc_logits.flatten(1).softmax(dim=1).view_as(pred.loc_logits)[0].detach().cpu()
    cfg = batcher.image_config
    source_xy = batch.source_xy[0].detach().cpu()
    sensor_xy = batch.sensor_xy[0].detach().cpu()
    measurement = batch.measurement[0].detach().cpu()
    pred_idx = probs.argmax()
    pred_x = (int(pred_idx % cfg.grid_size) + 0.5) * cfg.court_lx / cfg.grid_size
    pred_y = (int(pred_idx // cfg.grid_size) + 0.5) * cfg.court_ly / cfg.grid_size

    fig, axes = plt.subplots(1, 4, figsize=(15, 4), constrained_layout=True)
    extent = [0, cfg.court_lx, 0, cfg.court_ly]
    axes[0].plot(sensor_xy[:, 0], sensor_xy[:, 1], color="0.6", linewidth=0.8, alpha=0.7)
    axes[0].scatter(sensor_xy[:, 0], sensor_xy[:, 1], c=torch.log1p(measurement), cmap="magma", s=18)
    axes[0].scatter([source_xy[0]], [source_xy[1]], c="red", marker="x", label="true")
    axes[0].set_title("Observation sequence")
    axes[1].imshow(probs, origin="lower", extent=extent)
    axes[1].scatter([source_xy[0]], [source_xy[1]], c="red", marker="x")
    axes[1].scatter([pred_x], [pred_y], c="white", marker="+")
    axes[1].set_title("RSSM source posterior")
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
                f"latent samples: {samples}",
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
    device = resolve_device(args)
    print(f"device: {device}", flush=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = device.type == "cuda"
    train_counts = parse_obs_counts(args.obs_counts)
    val_counts = parse_obs_counts(args.val_obs_counts) if args.val_obs_counts else default_val_counts(train_counts)
    val_counts = [count for count in val_counts if count in set(train_counts)]
    if not val_counts:
        raise ValueError("validation observation counts must overlap training counts")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    image_cfg = ImageObservationConfig(grid_size=args.grid_size, source_margin_frac=args.source_margin_frac)
    gas_cfg = GasModelConfig(source_margin_frac=args.source_margin_frac)
    train_batcher = SyntheticGasImageBatcher(image_config=image_cfg, gas_config=gas_cfg, device=device, seed=args.seed)
    val_batcher = SyntheticGasImageBatcher(image_config=image_cfg, gas_config=gas_cfg, device=device, seed=args.seed + 1009)
    model = build_model(args, image_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best_loc_rmse = float("inf")
    rows: list[dict[str, float | int | str]] = []

    print(
        "training RSSM source model: "
        f"grid={args.grid_size}, train_counts={summarize_counts(train_counts)}, val_counts={val_counts}, "
        f"deter={args.deter_size}, stoch={args.stoch_size}, prefix_samples={args.prefix_samples}, "
        f"device={device}, epochs={args.epochs}, steps_per_epoch={args.steps_per_epoch}",
        flush=True,
    )
    epoch_bar = trange(1, args.epochs + 1, desc="epochs", unit="ep", dynamic_ncols=True)
    for epoch in epoch_bar:
        model.train()
        epoch_start = time.perf_counter()
        allowed_counts = allowed_counts_for_epoch(train_counts, epoch, args.epochs, not args.no_curriculum)
        train_accum: list[dict[str, float]] = []
        step_bar = tqdm(range(args.steps_per_epoch), desc=f"ep{epoch:03d}", leave=False, unit="step", dynamic_ncols=True)
        for _ in step_bar:
            max_obs = max(allowed_counts)
            prefix_list = sample_prefix_counts(allowed_counts, args.prefix_samples)
            prefix_counts = torch.tensor(prefix_list, device=device, dtype=torch.long)
            batch = train_batcher.make_batch(args.batch_size, max_obs)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                losses = model.sequence_loss(
                    batch.sensor_xy,
                    batch.measurement,
                    prefix_counts,
                    batch.loc_index,
                    batch.conc_log_field,
                    batch.log_source_q,
                    kl_weight=args.kl_weight,
                    free_nats=args.free_nats,
                    conc_weight=args.conc_weight,
                    loc_weight=args.loc_weight,
                    strength_weight=args.strength_weight,
                    use_conc_aux=not args.no_conc_aux,
                    sample=True,
                )
            scaler.scale(losses["loss"]).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            pred = losses["prediction"]
            repeat = len(prefix_list)
            batch_size = batch.source_xy.shape[0]
            with torch.no_grad():
                source_xy = batch.source_xy[:, None].expand(batch_size, repeat, 2).reshape(batch_size * repeat, 2)
                source_q = batch.source_q[:, None].expand(batch_size, repeat).reshape(batch_size * repeat)
                loc_index = batch.loc_index[:, None].expand(batch_size, repeat).reshape(batch_size * repeat)
                metrics = prediction_metrics(
                    pred,
                    loc_index,
                    source_xy,
                    source_q,
                    court_lx=image_cfg.court_lx,
                    court_ly=image_cfg.court_ly,
                )
            cur = {
                "loss": float(losses["loss"].detach().cpu()),
                "source_loss": float(losses["source_loss"].cpu()),
                "loc_loss": float(losses["loc_loss"].cpu()),
                "strength_nll": float(losses["strength_nll"].cpu()),
                "conc_nll": float(losses["conc_nll"].cpu()),
                "kl_loss": float(losses["kl_loss"].cpu()),
                "kl": float(losses["kl"].cpu()),
            }
            cur.update({key: float(value.cpu()) for key, value in metrics.items()})
            train_accum.append(cur)
            step_bar.set_postfix(loss=f"{cur['loss']:.3f}", src=f"{cur['source_loss']:.3f}", kl=f"{cur['kl']:.3f}")
        step_bar.close()

        train_mean = mean_dict(train_accum)
        epoch_bar.write(f"epoch {epoch:03d}/{args.epochs} validating...")
        val_by_count, val_mean = evaluate(
            model,
            val_batcher,
            obs_counts=val_counts,
            batch_size=args.batch_size,
            val_batches=args.val_batches,
            kl_weight=args.kl_weight,
            free_nats=args.free_nats,
            conc_weight=args.conc_weight,
            loc_weight=args.loc_weight,
            strength_weight=args.strength_weight,
            use_conc_aux=not args.no_conc_aux,
            eval_samples=args.eval_samples,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - epoch_start
        rows.append({"epoch": epoch, "split": "train", "obs_count": summarize_counts(allowed_counts), **train_mean, "seconds": elapsed})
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
                    "model_type": "rssm",
                    "image_config": image_cfg,
                    "gas_config": gas_cfg,
                    "obs_counts": train_counts,
                    "val_obs_counts": val_counts,
                    "epoch": epoch,
                    "val_mean": val_mean,
                },
                args.out_dir / "best.pt",
            )

        epoch_bar.write(
            f"epoch {epoch:03d}/{args.epochs} counts={summarize_counts(allowed_counts)} "
            f"train_loss={train_mean['loss']:.3f} val_loc={val_mean['loc_rmse']:.3f}m "
            f"val_q={val_mean['q_rmse']:.1f} entropy={val_mean['norm_entropy']:.3f} "
            f"kl={val_mean['kl']:.3f} {elapsed:.1f}s"
        )
        epoch_bar.set_postfix(val_loc=f"{val_mean['loc_rmse']:.3f}", train_loss=f"{train_mean['loss']:.3f}")

    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "model_type": "rssm",
            "image_config": image_cfg,
            "gas_config": gas_cfg,
            "obs_counts": train_counts,
            "val_obs_counts": val_counts,
            "epoch": args.epochs,
        },
        args.out_dir / "last.pt",
    )
    if args.plot:
        plot_training(args.out_dir, rows, val_counts)
    if args.sample_plot:
        plot_sample_prediction(args.out_dir, model, val_batcher, max(val_counts), samples=args.eval_samples)
    tqdm.write(f"wrote metrics/checkpoints to {args.out_dir}")


if __name__ == "__main__":
    main()
