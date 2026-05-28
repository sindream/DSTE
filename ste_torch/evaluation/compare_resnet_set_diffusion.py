from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from .compare_pf_svgd import resolve_device
from .compare_resnet_set_transformer import (
    SCENARIOS,
    empty_accumulator,
    finalize_accumulator,
    first_termination,
    gif_counts,
    parse_name_list,
    sample_observation_case,
    update_accumulator,
)
from ..core.gas import GasModelConfig
from ..core.io_utils import write_rows
from ..data.image_data import ImageObservationConfig, parse_obs_counts
from ..models.source_inference import (
    DEFAULT_ENTROPY_THRESHOLD,
    load_diffusion_model,
    load_gru_model,
    load_image_model,
    load_resnet_gas_config,
    load_rssm_model,
    load_set_model,
    predict_diffusion_model,
    predict_gru_model,
    predict_image_model,
    predict_rssm_model,
    predict_set_model,
)


MODEL_NAMES = {"resnet", "set_transformer", "resnet_diffusion", "gru", "rssm"}
MODEL_COLORS = {
    "resnet": "tab:blue",
    "set_transformer": "tab:orange",
    "resnet_diffusion": "tab:green",
    "gru": "tab:purple",
    "rssm": "tab:red",
}


@dataclass
class LoadedEstimator:
    name: str
    cfg: ImageObservationConfig
    predict: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare learned source estimators on shared synthetic observation streams."
    )
    parser.add_argument("--resnet-checkpoint", type=Path, default=Path("runs/image_source_resnet_full/best.pt"))
    parser.add_argument("--set-checkpoint", type=Path, default=Path("runs/set_source_transformer_full/best.pt"))
    parser.add_argument("--diffusion-checkpoint", type=Path, default=Path("runs/resnet_diffusion_source/best.pt"))
    parser.add_argument("--gru-checkpoint", type=Path, default=Path("runs/gru_source_full/best.pt"))
    parser.add_argument("--rssm-checkpoint", type=Path, default=Path("runs/rssm_source_full/best.pt"))
    parser.add_argument(
        "--models",
        type=lambda text: parse_name_list(text, valid=MODEL_NAMES),
        default=parse_name_list("resnet,set_transformer,resnet_diffusion", valid=MODEL_NAMES),
    )
    parser.add_argument("--obs-counts", type=str, default="5,10,20,30,50,100,150,200,300")
    parser.add_argument(
        "--scenarios",
        type=lambda text: parse_name_list(text, valid=set(SCENARIOS)),
        default=parse_name_list("nominal,edge,center,low_q,high_q,low_diff,high_diff,short_t,long_t,high_noise", valid=set(SCENARIOS)),
    )
    parser.add_argument("--batches", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--success-radius", type=float, default=2.0)
    parser.add_argument("--entropy-threshold", type=float, default=DEFAULT_ENTROPY_THRESHOLD)
    parser.add_argument("--neural-estimator", choices=["expected", "map"], default="map")
    parser.add_argument("--diffusion-sample-steps", type=int, default=25)
    parser.add_argument("--diffusion-samples", type=int, default=1)
    parser.add_argument("--rssm-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/resnet_set_diffusion_compare"))
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--gif-scenarios",
        type=lambda text: parse_name_list(text, valid=set(SCENARIOS)),
        default=parse_name_list("nominal,edge,high_noise", valid=set(SCENARIOS)),
    )
    parser.add_argument("--gif-samples", type=int, default=1)
    parser.add_argument("--gif-max-observations", type=int, default=150)
    parser.add_argument("--gif-every", type=int, default=3)
    parser.add_argument("--gif-fps", type=int, default=8)
    parser.add_argument("--gif-dpi", type=int, default=100)
    return parser.parse_args()


def load_estimators(args: argparse.Namespace, device: torch.device) -> tuple[list[LoadedEstimator], ImageObservationConfig, GasModelConfig]:
    estimators: list[LoadedEstimator] = []
    sample_cfg: ImageObservationConfig | None = None
    gas_cfg: GasModelConfig | None = None
    mode = args.neural_estimator

    if "resnet" in args.models:
        model, cfg, _ = load_image_model(args.resnet_checkpoint, device)
        this_gas_cfg = load_resnet_gas_config(args.resnet_checkpoint, cfg, device)
        sample_cfg = sample_cfg or cfg
        gas_cfg = gas_cfg or this_gas_cfg
        estimators.append(
            LoadedEstimator(
                "resnet",
                cfg,
                lambda xy, meas, model=model, cfg=cfg: predict_image_model(model, cfg, xy, meas, mode=mode),
            )
        )

    if "set_transformer" in args.models:
        model, cfg, this_gas_cfg, _, _ = load_set_model(args.set_checkpoint, device)
        sample_cfg = sample_cfg or cfg
        gas_cfg = gas_cfg or this_gas_cfg
        estimators.append(
            LoadedEstimator(
                "set_transformer",
                cfg,
                lambda xy, meas, model=model, cfg=cfg: predict_set_model(model, cfg, xy, meas, mode=mode),
            )
        )

    if "resnet_diffusion" in args.models:
        model, cfg, this_gas_cfg, _, _ = load_diffusion_model(args.diffusion_checkpoint, device)
        sample_cfg = sample_cfg or cfg
        gas_cfg = gas_cfg or this_gas_cfg
        estimators.append(
            LoadedEstimator(
                "resnet_diffusion",
                cfg,
                lambda xy, meas, model=model, cfg=cfg: predict_diffusion_model(
                    model,
                    cfg,
                    xy,
                    meas,
                    mode=mode,
                    sample_steps=args.diffusion_sample_steps,
                    samples=args.diffusion_samples,
                ),
            )
        )

    if "gru" in args.models:
        model, cfg, this_gas_cfg, _, _ = load_gru_model(args.gru_checkpoint, device)
        sample_cfg = sample_cfg or cfg
        gas_cfg = gas_cfg or this_gas_cfg
        estimators.append(
            LoadedEstimator(
                "gru",
                cfg,
                lambda xy, meas, model=model, cfg=cfg: predict_gru_model(model, cfg, xy, meas, mode=mode),
            )
        )

    if "rssm" in args.models:
        model, cfg, this_gas_cfg, _, _ = load_rssm_model(args.rssm_checkpoint, device)
        sample_cfg = sample_cfg or cfg
        gas_cfg = gas_cfg or this_gas_cfg
        estimators.append(
            LoadedEstimator(
                "rssm",
                cfg,
                lambda xy, meas, model=model, cfg=cfg: predict_rssm_model(
                    model,
                    cfg,
                    xy,
                    meas,
                    mode=mode,
                    samples=args.rssm_samples,
                ),
            )
        )

    if not estimators or sample_cfg is None or gas_cfg is None:
        raise ValueError("at least one model must be selected")
    return estimators, sample_cfg, gas_cfg


@torch.no_grad()
def evaluate(
    *,
    estimators: list[LoadedEstimator],
    sample_cfg: ImageObservationConfig,
    gas_cfg: GasModelConfig,
    scenario_name: str,
    obs_counts: list[int],
    batches: int,
    batch_size: int,
    success_radius: float,
    entropy_threshold: float,
    generator: torch.Generator,
    device: torch.device,
) -> list[dict[str, float | int | str]]:
    scenario = SCENARIOS[scenario_name]
    max_obs = max(obs_counts)
    acc = {(est.name, count): empty_accumulator() for est in estimators for count in obs_counts}

    for _ in range(batches):
        world, sensor_xy, measurement = sample_observation_case(
            cfg=sample_cfg,
            gas_cfg=gas_cfg,
            scenario=scenario,
            batch_size=batch_size,
            max_observations=max_obs,
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        for obs_count in obs_counts:
            xy = sensor_xy[:, :obs_count]
            meas = measurement[:, :obs_count]
            for est in estimators:
                estimate, probs, entropy = est.predict(xy, meas)
                update_accumulator(
                    acc[(est.name, obs_count)],
                    estimate=estimate,
                    probs=probs,
                    entropy=entropy,
                    world=world,
                    cfg=est.cfg,
                    success_radius=success_radius,
                    entropy_threshold=entropy_threshold,
                )

    rows: list[dict[str, float | int | str]] = []
    for est in estimators:
        for obs_count in obs_counts:
            row: dict[str, float | int | str] = {
                "scenario": scenario.name,
                "description": scenario.description,
                "model": est.name,
                "obs_count": obs_count,
                "samples": batches * batch_size,
                "entropy_threshold": entropy_threshold,
                "success_radius": success_radius,
            }
            row.update(finalize_accumulator(acc[(est.name, obs_count)]))
            rows.append(row)
    return rows


def plot_by_observation(path: Path, rows: list[dict[str, float | int | str]], scenarios: list[str], models: list[str]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return

    entropy_threshold = float(rows[0].get("entropy_threshold", 0.4)) if rows else 0.4
    metrics = [
        ("pos_rmse", "Localization RMSE (m)"),
        ("success_rate", "Success Rate"),
        ("norm_entropy", "Entropy"),
        ("q_rmse", "Strength RMSE"),
    ]
    fig, axes = plt.subplots(
        len(scenarios),
        len(metrics),
        figsize=(4.7 * len(metrics), 2.7 * len(scenarios)),
        squeeze=False,
        constrained_layout=True,
    )
    for row_idx, scenario in enumerate(scenarios):
        scenario_rows = [row for row in rows if row["scenario"] == scenario]
        for col_idx, (metric, title) in enumerate(metrics):
            ax = axes[row_idx][col_idx]
            for model_name in models:
                model_rows = sorted(
                    [row for row in scenario_rows if row["model"] == model_name],
                    key=lambda row: int(row["obs_count"]),
                )
                if not model_rows:
                    continue
                ax.plot(
                    [int(row["obs_count"]) for row in model_rows],
                    [float(row[metric]) for row in model_rows],
                    marker="o",
                    color=MODEL_COLORS.get(model_name),
                    label=model_name,
                )
            if metric == "norm_entropy":
                ax.axhline(entropy_threshold, color="tab:red", linestyle="--", linewidth=1.0, alpha=0.8)
            if metric in {"success_rate", "norm_entropy"}:
                ax.set_ylim(-0.03, 1.03)
            ax.set_title(title if row_idx == 0 else "")
            ax.set_xlabel("observations")
            ax.grid(True, alpha=0.25)
            if col_idx == 0:
                ax.set_ylabel(scenario)
            if row_idx == 0 and col_idx == len(metrics) - 1:
                ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_scenario_summary(path: Path, rows: list[dict[str, float | int | str]], models: list[str]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"summary plot skipped: {exc}")
        return

    scenarios = list(dict.fromkeys(str(row["scenario"]) for row in rows))
    max_obs = max(int(row["obs_count"]) for row in rows)
    final_rows = [row for row in rows if int(row["obs_count"]) == max_obs]
    metrics = [
        ("pos_rmse", "Final Localization RMSE (m)"),
        ("success_rate", "Final Success Rate"),
        ("terminated_rate", "Entropy Termination Rate"),
        ("false_terminate_rate", "False Termination Rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), constrained_layout=True)
    width = min(0.8 / max(len(models), 1), 0.28)
    xs = torch.arange(len(scenarios)).tolist()
    center = (len(models) - 1) / 2.0
    for ax, (metric, title) in zip(axes.flat, metrics):
        for model_idx, model_name in enumerate(models):
            values = []
            for scenario in scenarios:
                match = [row for row in final_rows if row["scenario"] == scenario and row["model"] == model_name]
                values.append(float(match[0][metric]) if match else 0.0)
            offset = (model_idx - center) * width
            ax.bar(
                [x + offset for x in xs],
                values,
                width=width,
                label=model_name,
                color=MODEL_COLORS.get(model_name),
            )
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(scenarios, rotation=35, ha="right")
        if "Rate" in title:
            ax.set_ylim(0, 1.0)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


@torch.no_grad()
def make_gif_data(
    *,
    estimators: list[LoadedEstimator],
    sample_cfg: ImageObservationConfig,
    gas_cfg: GasModelConfig,
    scenario_name: str,
    counts: list[int],
    success_radius: float,
    entropy_threshold: float,
    generator: torch.Generator,
    device: torch.device,
) -> dict[str, Any]:
    scenario = SCENARIOS[scenario_name]
    world, sensor_xy, measurement = sample_observation_case(
        cfg=sample_cfg,
        gas_cfg=gas_cfg,
        scenario=scenario,
        batch_size=1,
        max_observations=max(counts),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    model_data: dict[str, list[dict[str, Any]]] = {est.name: [] for est in estimators}
    for obs_count in counts:
        xy = sensor_xy[:, :obs_count]
        meas = measurement[:, :obs_count]
        for est in estimators:
            estimate, probs, entropy = est.predict(xy, meas)
            pos_err = torch.linalg.norm(estimate[0, :2] - world["source_xy"][0]).item()
            q_err = abs(float(estimate[0, 2].cpu()) - float(world["source_q"][0].cpu()))
            model_data[est.name].append(
                {
                    "obs_count": obs_count,
                    "estimate": estimate[0].detach().cpu(),
                    "probs": probs[0].detach().cpu(),
                    "entropy": float(entropy[0].cpu()),
                    "pos_err": pos_err,
                    "q_err": q_err,
                    "success": pos_err <= success_radius,
                    "terminated": float(entropy[0].cpu()) <= entropy_threshold,
                    "cfg": est.cfg,
                }
            )
    world_cpu = {key: value[0].detach().cpu() for key, value in world.items()}
    return {
        "scenario": scenario,
        "sensor_xy": sensor_xy[0].detach().cpu(),
        "measurement": measurement[0].detach().cpu(),
        "world": world_cpu,
        "models": model_data,
    }


def write_comparison_gif(
    path: Path,
    data: dict[str, Any],
    *,
    model_names: list[str],
    success_radius: float,
    entropy_threshold: float,
    fps: int,
    dpi: int,
) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import PillowWriter
    except Exception as exc:
        print(f"gif skipped: {exc}")
        return

    frame_count = min(len(data["models"][name]) for name in model_names)
    max_err = max(
        max(frame["pos_err"] for name in model_names for frame in data["models"][name]),
        success_radius * 1.5,
    )
    terms = {name: first_termination(data["models"][name]) for name in model_names}
    sensor_xy = data["sensor_xy"]
    measurement = data["measurement"]
    source_xy = data["world"]["source_xy"]
    source_q = float(data["world"]["source_q"])
    scenario = data["scenario"]
    cfg = data["models"][model_names[0]][0]["cfg"]
    extent = [0, cfg.court_lx, 0, cfg.court_ly]
    cols = max(3, len(model_names))
    fig, axes = plt.subplots(2, cols, figsize=(4.5 * cols, 8.0), constrained_layout=True)
    writer = PillowWriter(fps=fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(path), dpi=dpi):
        for idx in range(frame_count):
            for ax in axes.flat:
                ax.clear()
                ax.axis("off")
            obs_count = int(data["models"][model_names[0]][idx]["obs_count"])
            obs_xy = sensor_xy[:obs_count]
            obs_measure = measurement[:obs_count]
            for col, model_name in enumerate(model_names):
                frame = data["models"][model_name][idx]
                ax = axes[0, col]
                ax.axis("on")
                ax.imshow(frame["probs"], origin="lower", extent=extent, cmap="viridis")
                ax.scatter(obs_xy[:, 0], obs_xy[:, 1], c=torch.log1p(obs_measure), cmap="magma", s=14, edgecolors="none")
                ax.scatter([source_xy[0]], [source_xy[1]], c="red", marker="x", s=90, label="true")
                estimate = frame["estimate"]
                ax.scatter([estimate[0]], [estimate[1]], c="white", marker="+", s=110, label="pred")
                status = "S" if frame["success"] else "F"
                term = f" term@{terms[model_name]}" if terms[model_name] is not None else ""
                ax.set_title(
                    f"{model_name} | obs {obs_count} | err {frame['pos_err']:.2f}m | H {frame['entropy']:.2f} | {status}{term}",
                    fontsize=9,
                )
                ax.set_xlim(0, cfg.court_lx)
                ax.set_ylim(0, cfg.court_ly)
                ax.set_aspect("equal", adjustable="box")
                ax.legend(loc="upper right", fontsize=7)

            ax_err, ax_ent, ax_q = axes[1, 0], axes[1, 1], axes[1, 2]
            for ax in [ax_err, ax_ent, ax_q]:
                ax.axis("on")
            for model_name in model_names:
                upto = data["models"][model_name][: idx + 1]
                color = MODEL_COLORS.get(model_name)
                ax_err.plot([f["obs_count"] for f in upto], [f["pos_err"] for f in upto], color=color, label=model_name)
                ax_ent.plot([f["obs_count"] for f in upto], [f["entropy"] for f in upto], color=color, label=model_name)
                ax_q.plot([f["obs_count"] for f in upto], [f["q_err"] for f in upto], color=color, label=model_name)
                if terms[model_name] is not None:
                    ax_err.axvline(terms[model_name], color=color, linestyle=":", linewidth=1.0)
                    ax_ent.axvline(terms[model_name], color=color, linestyle=":", linewidth=1.0)
            ax_err.axhline(success_radius, color="tab:green", linestyle="--", linewidth=1.0, label=f"{success_radius:g}m success")
            ax_err.set_ylim(0.0, max_err * 1.08)
            ax_err.set_title(f"{scenario.name}: localization error | true q={source_q:.0f}")
            ax_err.set_xlabel("observations")
            ax_err.set_ylabel("m")
            ax_err.grid(True, alpha=0.25)
            ax_err.legend(fontsize=8)
            ax_ent.axhline(entropy_threshold, color="tab:red", linestyle="--", linewidth=1.0, label=f"eta={entropy_threshold:g}")
            ax_ent.set_ylim(0.0, 1.03)
            ax_ent.set_title("normalized source entropy")
            ax_ent.set_xlabel("observations")
            ax_ent.grid(True, alpha=0.25)
            ax_ent.legend(fontsize=8)
            ax_q.set_title("strength absolute error")
            ax_q.set_xlabel("observations")
            ax_q.grid(True, alpha=0.25)
            ax_q.legend(fontsize=8)
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    estimators, sample_cfg, gas_cfg = load_estimators(args, device)
    obs_counts = parse_obs_counts(args.obs_counts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_names = [est.name for est in estimators]

    print(
        "comparing source estimators: "
        f"models={model_names}, scenarios={args.scenarios}, obs_counts={obs_counts}, "
        f"diffusion_steps={args.diffusion_sample_steps}, diffusion_samples={args.diffusion_samples}, "
        f"rssm_samples={args.rssm_samples}, device={device}",
        flush=True,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    rows: list[dict[str, float | int | str]] = []
    for scenario_name in args.scenarios:
        scenario_rows = evaluate(
            estimators=estimators,
            sample_cfg=sample_cfg,
            gas_cfg=gas_cfg,
            scenario_name=scenario_name,
            obs_counts=obs_counts,
            batches=args.batches,
            batch_size=args.batch_size,
            success_radius=args.success_radius,
            entropy_threshold=args.entropy_threshold,
            generator=generator,
            device=device,
        )
        rows.extend(scenario_rows)
        final_obs = max(obs_counts)
        final = [row for row in scenario_rows if int(row["obs_count"]) == final_obs]
        summary = ", ".join(
            f"{row['model']} pos={float(row['pos_rmse']):.2f}m hit={float(row['success_rate']):.2f}"
            for row in final
        )
        print(f"{scenario_name:>10s} | {summary}", flush=True)

    metrics_path = args.out_dir / "resnet_set_diffusion_metrics.csv"
    write_rows(metrics_path, rows)
    if args.plot:
        plot_by_observation(args.out_dir / "resnet_set_diffusion_by_observations.png", rows, args.scenarios, model_names)
        plot_scenario_summary(args.out_dir / "resnet_set_diffusion_scenario_summary.png", rows, model_names)

    if args.gif:
        counts = gif_counts(args.gif_max_observations, args.gif_every)
        gif_dir = args.out_dir / "gifs"
        for scenario_name in args.gif_scenarios:
            for sample_idx in range(args.gif_samples):
                data = make_gif_data(
                    estimators=estimators,
                    sample_cfg=sample_cfg,
                    gas_cfg=gas_cfg,
                    scenario_name=scenario_name,
                    counts=counts,
                    success_radius=args.success_radius,
                    entropy_threshold=args.entropy_threshold,
                    generator=generator,
                    device=device,
                )
                write_comparison_gif(
                    gif_dir / f"{scenario_name}_sample{sample_idx:02d}.gif",
                    data,
                    model_names=model_names,
                    success_radius=args.success_radius,
                    entropy_threshold=args.entropy_threshold,
                    fps=args.gif_fps,
                    dpi=args.gif_dpi,
                )

    print(f"metrics: {metrics_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'resnet_set_diffusion_by_observations.png'}")
        print(f"plot: {args.out_dir / 'resnet_set_diffusion_scenario_summary.png'}")
    if args.gif:
        print(f"gifs: {args.out_dir / 'gifs'}")


if __name__ == "__main__":
    main()
