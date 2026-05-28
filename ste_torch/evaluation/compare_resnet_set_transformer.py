from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import math

import torch

from .compare_pf_svgd import resolve_device
from ..core.gas import GasModelConfig, gas_concentration
from ..core.io_utils import write_rows
from ..data.image_data import ImageObservationConfig, parse_obs_counts
from ..models.source_inference import (
    DEFAULT_ENTROPY_THRESHOLD,
    load_image_model,
    load_resnet_gas_config,
    load_set_model,
    posterior_spatial_sigma,
    predict_image_model,
    predict_set_model,
)


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    q_range: tuple[float, float] | None = None
    gas_d_range: tuple[float, float] | None = None
    gas_t_range: tuple[float, float] | None = None
    source_mode: str = "nominal"
    noise_scale: float = 1.0


SCENARIOS: dict[str, Scenario] = {
    "nominal": Scenario("nominal", "training-like random source/gas parameters"),
    "edge": Scenario("edge", "source sampled near court boundary", source_mode="edge"),
    "center": Scenario("center", "source sampled near the center", source_mode="center"),
    "low_q": Scenario("low_q", "weak source", q_range=(1000.0, 1400.0)),
    "high_q": Scenario("high_q", "strong source", q_range=(2600.0, 3000.0)),
    "low_diff": Scenario("low_diff", "low diffusion coefficient", gas_d_range=(5.0, 7.0)),
    "high_diff": Scenario("high_diff", "high diffusion coefficient", gas_d_range=(13.0, 15.0)),
    "short_t": Scenario("short_t", "short plume time", gas_t_range=(500.0, 700.0)),
    "long_t": Scenario("long_t", "long plume time", gas_t_range=(1300.0, 1500.0)),
    "high_noise": Scenario("high_noise", "2x measurement noise", noise_scale=2.0),
}


def parse_name_list(text: str, *, valid: set[str], allow_all: bool = True) -> list[str]:
    names = [part.strip() for part in text.split(",") if part.strip()]
    if allow_all and names == ["all"]:
        return sorted(valid)
    unknown = set(names) - valid
    if unknown:
        raise ValueError(f"unknown names: {sorted(unknown)}; valid={sorted(valid)}")
    if not names:
        raise ValueError("at least one name is required")
    return names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare image ResNet and set-transformer source estimators on shared synthetic test cases."
    )
    parser.add_argument("--resnet-checkpoint", type=Path, default=Path("runs/image_source_resnet_full/best.pt"))
    parser.add_argument("--set-checkpoint", type=Path, default=Path("runs/set_source_transformer_full/best.pt"))
    parser.add_argument("--obs-counts", type=str, default="5,10,20,30,50,100,150,200,300")
    parser.add_argument(
        "--scenarios",
        type=lambda text: parse_name_list(text, valid=set(SCENARIOS)),
        default=parse_name_list("nominal,edge,low_q,high_q,low_diff,high_diff,short_t,long_t,high_noise", valid=set(SCENARIOS)),
    )
    parser.add_argument("--batches", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--success-radius", type=float, default=2.0)
    parser.add_argument("--entropy-threshold", type=float, default=DEFAULT_ENTROPY_THRESHOLD)
    parser.add_argument("--neural-estimator", choices=["expected", "map"], default="map")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/resnet_set_transformer_compare"))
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


def rand_uniform(
    generator: torch.Generator,
    shape: tuple[int, ...],
    *,
    low: float,
    high: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return low + (high - low) * torch.rand(*shape, device=device, dtype=dtype, generator=generator)


def sample_source_xy(
    cfg: ImageObservationConfig,
    scenario: Scenario,
    batch_size: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if scenario.source_mode == "edge":
        edge_width = 10.0
        x = rand_uniform(generator, (batch_size,), low=0.0, high=cfg.court_lx, device=device, dtype=dtype)
        y = rand_uniform(generator, (batch_size,), low=0.0, high=cfg.court_ly, device=device, dtype=dtype)
        side = torch.randint(0, 4, (batch_size,), device=device, generator=generator)
        edge_x = rand_uniform(generator, (batch_size,), low=0.0, high=edge_width, device=device, dtype=dtype)
        edge_y = rand_uniform(generator, (batch_size,), low=0.0, high=edge_width, device=device, dtype=dtype)
        x = torch.where(side == 0, edge_x, x)
        x = torch.where(side == 1, cfg.court_lx - edge_x, x)
        y = torch.where(side == 2, edge_y, y)
        y = torch.where(side == 3, cfg.court_ly - edge_y, y)
        return torch.stack([x, y], dim=-1)
    if scenario.source_mode == "center":
        x = rand_uniform(generator, (batch_size,), low=0.35 * cfg.court_lx, high=0.65 * cfg.court_lx, device=device, dtype=dtype)
        y = rand_uniform(generator, (batch_size,), low=0.35 * cfg.court_ly, high=0.65 * cfg.court_ly, device=device, dtype=dtype)
        return torch.stack([x, y], dim=-1)

    margin = cfg.source_margin_frac
    x = rand_uniform(
        generator,
        (batch_size,),
        low=margin * cfg.court_lx,
        high=(1.0 - margin) * cfg.court_lx,
        device=device,
        dtype=dtype,
    )
    y = rand_uniform(
        generator,
        (batch_size,),
        low=margin * cfg.court_ly,
        high=(1.0 - margin) * cfg.court_ly,
        device=device,
        dtype=dtype,
    )
    return torch.stack([x, y], dim=-1)


def sample_world(
    cfg: ImageObservationConfig,
    scenario: Scenario,
    batch_size: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    q_min, q_max = scenario.q_range or (cfg.source_q_min, cfg.source_q_max)
    d_min, d_max = scenario.gas_d_range or (cfg.gas_d_min, cfg.gas_d_max)
    t_min, t_max = scenario.gas_t_range or (cfg.gas_t_min, cfg.gas_t_max)
    return {
        "source_xy": sample_source_xy(cfg, scenario, batch_size, generator, device, dtype),
        "source_q": rand_uniform(generator, (batch_size,), low=q_min, high=q_max, device=device, dtype=dtype),
        "gas_d": rand_uniform(generator, (batch_size,), low=d_min, high=d_max, device=device, dtype=dtype),
        "gas_t": rand_uniform(generator, (batch_size,), low=t_min, high=t_max, device=device, dtype=dtype),
    }


def measure_observations(
    *,
    cfg: ImageObservationConfig,
    gas_cfg: GasModelConfig,
    scenario: Scenario,
    sensor_xy: torch.Tensor,
    world: dict[str, torch.Tensor],
    generator: torch.Generator,
) -> torch.Tensor:
    conc = gas_concentration(
        sensor_xy,
        world["source_xy"][:, None, :],
        world["source_q"][:, None],
        world["gas_d"][:, None],
        world["gas_t"][:, None],
        cfg.wind_phi,
        cfg.wind_speed,
        conc_eps=gas_cfg.conc_eps,
        clip=True,
    )
    env_sig = gas_cfg.measure_env_sig * scenario.noise_scale
    sensor_sig_m = gas_cfg.measure_sensor_sig_m * scenario.noise_scale
    noisy = conc + env_sig * torch.randn(*conc.shape, device=conc.device, dtype=conc.dtype, generator=generator)
    noisy = noisy.clamp_min(0.0)
    sensor_sigma = (noisy * sensor_sig_m).clamp_min(1e-6)
    noisy = noisy + sensor_sigma * torch.randn(*conc.shape, device=conc.device, dtype=conc.dtype, generator=generator)
    return noisy.clamp_min(0.0)


def sample_observation_case(
    *,
    cfg: ImageObservationConfig,
    gas_cfg: GasModelConfig,
    scenario: Scenario,
    batch_size: int,
    max_observations: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    world = sample_world(cfg, scenario, batch_size, generator, device, dtype)
    sensor_xy = torch.stack(
        [
            rand_uniform(generator, (batch_size, max_observations), low=0.0, high=cfg.court_lx, device=device, dtype=dtype),
            rand_uniform(generator, (batch_size, max_observations), low=0.0, high=cfg.court_ly, device=device, dtype=dtype),
        ],
        dim=-1,
    )
    measurement = measure_observations(
        cfg=cfg,
        gas_cfg=gas_cfg,
        scenario=scenario,
        sensor_xy=sensor_xy,
        world=world,
        generator=generator,
    )
    return world, sensor_xy, measurement


def empty_accumulator() -> dict[str, float]:
    return {
        "count": 0.0,
        "pos_sq": 0.0,
        "pos_abs": 0.0,
        "q_sq": 0.0,
        "q_abs": 0.0,
        "entropy": 0.0,
        "loc_sigma": 0.0,
        "success": 0.0,
        "terminated": 0.0,
        "terminated_success": 0.0,
        "false_terminated": 0.0,
    }


def update_accumulator(
    acc: dict[str, float],
    *,
    estimate: torch.Tensor,
    probs: torch.Tensor,
    entropy: torch.Tensor,
    world: dict[str, torch.Tensor],
    cfg: ImageObservationConfig,
    success_radius: float,
    entropy_threshold: float,
) -> None:
    pos_err = torch.linalg.norm(estimate[:, :2] - world["source_xy"], dim=1)
    q_err = (estimate[:, 2] - world["source_q"]).abs()
    success = pos_err <= success_radius
    terminated = entropy <= entropy_threshold
    sigma = posterior_spatial_sigma(probs, cfg)
    acc["count"] += float(pos_err.numel())
    acc["pos_sq"] += float(pos_err.square().sum().cpu())
    acc["pos_abs"] += float(pos_err.sum().cpu())
    acc["q_sq"] += float(q_err.square().sum().cpu())
    acc["q_abs"] += float(q_err.sum().cpu())
    acc["entropy"] += float(entropy.sum().cpu())
    acc["loc_sigma"] += float(sigma.sum().cpu())
    acc["success"] += float(success.to(torch.float32).sum().cpu())
    acc["terminated"] += float(terminated.to(torch.float32).sum().cpu())
    acc["terminated_success"] += float((terminated & success).to(torch.float32).sum().cpu())
    acc["false_terminated"] += float((terminated & ~success).to(torch.float32).sum().cpu())


def finalize_accumulator(acc: dict[str, float]) -> dict[str, float]:
    count = max(acc["count"], 1.0)
    terminated = max(acc["terminated"], 1.0)
    return {
        "pos_rmse": math.sqrt(acc["pos_sq"] / count),
        "pos_mae": acc["pos_abs"] / count,
        "q_rmse": math.sqrt(acc["q_sq"] / count),
        "q_mae": acc["q_abs"] / count,
        "norm_entropy": acc["entropy"] / count,
        "loc_sigma_m": acc["loc_sigma"] / count,
        "success_rate": acc["success"] / count,
        "terminated_rate": acc["terminated"] / count,
        "terminated_success_rate": acc["terminated_success"] / terminated,
        "false_terminate_rate": acc["false_terminated"] / count,
    }


@torch.no_grad()
def evaluate(
    *,
    resnet_model,
    set_model,
    resnet_cfg: ImageObservationConfig,
    set_cfg: ImageObservationConfig,
    gas_cfg: GasModelConfig,
    scenario: Scenario,
    obs_counts: list[int],
    batches: int,
    batch_size: int,
    success_radius: float,
    entropy_threshold: float,
    mode: str,
    generator: torch.Generator,
    device: torch.device,
) -> list[dict[str, float | int | str]]:
    max_obs = max(obs_counts)
    dtype = torch.float32
    acc: dict[tuple[str, int], dict[str, float]] = {
        ("resnet", count): empty_accumulator() for count in obs_counts
    }
    acc.update({("set_transformer", count): empty_accumulator() for count in obs_counts})

    for _ in range(batches):
        world, sensor_xy, measurement = sample_observation_case(
            cfg=resnet_cfg,
            gas_cfg=gas_cfg,
            scenario=scenario,
            batch_size=batch_size,
            max_observations=max_obs,
            generator=generator,
            device=device,
            dtype=dtype,
        )
        for obs_count in obs_counts:
            xy = sensor_xy[:, :obs_count]
            meas = measurement[:, :obs_count]
            estimate, probs, entropy = predict_image_model(resnet_model, resnet_cfg, xy, meas, mode=mode)
            update_accumulator(
                acc[("resnet", obs_count)],
                estimate=estimate,
                probs=probs,
                entropy=entropy,
                world=world,
                cfg=resnet_cfg,
                success_radius=success_radius,
                entropy_threshold=entropy_threshold,
            )

            estimate, probs, entropy = predict_set_model(set_model, set_cfg, xy, meas, mode=mode)
            update_accumulator(
                acc[("set_transformer", obs_count)],
                estimate=estimate,
                probs=probs,
                entropy=entropy,
                world=world,
                cfg=set_cfg,
                success_radius=success_radius,
                entropy_threshold=entropy_threshold,
            )

    rows: list[dict[str, float | int | str]] = []
    for model_name in ["resnet", "set_transformer"]:
        for obs_count in obs_counts:
            row: dict[str, float | int | str] = {
                "scenario": scenario.name,
                "description": scenario.description,
                "model": model_name,
                "obs_count": obs_count,
                "samples": batches * batch_size,
                "entropy_threshold": entropy_threshold,
                "success_radius": success_radius,
            }
            row.update(finalize_accumulator(acc[(model_name, obs_count)]))
            rows.append(row)
    return rows


def plot_by_observation(path: Path, rows: list[dict[str, float | int | str]], scenarios: list[str]) -> None:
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
    fig, axes = plt.subplots(len(scenarios), len(metrics), figsize=(4.6 * len(metrics), 2.7 * len(scenarios)), squeeze=False, constrained_layout=True)
    colors = {"resnet": "tab:blue", "set_transformer": "tab:orange"}
    for row_idx, scenario in enumerate(scenarios):
        scenario_rows = [row for row in rows if row["scenario"] == scenario]
        for col_idx, (metric, title) in enumerate(metrics):
            ax = axes[row_idx][col_idx]
            for model_name in ["resnet", "set_transformer"]:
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
                    color=colors[model_name],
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


def plot_scenario_summary(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"summary plot skipped: {exc}")
        return

    scenarios = list(dict.fromkeys(str(row["scenario"]) for row in rows))
    max_obs = max(int(row["obs_count"]) for row in rows)
    final_rows = [row for row in rows if int(row["obs_count"]) == max_obs]
    models = ["resnet", "set_transformer"]
    metrics = [
        ("pos_rmse", "Final Localization RMSE (m)"),
        ("success_rate", "Final Success Rate"),
        ("terminated_rate", "Entropy Termination Rate"),
        ("false_terminate_rate", "False Termination Rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), constrained_layout=True)
    width = 0.36
    xs = torch.arange(len(scenarios)).tolist()
    for ax, (metric, title) in zip(axes.flat, metrics):
        for model_idx, model_name in enumerate(models):
            values = []
            for scenario in scenarios:
                match = [row for row in final_rows if row["scenario"] == scenario and row["model"] == model_name]
                values.append(float(match[0][metric]) if match else 0.0)
            offset = (model_idx - 0.5) * width
            ax.bar([x + offset for x in xs], values, width=width, label=model_name)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(scenarios, rotation=35, ha="right")
        if "Rate" in title:
            ax.set_ylim(0, 1.0)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def gif_counts(max_observations: int, every: int) -> list[int]:
    counts = [1]
    counts.extend(range(max(1, every), max_observations + 1, max(1, every)))
    if max_observations not in counts:
        counts.append(max_observations)
    return sorted(set(counts))


@torch.no_grad()
def make_gif_data(
    *,
    resnet_model,
    set_model,
    resnet_cfg: ImageObservationConfig,
    set_cfg: ImageObservationConfig,
    gas_cfg: GasModelConfig,
    scenario: Scenario,
    counts: list[int],
    success_radius: float,
    entropy_threshold: float,
    mode: str,
    generator: torch.Generator,
    device: torch.device,
) -> dict[str, Any]:
    world, sensor_xy, measurement = sample_observation_case(
        cfg=resnet_cfg,
        gas_cfg=gas_cfg,
        scenario=scenario,
        batch_size=1,
        max_observations=max(counts),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    model_data: dict[str, list[dict[str, Any]]] = {"resnet": [], "set_transformer": []}
    for obs_count in counts:
        xy = sensor_xy[:, :obs_count]
        meas = measurement[:, :obs_count]
        for model_name, cfg, predictor in [
            ("resnet", resnet_cfg, lambda: predict_image_model(resnet_model, resnet_cfg, xy, meas, mode=mode)),
            ("set_transformer", set_cfg, lambda: predict_set_model(set_model, set_cfg, xy, meas, mode=mode)),
        ]:
            estimate, probs, entropy = predictor()
            pos_err = torch.linalg.norm(estimate[0, :2] - world["source_xy"][0]).item()
            q_err = abs(float(estimate[0, 2].cpu()) - float(world["source_q"][0].cpu()))
            model_data[model_name].append(
                {
                    "obs_count": obs_count,
                    "estimate": estimate[0].detach().cpu(),
                    "probs": probs[0].detach().cpu(),
                    "entropy": float(entropy[0].cpu()),
                    "pos_err": pos_err,
                    "q_err": q_err,
                    "success": pos_err <= success_radius,
                    "terminated": float(entropy[0].cpu()) <= entropy_threshold,
                    "cfg": cfg,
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


def first_termination(frames: list[dict[str, Any]]) -> int | None:
    for frame in frames:
        if frame["terminated"]:
            return int(frame["obs_count"])
    return None


def write_comparison_gif(
    path: Path,
    data: dict[str, Any],
    *,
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

    frames_resnet = data["models"]["resnet"]
    frames_set = data["models"]["set_transformer"]
    frame_count = min(len(frames_resnet), len(frames_set))
    max_err = max(
        max(frame["pos_err"] for frame in frames_resnet),
        max(frame["pos_err"] for frame in frames_set),
        success_radius * 1.5,
    )
    term_resnet = first_termination(frames_resnet)
    term_set = first_termination(frames_set)
    sensor_xy = data["sensor_xy"]
    measurement = data["measurement"]
    source_xy = data["world"]["source_xy"]
    source_q = float(data["world"]["source_q"])
    scenario = data["scenario"]
    cfg = frames_resnet[0]["cfg"]
    extent = [0, cfg.court_lx, 0, cfg.court_ly]
    colors = {"resnet": "tab:blue", "set_transformer": "tab:orange"}

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), constrained_layout=True)
    writer = PillowWriter(fps=fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(path), dpi=dpi):
        for idx in range(frame_count):
            for ax in axes.flat:
                ax.clear()
            current = {"resnet": frames_resnet[idx], "set_transformer": frames_set[idx]}
            obs_count = int(current["resnet"]["obs_count"])
            obs_xy = sensor_xy[:obs_count]
            obs_measure = measurement[:obs_count]
            for col, model_name in enumerate(["resnet", "set_transformer"]):
                frame = current[model_name]
                ax = axes[0, col]
                im = ax.imshow(frame["probs"], origin="lower", extent=extent, cmap="viridis")
                ax.scatter(obs_xy[:, 0], obs_xy[:, 1], c=torch.log1p(obs_measure), cmap="magma", s=14, edgecolors="none")
                ax.scatter([source_xy[0]], [source_xy[1]], c="red", marker="x", s=90, label="true")
                estimate = frame["estimate"]
                ax.scatter([estimate[0]], [estimate[1]], c="white", marker="+", s=110, label="pred")
                status = "S" if frame["success"] else "F"
                term = f" term@{first_termination(data['models'][model_name])}" if first_termination(data["models"][model_name]) else ""
                ax.set_title(
                    f"{model_name} | obs {obs_count} | err {frame['pos_err']:.2f}m | H {frame['entropy']:.2f} | {status}{term}",
                    fontsize=9,
                )
                ax.set_xlim(0, cfg.court_lx)
                ax.set_ylim(0, cfg.court_ly)
                ax.set_aspect("equal", adjustable="box")
                ax.legend(loc="upper right", fontsize=7)
            ax_err = axes[1, 0]
            ax_ent = axes[1, 1]
            for model_name, frames, term in [
                ("resnet", frames_resnet, term_resnet),
                ("set_transformer", frames_set, term_set),
            ]:
                upto = frames[: idx + 1]
                color = colors[model_name]
                ax_err.plot([f["obs_count"] for f in upto], [f["pos_err"] for f in upto], color=color, label=model_name)
                ax_ent.plot([f["obs_count"] for f in upto], [f["entropy"] for f in upto], color=color, label=model_name)
                if term is not None:
                    ax_err.axvline(term, color=color, linestyle=":", linewidth=1.0)
                    ax_ent.axvline(term, color=color, linestyle=":", linewidth=1.0)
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
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    resnet_model, resnet_cfg, _ = load_image_model(args.resnet_checkpoint, device)
    resnet_gas_cfg = load_resnet_gas_config(args.resnet_checkpoint, resnet_cfg, device)
    set_model, set_cfg, _, _, _ = load_set_model(args.set_checkpoint, device)
    obs_counts = parse_obs_counts(args.obs_counts)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(
        "comparing ResNet vs Set Transformer: "
        f"resnet={args.resnet_checkpoint}, set={args.set_checkpoint}, "
        f"scenarios={args.scenarios}, obs_counts={obs_counts}, device={device}",
        flush=True,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    rows: list[dict[str, float | int | str]] = []
    for scenario_name in args.scenarios:
        scenario = SCENARIOS[scenario_name]
        scenario_rows = evaluate(
            resnet_model=resnet_model,
            set_model=set_model,
            resnet_cfg=resnet_cfg,
            set_cfg=set_cfg,
            gas_cfg=resnet_gas_cfg,
            scenario=scenario,
            obs_counts=obs_counts,
            batches=args.batches,
            batch_size=args.batch_size,
            success_radius=args.success_radius,
            entropy_threshold=args.entropy_threshold,
            mode=args.neural_estimator,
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
        print(f"{scenario.name:>10s} | {summary}", flush=True)

    metrics_path = args.out_dir / "resnet_set_metrics.csv"
    write_rows(metrics_path, rows)
    if args.plot:
        plot_by_observation(args.out_dir / "resnet_set_by_observations.png", rows, args.scenarios)
        plot_scenario_summary(args.out_dir / "resnet_set_scenario_summary.png", rows)

    if args.gif:
        counts = gif_counts(args.gif_max_observations, args.gif_every)
        gif_dir = args.out_dir / "gifs"
        for scenario_name in args.gif_scenarios:
            scenario = SCENARIOS[scenario_name]
            for sample_idx in range(args.gif_samples):
                data = make_gif_data(
                    resnet_model=resnet_model,
                    set_model=set_model,
                    resnet_cfg=resnet_cfg,
                    set_cfg=set_cfg,
                    gas_cfg=resnet_gas_cfg,
                    scenario=scenario,
                    counts=counts,
                    success_radius=args.success_radius,
                    entropy_threshold=args.entropy_threshold,
                    mode=args.neural_estimator,
                    generator=generator,
                    device=device,
                )
                write_comparison_gif(
                    gif_dir / f"{scenario.name}_sample{sample_idx:02d}.gif",
                    data,
                    success_radius=args.success_radius,
                    entropy_threshold=args.entropy_threshold,
                    fps=args.gif_fps,
                    dpi=args.gif_dpi,
                )

    print(f"metrics: {metrics_path}")
    if args.plot:
        print(f"plot: {args.out_dir / 'resnet_set_by_observations.png'}")
        print(f"plot: {args.out_dir / 'resnet_set_scenario_summary.png'}")
    if args.gif:
        print(f"gifs: {args.out_dir / 'gifs'}")


if __name__ == "__main__":
    main()
