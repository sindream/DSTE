from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from .compare_pf_svgd import resolve_device
from ..core.gas import gas_concentration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a 3D GIF comparing deterministic gas concentration and noisy measurement surfaces."
    )
    parser.add_argument("--grid-size", type=int, default=80)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--dpi", type=int, default=110)
    parser.add_argument("--source-x", type=float, default=30.0)
    parser.add_argument("--source-y", type=float, default=30.0)
    parser.add_argument("--source-q", type=float, default=2000.0)
    parser.add_argument("--gas-d", type=float, default=10.0)
    parser.add_argument("--gas-t", type=float, default=1000.0)
    parser.add_argument("--wind-phi-deg", type=float, default=310.0)
    parser.add_argument("--wind-speed", type=float, default=2.0)
    parser.add_argument("--conc-eps", type=float, default=0.2)
    parser.add_argument("--env-sig", type=float, default=0.4)
    parser.add_argument("--sensor-sig-m", type=float, default=0.2)
    parser.add_argument("--court-lx", type=float, default=60.0)
    parser.add_argument("--court-ly", type=float, default=60.0)
    parser.add_argument("--height-scale", choices=["log", "raw"], default="log")
    parser.add_argument("--z-quantile", type=float, default=0.995)
    parser.add_argument("--surface-stride", type=int, default=1)
    parser.add_argument("--elev", type=float, default=34.0)
    parser.add_argument("--azim", type=float, default=-58.0)
    parser.add_argument("--azim-step", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/gas_noise_surface"))
    parser.add_argument("--file-name", type=str, default="gas_noise_surface.gif")
    return parser.parse_args()


def make_grid(args: argparse.Namespace, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = torch.float32
    x = torch.linspace(0.0, args.court_lx, args.grid_size, device=device, dtype=dtype)
    y = torch.linspace(0.0, args.court_ly, args.grid_size, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    query_xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    return xx, yy, query_xy


def noisy_measurement(
    true_conc: torch.Tensor,
    *,
    env_sig: float,
    sensor_sig_m: float,
    generator: torch.Generator,
) -> torch.Tensor:
    noisy = true_conc + env_sig * torch.randn(
        true_conc.shape,
        device=true_conc.device,
        dtype=true_conc.dtype,
        generator=generator,
    )
    noisy = noisy.clamp_min(0.0)
    sensor_sigma = (noisy * sensor_sig_m).clamp_min(1e-6)
    noisy = noisy + sensor_sigma * torch.randn(
        true_conc.shape,
        device=true_conc.device,
        dtype=true_conc.dtype,
        generator=generator,
    )
    return noisy.clamp_min(0.0)


def height_transform(conc: torch.Tensor, scale: str) -> torch.Tensor:
    if scale == "raw":
        return conc
    return torch.log1p(conc)


def clipped_zmax(values: torch.Tensor, quantile: float) -> float:
    quantile = min(max(float(quantile), 0.0), 1.0)
    if quantile >= 1.0:
        zmax = values.max()
    else:
        zmax = torch.quantile(values.flatten(), quantile)
    return max(float(zmax.detach().cpu()), 1e-6)


def configure_axis(
    ax,
    *,
    title: str,
    args: argparse.Namespace,
    z_label: str,
    z_max: float,
    azim: float,
) -> None:
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x (m)", labelpad=6)
    ax.set_ylabel("y (m)", labelpad=6)
    ax.set_zlabel(z_label, labelpad=8)
    ax.set_xlim(0.0, args.court_lx)
    ax.set_ylim(0.0, args.court_ly)
    ax.set_zlim(0.0, z_max)
    ax.view_init(elev=args.elev, azim=azim)
    ax.grid(True, alpha=0.25)


def write_gif(
    path: Path,
    *,
    args: argparse.Namespace,
    x_cpu,
    y_cpu,
    true_z_cpu,
    noisy_z_cpu,
    source_z: float,
    z_max: float,
) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import PillowWriter
    except Exception as exc:
        raise RuntimeError(f"matplotlib/Pillow are required to write the GIF: {exc}") from exc

    z_label = "concentration" if args.height_scale == "raw" else "log(1 + concentration)"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13.0, 5.6), constrained_layout=True)
    writer = PillowWriter(fps=args.fps)
    stride = max(1, int(args.surface_stride))

    with writer.saving(fig, str(path), dpi=args.dpi):
        for frame_idx in range(args.frames):
            fig.clear()
            ax_left = fig.add_subplot(1, 2, 1, projection="3d")
            ax_right = fig.add_subplot(1, 2, 2, projection="3d")
            azim = args.azim + args.azim_step * frame_idx
            true_surface = true_z_cpu
            noisy_surface = noisy_z_cpu[frame_idx]

            ax_left.plot_surface(
                x_cpu,
                y_cpu,
                true_surface,
                cmap="viridis",
                vmin=0.0,
                vmax=z_max,
                linewidth=0,
                antialiased=True,
                rstride=stride,
                cstride=stride,
            )
            ax_right.plot_surface(
                x_cpu,
                y_cpu,
                noisy_surface,
                cmap="magma",
                vmin=0.0,
                vmax=z_max,
                linewidth=0,
                antialiased=True,
                rstride=stride,
                cstride=stride,
            )

            for ax in [ax_left, ax_right]:
                ax.scatter(
                    [args.source_x],
                    [args.source_y],
                    [min(source_z, z_max)],
                    c="red",
                    marker="x",
                    s=70,
                    depthshade=False,
                )

            configure_axis(
                ax_left,
                title="Noise-free gas model",
                args=args,
                z_label=z_label,
                z_max=z_max,
                azim=azim,
            )
            configure_axis(
                ax_right,
                title=f"Noisy measurement realization {frame_idx + 1}/{args.frames}",
                args=args,
                z_label=z_label,
                z_max=z_max,
                azim=azim,
            )
            fig.suptitle(
                (
                    "Same source and gas parameters, but the observed surface changes every measurement "
                    f"(env sigma={args.env_sig:g}, sensor sigma multiplier={args.sensor_sig_m:g})"
                ),
                fontsize=12,
            )
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    xx, yy, query_xy = make_grid(args, device)
    source_xy = torch.tensor([args.source_x, args.source_y], device=device, dtype=torch.float32)
    source_q = torch.tensor(args.source_q, device=device, dtype=torch.float32)
    true_conc = gas_concentration(
        query_xy,
        source_xy,
        source_q,
        args.gas_d,
        args.gas_t,
        math.radians(args.wind_phi_deg),
        args.wind_speed,
        conc_eps=args.conc_eps,
        clip=True,
    ).view(args.grid_size, args.grid_size)
    noisy_frames = torch.stack(
        [
            noisy_measurement(
                true_conc,
                env_sig=args.env_sig,
                sensor_sig_m=args.sensor_sig_m,
                generator=generator,
            )
            for _ in range(args.frames)
        ],
        dim=0,
    )

    true_z = height_transform(true_conc, args.height_scale)
    noisy_z = height_transform(noisy_frames, args.height_scale)
    z_max = clipped_zmax(torch.cat([true_z[None], noisy_z], dim=0), args.z_quantile)
    true_z = true_z.clamp_max(z_max)
    noisy_z = noisy_z.clamp_max(z_max)
    source_ix = int(round((args.source_x / args.court_lx) * (args.grid_size - 1)))
    source_iy = int(round((args.source_y / args.court_ly) * (args.grid_size - 1)))
    source_z = float(true_z[source_iy, source_ix].detach().cpu())

    out_path = args.out_dir / args.file_name
    write_gif(
        out_path,
        args=args,
        x_cpu=xx.detach().cpu().numpy(),
        y_cpu=yy.detach().cpu().numpy(),
        true_z_cpu=true_z.detach().cpu().numpy(),
        noisy_z_cpu=noisy_z.detach().cpu().numpy(),
        source_z=source_z,
        z_max=z_max,
    )
    print(f"wrote: {out_path}")
    print(
        "params: "
        f"source=({args.source_x:g},{args.source_y:g}, q={args.source_q:g}), "
        f"gas_d={args.gas_d:g}, gas_t={args.gas_t:g}, wind={args.wind_phi_deg:g}deg/{args.wind_speed:g}mps, "
        f"height={args.height_scale}, zmax={z_max:.3f}"
    )


if __name__ == "__main__":
    main()
