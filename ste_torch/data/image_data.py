from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch

from ..core.gas import GasModelConfig, gas_concentration


@dataclass(frozen=True)
class ImageObservationConfig:
    """Synthetic rasterized observation settings for source-image learning."""

    grid_size: int = 64
    court_lx: float = 60.0
    court_ly: float = 60.0
    source_margin_frac: float = 0.2
    source_q_min: float = 1000.0
    source_q_max: float = 3000.0
    gas_d_min: float = 5.0
    gas_d_max: float = 15.0
    gas_t_min: float = 500.0
    gas_t_max: float = 1500.0
    wind_phi: float = math.radians(310.0)
    wind_speed: float = 2.0
    wind_phi_min: float = 0.0
    wind_phi_max: float = 2.0 * math.pi
    wind_speed_min: float = 0.5
    wind_speed_max: float = 4.0
    noise_scale_min: float = 0.5
    noise_scale_max: float = 3.0
    gas_missing_value: float = -1.0
    log_eps: float = 1.0

    @property
    def channels(self) -> int:
        return 3


@dataclass
class ImageObservationBatch:
    image: torch.Tensor
    sensor_xy: torch.Tensor
    measurement: torch.Tensor
    conc_log_field: torch.Tensor
    loc_index: torch.Tensor
    source_xy: torch.Tensor
    source_q: torch.Tensor
    log_source_q: torch.Tensor
    obs_count: torch.Tensor
    gas_d: torch.Tensor
    gas_t: torch.Tensor
    wind_phi: torch.Tensor
    wind_speed: torch.Tensor
    noise_scale: torch.Tensor


def parse_obs_counts(text: str | Sequence[int]) -> list[int]:
    if isinstance(text, str):
        counts: list[int] = []
        for part in (piece.strip() for piece in text.split(",")):
            if not part:
                continue
            if ":" not in part:
                counts.append(int(part))
                continue
            pieces = [int(value.strip()) for value in part.split(":") if value.strip()]
            if len(pieces) not in {2, 3}:
                raise ValueError(f"invalid observation count range: {part!r}")
            start, end = pieces[:2]
            step = pieces[2] if len(pieces) == 3 else (1 if end >= start else -1)
            if step == 0:
                raise ValueError("observation count range step must be non-zero")
            if (end - start) * step < 0:
                raise ValueError(f"range step moves away from end: {part!r}")
            stop = end + (1 if step > 0 else -1)
            counts.extend(range(start, stop, step))
    else:
        counts = [int(v) for v in text]
    if not counts:
        raise ValueError("at least one observation count is required")
    if min(counts) < 0:
        raise ValueError("observation counts must be non-negative")
    return sorted(set(counts))


def rasterize_observation_image(
    cfg: ImageObservationConfig,
    sensor_xy: torch.Tensor,
    measurement: torch.Tensor,
) -> torch.Tensor:
    """Rasterize accumulated gas measurements into the model's image input.

    `sensor_xy` is `[B, T, 2]` and `measurement` is `[B, T]`. Repeated
    observations in the same cell are averaged in log space.
    """

    if sensor_xy.ndim != 3 or sensor_xy.shape[-1] != 2:
        raise ValueError("sensor_xy must have shape [batch, observations, 2]")
    if measurement.shape != sensor_xy.shape[:2]:
        raise ValueError("measurement must have shape [batch, observations]")

    batch_size, obs_count = measurement.shape
    device = sensor_xy.device
    dtype = sensor_xy.dtype
    gas_log = torch.full(
        (batch_size, cfg.grid_size, cfg.grid_size),
        cfg.gas_missing_value,
        device=device,
        dtype=dtype,
    )
    obs_mask = torch.zeros_like(gas_log)
    valid_mask = torch.ones_like(gas_log)

    if obs_count > 0:
        log_measurement = torch.log(measurement.to(dtype=dtype).clamp_min(0.0) + cfg.log_eps)
        ix = torch.clamp((sensor_xy[..., 0] / cfg.court_lx * cfg.grid_size).long(), 0, cfg.grid_size - 1)
        iy = torch.clamp((sensor_xy[..., 1] / cfg.court_ly * cfg.grid_size).long(), 0, cfg.grid_size - 1)
        batch_idx = torch.arange(batch_size, device=device)[:, None].expand(batch_size, obs_count)
        flat_idx = batch_idx * cfg.grid_size * cfg.grid_size + iy * cfg.grid_size + ix

        flat_sums = torch.zeros(batch_size * cfg.grid_size * cfg.grid_size, device=device, dtype=dtype)
        flat_counts = torch.zeros_like(flat_sums)
        flat_sums.scatter_add_(0, flat_idx.reshape(-1), log_measurement.reshape(-1))
        flat_counts.scatter_add_(0, flat_idx.reshape(-1), torch.ones_like(log_measurement).reshape(-1))

        sums = flat_sums.view(batch_size, cfg.grid_size, cfg.grid_size)
        counts = flat_counts.view(batch_size, cfg.grid_size, cfg.grid_size)
        observed = counts > 0
        gas_log = torch.where(observed, sums / counts.clamp_min(1.0), gas_log)
        obs_mask = observed.to(dtype)

    return torch.stack([gas_log, obs_mask, valid_mask], dim=1)


class SyntheticGasImageBatcher:
    """Generate sparse observation images directly on a torch device.

    The rasterization follows the paper's input convention for gas
    observations: negative measurements are clipped, measurements are
    log-transformed with log(raw + 1), and unobserved cells are filled with -1.
    Wind is deliberately omitted here because this project uses a fixed wind.
    """

    def __init__(
        self,
        *,
        image_config: ImageObservationConfig | None = None,
        gas_config: GasModelConfig | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        random_wind: bool = False,
        random_noise: bool = False,
    ) -> None:
        self.image_config = image_config or ImageObservationConfig()
        self.gas_config = gas_config or GasModelConfig()
        self.device = torch.device(device)
        self.dtype = dtype
        self.random_wind = bool(random_wind)
        self.random_noise = bool(random_noise)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        xs = (torch.arange(self.image_config.grid_size, device=self.device, dtype=self.dtype) + 0.5)
        ys = (torch.arange(self.image_config.grid_size, device=self.device, dtype=self.dtype) + 0.5)
        xs = xs * (self.image_config.court_lx / self.image_config.grid_size)
        ys = ys * (self.image_config.court_ly / self.image_config.grid_size)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.grid_xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)

    def rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, device=self.device, dtype=self.dtype, generator=self.generator)

    def randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=self.device, dtype=self.dtype, generator=self.generator)

    def sample_world(self, batch_size: int) -> dict[str, torch.Tensor]:
        cfg = self.image_config
        margin = cfg.source_margin_frac
        source_xy = torch.stack(
            [
                (margin + (1.0 - 2.0 * margin) * self.rand(batch_size)) * cfg.court_lx,
                (margin + (1.0 - 2.0 * margin) * self.rand(batch_size)) * cfg.court_ly,
            ],
            dim=-1,
        )
        source_q = cfg.source_q_min + (cfg.source_q_max - cfg.source_q_min) * self.rand(batch_size)
        gas_d = cfg.gas_d_min + (cfg.gas_d_max - cfg.gas_d_min) * self.rand(batch_size)
        gas_t = cfg.gas_t_min + (cfg.gas_t_max - cfg.gas_t_min) * self.rand(batch_size)
        if self.random_wind:
            wind_phi = cfg.wind_phi_min + (cfg.wind_phi_max - cfg.wind_phi_min) * self.rand(batch_size)
            wind_phi = torch.remainder(wind_phi, 2.0 * torch.pi)
            wind_speed = cfg.wind_speed_min + (cfg.wind_speed_max - cfg.wind_speed_min) * self.rand(batch_size)
        else:
            wind_phi = torch.full((batch_size,), float(cfg.wind_phi), device=self.device, dtype=self.dtype)
            wind_speed = torch.full((batch_size,), float(cfg.wind_speed), device=self.device, dtype=self.dtype)
        if self.random_noise:
            noise_scale = cfg.noise_scale_min + (cfg.noise_scale_max - cfg.noise_scale_min) * self.rand(batch_size)
        else:
            noise_scale = torch.ones(batch_size, device=self.device, dtype=self.dtype)
        return {
            "source_xy": source_xy,
            "source_q": source_q,
            "gas_d": gas_d,
            "gas_t": gas_t,
            "wind_phi": wind_phi,
            "wind_speed": wind_speed,
            "noise_scale": noise_scale,
        }

    def _measure(self, sensor_xy: torch.Tensor, world: dict[str, torch.Tensor]) -> torch.Tensor:
        cfg = self.image_config
        gas_cfg = self.gas_config
        conc = gas_concentration(
            sensor_xy,
            world["source_xy"][:, None, :],
            world["source_q"][:, None],
            world["gas_d"][:, None],
            world["gas_t"][:, None],
            world["wind_phi"][:, None],
            world["wind_speed"][:, None],
            conc_eps=gas_cfg.conc_eps,
            clip=True,
        )
        env_sig = gas_cfg.measure_env_sig * world["noise_scale"][:, None]
        sensor_sig_m = gas_cfg.measure_sensor_sig_m * world["noise_scale"][:, None]
        noisy = conc + env_sig * self.randn(*conc.shape)
        noisy = noisy.clamp_min(0.0)
        sensor_sigma = (noisy * sensor_sig_m).clamp_min(1e-6)
        noisy = noisy + sensor_sigma * self.randn(*conc.shape)
        return noisy.clamp_min(0.0)

    def make_batch(self, batch_size: int, obs_count: int | torch.Tensor) -> ImageObservationBatch:
        cfg = self.image_config
        batch_size = int(batch_size)
        obs_count_int = int(obs_count.item() if isinstance(obs_count, torch.Tensor) else obs_count)
        if obs_count_int < 0:
            raise ValueError("obs_count must be non-negative")

        world = self.sample_world(batch_size)
        sensor_xy = torch.empty(batch_size, obs_count_int, 2, device=self.device, dtype=self.dtype)
        measurement = torch.empty(batch_size, obs_count_int, device=self.device, dtype=self.dtype)
        if obs_count_int > 0:
            sensor_xy = torch.stack(
                [
                    self.rand(batch_size, obs_count_int) * cfg.court_lx,
                    self.rand(batch_size, obs_count_int) * cfg.court_ly,
                ],
                dim=-1,
            )
            measurement = self._measure(sensor_xy, world)
        image = rasterize_observation_image(cfg, sensor_xy, measurement)

        ix_src = torch.clamp(
            (world["source_xy"][:, 0] / cfg.court_lx * cfg.grid_size).long(),
            0,
            cfg.grid_size - 1,
        )
        iy_src = torch.clamp(
            (world["source_xy"][:, 1] / cfg.court_ly * cfg.grid_size).long(),
            0,
            cfg.grid_size - 1,
        )
        loc_index = iy_src * cfg.grid_size + ix_src
        conc_field = gas_concentration(
            self.grid_xy[None, :, :].expand(batch_size, -1, -1),
            world["source_xy"][:, None, :],
            world["source_q"][:, None],
            world["gas_d"][:, None],
            world["gas_t"][:, None],
            world["wind_phi"][:, None],
            world["wind_speed"][:, None],
            conc_eps=self.gas_config.conc_eps,
            clip=True,
        ).view(batch_size, cfg.grid_size, cfg.grid_size)
        obs_count_tensor = torch.full((batch_size,), obs_count_int, device=self.device, dtype=torch.long)
        return ImageObservationBatch(
            image=image,
            sensor_xy=sensor_xy,
            measurement=measurement,
            conc_log_field=torch.log(conc_field + cfg.log_eps),
            loc_index=loc_index,
            source_xy=world["source_xy"],
            source_q=world["source_q"],
            log_source_q=torch.log(world["source_q"] + cfg.log_eps),
            obs_count=obs_count_tensor,
            gas_d=world["gas_d"],
            gas_t=world["gas_t"],
            wind_phi=world["wind_phi"],
            wind_speed=world["wind_speed"],
            noise_scale=world["noise_scale"],
        )
