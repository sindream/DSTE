from __future__ import annotations

from dataclasses import dataclass

import torch

from .gas import GasModelConfig, gas_concentration


@dataclass
class ObservationBatch:
    xy: torch.Tensor
    measurement: torch.Tensor
    wind_phi: torch.Tensor
    wind_speed: torch.Tensor


class ParallelGasSourceEnv:
    """Torch vectorized STE observation environment.

    Each parallel environment owns a hidden source `(x, y, q)` plus known
    nuisance parameters `(gas_d, gas_t, wind)`. Calling `step()` samples random
    sensing coordinates and returns noisy concentration observations.
    """

    def __init__(
        self,
        num_envs: int,
        *,
        config: GasModelConfig | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
    ) -> None:
        self.num_envs = int(num_envs)
        self.config = config or GasModelConfig()
        self.device = torch.device(device)
        self.dtype = dtype
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)
        self.t = 0
        self.reset()

    def make_sensor_grid(
        self,
        grid_size: int = 4,
        *,
        margin: float | None = None,
        layout: str = "centers",
    ) -> torch.Tensor:
        """Return a fixed `[num_envs, grid_size**2, 2]` sensor grid."""

        cfg = self.config
        if grid_size < 1:
            raise ValueError("grid_size must be positive")
        if layout == "centers":
            margin = 0.5 * cfg.court_lx / grid_size if margin is None else margin
        elif layout == "edges":
            margin = 0.0 if margin is None else margin
        else:
            raise ValueError(f"unknown grid layout: {layout}")
        xs = torch.linspace(
            margin,
            cfg.court_lx - margin,
            grid_size,
            device=self.device,
            dtype=self.dtype,
        )
        ys = torch.linspace(
            margin,
            cfg.court_ly - margin,
            grid_size,
            device=self.device,
            dtype=self.dtype,
        )
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        return grid[None, :, :].expand(self.num_envs, -1, -1).contiguous()

    def rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, device=self.device, dtype=self.dtype, generator=self.generator)

    def randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=self.device, dtype=self.dtype, generator=self.generator)

    def reset(self) -> dict[str, torch.Tensor]:
        cfg = self.config
        self.t = 0
        self.agent_xy = torch.stack(
            [self.rand(self.num_envs) * cfg.court_lx, self.rand(self.num_envs) * cfg.court_ly],
            dim=-1,
        )
        self.source_xy = torch.stack(
            [
                (cfg.source_margin_frac + (1.0 - 2.0 * cfg.source_margin_frac) * self.rand(self.num_envs))
                * cfg.court_lx,
                (cfg.source_margin_frac + (1.0 - 2.0 * cfg.source_margin_frac) * self.rand(self.num_envs))
                * cfg.court_ly,
            ],
            dim=-1,
        )
        self.gas_d = 5.0 + 10.0 * self.rand(self.num_envs)
        self.gas_t = 500.0 + 1000.0 * self.rand(self.num_envs)
        self.source_q = 1000.0 + 2000.0 * self.rand(self.num_envs)
        self.wind_mean_phi = 2.0 * torch.pi * self.rand(self.num_envs)
        self.wind_mean_speed = 4.0 * self.rand(self.num_envs)
        return self.true_state()

    def true_state(self) -> dict[str, torch.Tensor]:
        return {
            "source_xy": self.source_xy,
            "source_q": self.source_q,
            "gas_d": self.gas_d,
            "gas_t": self.gas_t,
            "wind_mean_phi": self.wind_mean_phi,
            "wind_mean_speed": self.wind_mean_speed,
        }

    def sample_wind_sensor(self, obs_per_env: int, *, shared: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        wind_degree_fluc = torch.deg2rad(torch.as_tensor(5.0, device=self.device, dtype=self.dtype))
        wind_speed_fluc = 0.1
        sample_count = 1 if shared else obs_per_env
        phi = self.wind_mean_phi[:, None] + (2.0 * self.rand(self.num_envs, sample_count) - 1.0) * wind_degree_fluc
        phi = torch.remainder(phi, 2.0 * torch.pi)
        speed = self.wind_mean_speed[:, None] + (2.0 * self.rand(self.num_envs, sample_count) - 1.0) * wind_speed_fluc
        speed = speed.clamp_min(0.0)
        if shared:
            phi = phi.expand(-1, obs_per_env).contiguous()
            speed = speed.expand(-1, obs_per_env).contiguous()
        return phi, speed

    def measure_at(self, xy: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        conc = gas_concentration(
            xy,
            self.source_xy[:, None, :],
            self.source_q[:, None],
            self.gas_d[:, None],
            self.gas_t[:, None],
            self.wind_mean_phi[:, None],
            self.wind_mean_speed[:, None],
            conc_eps=cfg.conc_eps,
            clip=True,
        )
        noisy = conc + cfg.measure_env_sig * self.randn(*conc.shape)
        noisy = noisy.clamp_min(0.0)
        sensor_sigma = (noisy * cfg.measure_sensor_sig_m).clamp_min(1e-6)
        noisy = noisy + sensor_sigma * self.randn(*conc.shape)
        return noisy.clamp_min(0.0)

    def step(self, obs_per_env: int = 1) -> ObservationBatch:
        cfg = self.config
        xy = torch.stack(
            [
                self.rand(self.num_envs, obs_per_env) * cfg.court_lx,
                self.rand(self.num_envs, obs_per_env) * cfg.court_ly,
            ],
            dim=-1,
        )
        measurement = self.measure_at(xy)
        wind_phi, wind_speed = self.sample_wind_sensor(obs_per_env)
        self.t += 1
        return ObservationBatch(xy=xy, measurement=measurement, wind_phi=wind_phi, wind_speed=wind_speed)

    def observe_grid(
        self,
        grid_size: int = 4,
        *,
        margin: float | None = None,
        layout: str = "centers",
        shared_wind: bool = True,
    ) -> ObservationBatch:
        xy = self.make_sensor_grid(grid_size, margin=margin, layout=layout)
        measurement = self.measure_at(xy)
        wind_phi, wind_speed = self.sample_wind_sensor(xy.shape[1], shared=shared_wind)
        self.t += 1
        return ObservationBatch(xy=xy, measurement=measurement, wind_phi=wind_phi, wind_speed=wind_speed)
