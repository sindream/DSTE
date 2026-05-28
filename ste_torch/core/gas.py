from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class GasModelConfig:
    court_lx: float = 60.0
    court_ly: float = 60.0
    source_margin_frac: float = 0.2
    conc_eps: float = 0.2
    env_sig: float = 0.4
    sensor_sig_m: float = 0.2
    measure_env_sig: float = 0.4
    measure_sensor_sig_m: float = 0.2
    min_sigma: float = 1e-6


def _as_tensor(value, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


def gas_concentration(
    query_xy: torch.Tensor,
    source_xy: torch.Tensor,
    source_q: torch.Tensor,
    gas_d: torch.Tensor | float,
    gas_t: torch.Tensor | float,
    wind_phi: torch.Tensor | float,
    wind_speed: torch.Tensor | float,
    *,
    conc_eps: float = 0.2,
    clip: bool = True,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Compute the 2D advection-diffusion plume concentration.

    Shapes are broadcast normally by PyTorch. The final dimension of
    `query_xy` and `source_xy` must be `(x, y)`. For particle inference the
    usual shape is `query_xy=[E, T, 1, 2]`, `source_xy=[E, 1, P, 2]`, yielding
    `[E, T, P]`.
    """

    device = query_xy.device
    dtype = query_xy.dtype
    gas_d = _as_tensor(gas_d, device=device, dtype=dtype)
    gas_t = _as_tensor(gas_t, device=device, dtype=dtype)
    wind_phi = _as_tensor(wind_phi, device=device, dtype=dtype)
    wind_speed = _as_tensor(wind_speed, device=device, dtype=dtype)
    source_q = _as_tensor(source_q, device=device, dtype=dtype)

    dx = query_xy[..., 0] - source_xy[..., 0]
    dy = query_xy[..., 1] - source_xy[..., 1]
    dist = torch.sqrt(dx.square() + dy.square()).clamp_min(eps)
    y_n = -dx * torch.sin(wind_phi) + dy * torch.cos(wind_phi)
    lambda_plume = torch.sqrt(
        gas_d * gas_t / (1.0 + wind_speed.square() * gas_t / (4.0 * gas_d))
    ).clamp_min(eps)
    conc = source_q / (4.0 * math.pi * gas_d * dist)
    conc = conc * torch.exp(-y_n * wind_speed / (2.0 * gas_d) - dist / lambda_plume)
    if conc_eps:
        conc = conc - conc_eps
    if clip:
        conc = conc.clamp_min(0.0)
    return conc


def measurement_sigma(
    pred_conc: torch.Tensor,
    measure: torch.Tensor,
    *,
    env_sig: float,
    sensor_sig_m: float,
    min_sigma: float = 1e-6,
) -> torch.Tensor:
    mean_conc = 0.5 * (pred_conc + measure)
    return torch.sqrt((mean_conc * sensor_sig_m).square() + env_sig**2).clamp_min(min_sigma)


def measurement_log_prob(
    measure: torch.Tensor,
    pred_conc: torch.Tensor,
    *,
    env_sig: float,
    sensor_sig_m: float,
    min_sigma: float = 1e-6,
    sigma_power: float = 1.0,
) -> torch.Tensor:
    """Gaussian log likelihood used by both PF and SVGD."""

    sigma = measurement_sigma(
        pred_conc,
        measure,
        env_sig=env_sig,
        sensor_sig_m=sensor_sig_m,
        min_sigma=min_sigma,
    )
    z = (measure - pred_conc) / sigma
    return -0.5 * z.square() - sigma_power * torch.log(sigma) - 0.5 * math.log(2.0 * math.pi)
