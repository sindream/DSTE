from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .resnet_source import ResidualBlock, SourcePrediction


def _norm(channels: int) -> nn.Module:
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class GRUSourceEstimator(nn.Module):
    """Sequential sparse-observation encoder with CNN map decoders.

    The model is intended for prefix learning: observations are fed in the
    order they arrive, the GRU hidden state summarizes the accumulated prefix,
    and dense CNN decoders reconstruct the source posterior and concentration
    field.
    """

    def __init__(
        self,
        *,
        grid_size: int = 64,
        court_lx: float = 60.0,
        court_ly: float = 60.0,
        hidden_size: int = 128,
        num_layers: int = 2,
        base_channels: int = 32,
        dropout: float = 0.1,
        log_measure_scale: float = 8.0,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.court_lx = float(court_lx)
        self.court_ly = float(court_ly)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.log_measure_scale = float(log_measure_scale)
        self.bidirectional = bool(bidirectional)
        self.latent_grid_size = max(4, self.grid_size // 8)
        directions = 2 if self.bidirectional else 1
        latent_dim = hidden_size * directions

        self.obs_embed = nn.Sequential(
            nn.Linear(7, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
        )
        self.encoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.encoder_norm = nn.LayerNorm(latent_dim)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        self.map_channels = c3
        self.latent_to_map = nn.Sequential(
            nn.Linear(latent_dim, c3 * self.latent_grid_size * self.latent_grid_size),
            nn.GELU(),
        )
        self.loc_decoder = nn.Sequential(
            nn.Conv2d(c3, c2, kernel_size=3, padding=1, bias=False),
            _norm(c2),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResidualBlock(c2, c2),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1, bias=False),
            _norm(c1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResidualBlock(c1, c1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResidualBlock(c1, c1),
            nn.Conv2d(c1, 1, kernel_size=1),
        )
        self.conc_decoder = nn.Sequential(
            nn.Conv2d(c3, c2, kernel_size=3, padding=1, bias=False),
            _norm(c2),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResidualBlock(c2, c2),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1, bias=False),
            _norm(c1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResidualBlock(c1, c1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResidualBlock(c1, c1),
            nn.Conv2d(c1, 2, kernel_size=1),
        )
        self.strength_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 2),
        )
        self.wind_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 2),
        )

    def observation_features(self, sensor_xy: torch.Tensor, measurement: torch.Tensor) -> torch.Tensor:
        x = (sensor_xy[..., 0] / self.court_lx).clamp(0.0, 1.0)
        y = (sensor_xy[..., 1] / self.court_ly).clamp(0.0, 1.0)
        log_m = torch.log(measurement.clamp_min(0.0) + 1.0) / self.log_measure_scale
        tau = 2.0 * math.pi
        return torch.stack(
            [
                x,
                y,
                log_m,
                torch.sin(tau * x),
                torch.cos(tau * x),
                torch.sin(tau * y),
                torch.cos(tau * y),
            ],
            dim=-1,
        )

    def encode(
        self,
        sensor_xy: torch.Tensor,
        measurement: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, obs_count = sensor_xy.shape[:2]
        directions = 2 if self.bidirectional else 1
        if obs_count == 0:
            return torch.zeros(
                batch_size,
                self.hidden_size * directions,
                device=sensor_xy.device,
                dtype=sensor_xy.dtype,
            )

        features = self.obs_embed(self.observation_features(sensor_xy, measurement))
        if lengths is None:
            _, hidden = self.encoder(features)
            if self.bidirectional:
                token = torch.cat([hidden[-2], hidden[-1]], dim=-1)
            else:
                token = hidden[-1]
            return self.encoder_norm(token)

        lengths = lengths.to(device=sensor_xy.device, dtype=torch.long).clamp_min(1).clamp_max(obs_count)
        packed = nn.utils.rnn.pack_padded_sequence(
            features,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.encoder(packed)
        if self.bidirectional:
            token = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        else:
            token = hidden[-1]
        return self.encoder_norm(token)

    def forward(
        self,
        sensor_xy: torch.Tensor,
        measurement: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> SourcePrediction:
        batch_size = sensor_xy.shape[0]
        global_token = self.encode(sensor_xy, measurement, lengths)
        h = self.latent_to_map(global_token)
        h = h.view(batch_size, self.map_channels, self.latent_grid_size, self.latent_grid_size)
        loc_logits = self.loc_decoder(h)
        conc = self.conc_decoder(h)
        if loc_logits.shape[-2:] != (self.grid_size, self.grid_size):
            loc_logits = F.interpolate(loc_logits, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
        if conc.shape[-2:] != (self.grid_size, self.grid_size):
            conc = F.interpolate(conc, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
        strength = self.strength_head(global_token)
        wind_vec = self.wind_head(global_token)
        return SourcePrediction(
            loc_logits=loc_logits[:, 0],
            conc_mu=conc[:, 0],
            conc_logvar=conc[:, 1].clamp(-8.0, 8.0),
            log_q_mu=strength[:, 0],
            log_q_logvar=strength[:, 1].clamp(-8.0, 8.0),
            wind_vec=wind_vec,
        )
