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


class SetSourceTransformer(nn.Module):
    """Observation-set encoder with dense source-image decoders.

    The input is an unordered set of sparse observations `(x, y, measurement)`.
    A transformer encoder embeds that set, then a learned latent feature map is
    decoded into the same outputs as `SourceResNet`: source-location logits,
    log-concentration mean/log-variance, and log-strength mean/log-variance.
    """

    def __init__(
        self,
        *,
        grid_size: int = 64,
        court_lx: float = 60.0,
        court_ly: float = 60.0,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        base_channels: int = 32,
        dropout: float = 0.1,
        log_measure_scale: float = 8.0,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.court_lx = float(court_lx)
        self.court_ly = float(court_ly)
        self.d_model = int(d_model)
        self.log_measure_scale = float(log_measure_scale)
        self.latent_grid_size = max(4, self.grid_size // 8)

        self.obs_embed = nn.Sequential(
            nn.Linear(7, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.encoder_norm = nn.LayerNorm(d_model)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        self.map_channels = c3
        self.latent_to_map = nn.Sequential(
            nn.Linear(d_model, c3 * self.latent_grid_size * self.latent_grid_size),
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
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )
        self.wind_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )
        nn.init.normal_(self.cls_token, std=0.02)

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

    def forward(self, sensor_xy: torch.Tensor, measurement: torch.Tensor) -> SourcePrediction:
        batch_size = sensor_xy.shape[0]
        features = self.observation_features(sensor_xy, measurement)
        obs_tokens = self.obs_embed(features)
        cls = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, obs_tokens], dim=1)
        encoded = self.encoder_norm(self.encoder(tokens))
        global_token = encoded[:, 0]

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
