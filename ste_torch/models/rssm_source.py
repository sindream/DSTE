from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .resnet_source import ResidualBlock, SourcePrediction, source_loss


def _norm(channels: int) -> nn.Module:
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def gaussian_kl(
    mean_q: torch.Tensor,
    std_q: torch.Tensor,
    mean_p: torch.Tensor,
    std_p: torch.Tensor,
) -> torch.Tensor:
    var_q = std_q.square()
    var_p = std_p.square().clamp_min(1e-8)
    return 0.5 * ((var_q + (mean_q - mean_p).square()) / var_p - 1.0 + 2.0 * (std_p.log() - std_q.log())).sum(dim=-1)


class RSSMSourceEstimator(nn.Module):
    """RSSM-lite source estimator for accumulating gas observations.

    `sensor_xy` plays the role of Dreamer-style action because it tells the
    model where the next measurement is taken. The RSSM prior predicts a latent
    state from the previous stochastic state and current sensing location,
    while the posterior additionally conditions on the noisy gas measurement.
    Dense CNN heads decode the latent belief into source posterior,
    concentration field, and source strength.
    """

    def __init__(
        self,
        *,
        grid_size: int = 64,
        court_lx: float = 60.0,
        court_ly: float = 60.0,
        deter_size: int = 192,
        stoch_size: int = 32,
        hidden_size: int = 192,
        base_channels: int = 32,
        dropout: float = 0.1,
        min_std: float = 0.1,
        log_measure_scale: float = 8.0,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.court_lx = float(court_lx)
        self.court_ly = float(court_ly)
        self.deter_size = int(deter_size)
        self.stoch_size = int(stoch_size)
        self.hidden_size = int(hidden_size)
        self.min_std = float(min_std)
        self.log_measure_scale = float(log_measure_scale)
        self.latent_grid_size = max(4, self.grid_size // 8)

        self.action_embed = nn.Sequential(
            nn.Linear(4, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )
        self.obs_embed = nn.Sequential(
            nn.Linear(7, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
        )
        self.prior_in = nn.Sequential(
            nn.Linear(stoch_size + hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
        )
        self.cell = nn.GRUCell(hidden_size, deter_size)
        self.prior_stats = nn.Sequential(
            nn.Linear(deter_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 2 * stoch_size),
        )
        self.post_stats = nn.Sequential(
            nn.Linear(deter_size + hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 2 * stoch_size),
        )
        self.initial_deter = nn.Parameter(torch.zeros(1, deter_size))

        feat_size = deter_size + stoch_size
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        self.map_channels = c3
        self.latent_to_map = nn.Sequential(
            nn.Linear(feat_size, c3 * self.latent_grid_size * self.latent_grid_size),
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
            nn.LayerNorm(feat_size),
            nn.Linear(feat_size, feat_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_size, 2),
        )

    def action_features(self, sensor_xy: torch.Tensor) -> torch.Tensor:
        x = (sensor_xy[..., 0] / self.court_lx).clamp(0.0, 1.0)
        y = (sensor_xy[..., 1] / self.court_ly).clamp(0.0, 1.0)
        tau = 2.0 * math.pi
        return torch.stack([x, y, torch.sin(tau * x), torch.sin(tau * y)], dim=-1)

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

    def stats(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std_raw = raw.chunk(2, dim=-1)
        std = F.softplus(std_raw + 0.5) + self.min_std
        return mean, std

    def initial(self, batch_size: int, *, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        deter = torch.tanh(self.initial_deter).to(device=device, dtype=dtype).expand(batch_size, -1)
        stoch = torch.zeros(batch_size, self.stoch_size, device=device, dtype=dtype)
        return deter, stoch

    def observe(self, sensor_xy: torch.Tensor, measurement: torch.Tensor, *, sample: bool = True) -> dict[str, torch.Tensor]:
        if sensor_xy.ndim != 3 or sensor_xy.shape[-1] != 2:
            raise ValueError("sensor_xy must have shape [batch, observations, 2]")
        if measurement.shape != sensor_xy.shape[:2]:
            raise ValueError("measurement must have shape [batch, observations]")

        batch_size, obs_count = measurement.shape
        device = sensor_xy.device
        dtype = sensor_xy.dtype
        prev_deter, prev_stoch = self.initial(batch_size, device=device, dtype=dtype)
        deter_values: list[torch.Tensor] = []
        stoch_values: list[torch.Tensor] = []
        prior_mean_values: list[torch.Tensor] = []
        prior_std_values: list[torch.Tensor] = []
        post_mean_values: list[torch.Tensor] = []
        post_std_values: list[torch.Tensor] = []

        for step in range(obs_count):
            action_emb = self.action_embed(self.action_features(sensor_xy[:, step]))
            prior_input = self.prior_in(torch.cat([prev_stoch, action_emb], dim=-1))
            deter = self.cell(prior_input, prev_deter)
            prior_mean, prior_std = self.stats(self.prior_stats(deter))

            obs_emb = self.obs_embed(self.observation_features(sensor_xy[:, step], measurement[:, step]))
            post_mean, post_std = self.stats(self.post_stats(torch.cat([deter, obs_emb], dim=-1)))
            if sample:
                stoch = post_mean + post_std * torch.randn_like(post_std)
            else:
                stoch = post_mean

            deter_values.append(deter)
            stoch_values.append(stoch)
            prior_mean_values.append(prior_mean)
            prior_std_values.append(prior_std)
            post_mean_values.append(post_mean)
            post_std_values.append(post_std)
            prev_deter = deter
            prev_stoch = stoch

        return {
            "deter": torch.stack(deter_values, dim=1),
            "stoch": torch.stack(stoch_values, dim=1),
            "prior_mean": torch.stack(prior_mean_values, dim=1),
            "prior_std": torch.stack(prior_std_values, dim=1),
            "post_mean": torch.stack(post_mean_values, dim=1),
            "post_std": torch.stack(post_std_values, dim=1),
        }

    def decode_features(self, feat: torch.Tensor) -> SourcePrediction:
        original_shape = feat.shape[:-1]
        flat = feat.reshape(-1, feat.shape[-1])
        h = self.latent_to_map(flat)
        h = h.view(flat.shape[0], self.map_channels, self.latent_grid_size, self.latent_grid_size)
        loc_logits = self.loc_decoder(h)
        conc = self.conc_decoder(h)
        if loc_logits.shape[-2:] != (self.grid_size, self.grid_size):
            loc_logits = F.interpolate(loc_logits, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
        if conc.shape[-2:] != (self.grid_size, self.grid_size):
            conc = F.interpolate(conc, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
        strength = self.strength_head(flat)
        out_shape = (*original_shape, self.grid_size, self.grid_size)
        return SourcePrediction(
            loc_logits=loc_logits[:, 0].reshape(out_shape),
            conc_mu=conc[:, 0].reshape(out_shape),
            conc_logvar=conc[:, 1].reshape(out_shape).clamp(-8.0, 8.0),
            log_q_mu=strength[:, 0].reshape(original_shape),
            log_q_logvar=strength[:, 1].reshape(original_shape).clamp(-8.0, 8.0),
        )

    def selected_features(self, states: dict[str, torch.Tensor], prefix_counts: torch.Tensor) -> torch.Tensor:
        idx = prefix_counts.to(device=states["deter"].device, dtype=torch.long).clamp(1, states["deter"].shape[1]) - 1
        deter = states["deter"][:, idx]
        stoch = states["stoch"][:, idx]
        return torch.cat([deter, stoch], dim=-1)

    def kl_loss(self, states: dict[str, torch.Tensor], *, free_nats: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        kl = gaussian_kl(states["post_mean"], states["post_std"], states["prior_mean"], states["prior_std"])
        kl_value = kl.mean()
        kl_loss = torch.clamp(kl, min=float(free_nats)).mean()
        return kl_loss, kl_value.detach()

    def sequence_loss(
        self,
        sensor_xy: torch.Tensor,
        measurement: torch.Tensor,
        prefix_counts: torch.Tensor,
        loc_index: torch.Tensor,
        conc_log_field: torch.Tensor,
        log_source_q: torch.Tensor,
        *,
        kl_weight: float = 0.1,
        free_nats: float = 1.0,
        conc_weight: float = 1.0,
        loc_weight: float = 0.05,
        strength_weight: float = 0.05,
        use_conc_aux: bool = True,
        sample: bool = True,
    ) -> dict[str, torch.Tensor | SourcePrediction]:
        states = self.observe(sensor_xy, measurement, sample=sample)
        features = self.selected_features(states, prefix_counts)
        pred = self.decode_features(features)
        batch_size, prefix_count = features.shape[:2]

        flat_pred = SourcePrediction(
            loc_logits=pred.loc_logits.reshape(batch_size * prefix_count, self.grid_size, self.grid_size),
            conc_mu=pred.conc_mu.reshape(batch_size * prefix_count, self.grid_size, self.grid_size),
            conc_logvar=pred.conc_logvar.reshape(batch_size * prefix_count, self.grid_size, self.grid_size),
            log_q_mu=pred.log_q_mu.reshape(batch_size * prefix_count),
            log_q_logvar=pred.log_q_logvar.reshape(batch_size * prefix_count),
        )
        loc_target = loc_index[:, None].expand(batch_size, prefix_count).reshape(-1)
        log_q_target = log_source_q[:, None].expand(batch_size, prefix_count).reshape(-1)
        conc_target = conc_log_field[:, None].expand(
            batch_size,
            prefix_count,
            self.grid_size,
            self.grid_size,
        ).reshape(batch_size * prefix_count, self.grid_size, self.grid_size)
        source_losses = source_loss(
            flat_pred,
            loc_target,
            log_q_target,
            conc_log_field=conc_target if use_conc_aux else None,
            conc_weight=conc_weight,
            loc_weight=loc_weight,
            strength_weight=strength_weight,
        )
        kl_objective, kl_value = self.kl_loss(states, free_nats=free_nats)
        total = source_losses["loss"] + float(kl_weight) * kl_objective
        return {
            "loss": total,
            "source_loss": source_losses["loss"].detach(),
            "loc_loss": source_losses["loc_loss"],
            "strength_nll": source_losses["strength_nll"],
            "conc_nll": source_losses["conc_nll"],
            "kl_loss": kl_objective.detach(),
            "kl": kl_value,
            "prediction": flat_pred,
        }

    @torch.no_grad()
    def predict(self, sensor_xy: torch.Tensor, measurement: torch.Tensor, *, samples: int = 1) -> SourcePrediction:
        states = self.observe(sensor_xy, measurement, sample=False)
        deter = states["deter"][:, -1]
        mean = states["post_mean"][:, -1]
        std = states["post_std"][:, -1]
        samples = max(1, int(samples))
        if samples == 1:
            return self.decode_features(torch.cat([deter, mean], dim=-1))

        batch_size = sensor_xy.shape[0]
        deter_samples = deter[:, None].expand(batch_size, samples, self.deter_size)
        z = mean[:, None] + std[:, None] * torch.randn(
            batch_size,
            samples,
            self.stoch_size,
            device=sensor_xy.device,
            dtype=sensor_xy.dtype,
        )
        pred = self.decode_features(torch.cat([deter_samples, z], dim=-1))
        probs = pred.loc_logits.flatten(2).softmax(dim=-1).mean(dim=1)
        loc_logits = probs.clamp_min(1e-12).log().view(batch_size, self.grid_size, self.grid_size)
        conc_mu = pred.conc_mu.mean(dim=1)
        conc_var = pred.conc_mu.var(dim=1, unbiased=False).clamp_min(1e-5)
        return SourcePrediction(
            loc_logits=loc_logits,
            conc_mu=conc_mu,
            conc_logvar=conc_var.log().clamp(-8.0, 8.0),
            log_q_mu=pred.log_q_mu.mean(dim=1),
            log_q_logvar=pred.log_q_logvar.mean(dim=1).clamp(-8.0, 8.0),
        )

    def forward(self, sensor_xy: torch.Tensor, measurement: torch.Tensor) -> SourcePrediction:
        return self.predict(sensor_xy, measurement, samples=1)
