from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .resnet_source import ResidualBlock, SourcePrediction


def _norm(channels: int) -> nn.Module:
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def sinusoidal_time_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    if half == 0:
        return timesteps[:, None].to(torch.float32)
    freq = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    args = timesteps.to(torch.float32)[:, None] * freq[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class TimeBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int, *, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = _norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = _norm(out_channels)
        self.time_proj = nn.Linear(time_dim, out_channels)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = h + self.time_proj(time_emb)[:, :, None, None]
        h = F.silu(self.norm1(h), inplace=True)
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


class ObservationEncoder(nn.Module):
    def __init__(self, *, in_channels: int, base_channels: int) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        self.out_channels = c3
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=5, padding=2, bias=False),
            _norm(c1),
            nn.SiLU(inplace=True),
            ResidualBlock(c1, c1),
        )
        self.stage1 = nn.Sequential(ResidualBlock(c1, c1), ResidualBlock(c1, c1))
        self.stage2 = nn.Sequential(ResidualBlock(c1, c2, stride=2), ResidualBlock(c2, c2))
        self.stage3 = nn.Sequential(ResidualBlock(c2, c3, stride=2), ResidualBlock(c3, c3))

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(image)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        global_token = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return h, global_token


class ConditionalDenoiser(nn.Module):
    def __init__(
        self,
        *,
        target_channels: int,
        cond_channels: int,
        base_channels: int,
        time_dim: int,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        self.cond_decoder = nn.Sequential(
            nn.Conv2d(cond_channels, c2, kernel_size=3, padding=1, bias=False),
            _norm(c2),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResidualBlock(c2, c2),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1, bias=False),
            _norm(c1),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResidualBlock(c1, c1),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(inplace=True),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.in_conv = nn.Conv2d(target_channels + c1, c1, kernel_size=3, padding=1)
        self.down1 = TimeBlock(c1, c1, time_dim)
        self.down2 = TimeBlock(c1, c2, time_dim, stride=2)
        self.down3 = TimeBlock(c2, c3, time_dim, stride=2)
        self.mid = TimeBlock(c3, c3, time_dim)
        self.up2 = TimeBlock(c3 + c2, c2, time_dim)
        self.up1 = TimeBlock(c2 + c1, c1, time_dim)
        self.out = nn.Sequential(
            _norm(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, target_channels, kernel_size=3, padding=1),
        )

    def forward(self, noisy_target: torch.Tensor, cond_features: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        time_emb = self.time_mlp(sinusoidal_time_embedding(timesteps, self.time_mlp[0].in_features))
        cond = self.cond_decoder(cond_features)
        if cond.shape[-2:] != noisy_target.shape[-2:]:
            cond = F.interpolate(cond, size=noisy_target.shape[-2:], mode="bilinear", align_corners=False)
        x = self.in_conv(torch.cat([noisy_target, cond], dim=1))
        h1 = self.down1(x, time_emb)
        h2 = self.down2(h1, time_emb)
        h3 = self.down3(h2, time_emb)
        h = self.mid(h3, time_emb)
        h = F.interpolate(h, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        h = self.up2(torch.cat([h, h2], dim=1), time_emb)
        h = F.interpolate(h, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        h = self.up1(torch.cat([h, h1], dim=1), time_emb)
        return self.out(h)


@dataclass(frozen=True)
class DiffusionLossWeights:
    diffusion_weight: float = 1.0
    conc_weight: float = 1.0
    loc_weight: float = 0.05
    strength_weight: float = 0.05


class ResNetDiffusionSource(nn.Module):
    """ResNet observation compressor with a conditional diffusion map decoder.

    The diffusion target has two channels: a smooth source-location heatmap and
    the log concentration field. Source strength is predicted by a scalar
    Gaussian head from the same compressed observation representation.
    """

    def __init__(
        self,
        *,
        in_channels: int = 3,
        grid_size: int = 64,
        base_channels: int = 32,
        timesteps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        heatmap_sigma_cells: float = 1.5,
        conc_scale: float = 8.0,
        loc_logit_scale: float = 10.0,
        time_dim: int = 128,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.target_channels = 2
        self.timesteps = int(timesteps)
        self.heatmap_sigma_cells = float(heatmap_sigma_cells)
        self.conc_scale = float(conc_scale)
        self.loc_logit_scale = float(loc_logit_scale)
        self.time_dim = int(time_dim)

        self.encoder = ObservationEncoder(in_channels=in_channels, base_channels=base_channels)
        self.denoiser = ConditionalDenoiser(
            target_channels=self.target_channels,
            cond_channels=self.encoder.out_channels,
            base_channels=base_channels,
            time_dim=time_dim,
        )
        c3 = self.encoder.out_channels
        self.strength_head = nn.Sequential(
            nn.LayerNorm(c3),
            nn.Linear(c3, c3 // 2),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(c3 // 2, 2),
        )

        betas = torch.linspace(beta_start, beta_end, self.timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        yy, xx = torch.meshgrid(
            torch.arange(self.grid_size, dtype=torch.float32),
            torch.arange(self.grid_size, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer("cell_x", xx.clone())
        self.register_buffer("cell_y", yy.clone())

    def _extract(self, values: torch.Tensor, timesteps: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        out = values.gather(0, timesteps).to(dtype=torch.float32)
        return out.view(-1, *([1] * (len(shape) - 1)))

    def encode(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features, global_token = self.encoder(image)
        strength = self.strength_head(global_token)
        log_q_mu = strength[:, 0]
        log_q_logvar = strength[:, 1].clamp(-8.0, 8.0)
        return features, log_q_mu, log_q_logvar

    def target_maps(self, loc_index: torch.Tensor, conc_log_field: torch.Tensor) -> torch.Tensor:
        width = self.grid_size
        center_x = torch.remainder(loc_index, width).to(conc_log_field.dtype)
        center_y = torch.div(loc_index, width, rounding_mode="floor").to(conc_log_field.dtype)
        dist2 = (self.cell_x[None].to(conc_log_field.dtype) - center_x[:, None, None]).square()
        dist2 = dist2 + (self.cell_y[None].to(conc_log_field.dtype) - center_y[:, None, None]).square()
        heatmap = torch.exp(-0.5 * dist2 / max(self.heatmap_sigma_cells**2, 1e-6))
        heatmap = heatmap.clamp(0.0, 1.0) * 2.0 - 1.0
        conc = (conc_log_field / self.conc_scale).clamp(0.0, 1.0) * 2.0 - 1.0
        return torch.stack([heatmap, conc], dim=1)

    def q_sample(self, x0: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self._extract(self.sqrt_alphas_cumprod, timesteps, x0.shape) * x0 + self._extract(
            self.sqrt_one_minus_alphas_cumprod,
            timesteps,
            x0.shape,
        ) * noise

    def predict_x0_from_eps(self, xt: torch.Tensor, timesteps: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        return (
            xt - self._extract(self.sqrt_one_minus_alphas_cumprod, timesteps, xt.shape) * eps
        ) / self._extract(self.sqrt_alphas_cumprod, timesteps, xt.shape).clamp_min(1e-6)

    def prediction_from_x0(
        self,
        x0: torch.Tensor,
        log_q_mu: torch.Tensor,
        log_q_logvar: torch.Tensor,
        *,
        conc_logvar: torch.Tensor | None = None,
    ) -> SourcePrediction:
        heat = ((x0[:, 0] + 1.0) * 0.5).clamp(0.0, 1.0)
        loc_logits = self.loc_logit_scale * heat
        conc_mu = ((x0[:, 1] + 1.0) * 0.5 * self.conc_scale).clamp_min(0.0)
        if conc_logvar is None:
            conc_logvar = torch.zeros_like(conc_mu)
        return SourcePrediction(
            loc_logits=loc_logits,
            conc_mu=conc_mu,
            conc_logvar=conc_logvar.clamp(-8.0, 8.0),
            log_q_mu=log_q_mu,
            log_q_logvar=log_q_logvar,
        )

    def training_losses(
        self,
        image: torch.Tensor,
        loc_index: torch.Tensor,
        conc_log_field: torch.Tensor,
        log_source_q: torch.Tensor,
        *,
        weights: DiffusionLossWeights | None = None,
        use_conc_aux: bool = True,
    ) -> dict[str, torch.Tensor | SourcePrediction]:
        weights = weights or DiffusionLossWeights()
        batch_size = image.shape[0]
        features, log_q_mu, log_q_logvar = self.encode(image)
        x0 = self.target_maps(loc_index, conc_log_field)
        timesteps = torch.randint(0, self.timesteps, (batch_size,), device=image.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, timesteps, noise)
        eps_pred = self.denoiser(xt, features, timesteps)
        x0_pred = self.predict_x0_from_eps(xt, timesteps, eps_pred).clamp(-1.5, 1.5)
        pred = self.prediction_from_x0(x0_pred, log_q_mu, log_q_logvar)

        diffusion_mse = F.mse_loss(eps_pred, noise)
        loc_loss = F.cross_entropy(pred.loc_logits.flatten(1), loc_index)
        sq_error = (log_source_q - pred.log_q_mu).square()
        strength_nll = 0.5 * (
            torch.exp(-pred.log_q_logvar) * sq_error + pred.log_q_logvar + math.log(2.0 * math.pi)
        )
        strength_loss = strength_nll.mean()
        if use_conc_aux:
            conc_loss = F.mse_loss(pred.conc_mu, conc_log_field)
        else:
            conc_loss = torch.zeros((), device=image.device, dtype=image.dtype)
        loss = (
            weights.diffusion_weight * diffusion_mse
            + weights.conc_weight * conc_loss
            + weights.loc_weight * loc_loss
            + weights.strength_weight * strength_loss
        )
        return {
            "loss": loss,
            "diffusion_mse": diffusion_mse.detach(),
            "loc_loss": loc_loss.detach(),
            "strength_nll": strength_loss.detach(),
            "conc_nll": conc_loss.detach(),
            "prediction": pred,
        }

    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        *,
        sample_steps: int = 25,
        samples: int = 1,
    ) -> SourcePrediction:
        self.eval()
        batch_size = image.shape[0]
        samples = max(1, int(samples))
        sample_steps = max(1, min(int(sample_steps), self.timesteps))
        if samples > 1:
            image_in = image[:, None].expand(batch_size, samples, *image.shape[1:]).reshape(
                batch_size * samples,
                *image.shape[1:],
            )
        else:
            image_in = image
        features, log_q_mu, log_q_logvar = self.encode(image_in)
        x = torch.randn(
            image_in.shape[0],
            self.target_channels,
            self.grid_size,
            self.grid_size,
            device=image.device,
            dtype=image.dtype,
        )
        steps = torch.linspace(self.timesteps - 1, 0, sample_steps, device=image.device).round().long()
        steps = torch.unique_consecutive(steps)
        if steps[-1].item() != 0:
            steps = torch.cat([steps, torch.zeros(1, device=image.device, dtype=torch.long)])
        for idx, timestep in enumerate(steps):
            t = torch.full((x.shape[0],), int(timestep.item()), device=image.device, dtype=torch.long)
            eps = self.denoiser(x, features, t)
            x0 = self.predict_x0_from_eps(x, t, eps).clamp(-1.2, 1.2)
            if idx == len(steps) - 1:
                x = x0
                continue
            next_t = int(steps[idx + 1].item())
            alpha_next = self.alphas_cumprod[next_t].to(device=image.device, dtype=image.dtype)
            x = torch.sqrt(alpha_next) * x0 + torch.sqrt(1.0 - alpha_next) * eps
        if samples == 1:
            return self.prediction_from_x0(x, log_q_mu, log_q_logvar)

        x = x.view(batch_size, samples, self.target_channels, self.grid_size, self.grid_size)
        heat = ((x[:, :, 0] + 1.0) * 0.5).clamp(0.0, 1.0)
        probs = torch.softmax((self.loc_logit_scale * heat).flatten(2), dim=-1).mean(dim=1)
        loc_logits = probs.clamp_min(1e-12).log().view(batch_size, self.grid_size, self.grid_size)
        conc_samples = ((x[:, :, 1] + 1.0) * 0.5 * self.conc_scale).clamp_min(0.0)
        conc_mu = conc_samples.mean(dim=1)
        conc_var = conc_samples.var(dim=1, unbiased=False).clamp_min(1e-5)
        log_q_mu = log_q_mu.view(batch_size, samples).mean(dim=1)
        log_q_logvar = log_q_logvar.view(batch_size, samples).mean(dim=1)
        return SourcePrediction(
            loc_logits=loc_logits,
            conc_mu=conc_mu,
            conc_logvar=conc_var.log().clamp(-8.0, 8.0),
            log_q_mu=log_q_mu,
            log_q_logvar=log_q_logvar.clamp(-8.0, 8.0),
        )
