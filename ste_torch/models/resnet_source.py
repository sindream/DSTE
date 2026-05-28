from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


def _norm(channels: int) -> nn.Module:
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


@dataclass
class SourcePrediction:
    loc_logits: torch.Tensor
    conc_mu: torch.Tensor
    conc_logvar: torch.Tensor
    log_q_mu: torch.Tensor
    log_q_logvar: torch.Tensor
    wind_vec: torch.Tensor | None = None


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = _norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = _norm(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                _norm(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        return F.relu(y + self.skip(x), inplace=True)


def _make_stage(in_channels: int, out_channels: int, blocks: int, *, stride: int) -> nn.Sequential:
    layers: list[nn.Module] = [ResidualBlock(in_channels, out_channels, stride=stride)]
    for _ in range(1, blocks):
        layers.append(ResidualBlock(out_channels, out_channels))
    return nn.Sequential(*layers)


class SourceResNet(nn.Module):
    """ResNet-style sparse-observation source estimator.

    The location head returns categorical logits over all grid cells. The
    strength head predicts log(source_q) with a Gaussian log-variance, matching
    the paper's log-variance likelihood convention while avoiding negative
    release-rate predictions.
    """

    def __init__(
        self,
        *,
        in_channels: int = 3,
        base_channels: int = 32,
        blocks: tuple[int, int, int] = (2, 2, 2),
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=5, padding=2, bias=False),
            _norm(c1),
            nn.ReLU(inplace=True),
            ResidualBlock(c1, c1),
        )
        self.stage1 = _make_stage(c1, c1, blocks[0], stride=1)
        self.stage2 = _make_stage(c1, c2, blocks[1], stride=2)
        self.stage3 = _make_stage(c2, c3, blocks[2], stride=2)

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
            nn.Conv2d(c1, 2, kernel_size=1),
        )
        self.strength_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c3, c2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(c2, 2),
        )
        self.wind_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c3, c2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(c2, 2),
        )

    def forward(self, x: torch.Tensor) -> SourcePrediction:
        input_hw = x.shape[-2:]
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        loc_logits = self.loc_decoder(h)
        if loc_logits.shape[-2:] != input_hw:
            loc_logits = F.interpolate(loc_logits, size=input_hw, mode="bilinear", align_corners=False)
        loc_logits = loc_logits[:, 0]
        conc = self.conc_decoder(h)
        if conc.shape[-2:] != input_hw:
            conc = F.interpolate(conc, size=input_hw, mode="bilinear", align_corners=False)
        conc_mu = conc[:, 0]
        conc_logvar = conc[:, 1].clamp(-8.0, 8.0)
        strength = self.strength_head(h)
        log_q_mu = strength[:, 0]
        log_q_logvar = strength[:, 1].clamp(-8.0, 8.0)
        wind_vec = self.wind_head(h)
        return SourcePrediction(
            loc_logits=loc_logits,
            conc_mu=conc_mu,
            conc_logvar=conc_logvar,
            log_q_mu=log_q_mu,
            log_q_logvar=log_q_logvar,
            wind_vec=wind_vec,
        )


def source_loss(
    pred: SourcePrediction,
    loc_index: torch.Tensor,
    log_source_q: torch.Tensor,
    *,
    conc_log_field: torch.Tensor | None = None,
    conc_weight: float = 1.0,
    loc_weight: float = 0.05,
    strength_weight: float = 0.05,
    wind_phi: torch.Tensor | None = None,
    wind_dir_weight: float = 0.02,
) -> dict[str, torch.Tensor]:
    loc_logits_flat = pred.loc_logits.flatten(1)
    loc_loss = F.cross_entropy(loc_logits_flat, loc_index)
    sq_error = (log_source_q - pred.log_q_mu).square()
    strength_nll = 0.5 * (torch.exp(-pred.log_q_logvar) * sq_error + pred.log_q_logvar + math.log(2.0 * math.pi))
    strength_loss = strength_nll.mean()
    if conc_log_field is None:
        conc_loss = torch.zeros((), device=pred.loc_logits.device, dtype=pred.loc_logits.dtype)
    else:
        conc_sq_error = (conc_log_field - pred.conc_mu).square()
        conc_nll = 0.5 * (
            torch.exp(-pred.conc_logvar) * conc_sq_error + pred.conc_logvar + math.log(2.0 * math.pi)
        )
        conc_loss = conc_nll.mean()
    if wind_phi is None or pred.wind_vec is None or wind_dir_weight <= 0:
        wind_loss = torch.zeros((), device=pred.loc_logits.device, dtype=pred.loc_logits.dtype)
    else:
        target = torch.stack([torch.cos(wind_phi), torch.sin(wind_phi)], dim=-1).to(pred.wind_vec.dtype)
        pred_wind = F.normalize(pred.wind_vec, dim=-1, eps=1e-6)
        wind_loss = F.mse_loss(pred_wind, target)
    loss = (
        conc_weight * conc_loss
        + loc_weight * loc_loss
        + strength_weight * strength_loss
        + wind_dir_weight * wind_loss
    )
    return {
        "loss": loss,
        "loc_loss": loc_loss.detach(),
        "strength_nll": strength_loss.detach(),
        "conc_nll": conc_loss.detach(),
        "wind_dir_loss": wind_loss.detach(),
    }


@torch.no_grad()
def prediction_metrics(
    pred: SourcePrediction,
    loc_index: torch.Tensor,
    source_xy: torch.Tensor,
    source_q: torch.Tensor,
    wind_phi: torch.Tensor | None = None,
    *,
    court_lx: float,
    court_ly: float,
) -> dict[str, torch.Tensor]:
    bsz, height, width = pred.loc_logits.shape
    probs = pred.loc_logits.flatten(1).softmax(dim=1)
    idx = torch.arange(height * width, device=pred.loc_logits.device, dtype=pred.loc_logits.dtype)
    xs = (torch.remainder(idx, width) + 0.5) * (court_lx / width)
    ys = (torch.div(idx, width, rounding_mode="floor") + 0.5) * (court_ly / height)
    pred_x = torch.sum(probs * xs[None, :], dim=1)
    pred_y = torch.sum(probs * ys[None, :], dim=1)
    pred_xy = torch.stack([pred_x, pred_y], dim=-1)

    argmax_idx = probs.argmax(dim=1)
    argmax_x = (torch.remainder(argmax_idx, width).to(pred.loc_logits.dtype) + 0.5) * (court_lx / width)
    argmax_y = (torch.div(argmax_idx, width, rounding_mode="floor").to(pred.loc_logits.dtype) + 0.5) * (
        court_ly / height
    )
    argmax_xy = torch.stack([argmax_x, argmax_y], dim=-1)

    loc_rmse = torch.sqrt((pred_xy - source_xy).square().sum(dim=1).mean())
    argmax_rmse = torch.sqrt((argmax_xy - source_xy).square().sum(dim=1).mean())
    loc_acc_cell = (argmax_idx == loc_index).to(pred.loc_logits.dtype).mean()
    pred_q = torch.exp(pred.log_q_mu) - 1.0
    q_rmse = torch.sqrt((pred_q - source_q).square().mean())
    q_mae = (pred_q - source_q).abs().mean()
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1).mean()
    norm_entropy = entropy / math.log(height * width)
    strength_sigma = torch.exp(0.5 * pred.log_q_logvar).mean()
    metrics = {
        "loc_rmse": loc_rmse,
        "argmax_loc_rmse": argmax_rmse,
        "cell_acc": loc_acc_cell,
        "q_rmse": q_rmse,
        "q_mae": q_mae,
        "entropy": entropy,
        "norm_entropy": norm_entropy,
        "log_q_sigma": strength_sigma,
    }
    if wind_phi is not None and pred.wind_vec is not None:
        pred_angle = torch.atan2(pred.wind_vec[:, 1], pred.wind_vec[:, 0])
        angle_err = torch.atan2(torch.sin(pred_angle - wind_phi), torch.cos(pred_angle - wind_phi)).abs()
        metrics["wind_angle_mae_deg"] = torch.rad2deg(angle_err).mean()
        metrics["wind_angle_rmse_deg"] = torch.rad2deg(torch.sqrt(angle_err.square().mean()))
    return metrics
