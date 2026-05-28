from __future__ import annotations

import torch


def estimator_metrics(estimate: torch.Tensor, source_xy: torch.Tensor, source_q: torch.Tensor) -> dict[str, float]:
    pos_err = torch.linalg.norm(estimate[:, :2] - source_xy, dim=-1)
    q_err = (estimate[:, 2] - source_q).abs()
    return {
        "pos_rmse": float(torch.sqrt(pos_err.square().mean()).cpu()),
        "pos_mae": float(pos_err.mean().cpu()),
        "pos_median": float(pos_err.median().cpu()),
        "q_rmse": float(torch.sqrt(q_err.square().mean()).cpu()),
        "q_mae": float(q_err.mean().cpu()),
    }
