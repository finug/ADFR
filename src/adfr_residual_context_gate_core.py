from __future__ import annotations

import inspect
from collections.abc import Iterable

import numpy as np
import torch
from torch import nn

from adfr_e2e_gate_core import RawTabularMLP, trainable_parameter_count


EVIDENCE_CLIP = 25.0
DYNAMIC_VARIANTS = (
    "raw_context_gate",
    "residual_only_context_gate",
    "residual_global_summary_gate",
    "residual_row_shuffled_context_gate",
    "full_raw_residual_context_gate",
)
ALL_GATE_VARIANTS = ("parameter_matched_identity", *DYNAMIC_VARIANTS)


def normalized_residual_context(residual: np.ndarray) -> np.ndarray:
    values = np.asarray(residual, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("residual must be a two-dimensional array")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("residual must be finite and nonnegative")
    clipped = np.clip(values, 0.0, EVIDENCE_CLIP)
    return (np.log1p(clipped) / np.log1p(EVIDENCE_CLIP)).astype(
        np.float32, copy=False
    )


def sattolo_rows(n_rows: int, seed: int) -> np.ndarray:
    if n_rows < 2:
        raise ValueError("at least two rows are required for a derangement")
    rng = np.random.default_rng(seed)
    order = np.arange(n_rows, dtype=np.int64)
    for index in range(n_rows - 1, 0, -1):
        swap = int(rng.integers(0, index))
        order[index], order[swap] = order[swap], order[index]
    if np.any(order == np.arange(n_rows)):
        raise RuntimeError("Sattolo construction unexpectedly produced a fixed point")
    return order


def global_topk_context(evidence: torch.Tensor, top_k: int = 5) -> torch.Tensor:
    if evidence.ndim != 2 or evidence.shape[1] < top_k:
        raise ValueError("evidence shape is incompatible with top_k")
    scalar = torch.topk(evidence, k=top_k, dim=1).values.mean(dim=1, keepdim=True)
    return scalar.expand_as(evidence)


class ResidualContextFeatureGate(nn.Module):
    def __init__(
        self,
        n_features: int,
        continuous_indices: Iterable[int],
        n_classes: int,
        alpha: float,
        variant: str,
    ) -> None:
        super().__init__()
        indices = tuple(int(value) for value in continuous_indices)
        if variant not in ALL_GATE_VARIANTS:
            raise ValueError(f"unknown variant: {variant}")
        if len(indices) != 36 or len(set(indices)) != len(indices):
            raise ValueError("exactly 36 unique continuous indices are required")
        if min(indices) < 0 or max(indices) >= n_features:
            raise ValueError("continuous index outside feature dimension")
        if alpha not in (0.25, 0.50):
            raise ValueError("alpha must be one of the frozen values")

        self.variant = variant
        self.alpha = float(alpha)
        self.n_features = int(n_features)
        self.register_buffer(
            "continuous_index", torch.tensor(indices, dtype=torch.long)
        )
        self.gate = nn.Sequential(
            nn.Linear(72, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 36),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.classifier = RawTabularMLP(n_features, n_classes)

    def _context(
        self, features: torch.Tensor, residual_context: torch.Tensor
    ) -> torch.Tensor:
        continuous = features.index_select(1, self.continuous_index)
        if residual_context.shape != continuous.shape:
            raise ValueError("residual context must match continuous feature shape")
        zeros = torch.zeros_like(continuous)
        if self.variant == "raw_context_gate":
            return torch.cat([continuous, zeros], dim=1)
        if self.variant == "residual_only_context_gate":
            return torch.cat([zeros, residual_context], dim=1)
        if self.variant == "residual_global_summary_gate":
            return torch.cat(
                [continuous, global_topk_context(residual_context)], dim=1
            )
        return torch.cat([continuous, residual_context], dim=1)

    def forward_with_multiplier(
        self, features: torch.Tensor, residual_context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 2 or features.shape[1] != self.n_features:
            raise ValueError("features have the wrong shape")
        continuous = features.index_select(1, self.continuous_index)
        if self.variant == "parameter_matched_identity":
            multiplier = torch.ones_like(continuous)
        else:
            multiplier = 1.0 + self.alpha * torch.tanh(
                self.gate(self._context(features, residual_context))
            )
        transformed = features.clone()
        transformed[:, self.continuous_index] = continuous * multiplier
        return self.classifier(transformed), multiplier

    def forward(
        self, features: torch.Tensor, residual_context: torch.Tensor
    ) -> torch.Tensor:
        logits, _ = self.forward_with_multiplier(features, residual_context)
        return logits


class ResidualAppendMLP(nn.Module):
    def __init__(self, n_features: int, n_classes: int) -> None:
        super().__init__()
        self.classifier = RawTabularMLP(n_features + 36, n_classes)

    def forward(
        self, features: torch.Tensor, residual_context: torch.Tensor
    ) -> torch.Tensor:
        if residual_context.ndim != 2 or residual_context.shape[1] != 36:
            raise ValueError("residual context must have 36 columns")
        return self.classifier(torch.cat([features, residual_context], dim=1))


def inference_accepts_no_labels(model: nn.Module) -> bool:
    parameters = tuple(inspect.signature(model.forward).parameters)
    return parameters == ("features", "residual_context")


__all__ = [
    "ALL_GATE_VARIANTS",
    "DYNAMIC_VARIANTS",
    "ResidualAppendMLP",
    "ResidualContextFeatureGate",
    "global_topk_context",
    "inference_accepts_no_labels",
    "normalized_residual_context",
    "sattolo_rows",
    "trainable_parameter_count",
]
