from __future__ import annotations
from collections.abc import Iterable
import numpy as np
import torch
from torch import nn

INFERENCE_BATCH_SIZE = 32768

class BenignAutoencoder(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 12),
            nn.ReLU(),
            nn.Linear(12, 24),
            nn.ReLU(),
            nn.Linear(24, input_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def raw_reconstruction_residual(
    model: BenignAutoencoder, features: np.ndarray, device: torch.device
) -> np.ndarray:
    residual = np.empty_like(features, dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(features), INFERENCE_BATCH_SIZE):
            stop = min(start + INFERENCE_BATCH_SIZE, len(features))
            batch = torch.from_numpy(features[start:stop]).to(device)
            reconstruction = model(batch)
            residual[start:stop] = (
                torch.abs(batch - reconstruction).cpu().numpy().astype(np.float32)
            )
    return residual

EVIDENCE_CLIP = 10.0

def normalize_residual(
    raw_residual: np.ndarray, normalizer: dict[str, np.ndarray]
) -> np.ndarray:
    evidence = raw_residual / normalizer["denominator"]
    return np.clip(evidence, 0.0, EVIDENCE_CLIP).astype(np.float32, copy=False)
