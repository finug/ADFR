from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PreprocessorState:
    median_values: list[float]
    continuous_center: list[float]
    continuous_scale: list[float]
    coded_mean: list[float]
    coded_scale: list[float]
    continuous_indices: list[int]
    coded_indices: list[int]


def impute_raw(x_raw: np.ndarray, state: PreprocessorState) -> np.ndarray:
    medians = np.asarray(state.median_values, dtype=np.float64)
    output = np.where(np.isnan(x_raw), medians, x_raw)
    output = np.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
    return output.astype(np.float32, copy=False)


def transform_with_preprocessor(
    x_raw: np.ndarray, state: PreprocessorState
) -> np.ndarray:
    output = impute_raw(x_raw, state).astype(np.float64, copy=False)
    continuous_indices = np.asarray(state.continuous_indices, dtype=np.int64)
    coded_indices = np.asarray(state.coded_indices, dtype=np.int64)
    output[:, continuous_indices] = (
        output[:, continuous_indices]
        - np.asarray(state.continuous_center, dtype=np.float64)
    ) / np.asarray(state.continuous_scale, dtype=np.float64)
    output[:, coded_indices] = (
        output[:, coded_indices] - np.asarray(state.coded_mean, dtype=np.float64)
    ) / np.asarray(state.coded_scale, dtype=np.float64)
    output = np.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
    return output.astype(np.float32, copy=False)
