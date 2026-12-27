"""Active Data Representation (ADR) for frame-level acoustic features.

This follows Haider et al. (2020) and the ADReSSo baseline description:

* scale frame-level acoustic vectors;
* train a one-dimensional self-organising map (SOM);
* assign each frame to its best matching SOM unit;
* represent a recording by the L1-normalised occupancy histogram and the
  mean and standard deviation of first differences in the ordered SOM-unit
  sequence.

The 100 ms frames all have equal duration, so a separate duration histogram
would duplicate the occupancy histogram and is intentionally omitted.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings
from typing import List, Optional, Sequence

import numpy as np
from minisom import MiniSom
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def _finite_float32(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Frame features must be a two-dimensional array")
    if values.shape[0] == 0:
        raise ValueError("A recording must contain at least one feature frame")
    if not np.isfinite(values).all():
        raise ValueError("Frame features contain NaN or infinite values")
    return values


def assign_bmus(features: np.ndarray, codebook: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    """Return the nearest codebook index for each row, using bounded memory."""
    features = _finite_float32(features)
    codebook = _finite_float32(codebook)
    if features.shape[1] != codebook.shape[1]:
        raise ValueError("Feature and codebook dimensions do not match")

    code_norm = np.einsum("ij,ij->i", codebook, codebook)
    assignments = np.empty(features.shape[0], dtype=np.int32)
    for start in range(0, features.shape[0], chunk_size):
        stop = min(start + chunk_size, features.shape[0])
        block = features[start:stop]
        distances = (
            np.einsum("ij,ij->i", block, block)[:, None]
            + code_norm[None, :]
            - 2.0 * np.matmul(block, codebook.T)
        )
        assignments[start:stop] = np.argmin(distances, axis=1)
    return assignments


def adr_vector(assignments: np.ndarray, n_clusters: int) -> np.ndarray:
    """Create the C+2 ADR vector from a time-ordered BMU sequence."""
    assignments = np.asarray(assignments, dtype=np.int32).reshape(-1)
    if assignments.size == 0:
        raise ValueError("ADR needs at least one SOM assignment")
    if assignments.min() < 0 or assignments.max() >= n_clusters:
        raise ValueError("SOM assignment is outside the codebook range")

    counts = np.bincount(assignments, minlength=n_clusters).astype(np.float64)
    histogram = counts / counts.sum()
    changes = np.diff(assignments.astype(np.float64))
    if changes.size:
        change_mean = float(changes.mean())
        change_std = float(changes.std(ddof=0))
    else:
        change_mean = 0.0
        change_std = 0.0
    return np.concatenate(
        [histogram, np.array([change_mean, change_std], dtype=np.float64)]
    )


@dataclass
class ADRConfig:
    n_clusters: int
    scaler: str = "minmax"
    som_iterations: int = 20000
    som_max_frames: int = 200000
    learning_rate: float = 0.5
    sigma: Optional[float] = None
    random_state: int = 2021


class ADRTransformer:
    """Fit a SOM codebook and convert variable-length recordings to ADR."""

    def __init__(self, config: ADRConfig):
        if config.n_clusters < 2:
            raise ValueError("n_clusters must be at least 2")
        if config.som_iterations < 1:
            raise ValueError("som_iterations must be positive")
        if config.som_max_frames < 1:
            raise ValueError("som_max_frames must be positive")
        if config.scaler not in {"minmax", "standard"}:
            raise ValueError("scaler must be 'minmax' or 'standard'")
        self.config = config
        self.scaler_ = None
        self.som_ = None
        self.codebook_ = None
        self.n_features_in_ = None

    def fit(self, recordings: Sequence[np.ndarray]) -> "ADRTransformer":
        frames = [_finite_float32(recording) for recording in recordings]
        if not frames:
            raise ValueError("At least one training recording is required")
        feature_counts = {frame.shape[1] for frame in frames}
        if len(feature_counts) != 1:
            raise ValueError("All recordings must use the same frame features")
        self.n_features_in_ = feature_counts.pop()

        all_frames = np.concatenate(frames, axis=0)
        if self.config.scaler == "minmax":
            self.scaler_ = MinMaxScaler(feature_range=(-1.0, 1.0))
        else:
            self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(all_frames).astype(np.float32, copy=False)

        rng = np.random.RandomState(self.config.random_state)
        if scaled.shape[0] > self.config.som_max_frames:
            sample_indices = rng.choice(
                scaled.shape[0], size=self.config.som_max_frames, replace=False
            )
            som_frames = scaled[sample_indices]
        else:
            som_frames = scaled

        sigma = self.config.sigma
        if sigma is None:
            sigma = max(1.0, self.config.n_clusters / 2.0)
        # MiniSom warns whenever sigma exceeds either map dimension. That check
        # is overly broad for a valid 1 x C map, where sigma acts along C.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Warning: sigma is too high for the dimension of the map."
            )
            self.som_ = MiniSom(
                1,
                self.config.n_clusters,
                self.n_features_in_,
                sigma=sigma,
                learning_rate=self.config.learning_rate,
                neighborhood_function="gaussian",
                topology="rectangular",
                activation_distance="euclidean",
                random_seed=self.config.random_state,
            )
        self.som_.random_weights_init(som_frames)
        self.som_.train_random(
            som_frames,
            num_iteration=self.config.som_iterations,
            verbose=False,
        )
        self.codebook_ = self.som_.get_weights().reshape(
            self.config.n_clusters, self.n_features_in_
        ).astype(np.float32)
        return self

    def transform(self, recordings: Sequence[np.ndarray]) -> np.ndarray:
        if self.scaler_ is None or self.codebook_ is None:
            raise RuntimeError("ADRTransformer must be fitted before transform")
        vectors: List[np.ndarray] = []
        for recording in recordings:
            frame = _finite_float32(recording)
            if frame.shape[1] != self.n_features_in_:
                raise ValueError("Unexpected frame feature dimension")
            scaled = self.scaler_.transform(frame).astype(np.float32, copy=False)
            assignments = assign_bmus(scaled, self.codebook_)
            vectors.append(adr_vector(assignments, self.config.n_clusters))
        return np.vstack(vectors)

    def fit_transform(self, recordings: Sequence[np.ndarray]) -> np.ndarray:
        return self.fit(recordings).transform(recordings)
