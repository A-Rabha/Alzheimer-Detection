from pathlib import Path
import sys

import numpy as np


MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from acoustic_adr import ADRConfig, ADRTransformer, adr_vector, assign_bmus


def test_adr_vector_is_normalised_and_has_temporal_statistics():
    vector = adr_vector(np.array([0, 0, 1, 2, 2]), n_clusters=3)
    np.testing.assert_allclose(vector[:3], [0.4, 0.2, 0.4])
    np.testing.assert_allclose(vector[3:], [0.5, 0.5])
    assert vector.shape == (5,)


def test_assign_bmus_returns_nearest_codebook_unit():
    features = np.array([[0.1, 0.1], [9.0, 9.0], [4.8, 5.2]], dtype=np.float32)
    codebook = np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 10.0]], dtype=np.float32)
    np.testing.assert_array_equal(assign_bmus(features, codebook), [0, 2, 1])


def test_transformer_is_deterministic_and_outputs_c_plus_two_features():
    rng = np.random.RandomState(7)
    recordings = [rng.normal(size=(20, 4)), rng.normal(loc=2, size=(15, 4))]
    config = ADRConfig(
        n_clusters=3,
        som_iterations=20,
        som_max_frames=100,
        random_state=11,
    )
    first = ADRTransformer(config).fit_transform(recordings)
    second = ADRTransformer(config).fit_transform(recordings)
    np.testing.assert_allclose(first, second)
    np.testing.assert_allclose(first[:, :3].sum(axis=1), 1.0)
    assert first.shape == (2, 5)
