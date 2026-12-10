"""Tests of the synthetic data generator's noise_scale (synthetic_data.py)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from synthetic_data import GeneratorConfig, WarpedKSinusoidal, generate_dataset, load_dataset


@pytest.mark.parametrize("nu", [0.05, 0.3, 2.0])
def test_noise_scale_scales_only_the_gaussian_noise(nu):
    base = GeneratorConfig()
    g1 = WarpedKSinusoidal.from_seed(base, 0)
    g2 = WarpedKSinusoidal.from_seed(dataclasses.replace(base, noise_scale=nu), 0)
    for k in g1.params:                                      # same random draws
        assert np.array_equal(g1.params[k], g2.params[k]), k
    x = np.random.default_rng(1).uniform(-1, 1, (7, base.n_x))
    assert np.allclose(g2.mixture_weights(x), g1.mixture_weights(x))
    assert np.allclose(g2.component_means(x), g1.component_means(x))
    assert np.allclose(g2.component_covariances(x), nu ** 2 * g1.component_covariances(x))
    # same rng stream: same regimes, and u - mu is scaled by nu
    _, l1 = g1.sample(x, 30, np.random.default_rng(2), return_latent=True)
    _, l2 = g2.sample(x, 30, np.random.default_rng(2), return_latent=True)
    assert np.array_equal(l1["regime"], l2["regime"])
    mu = np.take_along_axis(g1.component_means(x), l1["regime"][..., None], axis=1)
    assert np.allclose(l2["u"] - mu, nu * (l1["u"] - mu))


def test_default_noise_scale_reproduces_the_recorded_data():
    """noise_scale = 1 leaves the generator unchanged: data/synthetic_ksin.npz (made before the option existed)
    is regenerated exactly."""
    path = Path(__file__).resolve().parents[1] / "data" / "synthetic_ksin.npz"
    if not path.exists():
        pytest.skip("data/synthetic_ksin.npz not generated")
    splits, gen, data_config = load_dataset(path)
    assert gen.config.noise_scale == 1.0
    new, _ = generate_dataset(GeneratorConfig(), data_config)
    for name, (x, c) in splits.items():
        assert np.array_equal(new[name][0], x) and np.array_equal(new[name][1], c), name


def test_noise_scale_must_be_positive():
    with pytest.raises(ValueError):
        GeneratorConfig(noise_scale=0.0)
