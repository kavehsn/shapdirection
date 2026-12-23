import numpy as np
import pytest

from shapdirection import direction


def test_linear_recovery():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(1000, 3))

    Z = (X - X.mean(axis=0)) / X.std(axis=0)

    beta = np.array([2.0, -3.0, 0.5])

    phi = Z * beta

    result = direction(X, phi)

    np.testing.assert_allclose(
        result["coefficient"].to_numpy(),
        beta,
        atol=1e-12
    )

def test_shift_invariance():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(1000, 3))

    phi = rng.normal(size=(1000, 3))

    shift = np.array([50.0, -20.0, 100.0])

    original = direction(X, phi)

    shifted = direction(X, phi + shift)

    np.testing.assert_allclose(
        original["coefficient"],
        shifted["coefficient"],
        atol=1e-12
    )

def test_monotone_recovery():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(1000, 2))

    phi = np.column_stack(
        [
            np.exp(X[:, 0]),
            -X[:, 1] ** 3
        ]
    )

    result = direction(X, phi)

    coefficients = result["coefficient"].to_numpy()

    assert coefficients[0] > 0

    assert coefficients[1] < 0


def test_constant_feature():

    X = np.ones((100, 2))

    phi = np.zeros((100, 2))

    with pytest.raises(ValueError):
        direction(X, phi)