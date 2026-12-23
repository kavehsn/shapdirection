import numpy as np

from shapdirection import interactions


def test_bilinear_recovery():

    X = np.array([
        [-1.0, -1.0],
        [-1.0,  1.0],
        [ 1.0, -1.0],
        [ 1.0,  1.0]
    ])

    Phi = np.zeros((4, 2, 2))

    Phi[:, 0, 0] = 2 * X[:, 0]

    Phi[:, 1, 1] = -3 * X[:, 1]

    Phi[:, 0, 1] = 2 * X[:, 0] * X[:, 1]

    Phi[:, 1, 0] = Phi[:, 0, 1]

    result = interactions(X, Phi)

    np.testing.assert_allclose(
        result.main["main_coefficient"],
        [2.0, -3.0],
        atol=1e-12
    )

    np.testing.assert_allclose(
        result.pairwise.iloc[0, 1],
        4.0,
        atol=1e-12
    )

    np.testing.assert_allclose(
        result.pairwise.iloc[1, 0],
        4.0,
        atol=1e-12
    )

def test_correlated_interaction():

    rng = np.random.default_rng(42)

    X = rng.multivariate_normal(
        mean=[0, 0],
        cov=[[1, 0.8], [0.8, 1]],
        size=1000
    )

    Z = (X - X.mean(axis=0)) / X.std(axis=0)

    Phi = np.zeros((1000, 2, 2))

    W = Z[:, 0] * Z[:, 1]

    Phi[:, 0, 1] = 1.5 * W + 7.0

    Phi[:, 1, 0] = Phi[:, 0, 1]

    result = interactions(X, Phi)

    np.testing.assert_allclose(
        result.pairwise.iloc[0, 1],
        3.0,
        atol=1e-12
    )