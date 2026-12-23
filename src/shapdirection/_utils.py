import numpy as np
import pandas as pd


def standardise(X):
    """
    Standardise features using the empirical mean and
    standard deviation with denominator N.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Evaluation data.

    Returns
    -------
    Z : numpy.ndarray
        Standardised feature matrix.
    names : list
        Feature names.
    """

    if isinstance(X, pd.DataFrame):
        names = X.columns.tolist()

        if not X.columns.is_unique:
            raise ValueError("Feature names must be unique.")

    else:
        names = None

    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional matrix.")

    n, p = X.shape

    if n < 2 or p < 1:
        raise ValueError(
            "X must contain at least two observations "
            "and one feature."
        )

    if not np.isfinite(X).all():
        raise ValueError("X contains missing or infinite values.")

    if names is None:
        names = [f"X{k + 1}" for k in range(p)]

    means = X.mean(axis=0)

    stds = X.std(axis=0, ddof=0)

    if np.any(stds == 0):
        raise ValueError(
            "Projection coefficients are undefined "
            "for constant features."
        )

    Z = (X - means) / stds

    return Z, names


def validate_attributions(values, expected_shape):
    """
    Validate SHAP values or SHAP interaction values.
    """

    if hasattr(values, "values"):
        values = values.values

    values = np.asarray(values, dtype=float)

    if values.shape != expected_shape:
        raise ValueError(
            f"Expected shape {expected_shape}, "
            f"received {values.shape}."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Attributions contain missing or infinite values."
        )

    return values