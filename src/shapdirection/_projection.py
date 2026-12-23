import numpy as np
import pandas as pd

from ._utils import standardise, validate_attributions


def direction(X, shap_values):
    """
    Compute SHAP projection coefficients.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Evaluation features.

    shap_values : array-like of shape (n_samples, n_features)
        Individual SHAP attributions, excluding the bias term.

    Returns
    -------
    pandas.DataFrame
        Feature importance, projection coefficients and
        their corresponding signs.

    Notes
    -----
    Implements Equation (3.7) of Salehzadeh Nobari,
    Brandi and Lordan (2026).
    """

    Z, names = standardise(X)

    phi = validate_attributions(shap_values, Z.shape)

    phi_centred = phi - phi.mean(axis=0)

    coefficients = np.mean(
        Z * phi_centred,
        axis=0
    )

    importance = np.mean(
        np.abs(phi),
        axis=0
    )

    signs = np.select(
        [
            coefficients > 0,
            coefficients < 0
        ],
        [
            "Positive",
            "Negative"
        ],
        default="Zero"
    )

    return pd.DataFrame(
        {
            "mean_abs_shap": importance,
            "coefficient": coefficients,
            "direction": signs
        },
        index=pd.Index(names, name="feature")
    )