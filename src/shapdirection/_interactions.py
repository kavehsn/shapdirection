from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._utils import standardise, validate_attributions
from ._projection import direction


@dataclass
class InteractionResult:
    """
    Container for SHAP projection results.
    """

    overall: pd.DataFrame
    main: pd.DataFrame
    pairwise: pd.DataFrame

def interactions(X, shap_interaction_values):
    """
    Compute overall, main-effect and pairwise SHAP
    projection coefficients.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Evaluation features.

    shap_interaction_values : array-like
        Symmetric SHAP interaction tensor of shape
        (n_samples, n_features, n_features).

    Returns
    -------
    InteractionResult
        Overall, main-effect and pairwise coefficients.

    Notes
    -----
    Implements Equations (3.18) and (3.19).
    """

    Z, names = standardise(X)

    n, p = Z.shape

    Phi = validate_attributions(
        shap_interaction_values,
        (n, p, p)
    )

    # Check symmetry

    if not np.allclose(
        Phi,
        Phi.swapaxes(1, 2),
        rtol=1e-5,
        atol=1e-6
    ):
        raise ValueError(
            "The SHAP interaction tensor must be symmetric."
        )

    # Recover ordinary SHAP values

    phi = Phi.sum(axis=2)

    overall = direction(X, phi)

    # Extract diagonal attributions

    diagonal = np.diagonal(
        Phi,
        axis1=1,
        axis2=2
    )

    # Main-effect projection coefficients

    main_coefficients = np.mean(
        Z * (diagonal - diagonal.mean(axis=0)),
        axis=0
    )

    main = pd.DataFrame(
        {
            "main_coefficient": main_coefficients
        },
        index=pd.Index(names, name="feature")
    )

    # Initialise the interaction matrix

    B = np.full((p, p), np.nan)

    # Compute upper triangular elements

    for j in range(p):

        for k in range(j + 1, p):

            W = Z[:, j] * Z[:, k]

            W_centred = W - W.mean()

            interaction = Phi[:, j, k]

            interaction_centred = (
                interaction - interaction.mean()
            )

            denominator = np.dot(
                W_centred,
                W_centred
            )

            if denominator == 0:
                continue

            numerator = np.dot(
                interaction_centred,
                W_centred
            )

            coefficient = 2 * numerator / denominator

            B[j, k] = coefficient
            B[k, j] = coefficient

    pairwise = pd.DataFrame(
        B,
        index=names,
        columns=names
    )

    return InteractionResult(
        overall=overall,
        main=main,
        pairwise=pairwise
    )