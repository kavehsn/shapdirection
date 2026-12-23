from ._projection import direction
from ._interactions import interactions as compute_interactions


def from_xgboost(
    model,
    X,
    *,
    interactions=False,
    output=0,
    iteration_range=None
):
    """
    Compute SHAP directional summaries from an XGBoost model.

    Parameters
    ----------
    model : xgboost.Booster or fitted XGBoost estimator
        Fitted tree-based XGBoost model.

    X : array-like
        Evaluation features.

    interactions : bool, default=False
        Whether to compute interaction coefficients.

    output : int, default=0
        Output group or class index.

    iteration_range : tuple or None
        Optional range of boosting iterations.

    Returns
    -------
    pandas.DataFrame or InteractionResult
    """

    try:
        import xgboost as xgb

    except ImportError as exc:
        raise ImportError(
            "Install XGBoost using "
            "'pip install shapdirection[xgboost]'."
        ) from exc

    if isinstance(model, xgb.Booster):
        booster = model

    elif hasattr(model, "get_booster"):
        booster = model.get_booster()

    else:
        raise TypeError(
            "Expected a fitted XGBoost model."
        )

    data = xgb.DMatrix(X)

    if iteration_range is None:

        best_iteration = getattr(
            booster,
            "best_iteration",
            None
        )

        if best_iteration is None:
            iteration_range = (0, 0)

        else:
            iteration_range = (0, best_iteration + 1)

    if interactions:

        values = booster.predict(
            data,
            pred_interactions=True,
            strict_shape=True,
            iteration_range=iteration_range
        )

        if not 0 <= output < values.shape[1]:
            raise ValueError("Invalid output group.")

        Phi = values[:, output, :-1, :-1]

        return compute_interactions(X, Phi)

    values = booster.predict(
        data,
        pred_contribs=True,
        strict_shape=True,
        iteration_range=iteration_range
    )

    if not 0 <= output < values.shape[1]:
        raise ValueError("Invalid output group.")

    phi = values[:, output, :-1]

    return direction(X, phi)