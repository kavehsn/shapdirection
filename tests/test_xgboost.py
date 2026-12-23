import numpy as np
import pytest

import shapdirection as sd

xgb = pytest.importorskip("xgboost")


def test_xgboost_integration():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(500, 3))

    y = (
        2 * X[:, 0]
        - 3 * X[:, 1]
        + 0.5 * X[:, 2]
    )

    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=1,
        learning_rate=0.1,
        random_state=42,
        n_jobs=1
    )

    model.fit(X, y)

    result = sd.from_xgboost(model, X)

    coefficients = result["coefficient"].to_numpy()

    assert coefficients[0] > 0
    assert coefficients[1] < 0
    assert coefficients[2] > 0

    interaction_result = sd.from_xgboost(
        model,
        X,
        interactions=True
    )

    np.testing.assert_allclose(
        interaction_result.overall["coefficient"],
        coefficients,
        atol=1e-5,
        rtol=1e-5
    )