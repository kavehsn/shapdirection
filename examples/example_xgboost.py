import numpy as np
import pandas as pd
import xgboost as xgb

import shapdirection as sd


rng = np.random.default_rng(42)

n = 5000

X = pd.DataFrame(
    rng.normal(size=(n, 4)),
    columns=[
        "Temperature",
        "Humidity",
        "Wind",
        "Rainfall"
    ]
)

y = (
    2 * X["Temperature"]
    - 3 * X["Humidity"]
    + 0.5 * X["Wind"]
    - X["Rainfall"]
    + 2 * X["Temperature"] * X["Wind"]
    + rng.normal(scale=0.2, size=n)
)

X_train = X.iloc[:4000]
X_test = X.iloc[4000:]

y_train = y.iloc[:4000]

model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    random_state=42
)

model.fit(X_train, y_train)

results = sd.from_xgboost(
    model,
    X_test,
    interactions=True
)

print("Overall projection coefficients")
print(results.overall.round(3))

print("\nMain-effect projection coefficients")
print(results.main.round(3))

print("\nInteraction projection coefficients")
print(results.pairwise.round(3))