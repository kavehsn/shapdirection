# shapdirection

Directional projection coefficients for SHAP values
and SHAP interaction values.

## Overview

SHAP values explain how individual features contribute
to a model's predictions. Their signed average, however,
need not identify the direction of a feature's effect.

shapdirection implements projection coefficients that
summarise the relationship between feature values and
their corresponding SHAP attributions.

The package provides

- Overall feature projection coefficients
- Main-effect projection coefficients
- Pairwise interaction projection coefficients
- Native integration with XGBoost

## Installation

```python
pip install shapdirection
```

For XGBoost integration

```python
pip install "shapdirection[xgboost]"
```

## Basic usage

```python
import shapdirection as sd

results = sd.direction(X, shap_values)

print(results)
```

## Interaction effects

```python
results = sd.interactions(
    X,
    shap_interaction_values
)

print(results.overall)
print(results.main)
print(results.pairwise)
```

## XGBoost

```python
results = sd.from_xgboost(
    model,
    X_test,
    interactions=True
)

print(results.pairwise)
```

## Interpretation

A positive projection coefficient indicates a positive
linear association between a standardised feature and
its corresponding SHAP attribution.

Directional recovery guarantees depend on the fitted
model and the attribution rule. The coefficients do
not generally identify causal effects.

The current release supports complete numerical features.
Rows and features must be aligned between the evaluation
data and attribution arrays.

## Reference

Salehzadeh Nobari, K., Brandi, G. and Lordan, G. (2026).

When Mean Signed SHAP Values Mislead: Recovering
the Direction of Feature Effects.

Preprint.