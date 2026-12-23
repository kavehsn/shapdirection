"""
Directional summaries of SHAP values.

Individual, main-effect and interaction
projection coefficients.
"""

from ._projection import direction

from ._interactions import (
    interactions,
    InteractionResult
)

from ._xgboost import from_xgboost


__all__ = [
    "direction",
    "interactions",
    "InteractionResult",
    "from_xgboost"
]