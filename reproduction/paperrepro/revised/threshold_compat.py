"""Prediction-only Fairlearn/pandas dtype compatibility, without retraining changes.

Fairlearn0.15 initializes its interpolation output from base-score dtype. With
float32 scores, pandas3 rejects assigning float64 randomized policy values.
Promote already-computed scores to float64 after predict_proba, preserving all
float32 values exactly. Do not cast input features, refit estimators, alter
thresholds/interpolation weights, or change policy randomization.
"""
from functools import wraps
import numpy as np

COMPATIBILITY_ID = "fairlearn015-pandas3-probability-output-float64-v1"


class Float64ProbabilityEstimator:
    """A fitted estimator view that preserves scores while widening their dtype."""
    def __init__(self, estimator):
        self.estimator = estimator

    @property
    def classes_(self):
        return self.estimator.classes_

    def predict_proba(self, X):
        return np.asarray(self.estimator.predict_proba(X), dtype=np.float64)

    def predict(self, X):
        return self.estimator.predict(X)


def adapt_fitted_threshold(model):
    """Adapt only the fitted interpolation estimator; original base stays intact."""
    interpolation = model.post.interpolated_thresholder_
    if not isinstance(interpolation.estimator_, Float64ProbabilityEstimator):
        interpolation.estimator_ = Float64ProbabilityEstimator(interpolation.estimator_)
    return model


def install_threshold_float64_compat():
    """Idempotent CLI hook around the unchanged original trainer's return value."""
    from .. import _orig_binary as B
    if getattr(B.train_threshold, "_probability_output_compat", None) == COMPATIBILITY_ID:
        return
    original = B.train_threshold

    @wraps(original)
    def train_threshold_compatible(*args, **kwargs):
        return adapt_fitted_threshold(original(*args, **kwargs))

    train_threshold_compatible._probability_output_compat = COMPATIBILITY_ID
    B.train_threshold = train_threshold_compatible
