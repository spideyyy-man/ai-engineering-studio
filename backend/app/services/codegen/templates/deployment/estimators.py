"""Load a model saved by AI Engineering Studio, without needing the Studio itself.

Some models (XGBoost classifiers) are wrapped in a small helper class that
lives inside the Studio's code. A pickle remembers the module path of every
class it contains, so this file ships a copy of that helper and tells the
unpickler where to find it.

Only load model files you trust: unpickling can run code.
"""
from __future__ import annotations

import pickle
from pathlib import Path

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder


class LabelEncodedClassifier(BaseEstimator, ClassifierMixin):
    """Lets classifiers that need integer labels (e.g. XGBoost) accept and
    return the original labels, such as "yes"/"no"."""

    def __init__(self, base_estimator=None):
        self.base_estimator = base_estimator

    def fit(self, X, y, **kwargs):
        self.label_encoder_ = LabelEncoder()
        self.base_estimator.fit(X, self.label_encoder_.fit_transform(y), **kwargs)
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict(self, X):
        return self.label_encoder_.inverse_transform(self.base_estimator.predict(X).astype(int))

    def predict_proba(self, X):
        return self.base_estimator.predict_proba(X)


# Where the Studio defined these classes when the model was saved.
_STUDIO_CLASSES = {
    ("app.services.ml_studio.registry", "_LabelEncodedClassifier"): LabelEncodedClassifier,
}


class _StudioUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        return _STUDIO_CLASSES.get((module, name)) or super().find_class(module, name)


def load_model(path: str | Path):
    with open(path, "rb") as f:
        return _StudioUnpickler(f).load()
