import numpy as np
import pandas as pd
import pytest

from automl_xai.explain import lime_values, save_plots, shap_values
from automl_xai.training import MODELS

CASES = [(kind, n) for kind in MODELS["classification"] for n in (2, 6)] + [(kind, 0) for kind in MODELS["regression"]]


def fitted(kind, n, X):
    y = pd.qcut(X.a, n, labels=[f"class{i}" for i in range(n)]).astype(str) if n else X.a * 2 + X.b
    model = kind(random_state=0, max_depth=3)
    return model.fit(X, y)


@pytest.mark.parametrize("kind, n", CASES)
def test_shap_adds_up_to_the_prediction(numbers, kind, n):
    model, X = fitted(kind, n, numbers), numbers.head(8)
    found = shap_values(model, X, numbers)
    assert found.values.shape == (8, 3)
    total = found.values.sum(1) + found.base_values
    if not n:
        expected = model.predict(X)
    elif n == 2 and hasattr(model, "learning_rate"):
        expected = np.abs(model.decision_function(X))  # log odds of the predicted class are never negative
    else:
        expected = model.predict_proba(X).max(1)
    np.testing.assert_allclose(total, expected, atol=1e-3)


@pytest.mark.parametrize("kind, n", CASES)
def test_lime_explains_the_predicted_class(numbers, kind, n):
    model = fitted(kind, n, numbers)
    explanation, label = lime_values(model, numbers, numbers.iloc[3])
    pairs = explanation.as_list() if label is None else explanation.as_list(label=label)
    assert len(pairs) == 3
    if n:
        assert model.classes_[label] == model.predict(numbers.iloc[[3]])[0]


@pytest.mark.parametrize("n", [0, 2, 6])
def test_plots_are_saved(numbers, tmp_path, n):
    kind = list(MODELS["classification" if n else "regression"])[0]
    files = save_plots(fitted(kind, n, numbers), numbers, numbers.head(20), tmp_path, rows=1)
    assert all(f.stat().st_size > 1000 for f in files) and len(files) == (3 if n > 2 else 5)
