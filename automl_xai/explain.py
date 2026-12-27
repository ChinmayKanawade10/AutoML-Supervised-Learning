"""Explains predictions with SHAP and LIME."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import GradientBoostingClassifier

SLOW_ROWS = 50  # for the one model that SHAP can only explain by trying out many inputs


def shap_values(model, X, background, toward=None):
    """One SHAP value per row and feature.

    For a classifier, the values say what speaks for one class: the predicted one, or `toward`.
    """
    if not hasattr(model, "classes_"):
        return shap.Explainer(model)(X)
    if isinstance(model, GradientBoostingClassifier) and len(model.classes_) > 2:
        # SHAP's fast method for trees covers this model for two classes only
        X = X.head(SLOW_ROWS)
        sample = background.sample(min(SLOW_ROWS, len(background)), random_state=0)
        found = shap.Explainer(model.predict_proba, sample, seed=0)(X)
    else:
        found = shap.Explainer(model)(X)
    classes = list(model.classes_)
    wanted = [classes.index(c) for c in (model.predict(X) if toward is None else [toward] * len(X))]
    rows = np.arange(len(X))
    base = np.asarray(found.base_values)
    if found.values.ndim == 3:
        values, base = found.values[rows, :, wanted], np.broadcast_to(base, (len(X), len(classes)))[rows, wanted]
    else:
        # Boosting with two classes gives one value, which speaks for the second class
        sign = np.where(np.array(wanted) == 1, 1.0, -1.0)
        values, base = found.values * sign[:, None], np.broadcast_to(base.reshape(-1), (len(X),)) * sign
    return shap.Explanation(values, base, X.to_numpy(), feature_names=list(X.columns))


def lime_values(model, X_train, row, seed=42):
    """LIME's explanation of one row, as (explanation, label). The label is None for regression."""
    names = list(X_train.columns)

    def table(rows):
        return pd.DataFrame(rows, columns=names)

    common = {"feature_names": names, "random_state": seed}
    if not hasattr(model, "classes_"):
        explainer = LimeTabularExplainer(X_train.to_numpy(), mode="regression", **common)
        return explainer.explain_instance(row.to_numpy(), lambda r: model.predict(table(r))), None
    explainer = LimeTabularExplainer(
        X_train.to_numpy(), mode="classification", class_names=[str(c) for c in model.classes_], **common)
    label = list(model.classes_).index(model.predict(row.to_frame().T)[0])
    return explainer.explain_instance(row.to_numpy(), lambda r: model.predict_proba(table(r)), labels=(label,)), label


def save(path):
    plt.savefig(path, bbox_inches="tight", dpi=120)
    plt.close("all")
    return path


def save_plots(model, X_train, X_test, folder, rows=3, overview_rows=200):
    """Overview plots for the test rows, and a SHAP and a LIME plot for each of the first rows."""
    folder.mkdir(parents=True, exist_ok=True)
    classes = getattr(model, "classes_", None)
    many = classes is not None and len(classes) > 2
    overview = shap_values(model, X_test.head(overview_rows), X_train, toward=None if classes is None or many else classes[1])
    shap.plots.bar(overview, show=False)
    files = [save(folder / "shap_bar.png")]
    if not many:  # with several classes, a sign has no single meaning across rows
        shap.plots.beeswarm(overview, show=False)
        files.append(save(folder / "shap_beeswarm.png"))
        shap.plots.heatmap(overview, instance_order=np.argsort(overview.values.sum(1)), show=False)
        files.append(save(folder / "shap_heatmap.png"))

    first = X_test.head(rows)
    local = shap_values(model, first, X_train)
    for i in range(len(first)):
        predicted = model.predict(first.iloc[[i]])[0]
        title = f"Test row {i + 1}, predicted: {predicted:.4g}" if classes is None else f"Test row {i + 1}, predicted class: {predicted}"
        shap.plots.waterfall(local[i], show=False)
        plt.title(title)
        files.append(save(folder / f"row{i + 1}_shap.png"))
        explanation, label = lime_values(model, X_train, first.iloc[i])
        explanation.as_pyplot_figure() if label is None else explanation.as_pyplot_figure(label=label)
        plt.title(title)
        files.append(save(folder / f"row{i + 1}_lime.png"))
    return files
