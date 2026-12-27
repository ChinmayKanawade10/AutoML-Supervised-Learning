"""Chooses, tunes and scores a tree model. The test rows are used once, at the very end."""
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from bayes_opt import BayesianOptimization
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .cleaning import cleaning_steps, is_text, split_target

MAX_CLASSES = 20
FOLDS = 3
GIVEAWAY_SCORE = 0.95

TREE = {"max_depth": (1, 50), "min_samples_split": (2, 20), "min_samples_leaf": (1, 20)}
FOREST = {"n_estimators": (10, 100), **TREE}
BOOSTING = {"learning_rate": (0.001, 1.0), "subsample": (0.1, 1.0), **FOREST}
MODELS = {
    "classification": {DecisionTreeClassifier: TREE, RandomForestClassifier: FOREST, GradientBoostingClassifier: BOOSTING},
    "regression": {DecisionTreeRegressor: TREE, RandomForestRegressor: FOREST, GradientBoostingRegressor: BOOSTING},
}


def find_task(y):
    """Text and a few different whole numbers are classes. Everything else is a number."""
    if is_text(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    whole = (y % 1 == 0).all()
    return "classification" if whole and y.nunique() <= MAX_CLASSES else "regression"


def main_score(task, y, predicted):
    return accuracy_score(y, predicted) if task == "classification" else r2_score(y, predicted)


def all_scores(task, y, predicted):
    if task == "regression":
        return {
            "R2": r2_score(y, predicted),
            "mean absolute error": mean_absolute_error(y, predicted),
            "root mean squared error": root_mean_squared_error(y, predicted),
        }
    # Macro: every class counts the same, however rare it is
    how = {"average": "macro", "zero_division": 0}
    return {
        "accuracy": accuracy_score(y, predicted),
        "balanced accuracy": balanced_accuracy_score(y, predicted),
        "F1 (macro)": f1_score(y, predicted, **how),
        "precision (macro)": precision_score(y, predicted, **how),
        "recall (macro)": recall_score(y, predicted, **how),
    }


def make_folds(task, seed):
    kind = StratifiedKFold if task == "classification" else KFold
    return kind(FOLDS, shuffle=True, random_state=seed)


def clean_folds(task, X, y, seed):
    """Clean every fold once. The cleaning has no settings to tune, so all models can share the result."""
    out = []
    for fit, check in make_folds(task, seed).split(X, y):
        cleaning = cleaning_steps(task)
        out.append((cleaning.fit_transform(X.iloc[fit], y.iloc[fit]), y.iloc[fit],
                    cleaning.transform(X.iloc[check]), y.iloc[check]))
    return out


def fold_score(model, task, folds):
    return float(np.mean([main_score(task, yb, clone(model).fit(xa, ya).predict(xb)) for xa, ya, xb, yb in folds]))


def tune(kind, bounds, task, folds, seed, steps=(10, 10)):
    """Bayesian optimization of the cross-validated score."""
    def build(**values):
        settings = {k: float(v) if k in ("learning_rate", "subsample") else round(v) for k, v in values.items()}
        return kind(random_state=seed, **settings)

    search = BayesianOptimization(
        f=lambda **values: fold_score(build(**values), task, folds), pbounds=bounds, random_state=seed, verbose=0
    )
    search.maximize(init_points=steps[0], n_iter=steps[1])
    return build(**search.max["params"]), float(search.max["target"])


def choose_model(task, X, y, seed=42, steps=(10, 10)):
    """Pick the best of three models with default settings, then tune it. Sees training rows only."""
    folds = clean_folds(task, X, y, seed)
    scores = {kind: fold_score(kind(random_state=seed), task, folds) for kind in MODELS[task]}
    best = max(scores, key=scores.get)
    model, tuned = tune(best, MODELS[task][best], task, folds, seed, steps)
    return model, tuned, {kind.__name__: score for kind, score in scores.items()}


def beats_baseline(task, y, predicted, baseline):
    """Whether the model's errors are smaller by more than two standard errors, row by row."""
    if task == "classification":
        gain = (baseline != y).astype(float) - (predicted != y).astype(float)
    else:
        gain = (baseline - y) ** 2 - (predicted - y) ** 2
    return bool(gain.mean() > 2 * gain.std(ddof=1) / len(gain) ** 0.5)


def giveaways(task, X, y, seed=42):
    """Columns that nearly predict the target on their own. Often they were made from the target."""
    small = (DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor)(
        max_depth=6, min_samples_leaf=5, random_state=seed)
    found = {}
    for name in X.columns:
        if X[name].nunique() < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score = cross_val_score(
                make_pipeline(cleaning_steps(task, max_features=None), small), X[[name]], y, cv=make_folds(task, seed),
                scoring="balanced_accuracy" if task == "classification" else "r2",
            ).mean()
        if score >= GIVEAWAY_SCORE:
            found[name] = float(score)
    return found


@dataclass
class Result:
    task: str
    model: object
    cleaning: object
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    compared: dict
    tuned_score: float
    train_scores: dict
    test_scores: dict
    baseline_scores: dict
    baseline_answer: object
    warnings: list = field(default_factory=list)


def train(table, target, task=None, seed=42, steps=(10, 10), drop=()):
    """Run everything from the raw table to the scores, without the columns in `drop`.

    `X_train` and `X_test` in the result are cleaned.
    """
    for name in drop:
        if name == target:
            raise ValueError(f"{name!r} is the target, so it cannot be left out")
        if name not in table.columns:
            raise ValueError(f"there is no column {name!r} to leave out. The columns are: {', '.join(map(str, table.columns))}")
    with warnings.catch_warnings():
        # Both are expected: small tables have fewer features than the limit, and new categories count as rare
        warnings.filterwarnings("ignore", message="k=.* is greater than n_features")
        warnings.filterwarnings("ignore", message="Found unknown categories")
        return run_steps(table.drop(columns=list(drop)), target, task, seed, steps)


def run_steps(table, target, task, seed, steps):
    X, y = split_target(table, target)
    task = task or find_task(y)
    if task == "regression" and is_text(y):
        raise ValueError(f"the target {target!r} is text, so it cannot be predicted as a number")
    stratify = y if task == "classification" and y.value_counts().min() >= 2 else None
    raw_train, raw_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=stratify)

    model, tuned_score, compared = choose_model(task, raw_train, y_train, seed, steps)
    cleaning = cleaning_steps(task)
    X_train = cleaning.fit_transform(raw_train, y_train)
    X_test = cleaning.transform(raw_test)
    model.fit(X_train, y_train)

    predicted = model.predict(X_test)
    baseline = (DummyClassifier(strategy="most_frequent") if task == "classification" else DummyRegressor()).fit(X_train, y_train)
    simple = baseline.predict(X_test)
    notes = []
    if not beats_baseline(task, y_test.to_numpy(), predicted, simple):
        notes.append(f"The model is not clearly better than always answering {simple[0]}. Its score means little.")
    for name, score in giveaways(task, raw_train, y_train, seed).items():
        notes.append(f"The column {name!r} predicts the target almost alone ({score:.3f}). "
                     "If it is only known after the target, or was made from it, remove it and run again.")
    return Result(
        task, model, cleaning, X_train, X_test, y_train, y_test, compared, tuned_score,
        all_scores(task, y_train, model.predict(X_train)), all_scores(task, y_test, predicted),
        all_scores(task, y_test, simple), simple[0], notes,
    )
