import numpy as np
import pandas as pd
import pytest

from automl_xai import training
from automl_xai.training import MODELS, all_scores, clean_folds, find_task, giveaways, train, tune

QUICK = (2, 1)


@pytest.mark.parametrize("task, kind", [(task, kind) for task in MODELS for kind in MODELS[task]])
def test_each_model_can_be_tuned(numbers, task, kind):
    y = (numbers.a > 0).astype(int) if task == "classification" else numbers.a * 2 + numbers.b
    model, score = tune(kind, MODELS[task][kind], task, clean_folds(task, numbers, y, 0), 0, QUICK)
    assert type(model) is kind and np.isfinite(score)


def test_scores_for_more_than_two_classes():
    scores = all_scores("classification", ["a", "b", "c", "a"], ["a", "b", "a", "a"])
    assert scores["accuracy"] == 0.75 and scores["balanced accuracy"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("values, task", [
    (["high", "low", "mid"], "classification"), ([0, 1], "classification"), ([0.0, 1.0], "classification"),
    ([True, False], "classification"), (list(range(20)), "classification"), (list(range(21)), "regression"),
    ([0.5, 1.5], "regression"),
])
def test_task_is_found_from_the_target(values, task):
    assert find_task(pd.Series(values * 3)) == task


def test_the_test_rows_do_not_influence_model_or_settings(numbers, monkeypatch):
    table = numbers.assign(t=numbers.a + numbers.b)
    first = train(table, "t", steps=QUICK)
    real = training.train_test_split

    def spoiled(*args, **kwargs):
        a, b, c, d = real(*args, **kwargs)
        return a, b, c, d.sample(frac=1, random_state=1) * -50

    monkeypatch.setattr(training, "train_test_split", spoiled)
    second = train(table, "t", steps=QUICK)
    assert str(first.model) == str(second.model) and first.tuned_score == second.tuned_score
    assert first.test_scores != second.test_scores


def test_same_seed_same_result(numbers):
    table = numbers.assign(t=numbers.a + numbers.b)
    assert train(table, "t", steps=QUICK).test_scores == train(table, "t", steps=QUICK).test_scores


def test_warns_when_nothing_was_learned():
    rng = np.random.default_rng(3)
    table = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc")).assign(t=rng.random(300) < 0.06)
    assert any("not clearly better" in w for w in train(table, "t", steps=QUICK).warnings)


def test_no_warning_for_an_honest_result(numbers):
    assert train(numbers.assign(t=numbers.a + numbers.b), "t", steps=QUICK).warnings == []


def test_names_a_column_made_from_the_target(numbers):
    y = numbers.a + numbers.b
    assert list(giveaways("regression", numbers.assign(rank=y.rank()), y)) == ["rank"]


def test_text_cannot_be_a_number(numbers):
    with pytest.raises(ValueError, match="text"):
        train(numbers.assign(t=["x", "y"] * 75), "t", task="regression")


def test_left_out_columns_are_not_used(numbers):
    y = numbers.a + numbers.b
    result = train(numbers.assign(rank=y.rank(), t=y), "t", steps=QUICK, drop=["rank"])
    assert list(result.X_train) == ["a", "b", "c"] and result.warnings == []


@pytest.mark.parametrize("name, message", [("Rank", "no column 'Rank'"), ("t", "target")])
def test_a_wrong_column_to_leave_out_gives_a_message(numbers, name, message):
    with pytest.raises(ValueError, match=message):
        train(numbers.assign(t=numbers.a), "t", steps=QUICK, drop=[name])
