import numpy as np
import pandas as pd
import pytest

from automl_xai.cleaning import cleaning_steps, read_number, split_target


def clean(table, target="t", task="regression"):
    X, y = split_target(table, target)
    return cleaning_steps(task).fit_transform(X, y), y


@pytest.mark.parametrize("cell, number", [
    ("£12,500", 12500), ("-5.3 C", -5.3), ("7,250 km", 7250), ("3.5", 3.5), ("1.6L", 1.6), ("-£20", -20),
    ("12,50,000", 1250000), ("\t43", 43), (7, 7),
])
def test_numbers_in_text_keep_their_value(cell, number):
    assert read_number(cell) == number


@pytest.mark.parametrize("cell", ["A1", "2024-05-01", "10-20", "?", "", "3,5"])
def test_other_text_is_not_a_number(cell):
    assert np.isnan(read_number(cell))


def test_labels_are_not_changed_apart_from_spaces():
    table = pd.DataFrame({"a": range(6), "t": ["ckd", "ckd\t", "notckd", "ckd", "notckd", "notckd"]})
    _, y = split_target(table, "t")
    assert list(y) == ["ckd", "ckd", "notckd", "ckd", "notckd", "notckd"]


def test_a_row_without_a_target_is_left_out_and_not_invented():
    table = pd.DataFrame({"a": np.arange(10.0), "t": np.arange(10.0) * 3})
    table.loc[4, "t"] = np.nan
    X, y = split_target(table, "t")
    assert len(X) == len(y) == 9 and 4.0 not in set(X["a"])


def test_rows_stay_together_after_a_duplicate():
    table = pd.DataFrame({"a": [1, 1, 2, 3, 4, 5], "c": list("xxyzxy"), "t": [1.5, 1.5, 2.5, 3.5, 4.5, 5.5]})
    out, y = clean(table)
    assert len(out) == len(y) == 5 and not out.isna().any().any()
    assert list(out["c_x"]) == [1, 0, 0, 1, 0]


def test_a_table_of_numbers_with_gaps():
    table = pd.DataFrame({"a": np.arange(20.0), "b": np.arange(20.0) ** 2, "t": np.arange(20.0)})
    table.loc[[3, 7], "a"] = np.nan
    assert not clean(table)[0].isna().any().any()


def test_text_with_many_values_becomes_few_columns(numbers):
    table = numbers.assign(city=[f"city{i % 40}" for i in range(150)], t=numbers.a)
    out, _ = clean(table)
    assert all(pd.api.types.is_numeric_dtype(out[c]) for c in out) and out.shape[1] <= 11


def test_a_category_that_was_never_seen_before(numbers):
    X, y = split_target(numbers.assign(g=["x", "y", "z"] * 50, t=numbers.a), "t")
    steps = cleaning_steps("regression").fit(X, y)
    assert not steps.transform(X.head(2).assign(g="new")).isna().any().any()


def test_known_scales_keep_their_order():
    table = pd.DataFrame({"size": ["Low", "high", "medium", "low"] * 5, "t": np.arange(20.0)})
    assert list(clean(table)[0]["size"][:4]) == [1, 3, 2, 1]


def test_columns_to_drop_are_found_in_any_spelling_and_the_year_stays():
    table = pd.DataFrame({"Row ID": [1, 2], "customer_id": [3, 4], "Year": [2018, 2019], "id": [1, 0]})
    assert list(split_target(table, "id")[0]) == ["Year"]


def test_the_table_of_the_caller_is_not_changed():
    table = pd.DataFrame({"id": [1, 2, 3], "g": [" x", "y", "y"], "t": [1, 2, 3]})
    before = table.copy()
    clean(table)
    pd.testing.assert_frame_equal(table, before)


def test_nothing_is_learned_from_rows_it_was_not_fitted_on(numbers):
    X, y = split_target(numbers.assign(t=numbers.a), "t")
    steps = cleaning_steps("regression").fit(X[:100], y[:100])
    first = steps.transform(X[:5].assign(b=np.nan))
    X.iloc[100:] = 1e6
    again = cleaning_steps("regression").fit(X[:100], y[:100]).transform(X[:5].assign(b=np.nan))
    pd.testing.assert_frame_equal(first, again)


def test_a_wrong_target_name_lists_the_columns():
    with pytest.raises(ValueError, match="price"):
        split_target(pd.DataFrame({"price": [1, 2]}), "Price")
