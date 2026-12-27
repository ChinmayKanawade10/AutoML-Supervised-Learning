"""From a raw table to numbers a model can use.

`split_target` is applied to the whole table and learns nothing from it. Everything that does learn
from data is in `cleaning_steps`, which is fitted on training rows only.
"""
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

MAX_FEATURES = 11
MAX_CATEGORIES = 8
NUMBER_SHARE = 0.9  # a text column is read as numbers if at least this share of its cells are numbers

# Compared without case, spaces and separators, so "Customer ID" and "customer_id" are the same.
# Years are kept, because they often matter.
NAMES_TO_DROP = {
    "id", "index", "serialnumber", "address", "href", "timestamp", "creationdate", "lastupdateddate",
    "version", "checksum", "rowid", "recordid", "customerid", "clientid", "accountid", "transactionid",
    "email", "phonenumber", "website", "fax", "ipaddress", "macaddress", "socialsecuritynumber",
    "driverslicense",
}

ORDERED_WORDS = {
    "low": 1, "medium": 2, "moderate": 2, "high": 3,
    "high school diploma": 1, "associate's degree": 2, "bachelor's degree": 3, "master's degree": 4,
    "doctorate degree": 5,
    "low income": 1, "middle income": 2, "high income": 3,
    "very dissatisfied": 1, "dissatisfied": 2, "neutral": 3, "satisfied": 4, "very satisfied": 5,
    "strongly disagree": 1, "disagree": 2, "neither agree nor disagree": 3, "agree": 4, "strongly agree": 5,
    "entry-level": 1, "mid-level": 2, "senior-level": 3, "executive-level": 4,
    "mild": 1, "severe": 3,
    "cold": 1, "warm": 2, "hot": 3, "very hot": 4,
    "very unlikely": 1, "unlikely": 2, "likely": 4, "very likely": 5,
    "no pain": 1, "mild pain": 2, "moderate pain": 3, "severe pain": 4, "extreme pain": 5,
    "very unlikely to recommend": 1, "unlikely to recommend": 2, "likely to recommend": 4,
    "very likely to recommend": 5,
    "poor quality": 1, "fair quality": 2, "good quality": 3, "very good quality": 4, "excellent quality": 5,
    "very poor": 1, "poor": 2, "average": 3, "good": 4, "excellent": 5,
    "very difficult": 1, "difficult": 2, "easy": 4, "very easy": 5,
    "very unlikely to churn": 1, "unlikely to churn": 2, "likely to churn": 4, "very likely to churn": 5,
    "not satisfied": 1, "slightly satisfied": 2, "moderately satisfied": 3, "extremely satisfied": 5,
    "low risk": 1, "moderate risk": 2, "high risk": 3,
    "below expectations": 1, "meeting expectations": 2, "exceeding expectations": 3,
}

# One number per cell, with an optional currency sign in front and a unit behind: "£12,500", "-5.3 C".
# A cell such as "A1" or "2024-05-01" is not a number.
NUMBER = re.compile(
    r"(?P<sign>[+-]?)\s*[£$€₹]?\s*(?P<digits>\d{1,3}(?:,\d{2,3})*,\d{3}(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)[^\d,.]*"
)


def is_text(column):
    return not pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_datetime64_any_dtype(column)


def trim(column):
    return column.map(lambda v: v.strip() if isinstance(v, str) else v)


def read_number(cell):
    if isinstance(cell, (int, float)):
        return float(cell)
    found = NUMBER.fullmatch(str(cell).strip())
    if not found:
        return np.nan
    return float(found["sign"] + found["digits"].replace(",", ""))


def holds_numbers(column):
    cells = column.dropna()
    return len(cells) > 0 and cells.map(read_number).notna().mean() >= NUMBER_SHARE


def split_target(table, target):
    """Return the features and the target. Rows without a target and repeated rows are left out."""
    if target not in table.columns:
        raise ValueError(f"there is no column {target!r}. The columns are: {', '.join(map(str, table.columns))}")
    drop = [c for c in table.columns if c != target and re.sub(r"[^a-z0-9]", "", str(c).lower()) in NAMES_TO_DROP]
    table = table.drop(columns=drop).replace([np.inf, -np.inf], np.nan)
    for name in table.columns:
        if is_text(table[name]):
            table[name] = trim(table[name])
    if is_text(table[target]) and holds_numbers(table[target]):
        table[target] = table[target].map(read_number).astype(float)
    table = table.dropna(subset=[target]).drop_duplicates().reset_index(drop=True)
    if table[target].nunique() < 2:
        raise ValueError(f"the target {target!r} needs at least two different values")
    return table.drop(columns=target), table[target]


class ReadColumns(TransformerMixin, BaseEstimator):
    """Decides per column whether it holds numbers, ordered words or categories. Drops constant columns."""

    def fit(self, X, y=None):
        self.kinds_ = {}
        for name in X.columns:
            column = X[name]
            if column.nunique() < 2:
                continue
            if not is_text(column):
                kind = "number"
            elif holds_numbers(column):
                kind = "number in text"
            elif all(str(v).lower() in ORDERED_WORDS for v in column.dropna().unique()):
                kind = "ordered"
            else:
                kind = "category"
            self.kinds_[name] = kind
        if not self.kinds_:
            raise ValueError("no usable feature is left: every column is empty or constant")
        return self

    def transform(self, X):
        out = {}
        for name, kind in self.kinds_.items():
            column = X[name]
            if kind == "number in text":
                column = column.map(read_number)
            elif kind == "ordered":
                column = column.map(lambda v: ORDERED_WORDS.get(str(v).lower(), np.nan))
            if kind == "category":
                out[name] = column.map(lambda v: v if pd.isna(v) else str(v)).astype(object).where(column.notna(), np.nan)
            elif pd.api.types.is_datetime64_any_dtype(column):
                out[name] = column.map(lambda v: v.timestamp() if pd.notna(v) else np.nan).astype(float)
            else:
                out[name] = column.astype(float)
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.kinds_), dtype=object)


def cleaning_steps(task, max_features=MAX_FEATURES):
    """The part of the cleaning that learns from data. Fit it on training rows only."""
    categories = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(
            drop="if_binary", handle_unknown="infrequent_if_exist", max_categories=MAX_CATEGORIES,
            min_frequency=0.01, sparse_output=False,
        ),
    )
    columns = ColumnTransformer(
        [
            ("numbers", KNNImputer(n_neighbors=5), make_column_selector(dtype_include="number")),
            ("categories", categories, make_column_selector(dtype_exclude="number")),
        ],
        verbose_feature_names_out=False,
    )
    score = f_classif if task == "classification" else f_regression
    keep = SelectKBest(score, k=max_features) if max_features else "passthrough"
    return make_pipeline(ReadColumns(), columns, keep).set_output(transform="pandas")
