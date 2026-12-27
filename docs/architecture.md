# Architecture

One table goes in, and a scored and explained model comes out. The order of the steps follows from one rule: nothing that learns from data may see the test rows before the final score.

## Overview

```mermaid
flowchart LR
    M["Command<br/>__main__.py"] --> T["Train and score<br/>training.py"]
    M --> E["Explain<br/>explain.py"]
    T --> C["Clean<br/>cleaning.py"]
    T -- "model, cleaned rows" --> E
```

| Part | File | Job | Must not do |
|---|---|---|---|
| Command | `automl_xai/__main__.py` | Reads the CSV file, prints the scores, says where the plots are | Change data |
| Training | `automl_xai/training.py` | Finds the task, splits, compares, tunes, scores, warns | Look at the test rows before the end |
| Cleaning | `automl_xai/cleaning.py` | Turns a raw table into numbers | Learn from rows it was not fitted on |
| Explanations | `automl_xai/explain.py` | SHAP and LIME, for any of the six models | Change the model |

## One table, step by step

The kidney data as an example: 400 rows, 26 columns, 1009 empty cells.

1. **`split_target`** takes the column `classification` away first, so that the cleaning cannot touch the labels. It trims spaces, which turns two labels `ckd` with a hidden tab into `ckd`. It drops the column `id`, rows without a label, and repeated rows.
2. **`find_task`** sees text and decides on classification.
3. **The split** keeps 80 rows aside, with the same share of each class.
4. **`ReadColumns`** looks at the 320 training rows and decides what each column holds. `pcv` is stored as text because of a few cells like `?`, but at least 90% of its cells are numbers, so it becomes a number. `appet` holds good and poor, which are in the list of ordered words.
5. **Gaps** in numbers are filled from the five most similar rows, and gaps in text with the most common value. Text becomes one column per value, at most eight, with rare values grouped together.
6. **`SelectKBest`** keeps the 11 features that are most related to the target.
7. **`choose_model`** compares a decision tree, a random forest and gradient boosting with 3-fold cross-validation, and tunes the best one in 20 steps. Steps 4 to 6 are fitted again inside each fold.
8. **The score** on the 80 test rows is computed once, next to the score of always giving the most common answer.
9. **`save_plots`** explains the test rows.

## Rules that always hold

| Rule | Enforced by | Test |
|---|---|---|
| Labels leave the cleaning as they came, apart from outer spaces | The target is split off first | `test_labels_are_not_changed_apart_from_spaces` |
| A row keeps its values together | Cleaning works by column inside one scikit-learn pipeline | `test_rows_stay_together_after_a_duplicate` |
| The test rows do not choose the model or its settings | `choose_model` only gets training rows | `test_the_test_rows_do_not_influence_model_or_settings` |
| SHAP values add up to the prediction | `shap_values` picks the column and sign of the explained class | `test_shap_adds_up_to_the_prediction` |

## Failures

| What fails | What the user sees |
|---|---|
| The file or the target column does not exist | One line that starts with `Error:`, with the list of columns |
| Every feature is empty or constant | `no usable feature is left` |
| The model is not clearly better than the simplest answer | The scores, and a warning |
| One column almost gives the answer away | The scores, and a warning that names the column |

## Decisions

### Cleaning is a pipeline, not a list of functions

The first versions changed the whole table step by step, before the split and with the target still in it. That lost the kidney labels and mixed up rows. A scikit-learn pipeline is fitted on the training rows and then only applied. The price is that one has to know scikit-learn's rules to extend it.

### One tuning function for six models

Models and search ranges are one table in `training.py`. Before, each model had its own copy of the tuning code, and two of the six copies had an error that the others did not have.

### Three folds, 20 steps

Enough to compare models on small tables, and still quick on a laptop with two cores. The scores in [results/summary.md](../results/summary.md) show that more tuning is not where the gain is.

### SHAP with two methods

Trees have a fast and exact method. It does not support gradient boosting with more than two classes, so there SHAP tries out many inputs instead, for at most 50 rows.

## What would change at ten times the size

Filling gaps from similar rows comes first. It compares every row that has a gap with the training rows, so its time grows with the square of the table. Filling with the median would be the smallest change.
