# How this project developed

The current version is the package [`automl_xai`](../automl_xai). These notebooks came before it. They are kept as they were, with their saved output, and the package does not use them.

They were written in Google Colab, ask for input while running, and read CSV files by bare name, so they do not run from this folder. Two of them (cleaning v3 and v7) contain a cell with a syntax error.

`data/` holds two files that only these notebooks used: `regression_data.csv`, and `dp_data.csv`, which has the same 1000 rows and 25 columns as the `dp_data1.csv` that the cleaning notebooks ask for. `pipeline/early_draft.txt` is a shorter text copy of the pipeline.

## The pipeline

| Version | What changed | Recorded result |
|---|---|---|
| [1: choose and tune](pipeline/v1_choose_and_tune.ipynb) | Finds out whether the task is classification or regression, compares three tree models, tunes the best one | none, the last cell printed "No model selected" |
| [2: with cleaning](pipeline/v2_with_cleaning.ipynb) | Adds the cleaning functions from cleaning v7 | none saved |
| [3: with feature selection and scores](pipeline/v3_with_feature_selection_and_scores.ipynb) | Keeps the 11 best features, compares models on a sample of 3333 rows, prints training and test scores | R² 0.0001 on `regression_data.csv`, in 387 seconds |
| [4: with explanations](pipeline/v4_with_explanations.ipynb) | Adds SHAP and LIME | R² 0.9593 on the power plant data |
| Current | A package with tests. Classification works as well, and the test rows no longer choose the settings | see the main README |

[Model choice only](pipeline/model_choice_only.ipynb) is a separate trial of comparing models on larger data.

## The cleaning

| Version | What it tries |
|---|---|
| [1: compare techniques](cleaning/v1_compare_techniques.ipynb) | One function per technique, and a loop meant to find the best one by cross-validation |
| [2: cleaning classes](cleaning/v2_cleaning_classes.ipynb) | One class per task: duplicates, gaps, outliers, scaling, encoding. Ends with a draft of a neural network that picks the model |
| [3: classes and model search](cleaning/v3_classes_and_model_search.ipynb) | The same classes, followed by a random search over models |
| [4: auto cleaner with outliers](cleaning/v4_auto_cleaner_with_outliers.ipynb) | One class for everything, tried on the kidney data. Removing outliers cost 39 of 400 rows |
| [5: auto cleaner, shorter](cleaning/v5_auto_cleaner_shorter.ipynb) | The same idea with less code |
| [6: settings in one place](cleaning/v6_settings_in_one_place.ipynb) | The steps are chosen in one dictionary |
| [7: plain functions](cleaning/v7_plain_functions.ipynb) | Plain functions instead of classes, and no outlier removal. The pipeline used these from version 2 on |

## The tuning

| Notebook | What it does |
|---|---|
| [1: grid and Bayesian draft](tuning/v1_grid_and_bayesian_draft.ipynb) | Both searches written down, support vector machines included |
| [2: grid search, squared error](tuning/v2_grid_search_squared_error.ipynb) | Grid search on the power plant and breast cancer data |
| [3: grid search, R²](tuning/v3_grid_search_r2.ipynb) | The same with R² as score |
| [4: Bayesian](tuning/v4_bayesian.ipynb) | Bayesian optimization on the same two datasets |
| [Comparison, regression](tuning/compare_regression.ipynb) | Both searches with run times, on the Audi prices |
| [Comparison, classification](tuning/compare_classification.ipynb) | Both searches with run times |

## The explanations

[First try](explanations/first_try.ipynb), then one notebook each for [regression](explanations/regression.ipynb), [two classes](explanations/two_classes.ipynb) and [several classes](explanations/several_classes.ipynb). The last two train a regression tree on the class labels. SHAP and LIME stopped with an error for real classifiers at that time.

## Numbers not to rely on

- **Accuracy 0.94 on the stroke data** (comparison, classification) is what always answering "no stroke" gives on that split.
- **Grid search against Bayesian optimization** in the same notebook was saved with different datasets: wine quality for one, stroke for the other.
- **R² 0.999 on the Audi prices** (comparison, regression) uses columns that were made from the price, such as `PriceRank`.
- **Scores of the Bayesian searches** in tuning 4, both comparisons and the pipeline come from the same rows that chose the settings.
- **`thyroid_cancer_data.csv`** in these notebooks is the breast cancer dataset. It is now called `breast_cancer_data.csv`.
- **R² 0.9999 in model choice only** does not fit the data the notebook shows, `regression_data.csv`. Pipeline version 3 got 0.0001 on it, and a new check found nothing to learn there either.
