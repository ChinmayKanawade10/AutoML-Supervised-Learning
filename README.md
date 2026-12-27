<div align="center">

# AutoML for Supervised Learning

**Name a CSV file and the column to predict. Get a tuned model, an honest score and an explanation.**

<sub>Originally developed from February to May 2024. Documented and published in December 2026.</sub>

[![Tests](https://github.com/ChinmayKanawade10/AutoML-Supervised-Learning/actions/workflows/tests.yml/badge.svg)](https://github.com/ChinmayKanawade10/AutoML-Supervised-Learning/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E)
![SHAP](https://img.shields.io/badge/SHAP-0.51.0-8A2BE2)
![Licence](https://img.shields.io/badge/licence-MIT-lightgrey)

[Quick start](#quick-start) · [Results](#results) · [Three great scores that were not real](#three-great-scores-that-were-not-real) · [Architecture](#architecture) · [Limitations](#limitations)

</div>

---

## Overview

This started as a curious question: why not automate the modelling itself, at least at the basic level? One command cleans a table, finds out whether the target is a class or a number, compares three tree models, tunes the best one, and explains its predictions with SHAP and LIME.

The hardest parts were not the models. They were the automatic data preparation and the features. The measurements say the same: on nine datasets, tuning hardly changed a score, while a few wrong columns could turn a mediocre model into a perfect-looking one. So the program does not only print a score. It prints what the simplest possible answer would score, and warns when a result looks too good or means nothing.

```console
$ python -m automl_xai data/kidney_disease.csv --target classification
Task: classification, 320 training rows, 80 test rows

Compared with default settings, cross-validated on the training rows:
  DecisionTreeClassifier      0.9344
  RandomForestClassifier      0.9844
  GradientBoostingClassifier  0.9625
...
                            training      test  baseline
accuracy                      0.9938    0.9875    0.6250
balanced accuracy             0.9917    0.9833    0.5000
```

The same run explains single predictions. Here is why the model says "ckd", chronic kidney disease, for the first person in the test rows:

<div align="center">
<img src="docs/images/kidney_patient.png" width="620" alt="SHAP values for one person: specific gravity, haemoglobin and albumin speak for kidney disease, sodium against it">
</div>

## Features

| Feature | What it does | Limit |
|---|---|---|
| Cleans raw tables | Fills gaps, reads numbers inside text such as `£12,500` or `-5.3 C`, turns text into columns, keeps the order of words such as low, medium, high | No dates, and no free text |
| Finds the task | Text or at most 20 different whole numbers are classes, everything else is a number | `--task` overrides it |
| Chooses and tunes | Decision tree, random forest and gradient boosting, 20 steps of Bayesian optimization | Only these three |
| Warns | When the score is not clearly better than the simplest answer, or one column almost gives the target away | Looks at one column at a time |
| Explains | SHAP for all test rows together, SHAP and LIME for single rows, with two or more classes too | At most 200 rows in the overview |

## Results

Five random splits per dataset, 20% of the rows for testing. The value is the mean, with the lowest and highest in brackets. The baseline always gives the most common class or the mean.

| Dataset | Score | Baseline | Default settings | Tuned |
|---|---|---|---|---|
| Power plant output | R² | -0.001 | 0.960 (0.958 to 0.964) | 0.960 (0.957 to 0.964) |
| Manufacturing quality | R² | -0.002 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| Audi A1 prices, 5 columns left out | R² | -0.019 | 0.927 (0.917 to 0.946) | 0.919 (0.893 to 0.935) |
| pH from colour | R² | -0.024 | 0.909 (0.870 to 0.947) | 0.912 (0.881 to 0.957) |
| Breast cancer | accuracy | 0.632 | 0.937 (0.904 to 0.965) | 0.937 (0.904 to 0.965) |
| Kidney disease | accuracy | 0.625 | 0.980 (0.950 to 1.000) | 0.975 (0.938 to 1.000) |
| Z boson decays, 3 columns left out | accuracy | 0.500 | 0.808 (0.798 to 0.814) | 0.812 (0.805 to 0.818) |
| Wine quality, 6 classes | accuracy | 0.426 | 0.600 (0.564 to 0.627) | 0.597 (0.569 to 0.632) |
| Stroke | accuracy | 0.951 | 0.948 (0.947 to 0.950) | 0.950 (0.946 to 0.951) |

Every single score is in [`results/scores.csv`](results/scores.csv), and more measures are in [`results/summary.md`](results/summary.md). `python scripts/evaluate.py` computes all of it again.

**Tuning bought almost nothing.** Averaged over the splits, it changed no score in this table by more than 0.008, up or down. What did matter was which columns went in.

**Where it fails:** At rare cases. Over the five splits, the stroke model found 1 of 250 strokes, so its accuracy of 0.950 is worthless. The wine model never predicted the grades 3, 4 or 8, although 55 of the 1020 tested wines had one of them. Balanced accuracy shows both at once: 0.501 for stroke, where guessing gives 0.500, and 0.268 for wine.

Three great scores that were not real

The first two were saved in my earlier notebooks. The third came out of this program, after all known errors were fixed.

| Dataset | Looked like | What was going on | After the check |
|---|---|---|---|
| Stroke | accuracy 0.94 | 95% of the people had no stroke. Always answering "no" scores the same | no better than the baseline |
| Audi prices | R² 0.999 | Columns such as `PriceRank` look like they were made from the price | R² 0.919 |
| Z boson decays | accuracy 0.990 | The run and event numbers of the recording separate the classes | accuracy 0.812 |

None of them was a coding error that crashes. The program ran, the number was high, and nothing looked wrong. The Z boson case only turned up in this check: on a sample of 6000 rows, the row, run and event numbers alone reached 0.98, and all the particle measurements together 0.78.

The first two now produce a warning:

```text
WARNING: The model is not clearly better than always answering 0. Its score means little.
WARNING: The column 'PriceRank' predicts the target almost alone (0.994). If it is only known
after the target, or was made from it, remove it and run again.
```

The third one does not, because no single column gives it away. That still takes a person who knows the data.

## Architecture

```mermaid
flowchart LR
    A["CSV file and target<br/>__main__.py"] --> B["Set the target aside<br/>cleaning.py"]
    B --> C["Compare and tune<br/>training.py"]
    C --> D["Score once<br/>training.py"]
    D --> E["SHAP and LIME<br/>explain.py"]
    B -. "test rows, kept away" .-> D
    D -. "no better than the baseline" .-> W["Warning"]
    B -. "one column gives the answer" .-> W
    classDef warn fill:#fef3c7,stroke:#d97706,color:#111
    class W warn
```

The dotted path at the top is the important one. The test rows leave at the start and come back once, for the final score. The cleaning learns from the training rows only: what to fill into a gap, which words exist, which features to keep.

### Design decisions

| Decision | Why it fits here | What it costs |
|---|---|---|
| The target is set aside before any cleaning | An earlier version cleaned it like a feature, and the kidney labels disappeared | Rows without a target are dropped |
| Settings are chosen by cross-validation inside the training rows | Choosing them by the test score made that score 0.03 too high on the breast cancer data | Three models are trained per step |
| Only tree models | They need no scaling and SHAP explains them quickly | A linear model may do better on some tables, and is never tried |
| Suspicious columns are named, not removed | Some strong features are honest, and only a person can tell | The user has to decide and use `--drop` |

More in [docs/architecture.md](docs/architecture.md).

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| Tables | pandas 3.1.2, NumPy 2.4.6 | Reading and cleaning |
| Models | scikit-learn 1.9.1 | Pipeline, models, scores |
| Tuning | bayesian-optimization 3.4.0 | Search for settings |
| Explanations | SHAP 0.51.0, LIME 0.2.0.1, Matplotlib 3.11.2 | Values and plots |
| Tests | pytest 9.2.0 | 72 tests |

## Quick start

You need Python 3.11. No key, no account and no graphics card.

1. Clone the repository.
   ```bash
   git clone https://github.com/ChinmayKanawade10/AutoML-Supervised-Learning.git
   cd AutoML-Supervised-Learning
   ```
2. Create a virtual environment and install the dependencies.
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run it on one of the datasets.
   ```bash
   python -m automl_xai data/kidney_disease.csv --target classification
   ```

The scores appear in the terminal, and nine plots in the folder `output`. This one took about 10 seconds on a laptop with two cores. The largest dataset, with 20,000 rows, took over four minutes.

## Usage

| Option | What it does | Example |
|---|---|---|
| `--target` | The column to predict. Required | `--target quality` |
| `--drop` | Columns to leave out | `--drop PriceRank PPY` |
| `--task` | `classification` or `regression`, if the automatic choice does not fit | `--task regression` |
| `--out` | Folder for the plots | `--out plots/wine` |
| `--seed` | Another random split | `--seed 7` |

The pH data shows when `--task` matters. Its target has 15 whole numbers, so it counts as classes, but pH is a scale, and being off by one is better than being off by ten:

```bash
python -m automl_xai data/ph_data.csv --target label --task regression
```

## Project structure

```text
AutoML-Supervised-Learning/
├── automl_xai/          # the program: cleaning, training, explain
├── data/                # nine datasets
├── docs/                # architecture, data sources, images
├── results/             # every score of the evaluation, and the summary
├── scripts/             # evaluate.py measures all datasets again
├── tests/               # 72 tests
└── versions/            # the 22 notebooks this grew out of
```

[versions/README.md](versions/README.md) tells how the project developed, from seven attempts at cleaning to the first complete pipeline.

## Development

| Task | Command |
|---|---|
| Run the tests | `python -m pytest` |
| Measure all datasets again, about half an hour | `python scripts/evaluate.py` |

The tests need no download, take about a minute, and run on GitHub with every push. They check, for example, that labels survive the cleaning, that changed test rows do not change the chosen model, and that SHAP values add up to the prediction.

## Limitations

- **A giveaway spread over several columns goes unnoticed.** The Z boson data is the example. If a score looks too good, check what each column means.
- **Rare classes are ignored.** Models are chosen by accuracy, so with 5% strokes, always saying "no" wins. Compare balanced accuracy with the baseline to notice it.
- **Splits are random.** For data ordered in time, or several rows per person, the score will be too high.
- **Dates and free text are not understood.** They are treated as categories, and most values end up in one group for rare ones.
- **Very small tables stop with an unclear message,** for example five rows, or a class that has only one row.
- **Not for medical decisions.** The stroke, kidney and cancer data are small public tables, and nothing here was checked by a doctor.

If I started again, I would put more of the time into the data and less into tuning. The data is the core, and the results above agree.

## Documentation

| Document | Purpose |
|---|---|
| [docs/architecture.md](docs/architecture.md) | One table followed through the code, and the reasons behind it |
| [docs/data.md](docs/data.md) | Sources, sizes and known problems of the nine datasets |
| [results/summary.md](results/summary.md) | All measured scores |
| [versions/README.md](versions/README.md) | The earlier notebooks |

## Licence and credits

The code is under the [MIT licence](LICENSE). The datasets come from Kaggle and keep their own licences. [docs/data.md](docs/data.md) names their original authors as far as they are known, among them Tüfekci and Kaya (power plant), Rubini, Soundarapandian and Eswaran (kidney disease), and Cortez and others (wine quality).

Built by [Chinmay Kanawade](https://github.com/ChinmayKanawade10).
