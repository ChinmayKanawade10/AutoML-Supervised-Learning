"""Measures the pipeline on the nine datasets in data/, with five different splits each.

python scripts/evaluate.py                    everything, about half an hour with two jobs
python scripts/evaluate.py --only ph stroke   some datasets, results of the others are kept
python scripts/evaluate.py --summary          only write results/summary.md again

On every split, three answers are scored on the same test rows: the baseline (most common class or
mean), the best of the three models with default settings, and the tuned model.
"""
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # the jobs run side by side, so each one stays on one core

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

RESULTS = ROOT / "results"
SPLITS = range(5)
FROM_PRICE = ["PPY", "MileageRank", "PriceRank", "PPYRank", "Score"]
RECORDING = ["Unnamed: 0", "Run", "Event"]

# name: (file, target, task or None, columns to leave out)
DATASETS = {
    "power plant": ("powerplant_energy_data", "energy_output", None, []),
    "manufacturing": ("manufacturing_quality_data", "Quality Rating", None, []),
    "audi": ("audiA1_price_data", "Price(£)", None, FROM_PRICE),
    "audi, all columns": ("audiA1_price_data", "Price(£)", None, []),
    "ph": ("ph_data", "label", "regression", []),
    "breast cancer": ("breast_cancer_data", "diagnosis", None, []),
    "kidney": ("kidney_disease", "classification", None, []),
    "stroke": ("stroke_data", "stroke", None, []),
    "wine": ("wine_quality_data", "quality", None, []),
    "z boson": ("Zboson_decay_data", "class", None, RECORDING),
    "z boson, all columns": ("Zboson_decay_data", "class", None, []),
}
SHOWN = {"classification": ["accuracy", "balanced accuracy"], "regression": ["R2", "mean absolute error"]}


def run(name, split):
    from automl_xai.training import MODELS, all_scores, train

    warnings.filterwarnings("ignore")
    file, target, task, drop = DATASETS[name]
    result = train(pd.read_csv(ROOT / "data" / f"{file}.csv"), target, task, seed=split, drop=drop)
    kind = {k.__name__: k for k in MODELS[result.task]}[max(result.compared, key=result.compared.get)]
    default = kind(random_state=split).fit(result.X_train, result.y_train)
    scores = {
        "baseline": result.baseline_scores,
        "default": all_scores(result.task, result.y_test, default.predict(result.X_test)),
        "tuned": result.test_scores,
    }
    return [
        {"dataset": name, "split": split, "task": result.task, "model": kind.__name__, "test_rows": len(result.y_test),
         "method": method, "score": score, "value": values[score]}
        for method, values in scores.items() for score in SHOWN[result.task]
    ]


def summary(table):
    lines = [
        "# Results", "",
        "Written by `scripts/evaluate.py` from [scores.csv](scores.csv). Mean over five splits, with the lowest and highest value.",
        "\"Tuning gain\" is tuned minus default on the same split.", "",
    ]
    for task, names in SHOWN.items():
        for score in names:
            part = table[(table.task == task) & (table.score == score)]
            lines += [f"## {task.capitalize()}: {score}", "", "| Dataset | Test rows | Baseline | Default settings | Tuned | Tuning gain | Tuned better in |",
                      "|---|---|---|---|---|---|---|"]
            for name in [n for n in DATASETS if n in set(part.dataset)]:
                rows = part[part.dataset == name].pivot(index="split", columns="method", values="value")
                digits = 0 if rows["baseline"].abs().max() > 100 else 3

                def cell(values, sign=""):
                    return f"{values.mean():{sign}.{digits}f} ({values.min():{sign}.{digits}f} to {values.max():{sign}.{digits}f})"

                gain = rows["tuned"] - rows["default"]
                better = (gain < 0 if score == "mean absolute error" else gain > 0).sum()
                lines.append(f"| {name} | {part[part.dataset == name].test_rows.iloc[0]} | {cell(rows['baseline'])} | {cell(rows['default'])} "
                             f"| {cell(rows['tuned'])} | {cell(gain, '+')} | {better} of {len(rows)} |")
            lines.append("")
    models = table[table.method == "tuned"].drop_duplicates(["dataset", "split"]).groupby("dataset", sort=False).model
    lines += ["## Chosen models", "", "| Dataset | Chosen in the five splits |", "|---|---|"]
    lines += [f"| {name} | {', '.join(f'{m} {n}x' for m, n in group.value_counts().items())} |" for name, group in models]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(DATASETS), default=list(DATASETS), metavar="DATASET")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    path = RESULTS / "scores.csv"
    RESULTS.mkdir(exist_ok=True)
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not args.summary:
        order = {name: i for i, name in enumerate(DATASETS)}
        with ProcessPoolExecutor(args.jobs) as pool:
            jobs = {pool.submit(run, name, split): (name, split) for name in args.only for split in SPLITS}
            for job in as_completed(jobs):
                name, split = jobs[job]
                new = pd.DataFrame(job.result())
                if len(table):
                    table = table[~((table.dataset == name) & (table.split == split))]
                table = pd.concat([table, new], ignore_index=True)
                table = table.sort_values(["dataset", "split"], key=lambda c: c.map(order) if c.name == "dataset" else c, kind="stable")
                table = table.round(6)
                table.to_csv(path, index=False)  # saved after every run, so nothing is lost when it stops
                print(f"{name}, split {split} done", flush=True)
    (RESULTS / "summary.md").write_text(summary(table), encoding="utf-8")
    print("written: results/summary.md" if args.summary else "written: results/scores.csv, results/summary.md")


if __name__ == "__main__":
    main()
