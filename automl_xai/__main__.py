"""python -m automl_xai data.csv --target column"""
import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")


def report(result):
    lines = [f"Task: {result.task}, {len(result.y_train)} training rows, {len(result.y_test)} test rows", "",
             "Compared with default settings, cross-validated on the training rows:"]
    lines += [f"  {name:<28}{score:.4f}" for name, score in result.compared.items()]
    lines += ["", f"Chosen and tuned: {result.model}", f"Cross-validated score: {result.tuned_score:.4f}", "",
              f"{'':<26}{'training':>10}{'test':>10}{'baseline':>10}"]
    lines += [f"{name:<26}{result.train_scores[name]:>10.4f}{score:>10.4f}{result.baseline_scores[name]:>10.4f}"
              for name, score in result.test_scores.items()]
    answer = result.baseline_answer
    lines += ["", f"The baseline always answers {answer if result.task == 'classification' else format(answer, '.4g')}."]
    lines += [f"WARNING: {note}" for note in result.warnings]
    return "\n".join(lines)


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="automl_xai", description="Train and explain a model for one column of a CSV file.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--target", required=True, help="the column to predict")
    parser.add_argument("--drop", nargs="+", default=[], metavar="COLUMN", help="columns to leave out, for example those named in a warning")
    parser.add_argument("--task", choices=["classification", "regression"], help="found from the target if left out")
    parser.add_argument("--out", type=Path, default=Path("output"), help="folder for the plots (default: output)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(arguments)

    from .explain import save_plots  # slow to import, so --help stays quick
    from .training import train

    try:
        result = train(pd.read_csv(args.file), args.target, args.task, args.seed, drop=args.drop)
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
    if args.drop:
        print(f"Left out: {', '.join(args.drop)}")
    print(report(result), flush=True)
    files = save_plots(result.model, result.X_train, result.X_test, args.out)
    print(f"\n{len(files)} plots saved in {args.out}")


if __name__ == "__main__":
    main()
