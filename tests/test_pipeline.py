import numpy as np
import pandas as pd
import pytest

from automl_xai import training
from automl_xai.__main__ import main


@pytest.fixture
def quick(monkeypatch):
    real = training.choose_model
    monkeypatch.setattr(training, "choose_model", lambda task, X, y, seed, steps: real(task, X, y, seed, (2, 1)))


def test_from_a_messy_file_to_plots(quick, tmp_path, capsys):
    rng = np.random.default_rng(0)
    n = 120
    size = rng.normal(50, 10, n)
    table = pd.DataFrame({
        "id": range(n), "size": [f"{v:.1f} m" for v in size], "colour": rng.choice(["red", "blue", "green"], n),
        "city": [f"city{i % 30}" for i in range(n)], "kind": np.where(size + rng.normal(0, 3, n) > 50, "big", "small"),
    })
    table.loc[::9, "size"] = None
    table.loc[5, "kind"] = None
    table.to_csv(tmp_path / "data.csv", index=False)
    main([str(tmp_path / "data.csv"), "--target", "kind", "--drop", "city", "colour", "--out", str(tmp_path / "out")])
    printed = capsys.readouterr().out
    assert "Task: classification" in printed and "balanced accuracy" in printed
    assert "Left out: city, colour" in printed
    assert len(list((tmp_path / "out").glob("*.png"))) == 9


def test_a_missing_file_gives_a_message(tmp_path):
    with pytest.raises(SystemExit, match="Error"):
        main([str(tmp_path / "none.csv"), "--target", "t"])
