import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")


@pytest.fixture
def numbers():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(150, 3)), columns=["a", "b", "c"])
