"""Run notebooks 02 to 05 end to end on synthetic data (no network)."""
import ast
import os
import shutil
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SECTORS = ["Technology", "Healthcare", "Industrials"]


def write_synthetic_inputs(root: Path, n_tickers: int = 45) -> None:
    """Random files with the columns that notebook 01 saves."""
    rng = np.random.default_rng(7)
    for folder in ("data/raw/fundamentals", "data/raw/prices", "data/processed/scores",
                   "data/processed/portfolios", "outputs/results", "outputs/figures"):
        (root / folder).mkdir(parents=True)
    tickers = [f"T{i:02d}" for i in range(n_tickers)]
    pd.DataFrame({"Ticker": tickers, "Sector": [SECTORS[i % 3] for i in range(n_tickers)]}
                 ).to_csv(root / "data/processed/scores/sector_map.csv", index=False)

    dates = pd.bdate_range("2015-01-01", "2026-03-04", name="Date")
    steps = rng.normal(0.0003, 0.012, (len(dates), n_tickers + 1))
    pd.DataFrame(80 * np.exp(np.cumsum(steps, axis=0)), dates, tickers + ["SPY"]
                 ).to_csv(root / "data/raw/prices/prices_raw.csv")

    keys = pd.MultiIndex.from_product(
        [tickers, range(2015, 2025), ["Q1", "Q2", "Q3", "Q4"]],
        names=["Ticker", "Fiscal Year", "Fiscal Period"]).to_frame(index=False)
    n = len(keys)
    revenue = 5e9 * np.exp(rng.normal(0, 0.2, n))
    folder = root / "data/raw/fundamentals"
    keys.assign(**{"Revenue": revenue, "Net Income": revenue * rng.uniform(0.02, 0.2, n)}
                ).to_csv(folder / "income_quarterly.csv", index=False)
    keys.assign(**{"Total Equity": 3e10 * np.exp(rng.normal(0, 0.2, n)), "Shares (Basic)": 1e9}
                ).to_csv(folder / "balance_quarterly.csv", index=False)
    keys.assign(**{"Net Cash from Operating Activities": revenue * rng.uniform(0.05, 0.3, n),
                   "Change in Fixed Assets & Intangibles": -revenue * 0.04}
                ).to_csv(folder / "cashflow_quarterly.csv", index=False)


def run_notebook(path: Path) -> dict:
    namespace = {"__name__": "__main__"}
    for i, cell in enumerate(nbformat.read(path, as_version=4).cells):
        if cell.cell_type == "code":
            tree = ast.parse(cell.source, filename=f"{path.name}[{i}]")
            exec(compile(tree, f"{path.name}[{i}]", "exec"), namespace)
    return namespace


@pytest.mark.filterwarnings("ignore")
def test_notebooks_02_to_05(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    write_synthetic_inputs(tmp_path)
    shutil.copytree(ROOT / "src", tmp_path / "src")
    shutil.copytree(ROOT / "notebooks", tmp_path / "notebooks")
    monkeypatch.chdir(tmp_path / "notebooks")
    for number in ("02", "03", "04", "05"):
        run_notebook(next(Path(".").glob(f"{number}_*.ipynb")))

    weights = pd.read_csv("../data/processed/portfolios/portfolio_weights.csv")
    np.testing.assert_allclose(weights.drop(columns="Ticker").sum(), 100, atol=0.1)
    assert weights[["W_MKZ", "W_RF", "W_XGB"]].to_numpy().min() >= 2 - 1e-6
    metrics = pd.read_csv("../outputs/results/performance_metrics.csv", index_col=0)
    assert list(metrics.index) == ["P1_SPY", "P2_EW", "P3_MKZ_Classic", "P4_MKZ_RF", "P5_MKZ_XGB"]
    assert metrics.loc["P1_SPY", "Beta"] == 1.0
    assert len(os.listdir("../outputs/figures")) == 6
