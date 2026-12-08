import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import synthetic_prices, synthetic_rf  # noqa: E402


@pytest.fixture(scope="session")
def prices():
    return synthetic_prices(start="2007-01-01", end="2014-12-31", seed=1)


@pytest.fixture(scope="session")
def rf(prices):
    return synthetic_rf(prices.index, 0.02)
