import numpy as np
import pytest

from delay_model import PAYOUTS
from simulation import simulate_years, typhoon_cost, typhoon_days, yearly_typhoon_cost

AVERAGE = np.array([0.96, 0.025, 0.006, 0.009])


def test_no_typhoon_cost_in_winter():
    assert typhoon_cost(1, 15) == 0
    assert typhoon_cost(8, 15) > typhoon_cost(10, 15) > 0


def test_typhoon_frequency_matches_the_observatory():
    hits = typhoon_days(20_000, np.random.default_rng(0))
    assert hits.sum(axis=1).mean() == pytest.approx(2.43, abs=0.06)


def test_average_claims_match_the_price():
    claims = simulate_years(np.tile(AVERAGE, (10, 1)), AVERAGE, "independent", years=2_000)
    assert claims.mean() / (333 * 365) == pytest.approx(AVERAGE @ PAYOUTS, rel=0.01)


def test_typhoon_loading_covers_simulated_typhoon_claims():
    shares = np.tile(AVERAGE, (10, 1))
    normal = AVERAGE @ PAYOUTS
    claims = simulate_years(shares, AVERAGE, "typhoons", years=5_000)
    assert claims.mean() / (333 * 365) == pytest.approx(
        normal + yearly_typhoon_cost(normal), rel=0.02)
