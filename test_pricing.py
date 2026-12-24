import pytest

from pricing import premium


def test_no_costs_means_fair_price():
    assert premium(10, expense_ratio=0, profit_margin=0) == pytest.approx(10)


def test_premium_covers_claims_expenses_and_profit():
    price = premium(14, expense_ratio=0.25, profit_margin=0.05)
    assert price == pytest.approx(14 + 0.25 * price + 0.05 * price)


def test_impossible_costs_are_rejected():
    with pytest.raises(ValueError):
        premium(14, expense_ratio=0.8, profit_margin=0.2)
