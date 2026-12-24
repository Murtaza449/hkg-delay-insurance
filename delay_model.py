"""Predict which payout tier a passenger departure from Hong Kong will fall into.

Only uses facts known when the policy is sold (airline, flight number,
destination, scheduled hour and weekday), never anything from the day itself.

Usage:  python delay_model.py     prints a backtest on days the model hasn't seen
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from collect_flights import parse_day

RAW = Path(__file__).parent / "data" / "raw"
TIERS = ["Under 1 hour", "1 to 2 hours", "2 to 3 hours", "3+ hours or cancelled"]
PAYOUTS = np.array([0, 200, 500, 1000])  # HK$ for each tier
FEATURES = ["airline", "flight_no", "destination", "hour", "weekday"]
COLUMNS = ["flight_date", "direction", "is_cargo", "scheduled", "flight_no", "airline",
           "codeshares", "airports", "terminal", "gate", "status", "actual",
           "delay_minutes", "cancelled"]


def load_departures(raw=RAW):
    """Read every saved passenger departure and label its payout tier."""
    rows = []
    for path in sorted(Path(raw).glob("*_dep_pax.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows += parse_day(payload, path.name[:10], arrival=False, cargo=False)
    df = pd.DataFrame(rows, columns=COLUMNS)

    # A few flights stay marked "Delayed" with no departure time. Their outcome
    # is unknown, so they are dropped rather than guessed.
    df = df[df["cancelled"].eq(1) | df["delay_minutes"].notna()].copy()

    df["tier"] = np.select(
        [df["cancelled"].eq(1) | df["delay_minutes"].ge(180),
         df["delay_minutes"].ge(120),
         df["delay_minutes"].ge(60)],
        [3, 2, 1], default=0)
    df["payout"] = PAYOUTS[df["tier"]]

    scheduled = pd.to_datetime(df["scheduled"])
    df["hour"] = scheduled.dt.hour.astype(str)
    df["weekday"] = scheduled.dt.day_name()
    df["destination"] = df["airports"].str.split(",").str[0]  # first stop
    return df.reset_index(drop=True)


def make_model():
    """Regularised logistic regression on one-hot encoded categories.

    Values seen fewer than 20 times are grouped together. The small C pulls
    estimates towards the average, so a flight with one bad day isn't treated
    as certain to be late again.
    """
    return make_pipeline(
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20),
        LogisticRegression(C=0.1, max_iter=2000))


def fit(df):
    return make_model().fit(df[FEATURES], df["tier"])


def predict_tiers(model, df):
    """Probability of each payout tier, one row per flight."""
    return model.predict_proba(df[FEATURES])


def expected_payout(probabilities):
    """Average payout in HK$ implied by the tier probabilities."""
    return probabilities @ PAYOUTS


def backtest(df, folds=4, test_days=14):
    """Train on the past, test on the next two weeks, then roll forward.

    Returns (summary per period, every test flight with its expected payout).
    """
    days = sorted(df["flight_date"].unique())
    summary, tested = [], []
    for k in range(folds, 0, -1):
        start = len(days) - k * test_days
        train = df[df["flight_date"].isin(days[:start])]
        test = df[df["flight_date"].isin(days[start:start + test_days])].copy()

        # Baseline: give every flight the average rates seen in training.
        average = np.bincount(train["tier"], minlength=4) / len(train)
        baseline = np.tile(average, (len(test), 1))
        predicted = predict_tiers(fit(train), test)

        base_loss = log_loss(test["tier"], baseline, labels=range(4))
        model_loss = log_loss(test["tier"], predicted, labels=range(4))
        test["expected"] = expected_payout(predicted)
        tested.append(test)
        summary.append({
            "test_from": days[start], "flights": len(test),
            "baseline_log_loss": base_loss, "model_log_loss": model_loss,
            "improvement_%": 100 * (1 - model_loss / base_loss),
            "expected_HK$": test["expected"].mean(), "actual_HK$": test["payout"].mean(),
        })
    return pd.DataFrame(summary), pd.concat(tested)


if __name__ == "__main__":
    flights = load_departures()
    print(f"{len(flights)} departures, {flights['flight_date'].min()} to "
          f"{flights['flight_date'].max()}, average payout HK${flights['payout'].mean():.2f}\n")
    results, _ = backtest(flights)
    print(results.round(3).to_string(index=False))
