"""How much money must the insurer hold to survive a bad year?

Three versions of the same year are compared:
  independent   every flight's delay is unrelated to every other's
  observed      whole days are replayed from our data, so bad days stay bad
  typhoons      the same, plus direct typhoon hits on Hong Kong

Usage:  python simulation.py
"""
import numpy as np
import pandas as pd

from delay_model import PAYOUTS, load_departures
from pricing import premium

# Average number of days per month with typhoon signal No. 8 or higher in Hong
# Kong, 1991-2020. Source: Hong Kong Observatory,
# https://www.hko.gov.hk/en/informtc/tcStatTable5a.htm
SIGNAL_8_DAYS = {5: 0.03, 6: 0.27, 7: 0.53, 8: 0.80, 9: 0.67, 10: 0.13}
STORMS_PER_YEAR = 1.63  # storms needing signal No. 8 or higher, same source (table 5b)
DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

# ASSUMPTION: outcomes on a signal No. 8 day, as shares of the four payout tiers.
# Typhoon Wipha (20 July 2025) cancelled 500+ flights at an airport that handles
# about 1,100 a day, so roughly half. The delay shares are judgement.
TYPHOON_DAY = np.array([0.20, 0.15, 0.15, 0.50])

SAFETY_LEVEL = 0.995   # hold enough for all but 1 year in 200
POLICIES_PER_DAY = 333  # about 10,000 a month
BLOCK_DAYS = 5         # replay runs of days, because bad days come in runs


def typhoon_cost(month, normal_payout, typhoon_day=TYPHOON_DAY):
    """Extra expected payout per flight (HK$) in a month, from typhoon days."""
    share_of_days = SIGNAL_8_DAYS.get(month, 0) / DAYS_IN_MONTH[month - 1]
    return share_of_days * (np.asarray(typhoon_day) @ PAYOUTS - normal_payout)


def yearly_typhoon_cost(normal_payout, typhoon_day=TYPHOON_DAY):
    """Average of the monthly typhoon costs, weighted by days in the month."""
    return sum(typhoon_cost(m, normal_payout, typhoon_day) * d
               for m, d in enumerate(DAYS_IN_MONTH, 1)) / 365


def daily_tier_shares(df):
    """Share of flights in each payout tier, one row per day."""
    counts = df.groupby(["flight_date", "tier"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=range(4), fill_value=0).to_numpy(float)
    return counts / counts.sum(axis=1, keepdims=True)


def typhoon_days(years, rng):
    """True for each simulated day with a direct typhoon hit."""
    hit = np.zeros((years, 366), dtype=bool)  # the last column catches overruns
    month_start = np.concatenate([[0], np.cumsum(DAYS_IN_MONTH)[:-1]])
    signal_days = sum(SIGNAL_8_DAYS.values())
    two_day_share = signal_days / STORMS_PER_YEAR - 1  # storms last 1 or 2 days
    for month, days in SIGNAL_8_DAYS.items():
        storms = rng.poisson(STORMS_PER_YEAR * days / signal_days, years)
        year = np.repeat(np.arange(years), storms)
        start = month_start[month - 1] + rng.integers(0, DAYS_IN_MONTH[month - 1], len(year))
        hit[year, start] = True
        longer = rng.random(len(year)) < two_day_share
        hit[year[longer], start[longer] + 1] = True
    return hit[:, :365]


def simulate_years(shares, average, scenario, years=20_000,
                   policies=POLICIES_PER_DAY, typhoon_day=TYPHOON_DAY, seed=1):
    """Total claims in HK$ for each simulated year."""
    rng = np.random.default_rng(seed)
    totals = np.zeros(years)
    hits = typhoon_days(years, rng) if scenario == "typhoons" else None
    for day in range(365):
        if scenario == "independent":
            today = np.tile(average, (years, 1))
        else:
            if day % BLOCK_DAYS == 0:
                start = rng.integers(0, len(shares), years)
            today = shares[(start + day % BLOCK_DAYS) % len(shares)]
            if hits is not None:
                today = np.where(hits[:, [day]], typhoon_day, today)
        totals += rng.multinomial(policies, today) @ PAYOUTS
    return totals


def capital_needed(claims, price, policies=POLICIES_PER_DAY, expense_ratio=0.25):
    """Money needed on top of premiums so claims are met at the safety level."""
    available = price * (1 - expense_ratio) * policies * 365
    return max(0.0, np.quantile(claims, SAFETY_LEVEL) - available)


def compare(df, years=20_000, typhoon_day=TYPHOON_DAY):
    """Run every scenario. Returns (summary table, simulated claims)."""
    shares = daily_tier_shares(df)
    average = np.bincount(df["tier"], minlength=4) / len(df)
    normal = average @ PAYOUTS
    # The first price ignores typhoons; the second includes their average cost.
    basic = premium(normal)
    full = premium(normal + yearly_typhoon_cost(normal, typhoon_day))

    claims = {s: simulate_years(shares, average, s, years, typhoon_day=typhoon_day)
              for s in ("independent", "observed", "typhoons")}
    rows = []
    for label, scenario, price in [
            ("Independent flights", "independent", basic),
            ("Real days replayed", "observed", basic),
            ("With typhoons, old price", "typhoons", basic),
            ("With typhoons, new price", "typhoons", full)]:
        c = claims[scenario]
        income = price * (1 - 0.25) * POLICIES_PER_DAY * 365
        rows.append({"scenario": label, "premium_HK$": price,
                     "average_claims_HK$m": c.mean() / 1e6,
                     "1_in_200_claims_HK$m": np.quantile(c, SAFETY_LEVEL) / 1e6,
                     "capital_HK$m": capital_needed(c, price) / 1e6,
                     "loss_making_years_%": 100 * np.mean(c > income)})
    return pd.DataFrame(rows).set_index("scenario"), claims


if __name__ == "__main__":
    flights = load_departures()
    table, _ = compare(flights)
    print(table.round(2).to_string())
    print("\nWhat if a typhoon day cancels more or fewer flights?")
    for cancelled in (0.3, 0.5, 0.7):
        rest = TYPHOON_DAY[:3] / TYPHOON_DAY[:3].sum() * (1 - cancelled)
        t, _ = compare(flights, 5_000, np.append(rest, cancelled))
        row = t.loc["With typhoons, new price"]
        print(f"  {cancelled:.0%} cancelled: premium HK${row['premium_HK$']:.2f}, "
              f"capital HK${row['capital_HK$m']:.2f}m")
