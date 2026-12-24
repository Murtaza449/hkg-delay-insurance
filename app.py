"""Dashboard: price delay insurance for a flight, and see the insurer's risk.

Run with:  streamlit run app.py
"""
import calendar

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from delay_model import PAYOUTS, TIERS, expected_payout, fit, load_departures, predict_tiers
from pricing import premium
from simulation import compare, typhoon_cost

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
AIRLINES = {
    "CPA": "Cathay Pacific", "HKE": "HK Express", "CRK": "Hong Kong Airlines",
    "CES": "China Eastern", "CCA": "Air China", "HGB": "Greater Bay Airlines",
    "EVA": "EVA Air", "CEB": "Cebu Pacific", "CAL": "China Airlines", "UAL": "United",
    "SIA": "Singapore Airlines", "THA": "Thai Airways", "PAL": "Philippine Airlines",
    "KAL": "Korean Air", "CSN": "China Southern", "UAE": "Emirates", "ANA": "ANA",
    "JAL": "Japan Airlines", "AXM": "AirAsia", "ETH": "Ethiopian", "SJX": "Starlux",
    "QTR": "Qatar Airways", "HVN": "Vietnam Airlines", "QFA": "Qantas",
    "MAS": "Malaysia Airlines", "THY": "Turkish Airlines", "DAL": "Delta",
    "AIC": "Air India", "ETD": "Etihad", "FIN": "Finnair", "AFR": "Air France",
    "BAW": "British Airways", "SWR": "SWISS", "ACA": "Air Canada", "DLH": "Lufthansa",
    "ANZ": "Air New Zealand", "KLM": "KLM", "TGW": "Scoot",
}

st.set_page_config(page_title="HKG delay insurance", layout="wide")


@st.cache_resource(ttl="12h", show_spinner="Loading flights and training the model...")
def prepare():
    flights = load_departures()
    return flights, fit(flights)


@st.cache_data(ttl="12h", show_spinner="Simulating 5,000 years...")
def simulate(_flights, latest):  # latest: refreshes the cache when data is added
    return compare(_flights, years=5_000)


flights, model = prepare()
latest = flights["flight_date"].max()

st.title("Hong Kong flight delay insurance")
st.caption(f"Based on {len(flights):,} passenger departures, {flights['flight_date'].min()} "
           f"to {latest}. A student project, not a real insurance offer.")
quote_tab, risk_tab = st.tabs(["Price a flight", "Insurer's risk"])

with quote_tab:
    a, b, c, d = st.columns(4)
    airline = a.selectbox("Airline", flights["airline"].value_counts().index,
                          format_func=lambda code: AIRLINES.get(code, code))
    choices = flights[flights["airline"] == airline]
    number = b.selectbox("Flight", choices["flight_no"].value_counts().index)
    history = choices[choices["flight_no"] == number]
    month = c.selectbox("Month", range(1, 13), index=7, format_func=lambda m: calendar.month_name[m])
    weekday = d.selectbox("Day", list(calendar.day_name))

    trip = pd.DataFrame([{
        "airline": airline, "flight_no": number, "weekday": weekday,
        "destination": history["destination"].mode()[0], "hour": history["hour"].mode()[0]}])
    chances = predict_tiers(model, trip)[0]
    normal = float(expected_payout(chances))
    typhoon = typhoon_cost(month, normal)
    price = premium(normal + typhoon)

    st.subheader(f"{number} to {trip['destination'][0]}, around {int(trip['hour'][0]):02d}:00")
    x, y, z = st.columns(3)
    x.metric("Premium", f"HK${price:.2f}")
    y.metric("Expected claims", f"HK${normal + typhoon:.2f}")
    z.metric("Chance of any payout, before typhoons", f"{100 * (1 - chances[0]):.1f}%")

    left, right = st.columns(2)
    with left:
        st.markdown("**What the policy pays**")
        st.dataframe(pd.DataFrame({
            "Delay": TIERS, "Payout": [f"HK${p:,}" for p in PAYOUTS],
            "Chance": [f"{100 * p:.1f}%" for p in chances]}), hide_index=True)
    with right:
        st.markdown("**Where the premium goes**")
        parts = {"Everyday delays": normal, "Typhoon days": typhoon,
                 "Running costs": 0.25 * price, "Profit": 0.05 * price}
        st.dataframe(pd.DataFrame({"Part": parts.keys(),
                                   "HK$": [f"{v:.2f}" for v in parts.values()]}), hide_index=True)

    late = int((history["tier"] > 0).sum())
    st.markdown(
        f"**Track record:** {number} appears {len(history)} times in the data, and {late} of "
        f"those would have paid out. The model blends this with the airline, destination, "
        f"hour and weekday, so a few bad days don't decide the price.")
    if len(history) < 20:
        st.info("This flight has little history, so its price leans on similar flights.")

with risk_tab:
    table, claims = simulate(flights, latest)
    st.subheader("Bad days hit every customer at once")
    st.write("Simulated years for an insurer selling about 10,000 policies a month. "
             "Capital is the extra money needed to pay all claims in 199 years out of 200.")
    x, y, z = st.columns(3)
    for box, row, label in ((x, "Independent flights", "If delays were unrelated"),
                            (y, "Real days replayed", "Using real days"),
                            (z, "With typhoons, new price", "Adding typhoons")):
        box.metric(f"Capital: {label}", f"HK${table.loc[row, 'capital_HK$m']:.2f}m")

    fig, ax = plt.subplots(figsize=(9, 3.4))
    bins = pd.Series(claims["typhoons"] / 1e6).quantile([0, 0.999]).tolist()
    ax.hist(claims["observed"] / 1e6, bins=60, range=(1.8, bins[1]), color=BLUE, alpha=0.75,
            label="Real days replayed")
    ax.hist(claims["typhoons"] / 1e6, bins=60, range=(1.8, bins[1]), color=ORANGE, alpha=0.75,
            label="With typhoons")
    ax.set_xlabel("Total claims in a year (HK$ million)", color=MUTED)
    ax.set_ylabel("Simulated years", color=MUTED)
    ax.set_title("Typhoons create the expensive years", loc="left", fontweight="bold", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False)
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(table.round(2))
    st.caption("Typhoon frequency: Hong Kong Observatory, 1991-2020. Assumes half of all "
               "departures are cancelled on a signal No. 8 day.")
