# Hong Kong flight delay insurance

How much should insurance against a delayed flight cost, and how much money must the insurer hold for the day a typhoon delays everyone at once?

This project collects Hong Kong International Airport's flight records every day, predicts the chance of a long delay, prices a policy from it, and simulates the insurer's worst years.

**Live dashboard:** https://hkg-delay-insurance-abs2ln6tpdwxnajmkhxox7.streamlit.app/

## The policy

| Delay at departure | Payout |
|---|---|
| 1 to 2 hours | HK$200 |
| 2 to 3 hours | HK$500 |
| 3+ hours, or cancelled | HK$1,000 |

## Main findings

Figures use 39,320 passenger departures from 24 September to 23 December 2026.

- **Average cost:** everyday delays cost HK$16.84 per flight in claims.
- **Risk varies widely:** on unseen days, the fifth of flights the model rated riskiest cost HK$35.80 each. The safest fifth cost HK$6.10.
- **Bad days are shared:** on 23 October, 41 of 43 cancelled departures were bound for Taiwan as Typhoon Champi approached it.
- **Typhoons dominate the risk:** adding direct typhoon hits raises the average premium from HK$24.06 to HK$29.65. Capital needed rises from HK$0.16m to HK$1.11m for an insurer selling about 10,000 policies a month.

## Power BI dashboard

![Power BI dashboard of Hong Kong flight delay costs](powerbi/dashboard.png)

Built in Power BI Desktop from 39,789 departures, 24 September to 24 December 2026. Download `powerbi/hkg_delays.pbix` to explore it.

## How it works

| File | Purpose |
|---|---|
| `collect_flights.py` | Downloads flight records. GitHub Actions runs it daily, because the airport only keeps 91 days. |
| `delay_model.py` | Predicts the chance of each payout tier with regularised logistic regression. |
| `pricing.py` | Turns expected claims into a premium that covers costs and profit. |
| `simulation.py` | Simulates 20,000 years of claims to find the capital needed. |
| `app.py` | Streamlit dashboard. |
| `notebooks/` | Data exploration and the bad-year analysis. |

## Design choices

- **Tested on later days, not random flights.** Flights on the same day share the same problems, so a random split would leak answers into training.
- **Judged on probabilities, not accuracy.** Always predicting "on time" is about 96% accurate and useless for pricing.
- **No weather forecast in the price.** Policies are sold days ahead, when the weather isn't known. Typhoon risk is priced by month instead, using Hong Kong Observatory records.
- **Whole days are replayed in the simulation.** Treating flights as independent suggests the insurer needs no extra capital, which is wrong.

## Limits

- Only 91 days of data so far, with no direct typhoon hit on Hong Kong.
- The share of flights cancelled on a signal No. 8 day (50%) is an assumption based on Typhoon Wipha in July 2025. At 30% to 70%, capital needed ranges from HK$0.77m to HK$1.40m.
- Flights cancelled well in advance may be missing from the airport's feed.
- Model settings were compared on the same periods used for testing, so the results may be slightly flattering.
- A real insurer would stop selling once a typhoon is forecast. The simulation assumes steady sales.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest
```

## Sources

- Flight records: [Airport Authority Hong Kong, via DATA.GOV.HK](https://data.gov.hk/en-data/dataset/aahk-team1-flight-info)
- Typhoon signals: [Hong Kong Observatory, 1991-2020](https://www.hko.gov.hk/en/informtc/tcStatTable5a.htm)
- Typhoon Wipha cancellations: [Hong Kong Free Press](https://hongkongfp.com/2025/07/21/hong-kong-airport-to-handle-1076-flights-in-aftermath-of-typhoon-wipha/)

A student project. Not a real insurance offer.
