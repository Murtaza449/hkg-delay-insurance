"""Collect Hong Kong International Airport flight history into SQLite.

The airport's open data feed only serves roughly the last 91 days, so run this
once to save the available history, then regularly to extend it.

Usage:  python collect_flights.py             (all available days)
        python collect_flights.py --days 7    (last 7 days)

Needs Python 3.9+ and no extra packages. Safe to stop and re-run.
Raw responses go to data/raw/, parsed flights to data/flights.db.
"""
import argparse
import json
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

URL = "https://www.hongkongairport.com/flightinfo-rest/rest/flights/past"
HKT = timezone(timedelta(hours=8))
MAX_DAYS = 91
REFRESH_DAYS = 3  # recent days are fetched again: late flights may still change
STATUS = re.compile(r"(\d{1,2}:\d{2})(?:\s*\((\d{2}/\d{2}/\d{4})\))?")

SCHEMA = """
CREATE TABLE IF NOT EXISTS flights (
    flight_date   TEXT NOT NULL,      -- scheduled date, Hong Kong time
    direction     TEXT NOT NULL,      -- 'departure' or 'arrival'
    is_cargo      INTEGER NOT NULL,
    scheduled     TEXT NOT NULL,
    flight_no     TEXT NOT NULL,      -- operating flight (first listed)
    airline       TEXT,
    codeshares    TEXT,               -- other flight numbers, comma separated
    airports      TEXT,               -- destination(s) or origin(s)
    terminal      TEXT,
    gate          TEXT,
    status        TEXT,               -- original text from the airport
    actual        TEXT,               -- NULL if cancelled or unknown
    delay_minutes INTEGER,            -- negative means early
    cancelled     INTEGER NOT NULL
)
"""


def parse_status(status, flight_date):
    """Return (actual datetime or None, cancelled flag)."""
    text = status or ""
    if "cancel" in text.lower():
        return None, 1
    match = STATUS.search(text)
    if not match:
        return None, 0
    clock, other_date = match.groups()
    if other_date:  # the feed adds a date when it differs from the scheduled one
        return datetime.strptime(f"{other_date} {clock}", "%d/%m/%Y %H:%M"), 0
    return datetime.strptime(f"{flight_date} {clock}", "%Y-%m-%d %H:%M"), 0


def parse_day(payload, day, arrival, cargo):
    rows = []
    for block in payload:
        if block.get("date") != day:  # a response can include neighbouring days
            continue
        for item in block.get("list", []):
            flights = item.get("flight") or []
            if not flights or not item.get("time"):
                continue
            scheduled = datetime.strptime(f"{day} {item['time']}", "%Y-%m-%d %H:%M")
            actual, cancelled = parse_status(item.get("status"), day)
            delay = int((actual - scheduled).total_seconds() // 60) if actual else None
            places = item.get("origin" if arrival else "destination") or []
            rows.append((
                day, "arrival" if arrival else "departure", int(cargo),
                scheduled.isoformat(" ", "minutes"),
                flights[0]["no"], flights[0].get("airline"),
                ",".join(f["no"] for f in flights[1:]), ",".join(places),
                item.get("terminal"), item.get("gate"), item.get("status"),
                actual.isoformat(" ", "minutes") if actual else None,
                delay, cancelled,
            ))
    return rows


def fetch(day, arrival, cargo, attempts=3):
    query = urllib.parse.urlencode({
        "date": day, "arrival": str(arrival).lower(),
        "cargo": str(cargo).lower(), "lang": "en",
    })
    request = urllib.request.Request(
        f"{URL}?{query}", headers={"User-Agent": "hkg-delay-student-project"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.load(response)
            if not isinstance(payload, list):
                raise ValueError(str(payload)[:200])
            return payload
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            if attempt == attempts:
                raise RuntimeError(str(error)) from error
            time.sleep(3 * attempt)


def main():
    parser = argparse.ArgumentParser(description="Collect HKIA flight history")
    parser.add_argument("--days", type=int, default=MAX_DAYS)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.out / "flights.db")
    db.execute(SCHEMA)
    today = datetime.now(HKT).date()
    failures = 0

    # Days to download, plus older days saved by earlier runs, so the database
    # can always be rebuilt in full from data/raw. Oldest first, because those
    # days are the next to disappear from the feed.
    window = min(max(args.days, 1), MAX_DAYS)
    days = {(today - timedelta(days=age)).isoformat() for age in range(1, window + 1)}
    oldest = min(days)
    days |= {path.name[:10] for path in raw.glob("*.json")}

    for day in sorted(days):
        age = (today - datetime.strptime(day, "%Y-%m-%d").date()).days
        total = 0
        for arrival in (False, True):
            for cargo in (False, True):
                name = f"{day}_{'arr' if arrival else 'dep'}_{'cargo' if cargo else 'pax'}.json"
                path = raw / name
                try:
                    if path.exists() and age > REFRESH_DAYS:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                    elif day < oldest:
                        continue  # not saved, and outside the requested window
                    else:
                        payload = fetch(day, arrival, cargo)
                        temp = path.with_suffix(".tmp")
                        temp.write_text(json.dumps(payload), encoding="utf-8")
                        temp.replace(path)
                        time.sleep(0.5)  # be polite to the server
                    rows = parse_day(payload, day, arrival, cargo)
                except (RuntimeError, ValueError, KeyError) as error:
                    failures += 1
                    print(f"  {name}: failed ({error})", file=sys.stderr)
                    continue
                with db:
                    db.execute(
                        "DELETE FROM flights WHERE flight_date=? AND direction=? AND is_cargo=?",
                        (day, "arrival" if arrival else "departure", int(cargo)))
                    db.executemany(f"INSERT INTO flights VALUES ({','.join('?' * 14)})", rows)
                total += len(rows)
        print(f"{day}: {total} flights", flush=True)

    count, first, last = db.execute(
        "SELECT COUNT(*), MIN(flight_date), MAX(flight_date) FROM flights").fetchone()
    print(f"\nDatabase holds {count} flights from {first} to {last}.")
    db.close()
    if failures:
        print(f"{failures} downloads failed. Run the script again to retry them.")
        sys.exit(1)


if __name__ == "__main__":
    main()
