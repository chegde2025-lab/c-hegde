"""
Download Nifty 500 constituents from NSE and add the latest available
Yahoo Finance price to each row.

Dependencies: Python standard library only.
No NumPy, Pandas, or yfinance.

Output: nse500_with_last_price.csv
"""

import csv
import json
import logging
import time
import urllib.request
import urllib.parse
from datetime import datetime
from zoneinfo import ZoneInfo


NSE_CSV_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
)
OUTPUT_FILE = "nse500_with_last_price.csv"
REQUEST_DELAY_SECONDS = 0.20
MAX_RETRIES = 3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)


def http_get(url, timeout=25):
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
            ),
            "Accept": "text/csv,application/json,*/*",
            "Referer": "https://www.nseindia.com/"
        }
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def download_nse500():
    """Download the official Nifty 500 constituent CSV."""

    data = http_get(NSE_CSV_URL)
    text = data.decode("utf-8-sig")

    from io import StringIO
    reader = csv.DictReader(StringIO(text))

    if not reader.fieldnames:
        raise RuntimeError("NSE CSV did not contain a header row")

    # NSE's constituent file normally uses the 'Symbol' header.
    symbol_column = next(
        (name for name in reader.fieldnames
         if name.strip().lower() in ("symbol", "symbols")),
        None
    )

    if not symbol_column:
        raise RuntimeError(
            "Could not find a Symbol column in NSE CSV. "
            f"Headers received: {reader.fieldnames}"
        )

    rows = []
    seen = set()

    for row in reader:
        symbol = (row.get(symbol_column) or "").strip().upper()

        if not symbol or symbol in seen:
            continue

        seen.add(symbol)
        row["Symbol"] = symbol
        rows.append(row)

    if not rows:
        raise RuntimeError("NSE constituent CSV contained no symbols")

    return rows


def fetch_last_price(symbol):
    """
    Return latest available daily close and its trading date.
    Yahoo Finance chart API is unofficial and may rate-limit requests.
    """

    ticker = symbol if symbol.endswith(".NS") else symbol + ".NS"
    encoded = urllib.parse.quote(ticker, safe="")

    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{encoded}?range=5d&interval=1d"
    )

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            payload = json.loads(http_get(url).decode("utf-8"))
            chart = payload.get("chart", {})

            if chart.get("error"):
                raise RuntimeError(str(chart["error"]))

            results = chart.get("result") or []
            if not results:
                raise RuntimeError("No Yahoo chart result")

            result = results[0]
            timestamps = result.get("timestamp") or []
            quotes = result.get("indicators", {}).get("quote") or []

            if not timestamps or not quotes:
                raise RuntimeError("No daily price data")

            closes = quotes[0].get("close") or []

            # Use the latest non-null daily close.
            for index in range(len(timestamps) - 1, -1, -1):
                if index < len(closes) and closes[index] is not None:
                    timezone_name = (
                        result.get("meta", {}).get(
                            "exchangeTimezoneName", "Asia/Kolkata"
                        )
                    )
                    trading_date = datetime.fromtimestamp(
                        timestamps[index],
                        ZoneInfo(timezone_name)
                    ).date().isoformat()

                    return round(float(closes[index]), 2), trading_date

            raise RuntimeError("No non-null closing price")

        except Exception as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(attempt * 1.5)

    logging.warning("%s: price unavailable: %s", ticker, last_error)
    return "", ""


def main():
    print("Downloading Nifty 500 constituents from NSE...")
    rows = download_nse500()

    print(f"Found {len(rows)} constituents.")
    print("Fetching latest available daily closing prices...\n")

    output_rows = []

    for count, row in enumerate(rows, start=1):
        symbol = row["Symbol"]

        print(
            f"[{count}/{len(rows)}] {symbol}",
            end="",
            flush=True
        )

        last_price, price_date = fetch_last_price(symbol)

        row["LastPrice"] = last_price
        row["PriceDate"] = price_date
        output_rows.append(row)

        if last_price != "":
            print(f" | Last price: {last_price} | Date: {price_date}")
        else:
            print(" | Price unavailable")

        time.sleep(REQUEST_DELAY_SECONDS)

    # Preserve NSE columns, then append price fields.
    fieldnames = list(rows[0].keys())
    for extra_column in ("LastPrice", "PriceDate"):
        if extra_column not in fieldnames:
            fieldnames.append(extra_column)

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(output_rows)

    successful = sum(
        1 for row in output_rows if row["LastPrice"] != ""
    )

    print("\nCompleted.")
    print(f"Constituents: {len(output_rows)}")
    print(f"Prices retrieved: {successful}")
    print(f"Prices unavailable: {len(output_rows) - successful}")
    print(f"CSV saved as: {OUTPUT_FILE}")
    print(
        "\nLastPrice is the latest available daily closing price, "
        "not necessarily a live intraday quote."
    )


if __name__ == "__main__":
    main()
