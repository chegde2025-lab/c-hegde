"""Strong Uptrend F&O Stock Screener

Data source: Yahoo Finance via yfinance. This is a technical screening tool,
not investment advice. Yahoo Finance data may be delayed or incomplete.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
OPEN_MIN = 100
OPEN_MAX = 4500
MIN_VOLUME = 300_000
DOWNLOAD_PERIOD = "6mo"
DOWNLOAD_INTERVAL = "1d"
REQUEST_DELAY_SECONDS = 0.3

OUTPUT_CSV = Path("strong_uptrend_results.csv")
OUTPUT_EXCEL = Path("strong_uptrend_results.xlsx")

# Nifty 50 symbols. Update this list to match the desired universe.
SYMBOLS = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT",
    "AXISBANK", "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV",
    "BEL", "BHARTIARTL", "CIPLA", "COALINDIA",
    "DRREDDY", "EICHERMOT", "ETERNAL", "GRASIM",
    "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK",
    "INFY", "ITC", "JIOFIN", "JSWSTEEL",
    "KOTAKBANK", "LT", "M&M", "MARUTI",
    "MAXHEALTH", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN",
    "SHRIRAMFIN", "SUNPHARMA", "TATACONSUM", "TATASTEEL",
    "TCS", "TECHM", "TITAN", "TRENT",
    "ULTRACEMCO", "WIPRO",
]

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
INDICATOR_COLUMNS = [
    "EMA5", "EMA20", "SMA40", "RSI14", "ADX14",
    "PLUS_DI", "MINUS_DI", "MACD", "MACD_SIGNAL",
]
OUTPUT_COLUMNS = [
    "Symbol", "Date", "Open", "High", "Low", "Close", "Volume",
    "EMA5", "EMA20", "SMA40", "RSI14", "ADX14", "PLUS_DI",
    "MINUS_DI", "MACD", "MACD_SIGNAL", "EMA_SIGNAL", "ADX_SIGNAL",
    "MOMENTUM_SIGNAL", "RSI_SIGNAL", "MACD_SIGNAL_PASS",
]


def normalize_yfinance_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize both flat and yfinance MultiIndex columns for one ticker."""
    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        # yfinance may return (Price, Ticker) or (Ticker, Price).
        price_names = set(REQUIRED_COLUMNS + ["Adj Close"])
        selected_level = None
        for level in range(df.columns.nlevels):
            values = set(map(str, df.columns.get_level_values(level)))
            if price_names.issubset(values) or set(REQUIRED_COLUMNS).issubset(values):
                selected_level = level
                break
        if selected_level is None:
            raise ValueError(f"Unrecognized Yahoo Finance columns: {df.columns}")
        df.columns = df.columns.get_level_values(selected_level)

    # Remove duplicate column names if the provider returns duplicates.
    df = df.loc[:, ~pd.Index(df.columns).duplicated(keep="first")]

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{ticker}: missing required columns: {missing}")

    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.sort_index()
    return df


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate EMA, SMA, Wilder-style RSI/ADX/DI, and MACD."""
    df = df.copy()
    close = df["Close"].astype("float64")
    high = df["High"].astype("float64")
    low = df["Low"].astype("float64")

    # Moving averages
    df["EMA5"] = close.ewm(span=5, adjust=False).mean()
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["SMA40"] = close.rolling(window=40, min_periods=40).mean()

    # RSI (Wilder smoothing). Explicitly handle zero-loss / flat periods.
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain.div(avg_loss.where(avg_loss != 0))
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    df["RSI14"] = rsi

    # Directional movement and true range
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    smoothed_plus_dm = plus_dm.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()
    smoothed_minus_dm = minus_dm.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()

    plus_di = 100.0 * smoothed_plus_dm.div(atr.where(atr != 0))
    minus_di = 100.0 * smoothed_minus_dm.div(atr.where(atr != 0))
    plus_di = plus_di.fillna(0.0).where(atr.notna())
    minus_di = minus_di.fillna(0.0).where(atr.notna())

    di_sum = plus_di + minus_di
    dx = 100.0 * (plus_di - minus_di).abs().div(di_sum.where(di_sum != 0))
    dx = dx.mask((di_sum == 0) & atr.notna(), 0.0)

    df["PLUS_DI"] = plus_di
    df["MINUS_DI"] = minus_di
    df["ADX14"] = dx.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()

    return df


def _as_float(row: pd.Series, column: str) -> float:
    """Return a Python float, rejecting missing/non-finite indicator values."""
    value = float(row[column])
    if pd.isna(value):
        raise ValueError(f"Indicator {column} is NaN")
    return value


def screen_stock(symbol: str) -> Optional[dict]:
    ticker = f"{symbol}.NS"

    try:
        df = yf.download(
            ticker,
            period=DOWNLOAD_PERIOD,
            interval=DOWNLOAD_INTERVAL,
            auto_adjust=False,
            progress=False,
            threads=False,
            group_by="column",
            timeout=20,
        )

        if df is None or df.empty:
            print(f"{symbol}: no data returned")
            return None

        df = normalize_yfinance_columns(df, ticker)
        if len(df) < 60:
            print(f"{symbol}: insufficient history ({len(df)} rows)")
            return None

        df = calculate_indicators(df)
        # Drop rows only when fields needed by the screener are unavailable.
        df = df.dropna(subset=INDICATOR_COLUMNS + REQUIRED_COLUMNS)
        if len(df) < 5:
            return None

        today = df.iloc[-1]
        previous = df.iloc[-2]

        # Common conditions: all must pass.
        common = (
            _as_float(today, "Open") > OPEN_MIN
            and _as_float(today, "Open") < OPEN_MAX
            and _as_float(today, "Volume") > MIN_VOLUME
            and _as_float(today, "Close") > _as_float(previous, "Close")
        )
        if not common:
            return None

        # Technical groups: at least one must pass.
        ema_trend = (
            _as_float(today, "EMA5") > _as_float(today, "EMA20")
            and _as_float(today, "EMA20") > _as_float(today, "SMA40")
        )

        adx_strength = (
            _as_float(today, "ADX14") > 25
            and _as_float(today, "PLUS_DI") > _as_float(today, "MINUS_DI")
            and _as_float(today, "PLUS_DI") > 25
        )

        # Include the latest completed/downloaded session in the 4-session run.
        recent_closes = df["Close"].iloc[-4:].tolist()
        price_momentum = all(
            recent_closes[i] > recent_closes[i - 1]
            for i in range(1, len(recent_closes))
        )

        rsi_value = _as_float(today, "RSI14")
        rsi_condition = 30 < rsi_value < 60

        macd_condition = (
            _as_float(today, "MACD") > _as_float(today, "MACD_SIGNAL")
            and _as_float(today, "MACD") > 0
        )

        if not any([ema_trend, adx_strength, price_momentum, rsi_condition, macd_condition]):
            return None

        latest_date = pd.Timestamp(df.index[-1])
        if latest_date.tzinfo is not None:
            latest_date = latest_date.tz_localize(None)

        return {
            "Symbol": symbol,
            "Date": latest_date.strftime("%Y-%m-%d"),
            "Open": round(_as_float(today, "Open"), 2),
            "High": round(_as_float(today, "High"), 2),
            "Low": round(_as_float(today, "Low"), 2),
            "Close": round(_as_float(today, "Close"), 2),
            "Volume": int(_as_float(today, "Volume")),
            "EMA5": round(_as_float(today, "EMA5"), 2),
            "EMA20": round(_as_float(today, "EMA20"), 2),
            "SMA40": round(_as_float(today, "SMA40"), 2),
            "RSI14": round(rsi_value, 2),
            "ADX14": round(_as_float(today, "ADX14"), 2),
            "PLUS_DI": round(_as_float(today, "PLUS_DI"), 2),
            "MINUS_DI": round(_as_float(today, "MINUS_DI"), 2),
            "MACD": round(_as_float(today, "MACD"), 3),
            "MACD_SIGNAL": round(_as_float(today, "MACD_SIGNAL"), 3),
            "EMA_SIGNAL": ema_trend,
            "ADX_SIGNAL": adx_strength,
            "MOMENTUM_SIGNAL": price_momentum,
            "RSI_SIGNAL": rsi_condition,
            "MACD_SIGNAL_PASS": macd_condition,
        }

    except Exception as exc:
        print(f"ERROR {symbol}: {type(exc).__name__}: {exc}")
        return None


def save_results(results: list[dict]) -> None:
    """Write results even when no symbols match; Excel is optional."""
    output = pd.DataFrame(results, columns=OUTPUT_COLUMNS)
    if not output.empty:
        output = output.sort_values(
            by=["ADX14", "Volume"], ascending=[False, False]
        ).reset_index(drop=True)

    output.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"CSV saved: {OUTPUT_CSV.resolve()}")

    try:
        output.to_excel(OUTPUT_EXCEL, index=False, engine="openpyxl")
        print(f"Excel saved: {OUTPUT_EXCEL.resolve()}")
    except ImportError:
        print("Excel not saved: install openpyxl with 'python -m pip install openpyxl'.")
    except Exception as exc:
        print(f"Excel export failed: {type(exc).__name__}: {exc}")

    if output.empty:
        print("\nNo stocks matched the screening conditions.")
    else:
        print("\nMATCHING STOCKS")
        print(output.to_string(index=False))


def main() -> None:
    results = []
    errors = 0

    print("=" * 70)
    print("STRONG UPTREND F&O STOCK SCREENER")
    print("=" * 70)

    for index, symbol in enumerate(SYMBOLS, start=1):
        print(f"Scanning {index}/{len(SYMBOLS)}: {symbol}", end=" ... ", flush=True)
        result = screen_stock(symbol)
        if result is not None:
            results.append(result)
            print("MATCH")
        else:
            print("NO MATCH / DATA ERROR (see details above)")
        if index < len(SYMBOLS):
            time.sleep(REQUEST_DELAY_SECONDS)

    save_results(results)
    print(f"\nStocks scanned: {len(SYMBOLS)} | Matches: {len(results)}")
    print("Screening completed.")


if __name__ == "__main__":
    main()
