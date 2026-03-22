import yfinance as yf
import pandas as pd
import numpy as np

# -----------------------------
# STEP 1: DOWNLOAD DATA
# -----------------------------
tickers = {
    "stock": "NIFTYBEES.NS",
    "gold": "GLD",
    "crypto": "BTC-USD"
}

data = {}

for name, ticker in tickers.items():
    df = yf.download(ticker, start="2020-01-01", end="2024-01-01")

    if df.empty:
        print(f"No data for {ticker}")
        continue

    if "Close" not in df.columns:
        print(f"'Close' not found for {ticker}")
        continue

    # Store series
    data[name] = df["Close"]

# FIXED PART
market_df = pd.concat(data.values(), axis=1)
market_df.columns = data.keys()

market_df = market_df.dropna()

# -----------------------------
# STEP 2: RETURNS
# -----------------------------
returns = market_df.pct_change().dropna()

# -----------------------------
# STEP 3: SIP (SMOOTHED STOCK)
# -----------------------------
returns["sip"] = returns["stock"].rolling(window=5).mean()

# -----------------------------
# STEP 4: CLEANUP
# -----------------------------
returns = returns.fillna(0)

returns = returns[["stock", "sip", "gold", "crypto"]]

returns.to_csv("market_data.csv", index=False)

print("\n Market data created successfully")