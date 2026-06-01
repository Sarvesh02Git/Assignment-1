"""
01_generate_sample_data.py
==========================
Generates realistic sample CSVs that mirror the real dataset structure.
Run this ONLY if you don't have the real CSVs yet — it lets you test
the full pipeline before submitting.

Output files:
  fear_greed.csv        — 500 days of sentiment data
  hyperliquid.csv       — 5000 trade records
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Fix seeds so you get the same data every run
random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# PART 1: Fear & Greed Index
# Columns: date, value (1-100), classification
# ─────────────────────────────────────────────────────────────
start_date = datetime(2023, 1, 1)
dates = [start_date + timedelta(days=i) for i in range(500)]

values = []
classifications = []

for i in range(500):
    # Simulate realistic sine-wave sentiment cycles + noise
    base = 50 + 30 * np.sin(2 * np.pi * i / 90) + np.random.normal(0, 10)
    base = int(np.clip(base, 1, 100))
    values.append(base)

    if base < 25:
        classifications.append("Extreme Fear")
    elif base < 45:
        classifications.append("Fear")
    elif base < 55:
        classifications.append("Neutral")
    elif base < 75:
        classifications.append("Greed")
    else:
        classifications.append("Extreme Greed")

fear_greed_df = pd.DataFrame({
    "date":           [d.strftime("%Y-%m-%d") for d in dates],
    "value":          values,
    "classification": classifications,
})

fear_greed_df.to_csv("fear_greed_index.csv", index=False)
print("✅ fear_greed_index.csv created")
print(fear_greed_df["classification"].value_counts())

# ─────────────────────────────────────────────────────────────
# PART 2: Hyperliquid Trader Data
# Columns: account, symbol, execution_price, size, side,
#          time, start_position, event, closedPnL, leverage
# ─────────────────────────────────────────────────────────────
accounts = [f"0x{i:040x}" for i in range(1, 51)]   # 50 unique trader wallets
symbols  = ["BTC", "ETH", "SOL", "ARB", "DOGE", "MATIC", "AVAX"]
sides    = ["BUY", "SELL"]
events   = ["FILL", "LIQUIDATION", "PARTIAL_FILL"]

# Rough price ranges per asset
price_map = {
    "BTC": 30000, "ETH": 1800, "SOL": 20,
    "ARB": 1.2,   "DOGE": 0.08, "MATIC": 0.9, "AVAX": 12
}

rows = []
for _ in range(5000):
    # Random datetime within our 500-day window
    trade_dt = start_date + timedelta(
        days=random.randint(0, 499),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
    )
    symbol   = random.choice(symbols)
    side     = random.choice(sides)
    leverage = random.choice([1, 2, 3, 5, 10, 20, 50])

    # Price with ±15% variation around base
    price = price_map[symbol] * np.random.uniform(0.85, 1.15)
    size  = round(np.random.exponential(1.5) * 100, 2)

    # Higher leverage → more volatile PnL (realistic behaviour)
    pnl = round(np.random.normal(0, leverage * 20), 2)

    rows.append({
        "account":         random.choice(accounts),
        "symbol":          symbol,
        "execution_price": round(price, 2),
        "size":            size,
        "side":            side,
        "time":            trade_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "start_position":  round(np.random.uniform(-5000, 5000), 2),
        "event":           random.choice(events),
        "closedPnL":       pnl,
        "leverage":        leverage,
    })

hyperliquid_df = pd.DataFrame(rows)
hyperliquid_df.to_csv("hyperliquid.csv", index=False)
print("\n✅ hyperliquid.csv created")
print(f"   Rows: {len(hyperliquid_df)}")
print(hyperliquid_df.head(3).to_string())