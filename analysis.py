
"""
02_analysis.py
==============
Main analysis script for the Bitcoin Sentiment × Hyperliquid assignment.

WHAT THIS SCRIPT DOES (in order):
  1. Loads both CSVs
  2. Cleans & merges them on the date column
  3. Computes per-sentiment and per-trader statistics
  4. Runs statistical tests (ANOVA, Pearson correlation)
  5. Saves 3 publication-quality charts

OUTPUT:
  dashboard_overview.png      — 7-panel overview
  trader_deep_dive.png        — trader-level analysis
  timeseries_correlation.png  — time-series + rolling correlation
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # No display needed — saves files directly
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CHART STYLING  (dark "crypto dashboard" theme)
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#e6edf3",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#e6edf3",
    "grid.color":       "#21262d",
    "grid.linewidth":   0.8,
    "font.family":      "sans-serif",
    "font.size":        11,
})

# One colour per sentiment label — used consistently across all charts
SENTIMENT_COLORS = {
    "Extreme Fear":  "#ff4444",
    "Fear":          "#ff8c42",
    "Neutral":       "#ffd700",
    "Greed":         "#7fff7f",
    "Extreme Greed": "#00cc44",
}
# Ordered from most fearful → most greedy
SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data...")

# ⚠️  CHANGE THESE PATHS to your actual CSV files
fg = pd.read_csv("fear_greed_index.csv",   parse_dates=["date"])
hl = pd.read_csv("historical_data.csv",  parse_dates=["time"])

# Normalise column names (lowercase + strip spaces) to be safe
fg.columns = fg.columns.str.strip().str.lower()
hl.columns = hl.columns.str.strip().str.lower()

# The trades file has a full datetime; extract just the date for joining
hl["date"] = hl["time"].dt.normalize()

print(f"  Fear & Greed rows : {len(fg)}")
print(f"  Hyperliquid rows  : {len(hl)}")
print(f"  Fear & Greed cols : {fg.columns.tolist()}")
print(f"  Hyperliquid cols  : {hl.columns.tolist()}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — MERGE
# Left join: every trade gets the sentiment label for that day.
# Trades on days not in the sentiment dataset get "Unknown".
# ─────────────────────────────────────────────────────────────────────────────
print("\nMerging datasets...")

merged = hl.merge(
    fg[["date", "classification", "value"]],
    on="date",
    how="left"
)
merged["classification"] = merged["classification"].fillna("Unknown")

# Make classification an ordered category so charts sort correctly
merged["classification"] = pd.Categorical(
    merged["classification"],
    categories=SENTIMENT_ORDER,
    ordered=True
)

# Binary win/loss column: True if trade was profitable
merged["profit"] = merged["closedpnl"] > 0

print(f"  Merged rows: {len(merged)}")
print(f"  Trades per sentiment:\n{merged['classification'].value_counts()}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — COMPUTE STATISTICS
# ─────────────────────────────────────────────────────────────────────────────
print("\nComputing statistics...")

# --- 3a. Per-sentiment aggregation -------------------------------------------
# For each of the 5 sentiment labels, compute key trading metrics
sent_stats = (
    merged
    .groupby("classification", observed=True)
    .agg(
        trades       = ("closedpnl", "count"),         # number of trades
        total_pnl    = ("closedpnl", "sum"),            # total profit/loss
        avg_pnl      = ("closedpnl", "mean"),           # avg profit per trade
        win_rate     = ("profit",    "mean"),           # fraction of winning trades
        avg_leverage = ("leverage",  "mean"),           # avg leverage used
        liq_rate     = ("event", lambda x: (x == "LIQUIDATION").mean()),  # liquidation %
    )
    .reset_index()
)
print("\nSentiment Stats:")
print(sent_stats.to_string())

# --- 3b. Per-trader aggregation ----------------------------------------------
# For each wallet address, compute how they performed overall
trader_stats = (
    merged
    .groupby("account")
    .agg(
        total_trades  = ("closedpnl", "count"),
        total_pnl     = ("closedpnl", "sum"),
        win_rate      = ("profit",    "mean"),
        avg_leverage  = ("leverage",  "mean"),
        avg_pnl_trade = ("closedpnl", "mean"),
        pnl_std       = ("closedpnl", "std"),
    )
    .reset_index()
)
# Sharpe ratio = avg return / std dev of return  (higher = better risk-adjusted)
trader_stats["sharpe"] = (
    trader_stats["avg_pnl_trade"] / (trader_stats["pnl_std"] + 1e-9)
)

# --- 3c. Daily time-series ---------------------------------------------------
# Aggregate everything per day for the rolling correlation chart
daily = (
    merged
    .groupby("date")
    .agg(
        avg_pnl   = ("closedpnl", "mean"),
        total_pnl = ("closedpnl", "sum"),
        trades    = ("closedpnl", "count"),
        avg_lev   = ("leverage",  "mean"),
        fg_value  = ("value",     "first"),   # F&G value is same for all trades that day
    )
    .reset_index()
    .sort_values("date")
)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — STATISTICAL TESTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("STATISTICAL TESTS")
print("="*55)

# ANOVA: does avg PnL differ significantly across sentiment groups?
# H0 = all groups have the same mean  |  reject if p < 0.05
groups = [
    merged[merged["classification"] == s]["closedpnl"].dropna()
    for s in SENTIMENT_ORDER
    if s in merged["classification"].cat.categories
]
f_stat, p_anova = stats.f_oneway(*groups)
print(f"\nOne-Way ANOVA (PnL across sentiment groups)")
print(f"  F-statistic : {f_stat:.3f}")
print(f"  p-value     : {p_anova:.4f}")
if p_anova < 0.05:
    print("  ✅ SIGNIFICANT — sentiment groups have statistically different PnL")
else:
    print("  ℹ️  Not significant at 0.05 — groups may not differ meaningfully")

# Pearson r: linear correlation between daily F&G score and daily avg PnL
r, p_pearson = stats.pearsonr(
    daily["fg_value"].dropna(),
    daily["avg_pnl"].dropna()
)
print(f"\nPearson Correlation (daily F&G value vs daily avg PnL)")
print(f"  r = {r:.3f}  |  p = {p_pearson:.4f}")
if abs(r) > 0.3:
    print(f"  📈 Moderate-to-strong {'positive' if r>0 else 'negative'} relationship")
else:
    print("  ℹ️  Weak linear relationship")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — CHART 1: OVERVIEW DASHBOARD (7 panels)
# ─────────────────────────────────────────────────────────────────────────────
print("\nGenerating Chart 1: Overview Dashboard...")

fig = plt.figure(figsize=(20, 14))
fig.suptitle(
    "Bitcoin Market Sentiment × Hyperliquid Trader Performance",
    fontsize=18, fontweight="bold", color="#f0f6fc", y=0.98
)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.4)

# ── Panel A: Pie — how many trades happened in each sentiment ──────────────
ax_pie = fig.add_subplot(gs[0, 0])
pie_sizes  = [sent_stats.set_index("classification").loc[s, "trades"]
              if s in sent_stats["classification"].values else 0
              for s in SENTIMENT_ORDER]
pie_colors = [SENTIMENT_COLORS[s] for s in SENTIMENT_ORDER]
wedges, texts, autotexts = ax_pie.pie(
    pie_sizes, labels=SENTIMENT_ORDER, colors=pie_colors,
    autopct="%1.1f%%", startangle=140,
    textprops={"fontsize": 8, "color": "#e6edf3"},
    wedgeprops={"edgecolor": "#0d1117", "linewidth": 1.5},
)
for at in autotexts:
    at.set_fontsize(7)
ax_pie.set_title("Trade Distribution by Sentiment", fontsize=11, pad=10)

# ── Panel B: Bar — average PnL per trade by sentiment ─────────────────────
ax_pnl = fig.add_subplot(gs[0, 1])
bar_colors = [SENTIMENT_COLORS.get(str(s), "#888") for s in sent_stats["classification"]]
bars = ax_pnl.bar(
    sent_stats["classification"].astype(str),
    sent_stats["avg_pnl"],
    color=bar_colors, edgecolor="#0d1117", linewidth=0.8
)
ax_pnl.axhline(0, color="#8b949e", linewidth=0.8, linestyle="--")
ax_pnl.set_title("Avg PnL per Trade by Sentiment", fontsize=11)
ax_pnl.set_ylabel("USD")
ax_pnl.tick_params(axis="x", labelsize=7, rotation=20)
for bar, val in zip(bars, sent_stats["avg_pnl"]):
    ax_pnl.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{val:.1f}", ha="center", fontsize=7
    )

# ── Panel C: Bar — win rate by sentiment ──────────────────────────────────
ax_wr = fig.add_subplot(gs[0, 2])
ax_wr.bar(
    sent_stats["classification"].astype(str),
    sent_stats["win_rate"] * 100,
    color=bar_colors, edgecolor="#0d1117"
)
ax_wr.axhline(50, color="#ffd700", linewidth=1, linestyle="--", alpha=0.7, label="50% baseline")
ax_wr.set_title("Win Rate by Sentiment (%)", fontsize=11)
ax_wr.set_ylabel("%")
ax_wr.set_ylim(0, 75)
ax_wr.tick_params(axis="x", labelsize=7, rotation=20)
ax_wr.legend(fontsize=7)

# ── Panel D: Box plot — PnL spread per sentiment (rows 1, cols 0-1) ───────
ax_box = fig.add_subplot(gs[1, :2])
box_data = [
    merged[merged["classification"] == s]["closedpnl"].dropna()
    for s in SENTIMENT_ORDER
    if s in merged["classification"].cat.categories
]
bp = ax_box.boxplot(
    box_data,
    labels=[s[:8] for s in SENTIMENT_ORDER],
    patch_artist=True,
    notch=False,
    medianprops=dict(color="#ffffff", linewidth=2),
)
for patch, s in zip(bp["boxes"], SENTIMENT_ORDER):
    patch.set_facecolor(SENTIMENT_COLORS[s])
    patch.set_alpha(0.7)
ax_box.axhline(0, color="#8b949e", linewidth=0.8, linestyle="--")
ax_box.set_title("PnL Distribution by Market Sentiment (Box Plot)", fontsize=11)
ax_box.set_ylabel("Closed PnL (USD)")
ax_box.set_ylim(-500, 500)

# ── Panel E: Scatter — leverage vs PnL, coloured by sentiment ─────────────
ax_sc = fig.add_subplot(gs[1, 2])
sample = merged.sample(min(800, len(merged)), random_state=1)
for s in SENTIMENT_ORDER:
    sub = sample[sample["classification"] == s]
    ax_sc.scatter(sub["leverage"], sub["closedpnl"],
                  color=SENTIMENT_COLORS[s], alpha=0.4, s=12, label=s[:6])
ax_sc.axhline(0, color="#8b949e", linewidth=0.8, linestyle="--")
ax_sc.set_title("Leverage vs PnL", fontsize=11)
ax_sc.set_xlabel("Leverage")
ax_sc.set_ylabel("PnL")
ax_sc.legend(fontsize=6, framealpha=0.3)

# ── Panel F: Bar — liquidation rate by sentiment ───────────────────────────
ax_liq = fig.add_subplot(gs[2, 0])
ax_liq.bar(
    sent_stats["classification"].astype(str),
    sent_stats["liq_rate"] * 100,
    color=bar_colors, edgecolor="#0d1117"
)
ax_liq.set_title("Liquidation Rate by Sentiment (%)", fontsize=11)
ax_liq.set_ylabel("%")
ax_liq.tick_params(axis="x", labelsize=7, rotation=20)

# ── Panel G: Heatmap — avg PnL per symbol × sentiment ─────────────────────
ax_hm = fig.add_subplot(gs[2, 1:])
pivot = (
    merged
    .groupby(["classification", "symbol"], observed=True)["closedpnl"]
    .mean()
    .unstack(fill_value=0)
)
sns.heatmap(
    pivot, ax=ax_hm, cmap="RdYlGn", center=0,
    linewidths=0.3, annot=True, fmt=".0f",
    annot_kws={"fontsize": 7},
    cbar_kws={"shrink": 0.8},
)
ax_hm.set_title("Avg PnL: Symbol × Sentiment (Heatmap)", fontsize=11)
ax_hm.set_xlabel("")
ax_hm.tick_params(axis="x", labelsize=8)
ax_hm.tick_params(axis="y", labelsize=7)

plt.savefig("dashboard_overview.png", dpi=150, bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("  ✅ dashboard_overview.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — CHART 2: TRADER DEEP DIVE (4 panels)
# ─────────────────────────────────────────────────────────────────────────────
print("Generating Chart 2: Trader Deep Dive...")

fig2, axes2 = plt.subplots(2, 2, figsize=(18, 12))
fig2.patch.set_facecolor("#0d1117")
fig2.suptitle("Trader-Level Performance Analysis",
              fontsize=16, fontweight="bold", color="#f0f6fc")

# ── Top 10 vs Bottom 10 traders by total PnL ──────────────────────────────
top10    = trader_stats.nlargest(10,  "total_pnl")
bottom10 = trader_stats.nsmallest(10, "total_pnl")
combined = pd.concat([top10, bottom10])
bar_c    = ["#00cc44" if v >= 0 else "#ff4444" for v in combined["total_pnl"]]

axes2[0, 0].barh(range(len(combined)), combined["total_pnl"],
                 color=bar_c, edgecolor="#0d1117")
axes2[0, 0].set_yticks(range(len(combined)))
axes2[0, 0].set_yticklabels([a[-6:] for a in combined["account"]], fontsize=7)
axes2[0, 0].axvline(0, color="#8b949e", linewidth=0.8)
axes2[0, 0].set_title("Top 10 vs Bottom 10 Traders by Total PnL", fontsize=11)
axes2[0, 0].set_xlabel("Total PnL (USD)")

# ── Win rate histogram ─────────────────────────────────────────────────────
axes2[0, 1].hist(trader_stats["win_rate"] * 100, bins=15,
                 color="#58a6ff", edgecolor="#0d1117", alpha=0.8)
axes2[0, 1].axvline(50, color="#ffd700", linewidth=1.5, linestyle="--", label="50% line")
axes2[0, 1].set_title("Win Rate Distribution Across All Traders", fontsize=11)
axes2[0, 1].set_xlabel("Win Rate (%)")
axes2[0, 1].set_ylabel("Number of Traders")
axes2[0, 1].legend()

# ── Avg leverage vs win rate (colour = total PnL) ─────────────────────────
sc = axes2[1, 0].scatter(
    trader_stats["avg_leverage"],
    trader_stats["win_rate"] * 100,
    c=trader_stats["total_pnl"],
    cmap="RdYlGn", alpha=0.7, s=60,
    edgecolors="#0d1117", linewidths=0.4
)
fig2.colorbar(sc, ax=axes2[1, 0], label="Total PnL (USD)")
axes2[1, 0].axhline(50, color="#ffd700", linewidth=0.8, linestyle="--")
axes2[1, 0].set_title("Avg Leverage vs Win Rate\n(colour = Total PnL)", fontsize=11)
axes2[1, 0].set_xlabel("Avg Leverage")
axes2[1, 0].set_ylabel("Win Rate (%)")

# ── Sharpe ratio histogram ─────────────────────────────────────────────────
sharpe_clean = trader_stats["sharpe"].replace([np.inf, -np.inf], np.nan).dropna()
axes2[1, 1].hist(sharpe_clean, bins=15, color="#a371f7",
                 edgecolor="#0d1117", alpha=0.8)
axes2[1, 1].axvline(0, color="#ffd700", linewidth=1.5, linestyle="--")
axes2[1, 1].set_title("Sharpe Ratio Distribution (All Traders)", fontsize=11)
axes2[1, 1].set_xlabel("Sharpe Ratio  (avg PnL / std PnL)")
axes2[1, 1].set_ylabel("Count")

plt.tight_layout()
plt.savefig("trader_deep_dive.png", dpi=150, bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("  ✅ trader_deep_dive.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — CHART 3: TIME-SERIES & ROLLING CORRELATION (3 panels)
# ─────────────────────────────────────────────────────────────────────────────
print("Generating Chart 3: Time-Series & Correlation...")

fig3, axes3 = plt.subplots(3, 1, figsize=(18, 14), sharex=True)
fig3.patch.set_facecolor("#0d1117")
fig3.suptitle("Time-Series: Sentiment vs Trader PnL",
              fontsize=15, fontweight="bold", color="#f0f6fc")

# ── Panel 1: Fear & Greed index over time ─────────────────────────────────
axes3[0].fill_between(daily["date"], daily["fg_value"],
                      alpha=0.3, color="#58a6ff")
axes3[0].plot(daily["date"], daily["fg_value"],
              color="#58a6ff", linewidth=1, label="F&G value")
axes3[0].axhline(25, color="#ff4444", linewidth=0.8, linestyle="--",
                 alpha=0.6, label="Fear threshold (25)")
axes3[0].axhline(75, color="#00cc44", linewidth=0.8, linestyle="--",
                 alpha=0.6, label="Greed threshold (75)")
axes3[0].set_ylabel("Fear & Greed Index")
axes3[0].set_title("Fear & Greed Index over Time")
axes3[0].legend(fontsize=8)

# ── Panel 2: Daily average PnL (green = positive, red = negative) ─────────
pos_mask = daily["avg_pnl"] >= 0
axes3[1].bar(daily["date"][ pos_mask], daily["avg_pnl"][ pos_mask],
             color="#00cc44", alpha=0.7, width=1, label="Profitable day")
axes3[1].bar(daily["date"][~pos_mask], daily["avg_pnl"][~pos_mask],
             color="#ff4444", alpha=0.7, width=1, label="Losing day")
axes3[1].axhline(0, color="#8b949e", linewidth=0.8)
axes3[1].set_ylabel("Avg PnL (USD)")
axes3[1].set_title("Daily Average Trader PnL")
axes3[1].legend(fontsize=8)

# ── Panel 3: 30-day rolling correlation between F&G and daily avg PnL ─────
daily["rolling_corr"] = (
    daily["avg_pnl"]
    .rolling(30, min_periods=10)
    .corr(daily["fg_value"])
)
axes3[2].plot(daily["date"], daily["rolling_corr"],
              color="#f78166", linewidth=1.5, label="30-day rolling r")
axes3[2].axhline(0, color="#8b949e", linewidth=0.8, linestyle="--")
axes3[2].fill_between(
    daily["date"], daily["rolling_corr"], 0,
    where=daily["rolling_corr"] > 0, color="#00cc44", alpha=0.2, label="Positive corr"
)
axes3[2].fill_between(
    daily["date"], daily["rolling_corr"], 0,
    where=daily["rolling_corr"] < 0, color="#ff4444", alpha=0.2, label="Negative corr"
)
axes3[2].set_ylabel("Rolling Correlation (r)")
axes3[2].set_xlabel("Date")
axes3[2].set_title("30-Day Rolling Correlation: Fear & Greed vs Daily Avg PnL")
axes3[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig("timeseries_correlation.png", dpi=150,
            bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("  ✅ timeseries_correlation.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — PRINT KEY INSIGHTS SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("KEY INSIGHTS")
print("="*55)

best_sent  = sent_stats.loc[sent_stats["avg_pnl"].idxmax(),   "classification"]
worst_sent = sent_stats.loc[sent_stats["avg_pnl"].idxmin(),   "classification"]
best_wr    = sent_stats.loc[sent_stats["win_rate"].idxmax(),  "classification"]
liq_worst  = sent_stats.loc[sent_stats["liq_rate"].idxmax(),  "classification"]
corr_lev   = merged[["leverage", "closedpnl"]].corr().iloc[0, 1]

print(f"1. Best avg PnL sentiment     : {best_sent}")
print(f"2. Worst avg PnL sentiment    : {worst_sent}")
print(f"3. Highest win-rate sentiment : {best_wr}")
print(f"4. Highest liquidation rate   : {liq_worst}")
print(f"5. Leverage ↔ PnL correlation : {corr_lev:.3f}  "
      f"({'positive' if corr_lev > 0 else 'negative'} relationship)")
print(f"6. Overall win rate           : {merged['profit'].mean()*100:.1f}%")
print(f"7. ANOVA p-value              : {p_anova:.4f}  "
      f"({'significant' if p_anova < 0.05 else 'not significant at 0.05'})")

print("\n✅ All done! Check the 3 .png files in your folder.")