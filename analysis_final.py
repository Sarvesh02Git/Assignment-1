"""
analysis_final.py
=================
Bitcoin Market Sentiment × Hyperliquid Trader Analysis
Built specifically for the REAL datasets:
  - fear_greed_index.csv   (columns: timestamp, value, classification, date)
  - historical_data.csv    (211,224 rows, 32 traders, columns confirmed)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ─── Theme ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117", "axes.facecolor": "#161b22",
    "axes.edgecolor":   "#30363d", "axes.labelcolor": "#e6edf3",
    "xtick.color":      "#8b949e", "ytick.color":     "#8b949e",
    "text.color":       "#e6edf3", "grid.color":      "#21262d",
    "grid.linewidth":   0.8,       "font.family":     "sans-serif",
    "font.size":        11,
})
COLORS = {
    "Extreme Fear": "#ff4444", "Fear": "#ff8c42", "Neutral": "#ffd700",
    "Greed": "#7fff7f",        "Extreme Greed": "#00cc44",
}
ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD
# ══════════════════════════════════════════════════════════════════════════════
print("Loading data...")
fg = pd.read_csv("fear_greed_index.csv")
hl = pd.read_csv("historical_data.csv")
print(f"  Fear & Greed : {len(fg):,} rows")
print(f"  Hyperliquid  : {len(hl):,} rows  |  {hl['Account'].nunique()} unique traders")

# ══════════════════════════════════════════════════════════════════════════════
# 2. CLEAN
# ══════════════════════════════════════════════════════════════════════════════
# Fear & Greed — use the 'date' column directly
fg["date"] = pd.to_datetime(fg["date"])
fg = fg[["date", "value", "classification"]].dropna()

# Historical — parse DD-MM-YYYY HH:MM format
hl["datetime"] = pd.to_datetime(hl["Timestamp IST"], format="%d-%m-%Y %H:%M", errors="coerce")
hl["date"]     = hl["datetime"].dt.normalize()
hl["closedpnl"]= pd.to_numeric(hl["Closed PnL"], errors="coerce").fillna(0)
hl["fee"]      = pd.to_numeric(hl["Fee"], errors="coerce").fillna(0)
hl["size_usd"] = pd.to_numeric(hl["Size USD"], errors="coerce").fillna(0)
hl["exec_price"]= pd.to_numeric(hl["Execution Price"], errors="coerce")

# Normalise column names for convenience
hl = hl.rename(columns={
    "Account":   "account",
    "Coin":      "symbol",
    "Side":      "side",
    "Direction": "direction",
})

# Keep only rows with a valid date
hl = hl.dropna(subset=["date"])
print(f"  After cleaning: {len(hl):,} rows")

# ══════════════════════════════════════════════════════════════════════════════
# 3. MERGE
# ══════════════════════════════════════════════════════════════════════════════
merged = hl.merge(fg[["date","classification","value"]], on="date", how="left")
merged["classification"] = merged["classification"].fillna("Unknown")
merged["classification"] = pd.Categorical(merged["classification"],
                                           categories=ORDER, ordered=True)

# A "closing" trade has non-zero PnL — that's what we analyse for profit/loss
closed = merged[merged["closedpnl"] != 0].copy()
closed["profit"] = closed["closedpnl"] > 0
closed["net_pnl"] = closed["closedpnl"] - closed["fee"]

print(f"  Closing trades (non-zero PnL): {len(closed):,}")
print(f"  Sentiment coverage: {closed['classification'].value_counts().to_dict()}")

# ══════════════════════════════════════════════════════════════════════════════
# 4. AGGREGATIONS
# ══════════════════════════════════════════════════════════════════════════════

# ── 4a. Per-sentiment ─────────────────────────────────────────────────────────
sent_stats = (
    closed.groupby("classification", observed=True)
    .agg(
        trades        = ("closedpnl", "count"),
        total_pnl     = ("closedpnl", "sum"),
        avg_pnl       = ("closedpnl", "mean"),
        median_pnl    = ("closedpnl", "median"),
        win_rate      = ("profit",    "mean"),
        total_volume  = ("size_usd",  "sum"),
        avg_size      = ("size_usd",  "mean"),
        liq_rate      = ("direction", lambda x:
                         x.astype(str).str.lower().str.contains("liquidat").mean()),
    ).reset_index()
)
print("\nSentiment Stats:")
print(sent_stats.to_string())

# ── 4b. Per-trader ────────────────────────────────────────────────────────────
trader_stats = (
    closed.groupby("account")
    .agg(
        total_trades  = ("closedpnl", "count"),
        total_pnl     = ("closedpnl", "sum"),
        net_pnl       = ("net_pnl",   "sum"),
        win_rate      = ("profit",    "mean"),
        avg_pnl       = ("closedpnl", "mean"),
        pnl_std       = ("closedpnl", "std"),
        total_volume  = ("size_usd",  "sum"),
        total_fee     = ("fee",       "sum"),
    ).reset_index()
)
trader_stats["sharpe"]  = trader_stats["avg_pnl"] / (trader_stats["pnl_std"] + 1e-9)
trader_stats["fee_drag"]= trader_stats["total_fee"] / (trader_stats["total_volume"] + 1e-9) * 100

# ── 4c. Daily time-series ─────────────────────────────────────────────────────
daily = (
    closed.groupby("date")
    .agg(
        avg_pnl   = ("closedpnl", "mean"),
        total_pnl = ("closedpnl", "sum"),
        trades    = ("closedpnl", "count"),
        win_rate  = ("profit",    "mean"),
        fg_value  = ("value",     "first"),
    ).reset_index().sort_values("date")
)
daily["rolling_corr"] = (
    daily["avg_pnl"].rolling(30, min_periods=10).corr(daily["fg_value"])
)

# ── 4d. Per-symbol × sentiment heatmap ───────────────────────────────────────
sym_sent = (
    closed.groupby(["symbol","classification"], observed=True)["closedpnl"]
    .mean().unstack(fill_value=0)
)

# ── 4e. Direction breakdown by sentiment ─────────────────────────────────────
dir_sent = (
    merged[merged["direction"].isin(["Open Long","Close Long","Open Short","Close Short"])]
    .groupby(["classification","direction"], observed=True)
    .size().unstack(fill_value=0)
)

# ══════════════════════════════════════════════════════════════════════════════
# 5. STATISTICAL TESTS
# ══════════════════════════════════════════════════════════════════════════════
groups = [closed[closed["classification"]==s]["closedpnl"].dropna()
          for s in ORDER if s in closed["classification"].cat.categories]
groups = [g for g in groups if len(g) > 1]
f_stat, p_anova = stats.f_oneway(*groups)

corr_data = daily.dropna(subset=["fg_value","avg_pnl"])
r, p_pearson = stats.pearsonr(corr_data["fg_value"], corr_data["avg_pnl"])

print(f"\nANOVA: F={f_stat:.3f}  p={p_anova:.4f}  "
      f"({'SIGNIFICANT ✅' if p_anova < 0.05 else 'not significant'})")
print(f"Pearson r={r:.3f}  p={p_pearson:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# 6. CHART 1 — OVERVIEW DASHBOARD (8 panels)
# ══════════════════════════════════════════════════════════════════════════════
print("\nGenerating Chart 1: Overview Dashboard...")
fig = plt.figure(figsize=(22, 16))
fig.suptitle("Bitcoin Market Sentiment × Hyperliquid Trader Performance\n"
             f"211,224 trades · 32 traders · {closed['date'].min().date()} → {closed['date'].max().date()}",
             fontsize=17, fontweight="bold", color="#f0f6fc", y=0.99)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.42)
bc = [COLORS.get(str(s),"#888") for s in sent_stats["classification"]]

# A — Pie: trade count by sentiment
ax = fig.add_subplot(gs[0, 0])
w,t,at = ax.pie(sent_stats["trades"], labels=sent_stats["classification"].astype(str),
                colors=bc, autopct="%1.1f%%", startangle=140,
                textprops={"fontsize":8,"color":"#e6edf3"},
                wedgeprops={"edgecolor":"#0d1117","linewidth":1.5})
for a in at: a.set_fontsize(7)
ax.set_title("Closing Trade Count by Sentiment", fontsize=11, pad=8)

# B — Avg PnL per trade
ax = fig.add_subplot(gs[0, 1])
bars = ax.bar(sent_stats["classification"].astype(str), sent_stats["avg_pnl"],
              color=bc, edgecolor="#0d1117")
ax.axhline(0, color="#8b949e", lw=0.8, ls="--")
ax.set_title("Avg PnL per Closing Trade", fontsize=11)
ax.set_ylabel("USD"); ax.tick_params(axis="x", labelsize=7, rotation=18)
for bar, val in zip(bars, sent_stats["avg_pnl"]):
    ax.text(bar.get_x()+bar.get_width()/2,
            bar.get_height() + (abs(sent_stats["avg_pnl"].max())*0.02),
            f"${val:.0f}", ha="center", fontsize=7)

# C — Win Rate
ax = fig.add_subplot(gs[0, 2])
ax.bar(sent_stats["classification"].astype(str), sent_stats["win_rate"]*100,
       color=bc, edgecolor="#0d1117")
ax.axhline(50, color="#ffd700", lw=1, ls="--", alpha=0.8, label="50% baseline")
ax.set_title("Win Rate by Sentiment (%)", fontsize=11)
ax.set_ylabel("%"); ax.set_ylim(0, 75)
ax.tick_params(axis="x", labelsize=7, rotation=18); ax.legend(fontsize=7)

# D — Box plot PnL
ax = fig.add_subplot(gs[1, :2])
box_data = [closed[closed["classification"]==s]["closedpnl"].dropna()
            for s in ORDER if s in closed["classification"].cat.categories]
bp = ax.boxplot(box_data, labels=[s[:9] for s in ORDER],
                patch_artist=True, medianprops=dict(color="#fff", linewidth=2),
                flierprops=dict(marker=".", markersize=2, alpha=0.3))
for patch, s in zip(bp["boxes"], ORDER):
    patch.set_facecolor(COLORS[s]); patch.set_alpha(0.75)
ax.axhline(0, color="#8b949e", lw=0.8, ls="--")
# Cap y-axis at 5th/95th percentile for readability
p5, p95 = closed["closedpnl"].quantile(0.02), closed["closedpnl"].quantile(0.98)
ax.set_ylim(p5, p95)
ax.set_title("PnL Distribution by Sentiment (box=IQR, line=median)", fontsize=11)
ax.set_ylabel("Closed PnL (USD)")

# E — Total PnL by sentiment (bar)
ax = fig.add_subplot(gs[1, 2])
ax.bar(sent_stats["classification"].astype(str), sent_stats["total_pnl"]/1e6,
       color=bc, edgecolor="#0d1117")
ax.axhline(0, color="#8b949e", lw=0.8, ls="--")
ax.set_title("Total Cumulative PnL by Sentiment", fontsize=11)
ax.set_ylabel("PnL (Millions USD)"); ax.tick_params(axis="x", labelsize=7, rotation=18)

# F — Liquidation rate
ax = fig.add_subplot(gs[2, 0])
ax.bar(sent_stats["classification"].astype(str), sent_stats["liq_rate"]*100,
       color=bc, edgecolor="#0d1117")
ax.set_title("Liquidation Rate by Sentiment (%)", fontsize=11)
ax.set_ylabel("%"); ax.tick_params(axis="x", labelsize=7, rotation=18)

# G — Direction breakdown (stacked bar)
ax = fig.add_subplot(gs[2, 1])
dir_colors = {"Open Long":"#00cc44","Close Long":"#7fff7f",
              "Open Short":"#ff4444","Close Short":"#ff8c42"}
if not dir_sent.empty:
    bottom = np.zeros(len(dir_sent))
    for col in dir_sent.columns:
        vals = dir_sent[col].values
        ax.bar(dir_sent.index.astype(str), vals, bottom=bottom,
               label=col, color=dir_colors.get(col,"#888"), edgecolor="#0d1117", alpha=0.85)
        bottom += vals
ax.set_title("Trade Direction by Sentiment", fontsize=11)
ax.set_ylabel("Count"); ax.tick_params(axis="x", labelsize=7, rotation=18)
ax.legend(fontsize=6, framealpha=0.3)

# H — Symbol × Sentiment heatmap
ax = fig.add_subplot(gs[2, 2])
if not sym_sent.empty:
    # Show only columns (sentiment) that exist
    cols_to_show = [c for c in ORDER if c in sym_sent.columns]
    sns.heatmap(sym_sent[cols_to_show], ax=ax, cmap="RdYlGn", center=0,
                linewidths=0.4, annot=True, fmt=".0f",
                annot_kws={"fontsize":6}, cbar_kws={"shrink":0.8})
ax.set_title("Avg PnL: Coin × Sentiment", fontsize=11)
ax.set_xlabel(""); ax.tick_params(axis="x", labelsize=7, rotation=20)
ax.tick_params(axis="y", labelsize=7)

plt.savefig("dashboard_overview.png", dpi=150, bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("  ✅ dashboard_overview.png")

# ══════════════════════════════════════════════════════════════════════════════
# 7. CHART 2 — TRADER DEEP DIVE
# ══════════════════════════════════════════════════════════════════════════════
print("Generating Chart 2: Trader Deep Dive...")
fig2, axes2 = plt.subplots(2, 2, figsize=(18, 12))
fig2.patch.set_facecolor("#0d1117")
fig2.suptitle(f"Trader-Level Performance Analysis — {trader_stats['account'].nunique()} Traders",
              fontsize=16, fontweight="bold", color="#f0f6fc")

# Top/Bottom 10
top10    = trader_stats.nlargest(10,  "total_pnl")
bottom10 = trader_stats.nsmallest(10, "total_pnl")
combined = pd.concat([top10, bottom10])
bar_c    = ["#00cc44" if v>=0 else "#ff4444" for v in combined["total_pnl"]]
axes2[0,0].barh(range(len(combined)), combined["total_pnl"]/1e3,
                color=bar_c, edgecolor="#0d1117")
axes2[0,0].set_yticks(range(len(combined)))
axes2[0,0].set_yticklabels([str(a)[-8:] for a in combined["account"]], fontsize=7)
axes2[0,0].axvline(0, color="#8b949e", lw=0.8)
axes2[0,0].set_title("Top 10 vs Bottom 10 Traders (Total PnL)", fontsize=11)
axes2[0,0].set_xlabel("Total PnL (Thousands USD)")

# Win rate histogram
axes2[0,1].hist(trader_stats["win_rate"]*100, bins=12,
                color="#58a6ff", edgecolor="#0d1117", alpha=0.85)
axes2[0,1].axvline(50, color="#ffd700", lw=1.5, ls="--", label="50% line")
axes2[0,1].set_title("Win Rate Distribution Across All 32 Traders", fontsize=11)
axes2[0,1].set_xlabel("Win Rate (%)"); axes2[0,1].set_ylabel("Traders")
axes2[0,1].legend()

# Total PnL vs total trades scatter
sc = axes2[1,0].scatter(trader_stats["total_trades"],
                        trader_stats["total_pnl"]/1e3,
                        c=trader_stats["win_rate"],
                        cmap="RdYlGn", vmin=0.3, vmax=0.7,
                        s=80, edgecolors="#0d1117", lw=0.5, alpha=0.9)
fig2.colorbar(sc, ax=axes2[1,0], label="Win Rate")
axes2[1,0].axhline(0, color="#8b949e", lw=0.8, ls="--")
axes2[1,0].set_title("Trade Count vs Total PnL\n(colour = Win Rate)", fontsize=11)
axes2[1,0].set_xlabel("Number of Closing Trades")
axes2[1,0].set_ylabel("Total PnL (Thousands USD)")

# Net PnL (after fees) bar chart — all 32 traders
sorted_t = trader_stats.sort_values("net_pnl", ascending=True)
bar_c2 = ["#00cc44" if v>=0 else "#ff4444" for v in sorted_t["net_pnl"]]
axes2[1,1].barh(range(len(sorted_t)), sorted_t["net_pnl"]/1e3,
                color=bar_c2, edgecolor="#0d1117", alpha=0.85)
axes2[1,1].set_yticks(range(len(sorted_t)))
axes2[1,1].set_yticklabels([str(a)[-8:] for a in sorted_t["account"]], fontsize=6)
axes2[1,1].axvline(0, color="#8b949e", lw=0.8)
axes2[1,1].set_title("Net PnL After Fees — All 32 Traders", fontsize=11)
axes2[1,1].set_xlabel("Net PnL (Thousands USD)")

plt.tight_layout()
plt.savefig("trader_deep_dive.png", dpi=150, bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("  ✅ trader_deep_dive.png")

# ══════════════════════════════════════════════════════════════════════════════
# 8. CHART 3 — TIME-SERIES & ROLLING CORRELATION
# ══════════════════════════════════════════════════════════════════════════════
print("Generating Chart 3: Time-Series & Correlation...")
fig3, axes3 = plt.subplots(3, 1, figsize=(20, 15), sharex=True)
fig3.patch.set_facecolor("#0d1117")
fig3.suptitle("Time-Series: Bitcoin Fear & Greed vs Trader PnL (2023–2025)",
              fontsize=15, fontweight="bold", color="#f0f6fc")

# F&G index over time, coloured by zone
ax = axes3[0]
for s, (lo, hi) in [("Extreme Fear",(0,25)),("Fear",(25,45)),
                    ("Neutral",(45,55)),("Greed",(55,75)),("Extreme Greed",(75,100))]:
    mask = (daily["fg_value"] >= lo) & (daily["fg_value"] <= hi)
    ax.fill_between(daily["date"], daily["fg_value"],
                    where=mask, color=COLORS[s], alpha=0.4, label=s)
ax.plot(daily["date"], daily["fg_value"], color="#e6edf3", lw=0.8, alpha=0.7)
ax.set_ylabel("Fear & Greed Index"); ax.set_title("Fear & Greed Index over Time")
ax.legend(fontsize=7, ncol=5, framealpha=0.2)

# Daily total PnL
ax = axes3[1]
pos = daily["total_pnl"] >= 0
ax.bar(daily["date"][ pos], daily["total_pnl"][ pos]/1e3,
       color="#00cc44", alpha=0.7, width=1, label="Profitable day")
ax.bar(daily["date"][~pos], daily["total_pnl"][~pos]/1e3,
       color="#ff4444", alpha=0.7, width=1, label="Losing day")
ax.axhline(0, color="#8b949e", lw=0.8)
ax.set_ylabel("Total PnL (K USD)"); ax.set_title("Daily Total PnL Across All Traders")
ax.legend(fontsize=8)

# 30-day rolling correlation
ax = axes3[2]
ax.plot(daily["date"], daily["rolling_corr"], color="#f78166", lw=1.5,
        label="30-day rolling r")
ax.axhline(0,  color="#8b949e", lw=0.8, ls="--")
ax.axhline( 0.3, color="#00cc44", lw=0.6, ls=":", alpha=0.6)
ax.axhline(-0.3, color="#ff4444", lw=0.6, ls=":", alpha=0.6)
ax.fill_between(daily["date"], daily["rolling_corr"], 0,
    where=daily["rolling_corr"]>0, color="#00cc44", alpha=0.15)
ax.fill_between(daily["date"], daily["rolling_corr"], 0,
    where=daily["rolling_corr"]<0, color="#ff4444", alpha=0.15)
ax.set_ylabel("Rolling Correlation (r)"); ax.set_xlabel("Date")
ax.set_title("30-Day Rolling Correlation: Fear & Greed vs Daily Total PnL")
ax.legend(fontsize=8)
ax.set_ylim(-1, 1)

plt.tight_layout()
plt.savefig("timeseries_correlation.png", dpi=150, bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("  ✅ timeseries_correlation.png")

# ══════════════════════════════════════════════════════════════════════════════
# 9. CHART 4 — BONUS: PER-TRADER SENTIMENT PREFERENCE
# ══════════════════════════════════════════════════════════════════════════════
print("Generating Chart 4: Trader × Sentiment heatmap...")
trader_sent_pnl = (
    closed.groupby(["account", "classification"], observed=True)["closedpnl"]
    .sum().unstack(fill_value=0)
)
# Show only top 20 traders by volume for readability
top20 = trader_stats.nlargest(20, "total_trades")["account"]
trader_sent_pnl = trader_sent_pnl.loc[trader_sent_pnl.index.isin(top20)]
trader_sent_pnl.index = [str(i)[-10:] for i in trader_sent_pnl.index]

fig4, ax4 = plt.subplots(figsize=(14, 10))
fig4.patch.set_facecolor("#0d1117")
cols_show = [c for c in ORDER if c in trader_sent_pnl.columns]
sns.heatmap(trader_sent_pnl[cols_show]/1e3, ax=ax4, cmap="RdYlGn", center=0,
            linewidths=0.4, annot=True, fmt=".1f",
            annot_kws={"fontsize":8}, cbar_kws={"shrink":0.8, "label":"PnL (K USD)"})
ax4.set_title("Total PnL per Trader × Sentiment (K USD)\n"
              "Shows which traders profit under which market mood",
              fontsize=13, fontweight="bold", color="#f0f6fc")
ax4.set_xlabel("Market Sentiment"); ax4.set_ylabel("Trader (last 10 chars of address)")
ax4.tick_params(axis="x", labelsize=9); ax4.tick_params(axis="y", labelsize=8)

plt.tight_layout()
plt.savefig("trader_sentiment_heatmap.png", dpi=150, bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("  ✅ trader_sentiment_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# 10. PRINT FINAL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("FINAL KEY INSIGHTS (Real Data)")
print("="*60)
best_s  = sent_stats.loc[sent_stats["avg_pnl"].idxmax(), "classification"]
worst_s = sent_stats.loc[sent_stats["avg_pnl"].idxmin(), "classification"]
best_wr = sent_stats.loc[sent_stats["win_rate"].idxmax(), "classification"]

print(f"Total trades analysed       : {len(closed):,}")
print(f"Total PnL (all traders)     : ${closed['closedpnl'].sum():,.0f}")
print(f"Overall win rate            : {closed['profit'].mean()*100:.1f}%")
print(f"Best avg PnL sentiment      : {best_s}  (${sent_stats.loc[sent_stats['avg_pnl'].idxmax(),'avg_pnl']:.0f}/trade)")
print(f"Worst avg PnL sentiment     : {worst_s} (${sent_stats.loc[sent_stats['avg_pnl'].idxmin(),'avg_pnl']:.0f}/trade)")
print(f"Highest win-rate sentiment  : {best_wr} ({sent_stats.loc[sent_stats['win_rate'].idxmax(),'win_rate']*100:.1f}%)")
print(f"ANOVA p-value               : {p_anova:.4f}  ({'SIGNIFICANT' if p_anova < 0.05 else 'not significant at 0.05'})")
print(f"Pearson r (F&G vs PnL)      : {r:.3f}  (p={p_pearson:.4f})")
print(f"Best trader net PnL         : ${trader_stats['net_pnl'].max():,.0f}")
print(f"Worst trader net PnL        : ${trader_stats['net_pnl'].min():,.0f}")
print(f"Avg fee drag                : {trader_stats['fee_drag'].mean():.3f}%")
print("\n✅ All 4 charts saved. Ready to submit!")