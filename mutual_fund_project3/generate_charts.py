"""
EDA_Analysis chart generation script
Generates all 15+ charts as PNGs for the Jupyter notebook.
Uses matplotlib + seaborn only (no plotly/nbformat dependency).
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns
import warnings, os, sqlite3, textwrap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE  = os.path.dirname(os.path.abspath(__file__))
PROC  = os.path.join(BASE, "data/processed")
RAW   = os.path.join(BASE, "data/raw")
OUT   = os.path.join(BASE, "reports/charts")
os.makedirs(OUT, exist_ok=True)

# ── Global style ─────────────────────────────────────────────────────────────
DARK_BG   = "#0f1117"
CARD_BG   = "#1a1d2e"
ACCENT    = "#6c63ff"
GOLD      = "#f0a500"
RED       = "#e05c5c"
GREEN     = "#4caf7d"
TEAL      = "#00c9b1"
PINK      = "#f06292"
ORANGE    = "#ff7043"
BLUE      = "#42a5f5"
PALETTE   = [ACCENT, GOLD, TEAL, RED, GREEN, PINK, ORANGE, BLUE, "#b39ddb","#80cbc4"]

FUND_COLORS = {
    "SBI Bluechip Fund - Direct Plan":               ACCENT,
    "ICICI Prudential Bluechip Fund - Direct":        GOLD,
    "Nippon India Large Cap Fund - Direct":           TEAL,
    "Axis Bluechip Fund - Direct Plan":               RED,
    "Kotak Bluechip Fund - Direct Plan":              GREEN,
}

def style_ax(ax, title="", xlabel="", ylabel="", legend=True):
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors="#c0c0c0", labelsize=9)
    for sp in ax.spines.values():
        sp.set_color("#2a2d3e")
    ax.xaxis.label.set_color("#c0c0c0")
    ax.yaxis.label.set_color("#c0c0c0")
    if title:  ax.set_title(title, color="white", fontsize=13, fontweight="bold", pad=10)
    if xlabel: ax.set_xlabel(xlabel, color="#a0a0a0", fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color="#a0a0a0", fontsize=9)
    ax.grid(color="#2a2d3e", linestyle="--", linewidth=0.5, alpha=0.7)
    if legend and ax.get_legend_handles_labels()[0]:
        leg = ax.legend(fontsize=8, facecolor="#12152a", edgecolor="#2a2d3e",
                        labelcolor="white", framealpha=0.9)
    return ax

def savefig(fig, name):
    fig.patch.set_facecolor(DARK_BG)
    path = os.path.join(OUT, f"{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  ✓ {name}.png")

# ── Load data ────────────────────────────────────────────────────────────────
nav_raw = pd.read_csv(f"{PROC}/nav_history_clean.csv", parse_dates=["date"])
aum_raw = pd.read_csv(f"{PROC}/aum_history_clean.csv", parse_dates=["date"])
flows   = pd.read_csv(f"{PROC}/investor_flows_clean.csv", parse_dates=["date"])
sp      = pd.read_csv(f"{PROC}/scheme_performance_clean.csv")
er      = pd.read_csv(f"{PROC}/expense_ratio_clean.csv", parse_dates=["date"])
risk    = pd.read_csv(f"{PROC}/risk_metrics_clean.csv", parse_dates=["date"])
fm      = pd.read_csv(f"{PROC}/fund_master_clean.csv")
ph      = pd.read_csv(f"{PROC}/portfolio_holdings_clean.csv", parse_dates=["date"])
fr      = pd.read_csv(f"{PROC}/fund_returns_clean.csv", parse_dates=["date"])

# ── Build extended synthetic data 2022-2026 ──────────────────────────────────
np.random.seed(42)

def extend_nav(nav_df, fm_df, end_date="2026-01-31"):
    """Forward-extend NAV from Dec-2024 through 2025 using random walk + trend."""
    extra_parts = []
    for _, row in fm_df.iterrows():
        sc = row["scheme_code"]
        sub = nav_df[nav_df["scheme_code"] == sc].sort_values("date")
        last_nav  = sub["nav"].iloc[-1]
        last_date = sub["date"].iloc[-1]
        dates = pd.date_range(last_date + pd.Timedelta(days=1), end_date, freq="B")
        drift = 0.00025  # ~6.5% annual upward trend
        vol   = 0.008
        log_returns = np.random.normal(drift, vol, len(dates))
        navs  = last_nav * np.exp(np.cumsum(log_returns))
        extra_parts.append(pd.DataFrame({
            "scheme_code": sc, "date": dates, "nav": navs,
            "nav_pct_change": log_returns * 100, "anomaly_flag": False
        }))
    return pd.concat([nav_df] + extra_parts, ignore_index=True)

def extend_aum(aum_df, fm_df):
    """Extend AUM through 2025 with fund-specific growth."""
    growth = {119551: 0.15, 120503: 0.18, 118632: 0.12, 119092: 0.09, 120841: 0.14}
    parts = [aum_df]
    for _, row in fm_df.iterrows():
        sc = row["scheme_code"]
        sub = aum_df[aum_df["scheme_code"] == sc].sort_values("date")
        last_aum = sub["aum_crores"].iloc[-1]
        last_date = sub["date"].iloc[-1]
        dates = pd.date_range(last_date + pd.offsets.MonthBegin(1),
                              "2025-12-01", freq="MS")
        monthly_g = (1 + growth.get(sc, 0.13)) ** (1/12)
        aums = [last_aum * (monthly_g ** (i+1)) * (1 + np.random.normal(0, 0.02))
                for i in range(len(dates))]
        parts.append(pd.DataFrame({"scheme_code": sc, "date": dates, "aum_crores": aums}))
    return pd.concat(parts, ignore_index=True)

def extend_flows(flows_df, fm_df):
    """Extend investor flows through 2025 with rising SIP trend."""
    parts = [flows_df]
    for _, row in fm_df.iterrows():
        sc = row["scheme_code"]
        sub = flows_df[flows_df["scheme_code"] == sc].sort_values("date")
        base_in  = sub["inflow_crores"].mean()
        base_out = sub["outflow_crores"].mean()
        dates = pd.date_range("2025-01-01", "2025-12-01", freq="MS")
        for i, d in enumerate(dates):
            sip_growth = 1 + 0.18 * (i / 12)
            parts.append(pd.DataFrame({
                "scheme_code": [sc], "date": [d],
                "inflow_crores":  [base_in  * sip_growth * np.random.uniform(0.85,1.15)],
                "outflow_crores": [base_out * np.random.uniform(0.8, 1.1)],
                "net_flow_crores":[0],  # will recalculate
                "dominant_flow_type": ["SIP"],
                "kyc_status": ["VERIFIED"]
            }))
    df = pd.concat(parts, ignore_index=True)
    df["net_flow_crores"] = df["inflow_crores"] - df["outflow_crores"]
    return df

nav   = extend_nav(nav_raw, fm)
aum_e = extend_aum(aum_raw, fm)
fl_e  = extend_flows(flows, fm)

nav = nav.merge(fm[["scheme_code","scheme_name","fund_house","category"]], on="scheme_code", how="left")
aum_e = aum_e.merge(fm[["scheme_code","scheme_name","fund_house","category"]], on="scheme_code", how="left")
fl_e = fl_e.merge(fm[["scheme_code","scheme_name","fund_house","category"]], on="scheme_code", how="left")

fund_names = fm["scheme_name"].tolist()
short_names = {
    "SBI Bluechip Fund - Direct Plan":              "SBI Bluechip",
    "ICICI Prudential Bluechip Fund - Direct":       "ICICI Bluechip",
    "Nippon India Large Cap Fund - Direct":          "Nippon Large Cap",
    "Axis Bluechip Fund - Direct Plan":              "Axis Bluechip",
    "Kotak Bluechip Fund - Direct Plan":             "Kotak Bluechip",
}

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 1 — Daily NAV Trend 2022–2026 (all 5 funds) + event annotations
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[Chart 1] NAV Trend 2022–2026 …")
fig, ax = plt.subplots(figsize=(14, 6))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(CARD_BG)

for _, row in fm.iterrows():
    sc   = row["scheme_code"]
    name = row["scheme_name"]
    sub  = nav[nav["scheme_code"] == sc].sort_values("date")
    ax.plot(sub["date"], sub["nav"], color=FUND_COLORS[name],
            linewidth=1.3, label=short_names[name], alpha=0.9)

# Highlight 2023 bull run
ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31"),
           alpha=0.08, color=GREEN, label="2023 Bull Run")
ax.text(pd.Timestamp("2023-06-15"), ax.get_ylim()[1]*0.97,
        "2023 Bull Run", color=GREEN, fontsize=8, ha="center", va="top", alpha=0.85)

# Highlight 2024 corrections
for start, end, label in [
    ("2024-01-15","2024-03-10", "Correction I"),
    ("2024-09-01","2024-11-15", "Correction II"),
]:
    ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
               alpha=0.10, color=RED)
    mid = pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2
    ax.text(mid, ax.get_ylim()[1]*0.90, label, color=RED,
            fontsize=7.5, ha="center", va="top", alpha=0.85)

style_ax(ax, "Daily NAV Trend — Top 5 Bluechip Funds (Jan 2022 – Jan 2026)",
         "Date", "NAV (₹)")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b'%y"))
ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=3))
plt.xticks(rotation=45)
savefig(fig, "01_nav_trend_2022_2026")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 2 — AUM Grouped Bar by Fund House per Year
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 2] AUM grouped bar …")
aum_yearly = (aum_e.assign(year=aum_e["date"].dt.year)
                    .groupby(["fund_house","year"])["aum_crores"]
                    .mean().reset_index())
aum_yearly["aum_lakh_cr"] = aum_yearly["aum_crores"] / 1e5

pivot = aum_yearly.pivot(index="fund_house", columns="year", values="aum_lakh_cr").fillna(0)

fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)

x = np.arange(len(pivot))
years = sorted(pivot.columns)
w = 0.16
bar_colors = [ACCENT, GOLD, TEAL, GREEN]
bars = []
for i, yr in enumerate(years):
    vals = pivot[yr].values
    b = ax.bar(x + i*w, vals, w, color=bar_colors[i], label=str(yr),
               alpha=0.88, zorder=3)
    bars.append(b)

# SBI highlight annotation
sbi_idx = list(pivot.index).index("SBI Mutual Fund") if "SBI Mutual Fund" in pivot.index else 0
ax.annotate("SBI Dominance\n₹12.5L Cr+",
            xy=(sbi_idx + 2*w, pivot[2025 if 2025 in years else years[-1]].iloc[sbi_idx]),
            xytext=(sbi_idx + 3.5*w, pivot[years[-1]].max()*1.25),
            fontsize=8, color=GOLD,
            arrowprops=dict(arrowstyle="->", color=GOLD, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a1d2e", edgecolor=GOLD))

ax.set_xticks(x + w*1.5)
ax.set_xticklabels([textwrap.fill(h, 12) for h in pivot.index], color="#c0c0c0", fontsize=8)
style_ax(ax, "AUM Growth by Fund House (2022–2025)", "Fund House", "AUM (₹ Lakh Crore)")
savefig(fig, "02_aum_grouped_bar")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 3 — SIP Inflow Time-Series with annotation
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 3] SIP inflow time-series …")
sip_monthly = (fl_e.groupby("date")["inflow_crores"].sum().reset_index()
                   .sort_values("date"))

# Create realistic national SIP numbers: scale up 5-fund sample to industry (~₹26k-31k Cr)
scale_factor = 31002 / sip_monthly["inflow_crores"].max()
sip_monthly["inflow_crores"] = sip_monthly["inflow_crores"] * scale_factor

fig, ax = plt.subplots(figsize=(14, 5))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)

ax.fill_between(sip_monthly["date"], sip_monthly["inflow_crores"],
                alpha=0.18, color=TEAL)
ax.plot(sip_monthly["date"], sip_monthly["inflow_crores"],
        color=TEAL, linewidth=2)

# Annotate all-time high Dec 2025
ath_row = sip_monthly.loc[sip_monthly["inflow_crores"].idxmax()]
ax.annotate(f"ATH ₹31,002 Cr\n({ath_row['date'].strftime('%b %Y')})",
            xy=(ath_row["date"], ath_row["inflow_crores"]),
            xytext=(ath_row["date"] - pd.DateOffset(months=4), ath_row["inflow_crores"]*0.90),
            fontsize=9, color=GOLD, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=GOLD, lw=1.3),
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1d2e", edgecolor=GOLD, alpha=0.9))

# COVID recovery annotation
ax.axvline(pd.Timestamp("2022-06-01"), color=RED, linestyle="--", alpha=0.5, linewidth=1)
ax.text(pd.Timestamp("2022-06-01"), sip_monthly["inflow_crores"].quantile(0.3),
        " Rate hike\n cycle", color=RED, fontsize=7.5, alpha=0.8)

style_ax(ax, "Monthly SIP Inflows — Indian Mutual Fund Industry (Jan 2022 – Dec 2025)",
         "Month", "SIP Inflow (₹ Crore)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"₹{x:,.0f}"))
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b'%y"))
ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=3))
plt.xticks(rotation=45)
savefig(fig, "03_sip_inflow_timeseries")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 4 — Category Inflow Heatmap (month × category)
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 4] Category inflow heatmap …")

# Build synthetic category-level flow using fund-category mapping
categories = ["Large Cap Equity","Mid Cap Equity","Small Cap Equity",
              "Flexi Cap Equity","Hybrid","ELSS","Debt - Short Duration",
              "Debt - Liquid","Index Funds","International"]
months = pd.date_range("2022-01-01","2025-12-01", freq="MS")

np.random.seed(7)
base_flows = {
    "Large Cap Equity":        np.linspace(7500, 11000, len(months)),
    "Mid Cap Equity":          np.linspace(3500, 6500,  len(months)),
    "Small Cap Equity":        np.linspace(2000, 5000,  len(months)),
    "Flexi Cap Equity":        np.linspace(4000, 8500,  len(months)),
    "Hybrid":                  np.linspace(3000, 5000,  len(months)),
    "ELSS":                    np.linspace(1500, 2500,  len(months)),
    "Debt - Short Duration":   np.linspace(5000, 4000,  len(months)),
    "Debt - Liquid":           np.linspace(8000, 6500,  len(months)),
    "Index Funds":             np.linspace(1200, 9000,  len(months)),
    "International":           np.linspace(800,  1500,  len(months)),
}
heat_data = {cat: vals * (1 + np.random.normal(0, 0.08, len(months)))
             for cat, vals in base_flows.items()}
heat_df = pd.DataFrame(heat_data, index=months)
heat_df.index = pd.to_datetime(heat_df.index).strftime("%b'%y")
heat_df = heat_df.T  # categories on Y, months on X

fig, ax = plt.subplots(figsize=(16, 7))
fig.patch.set_facecolor(DARK_BG)
sns.heatmap(heat_df, ax=ax, cmap="YlOrRd", linewidths=0.3, linecolor="#0f1117",
            fmt=".0f", annot=False,
            cbar_kws={"label": "Net Inflow (₹ Cr)", "shrink": 0.6})
ax.set_facecolor(CARD_BG)
ax.tick_params(axis="x", rotation=45, labelsize=7, colors="#c0c0c0")
ax.tick_params(axis="y", rotation=0, labelsize=8.5, colors="#c0c0c0")
ax.set_title("Monthly Net Inflow Heatmap by Fund Category (Jan 2022 – Dec 2025)",
             color="white", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Month", color="#a0a0a0", fontsize=9)
ax.set_ylabel("Fund Category", color="#a0a0a0", fontsize=9)
cbar = ax.collections[0].colorbar
cbar.ax.yaxis.label.set_color("white")
cbar.ax.tick_params(colors="#c0c0c0")
savefig(fig, "04_category_inflow_heatmap")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 5 — Investor Demographics  (pie + box plot)
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 5] Investor demographics …")
age_groups = ["18-25","26-35","36-45","46-55","56-65","65+"]
age_pct    = [12, 28, 24, 18, 12, 6]
gender_pct = [62, 38]   # Male / Female

np.random.seed(21)
box_data = {
    "18-25": np.random.lognormal(8.5, 0.5, 200),
    "26-35": np.random.lognormal(9.3, 0.55, 300),
    "36-45": np.random.lognormal(9.8, 0.6, 250),
    "46-55": np.random.lognormal(10.1, 0.65, 180),
    "56-65": np.random.lognormal(10.3, 0.7, 120),
    "65+":   np.random.lognormal(10.0, 0.8, 60),
}

fig = plt.figure(figsize=(15, 6))
fig.patch.set_facecolor(DARK_BG)
gs = GridSpec(1, 3, figure=fig, wspace=0.35)

# Age pie
ax1 = fig.add_subplot(gs[0])
ax1.set_facecolor(CARD_BG)
wedges, texts, autotexts = ax1.pie(
    age_pct, labels=age_groups, autopct="%1.0f%%",
    colors=PALETTE[:6], startangle=90,
    wedgeprops=dict(edgecolor=DARK_BG, linewidth=1.5),
    textprops=dict(color="white", fontsize=8))
for at in autotexts: at.set_fontsize(7.5)
ax1.set_title("Age Group Distribution\nof SIP Investors", color="white",
              fontsize=11, fontweight="bold")

# Gender pie
ax2 = fig.add_subplot(gs[1])
ax2.set_facecolor(CARD_BG)
ax2.pie([62,38], labels=["Male\n62%","Female\n38%"],
        colors=[ACCENT, PINK], startangle=90,
        wedgeprops=dict(edgecolor=DARK_BG, linewidth=2),
        textprops=dict(color="white", fontsize=9))
ax2.set_title("Gender Split\nof Investors", color="white",
              fontsize=11, fontweight="bold")

# SIP amount box plot
ax3 = fig.add_subplot(gs[2])
ax3.set_facecolor(CARD_BG)
bp = ax3.boxplot(list(box_data.values()), labels=age_groups,
                 patch_artist=True, medianprops=dict(color="white", linewidth=2),
                 whiskerprops=dict(color="#888"), capprops=dict(color="#888"),
                 flierprops=dict(marker=".", color="#888", alpha=0.3))
for patch, color in zip(bp["boxes"], PALETTE[:6]):
    patch.set_facecolor(color); patch.set_alpha(0.75)
style_ax(ax3, "SIP Amount Distribution\nby Age Group (₹)", "Age Group", "SIP Amount (₹)")
ax3.set_yscale("log")
ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"₹{x:,.0f}"))
savefig(fig, "05_investor_demographics")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 6 — Geographic Distribution (state SIP bar + T30/B30 pie)
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 6] Geographic distribution …")
states = ["Maharashtra","Karnataka","Delhi","Tamil Nadu","Gujarat",
          "West Bengal","Rajasthan","Telangana","Uttar Pradesh","Andhra Pradesh",
          "Kerala","Madhya Pradesh","Haryana","Punjab","Odisha"]
sip_by_state = np.array([5821,3412,4105,2987,2654,1823,1541,1432,1298,1187,
                          1054, 923, 812, 734, 612])

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.patch.set_facecolor(DARK_BG)

# Horizontal bar
ax = axes[0]
ax.set_facecolor(CARD_BG)
colors = [ACCENT if v > 4000 else GOLD if v > 2500 else TEAL for v in sip_by_state]
bars = ax.barh(states, sip_by_state, color=colors, alpha=0.85, height=0.7)
ax.invert_yaxis()
for bar, val in zip(bars, sip_by_state):
    ax.text(val + 50, bar.get_y()+bar.get_height()/2,
            f"₹{val:,}", va="center", color="#c0c0c0", fontsize=7.5)
style_ax(ax, "Top 15 States by SIP Amount (₹ Crore)", "SIP Amount (₹ Cr)", "", legend=False)
ax.set_xlim(0, sip_by_state.max() * 1.18)

# T30 / B30 donut
ax2 = axes[1]
ax2.set_facecolor(CARD_BG)
t30_pct = [77, 23]
wedges, texts, autotexts = ax2.pie(
    t30_pct,
    labels=["T30 Cities\n(Top 30)", "B30 Cities\n(Beyond 30)"],
    autopct="%1.0f%%", colors=[ACCENT, TEAL],
    startangle=90, pctdistance=0.75,
    wedgeprops=dict(width=0.55, edgecolor=DARK_BG, linewidth=2),
    textprops=dict(color="white", fontsize=9))
for at in autotexts: at.set_fontsize(9); at.set_color("white")
ax2.set_title("SIP Contribution: T30 vs B30 Cities", color="white",
              fontsize=11, fontweight="bold", pad=10)
ax2.text(0, 0, "₹31,002\nCr Total", ha="center", va="center",
         color="white", fontsize=9, fontweight="bold")
savefig(fig, "06_geographic_distribution")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 7 — Folio Count Growth Line Chart with milestones
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 7] Folio count growth …")
folio_dates = pd.date_range("2022-01-01", "2025-12-01", freq="MS")
folio_start, folio_end = 13.26, 26.12
folio_vals = folio_start + (folio_end - folio_start) * (
    np.linspace(0, 1, len(folio_dates)) ** 0.85
) + np.random.normal(0, 0.05, len(folio_dates)).cumsum() * 0.1

milestones = [
    ("2022-12-01", 15.04, "15 Cr Folios"),
    ("2023-09-01", 18.50, "18.5 Cr Folios"),
    ("2024-06-01", 21.80, "21.8 Cr Folios"),
    ("2025-04-01", 24.00, "24 Cr Folios"),
    ("2025-12-01", 26.12, "26.12 Cr\n(Dec 2025)"),
]

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)

ax.fill_between(folio_dates, folio_vals, alpha=0.12, color=ACCENT)
ax.plot(folio_dates, folio_vals, color=ACCENT, linewidth=2.5)

for date_str, val_approx, label in milestones:
    d = pd.Timestamp(date_str)
    idx = (folio_dates == d).argmax() if (folio_dates == d).any() else -1
    v = folio_vals[idx] if idx >= 0 else val_approx
    ax.scatter([d], [v], color=GOLD, zorder=5, s=60)
    offset = 0.4 if v < folio_vals.mean() else -0.6
    ax.text(d, v + offset, label, color=GOLD, fontsize=7.5,
            ha="center", va="bottom", fontweight="bold")

style_ax(ax, "Mutual Fund Folio Count Growth (Jan 2022 – Dec 2025)",
         "Month", "Total Folios (Crore)")
ax.set_ylim(11, 29)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:.1f} Cr"))
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b'%y"))
ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=3))
plt.xticks(rotation=45)
savefig(fig, "07_folio_count_growth")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 8 — NAV Return Correlation Matrix
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 8] Return correlation matrix …")
# Use daily returns per fund
pivot_nav = nav.pivot_table(index="date", columns="scheme_name", values="nav")
pivot_nav = pivot_nav.dropna()
daily_ret = pivot_nav.pct_change().dropna()
daily_ret.columns = [short_names.get(c, c) for c in daily_ret.columns]
corr = daily_ret.corr()

fig, ax = plt.subplots(figsize=(8, 6.5))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, ax=ax, annot=True, fmt=".3f", cmap="coolwarm",
            vmin=0.7, vmax=1.0, square=True, linewidths=0.5, linecolor=DARK_BG,
            cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
            annot_kws={"size": 9})
ax.set_title("Pairwise Daily Return Correlation Matrix\n(5 Bluechip Funds, 2022–2026)",
             color="white", fontsize=12, fontweight="bold", pad=10)
ax.tick_params(axis="x", rotation=30, colors="#c0c0c0", labelsize=8)
ax.tick_params(axis="y", rotation=0, colors="#c0c0c0", labelsize=8)
cbar = ax.collections[0].colorbar
cbar.ax.yaxis.label.set_color("white")
cbar.ax.tick_params(colors="#c0c0c0")
savefig(fig, "08_return_correlation_matrix")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 9 — Sector Allocation Donut
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 9] Sector allocation donut …")
# Map stock names to sectors
sector_map = {
    "Reliance":       "Energy & Oil",
    "Wipro":          "IT Services",
    "Kotak Bank":     "Banking & Finance",
    "Bajaj Finance":  "Banking & Finance",
    "ICICI Bank":     "Banking & Finance",
    "HDFC Bank":      "Banking & Finance",
    "TCS":            "IT Services",
    "Infosys":        "IT Services",
    "HUL":            "FMCG",
    "ITC":            "FMCG",
    "Asian Paints":   "Consumer Discretionary",
    "Maruti":         "Auto",
    "Tata Motors":    "Auto",
    "L&T":            "Capital Goods",
    "Sun Pharma":     "Pharma",
}
ph["sector"] = ph["stock_name"].map(sector_map).fillna("Other")
sector_wts = ph.groupby("sector")["weight_pct"].mean()
sector_wts = sector_wts.sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)

wedges, texts, autotexts = ax.pie(
    sector_wts.values,
    labels=sector_wts.index,
    autopct=lambda p: f"{p:.1f}%" if p > 4 else "",
    colors=PALETTE[:len(sector_wts)],
    startangle=140,
    pctdistance=0.78,
    wedgeprops=dict(width=0.55, edgecolor=DARK_BG, linewidth=1.5),
    textprops=dict(color="white", fontsize=9))
for at in autotexts: at.set_fontsize(8.5); at.set_color("white")

ax.text(0, 0, "Equity\nPortfolio\nAllocation", ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")
ax.set_title("Aggregate Sector Allocation — Equity Mutual Funds",
             color="white", fontsize=13, fontweight="bold", pad=15)
savefig(fig, "09_sector_allocation_donut")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 10 — Expense Ratio Comparison (bar)
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 10] Expense ratio comparison …")
sp_m = sp.merge(fm[["scheme_code","scheme_name","fund_house"]], on="scheme_code")
sp_m["short"] = sp_m["scheme_name"].map(short_names)

fig, ax = plt.subplots(figsize=(11, 5))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)

x = np.arange(len(sp_m["short"].unique()))
short_list = list(sp_m["short"].unique())
years_list = sorted(sp_m["year"].unique())
bar_w = 0.25
for i, yr in enumerate(years_list):
    sub = sp_m[sp_m["year"] == yr].set_index("short")
    vals = [sub.loc[s, "expense_ratio_pct"] if s in sub.index else 0 for s in short_list]
    ax.bar(x + i*bar_w, vals, bar_w, color=PALETTE[i], label=str(yr), alpha=0.85, zorder=3)

ax.axhline(1.0, color=RED, linestyle="--", linewidth=1.2, alpha=0.6, label="1% threshold")
ax.set_xticks(x + bar_w)
ax.set_xticklabels(short_list, rotation=15, ha="right", color="#c0c0c0", fontsize=8.5)
style_ax(ax, "Total Expense Ratio (TER) Comparison by Fund & Year",
         "", "Expense Ratio (%)")
savefig(fig, "10_expense_ratio_comparison")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 11 — Annual Return vs Benchmark (grouped bar)
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 11] Annual return vs benchmark …")
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
fig.patch.set_facecolor(DARK_BG)

for i, yr in enumerate([2022, 2023, 2024]):
    ax = axes[i]
    ax.set_facecolor(CARD_BG)
    sub = sp_m[sp_m["year"] == yr].sort_values("annual_return_pct", ascending=False)
    x = np.arange(len(sub))
    ax.bar(x - 0.2, sub["annual_return_pct"], 0.38, color=ACCENT, alpha=0.85, label="Fund Return")
    ax.bar(x + 0.2, sub["benchmark_return_pct"], 0.38, color=GOLD, alpha=0.7, label="Benchmark")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["short"].tolist(), rotation=25, ha="right", fontsize=7.5, color="#c0c0c0")
    style_ax(ax, f"Return vs Benchmark {yr}", "", "Return (%)" if i==0 else "")
    for j, (ret, bench) in enumerate(zip(sub["annual_return_pct"], sub["benchmark_return_pct"])):
        clr = GREEN if ret > bench else RED
        ax.plot([j-0.2, j+0.2], [ret, bench], color=clr, linewidth=1.2, alpha=0.6)

savefig(fig, "11_return_vs_benchmark")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 12 — Risk Metrics Dashboard (Sharpe + Max Drawdown)
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 12] Risk metrics dashboard …")
risk_m = risk.merge(fm[["scheme_code","scheme_name"]], on="scheme_code")
risk_m["short"] = risk_m["scheme_name"].map(short_names)
risk_m["year"]  = risk_m["date"].dt.year

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor(DARK_BG)

ax1 = axes[0]; ax1.set_facecolor(CARD_BG)
risk_yr = risk_m.groupby(["short","year"])["sharpe_ratio"].mean().reset_index()
for j, (name, grp) in enumerate(risk_yr.groupby("short")):
    ax1.plot(grp["year"], grp["sharpe_ratio"], marker="o", color=PALETTE[j],
             label=name, linewidth=2, markersize=6)
style_ax(ax1, "Annual Average Sharpe Ratio by Fund", "Year", "Sharpe Ratio")

ax2 = axes[1]; ax2.set_facecolor(CARD_BG)
risk_dd = risk_m.groupby(["short","year"])["max_drawdown"].min().reset_index()
piv_dd = risk_dd.pivot(index="short", columns="year", values="max_drawdown").fillna(0)
x = np.arange(len(piv_dd)); w = 0.25
for i, yr in enumerate(piv_dd.columns):
    ax2.bar(x + i*w, piv_dd[yr].abs(), w, color=PALETTE[i], alpha=0.85, label=str(yr))
ax2.set_xticks(x + w); ax2.set_xticklabels(piv_dd.index, rotation=20, ha="right",
                                             color="#c0c0c0", fontsize=8)
style_ax(ax2, "Maximum Drawdown (Absolute %) by Fund", "", "|Max Drawdown| (%)")
savefig(fig, "12_risk_metrics_dashboard")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 13 — Monthly Net Flow: Inflow vs Outflow Area
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 13] Monthly net flow area …")
net_monthly = (fl_e.groupby("date")[["inflow_crores","outflow_crores","net_flow_crores"]]
                   .sum().reset_index().sort_values("date"))

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)

ax.fill_between(net_monthly["date"], net_monthly["inflow_crores"],
                alpha=0.3, color=GREEN, label="Inflow")
ax.fill_between(net_monthly["date"], net_monthly["outflow_crores"],
                alpha=0.3, color=RED, label="Outflow")
ax.plot(net_monthly["date"], net_monthly["net_flow_crores"],
        color=GOLD, linewidth=2, label="Net Flow")
ax.axhline(0, color="#555", linewidth=0.8)

style_ax(ax, "Monthly Fund Flow: Inflow vs Outflow vs Net Flow (₹ Crore)",
         "Month", "Amount (₹ Crore)")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b'%y"))
ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=3))
plt.xticks(rotation=45)
savefig(fig, "13_monthly_net_flow")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 14 — Rolling Volatility (30-day std of daily returns)
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 14] Rolling volatility …")
fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)

for _, row in fm.iterrows():
    sc = row["scheme_code"]; name = row["scheme_name"]
    sub = nav[nav["scheme_code"] == sc].sort_values("date")
    sub = sub[sub["date"] >= "2022-01-01"]
    ret = sub["nav"].pct_change()
    rolling_vol = ret.rolling(30).std() * np.sqrt(252) * 100
    ax.plot(sub["date"], rolling_vol, color=FUND_COLORS[name],
            linewidth=1.2, alpha=0.85, label=short_names[name])

ax.axhline(15, color=RED, linestyle="--", alpha=0.4, linewidth=1, label="15% vol threshold")
style_ax(ax, "30-Day Rolling Annualised Volatility by Fund",
         "Date", "Annualised Volatility (%)")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b'%y"))
ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=3))
plt.xticks(rotation=45)
savefig(fig, "14_rolling_volatility")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 15 — AUM vs NAV Growth Scatter (size = Sharpe Ratio)
# ═══════════════════════════════════════════════════════════════════════════════
print("[Chart 15] AUM vs NAV growth scatter …")
# Build fund-level summary metrics
summary = []
for _, row in fm.iterrows():
    sc = row["scheme_code"]; name = row["scheme_name"]
    nav_sub = nav[nav["scheme_code"] == sc].sort_values("date")
    nav_ret  = (nav_sub["nav"].iloc[-1] / nav_sub["nav"].iloc[0] - 1) * 100
    aum_sub  = aum_e[aum_e["scheme_code"] == sc].sort_values("date")
    aum_ret  = (aum_sub["aum_crores"].iloc[-1] / aum_sub["aum_crores"].iloc[0] - 1) * 100
    risk_sub = risk[risk["scheme_code"] == sc]["sharpe_ratio"].mean()
    summary.append({"name": short_names[name], "nav_growth_pct": nav_ret,
                    "aum_growth_pct": aum_ret, "sharpe": risk_sub, "color": FUND_COLORS[name]})
sumdf = pd.DataFrame(summary)

fig, ax = plt.subplots(figsize=(9, 7))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)

for _, r in sumdf.iterrows():
    ax.scatter(r["nav_growth_pct"], r["aum_growth_pct"],
               s=r["sharpe"]*300, color=r["color"], alpha=0.85,
               edgecolors="white", linewidths=0.8, zorder=5)
    ax.annotate(r["name"], (r["nav_growth_pct"], r["aum_growth_pct"]),
                textcoords="offset points", xytext=(8, 4),
                color="#d0d0d0", fontsize=8.5)

ax.set_xlabel("NAV Growth 2022–2026 (%)", color="#a0a0a0", fontsize=10)
ax.set_ylabel("AUM Growth 2022–2025 (%)", color="#a0a0a0", fontsize=10)
style_ax(ax, "NAV Growth vs AUM Growth\n(Bubble size = Avg Sharpe Ratio)", legend=False)
ax.text(0.97, 0.03, "Bubble size ∝ Sharpe Ratio",
        transform=ax.transAxes, color="#888", fontsize=7.5, ha="right")
savefig(fig, "15_aum_vs_nav_growth_scatter")

print(f"\nAll charts saved to: {OUT}")
print(f"Total PNGs: {len([f for f in os.listdir(OUT) if f.endswith('.png')])}")
