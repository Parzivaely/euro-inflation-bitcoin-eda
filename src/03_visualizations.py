# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 13:32:28 2026

@author: Parzival
"""

# %% 1. IMPORTS, ORDNER-SETUP & EINHEITLICHES DESIGN
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROCESSED_DIR = Path("data/processed")
FIGURES_DIR   = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Einheitlicher, moderner Corporate-Stil für alle 6 Grafiken
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.8,
    "font.size": 10.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
})

# Farbpalette (konsistent über das gesamte Projekt)
COL_BLUE   = "#1E3A8A"  # EZB M3 / Nominallohn
COL_RED    = "#DC2626"  # VPI / Inflation / Risiko
COL_GREEN  = "#059669"  # Reallohn / Positiv
COL_ORANGE = "#F59E0B"  # Bitcoin / Satoshis
COL_GRAY   = "#64748B"  # Hilfslinien / Quellen

# Angereicherte Daten aus Phase 6 laden
df_m    = pd.read_csv(PROCESSED_DIR / "eda_monthly_enriched.csv", parse_dates=["date"])
df_q    = pd.read_csv(PROCESSED_DIR / "eda_quarterly_enriched.csv", parse_dates=["date"])
df_lags = pd.read_csv(PROCESSED_DIR / "eda_lag_correlations.csv")
df_btc  = pd.read_csv(PROCESSED_DIR / "btc_daily_clean.csv", parse_dates=["date"])
df_btc  = df_btc.loc[df_btc["date"] >= "2015-01-01"].copy()

def style_axes(ax, quelle_text):
    """Entfernt unnötige Rahmen und ergänzt eine einheitliche Quellenzeile."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.annotate(
        quelle_text, xy=(0, -0.15), xycoords="axes fraction",
        fontsize=8.5, color=COL_GRAY
    )


# %% 2. CHART 1: MAKRO-ÜBERBLICK (M3 VS. VPI, INDEXIERT 2015 = 100)
fig, ax = plt.subplots(figsize=(10, 5.5))

# Endwerte und prozentualen Zuwachs seit Jan 2015 dynamisch auslesen
letztes_datum = df_m["date"].iloc[-1]
m3_ende = df_m["m3_idx_2015"].iloc[-1]
vpi_ende = df_m["vpi_idx_2015"].iloc[-1]
m3_plus = m3_ende - 100
vpi_plus = vpi_ende - 100

# Zahlen ins deutsche Komma-Format bringen (z. B. 70.3 -> "70,3")
m3_ende_txt = f"{m3_ende:.1f}".replace(".", ",")
vpi_ende_txt = f"{vpi_ende:.1f}".replace(".", ",")
m3_plus_txt = f"{m3_plus:.1f}".replace(".", ",")
vpi_plus_txt = f"{vpi_plus:.1f}".replace(".", ",")

ax.plot(df_m["date"], df_m["m3_idx_2015"], color=COL_BLUE, linewidth=2.5,
        label=f"EZB Geldmenge M3 (+{m3_plus_txt} %)")
ax.plot(df_m["date"], df_m["vpi_idx_2015"], color=COL_RED, linewidth=2.5,
        label=f"Verbraucherpreisindex DE (+{vpi_plus_txt} %)")
ax.axhline(100, color=COL_GRAY, linestyle=":", linewidth=1)

# Endwerte dynamisch direkt an die Linien schreiben
ax.annotate(m3_ende_txt, xy=(letztes_datum, m3_ende), xytext=(6, 0),
            textcoords="offset points", color=COL_BLUE, fontweight="bold", va="center")
ax.annotate(vpi_ende_txt, xy=(letztes_datum, vpi_ende), xytext=(6, 0),
            textcoords="offset points", color=COL_RED, fontweight="bold", va="center")

ax.set_title(
    f"Euro-Geldmenge M3 wuchs seit 2015 um {m3_plus_txt} % – Verbraucherpreise stiegen um {vpi_plus_txt} %",
    loc="left", pad=12
)
ax.set_ylabel("Index (Januar 2015 = 100)")
ax.legend(frameon=True, facecolor="white")
style_axes(ax, "Quelle: EZB Data Portal (M3 Stocks), Destatis GENESIS (61111-0002) | Zeitraum: 01/2015–09/2026")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "01_m3_vs_vpi_index.png", dpi=200, bbox_inches="tight")
plt.show()

# %% 3. CHART 2: TIME-LAG-KORRELATION (SCHUTZ VOR SCHEINKORRELATION)
fig, ax = plt.subplots(figsize=(9.5, 5))

farben = [COL_ORANGE if lag == 24 else (COL_RED if r < 0 else COL_BLUE)
          for lag, r in zip(df_lags["lag_monate"], df_lags["pearson_r"])]

balken = ax.bar(df_lags["lag_monate"].astype(str) + " M.", df_lags["pearson_r"], color=farben, width=0.6)
ax.axhline(0, color="black", linewidth=1)

# Werte über/unter jeden Balken schreiben
for b, r in zip(balken, df_lags["pearson_r"]):
    offset = 0.03 if r >= 0 else -0.06
    ax.text(b.get_x() + b.get_width() / 2, r + offset, f"{r:+.2f}",
            ha="center", va="bottom" if r >= 0 else "top", fontweight="bold", fontsize=9.5)

ax.set_ylim(-0.42, 0.90)
ax.set_title("Stärkste Korrelation zwischen M3-Wachstum und Inflation erst nach 24 Monaten (r = 0,75)", loc="left", pad=12)
ax.set_xlabel("Zeitverzug (Lag) des EZB-M3-Wachstums gegenüber dem deutschen VPI")
ax.set_ylabel("Pearson-Korrelationskoeffizient (r)")
style_axes(ax, "Hinweis: Basis sind YoY-Wachstumsraten (keine Niveau-Trends) | Zeitraum: 01/2015–09/2026")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "02_time_lag_correlation.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 4. CHART 3: LINEARE REGRESSION & RESIDUENANALYSE (3-TEILIGER MODELL-CHECK)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# Subplot A: Scatter + OLS-Regressionsgerade
axes[0].scatter(df_m["m3_best_lag"], df_m["vpi_yoy_pct"], alpha=0.65, color=COL_BLUE, label="Monatswerte")
x_sort = np.sort(df_m["m3_best_lag"])
y_sort = -0.230 + 0.587 * x_sort
axes[0].plot(x_sort, y_sort, color=COL_RED, linewidth=2.2, label="OLS-Gerade (R² = 0,565)")
axes[0].set_title("A) OLS-Modell (Lag 24 Monate)", loc="left")
axes[0].set_xlabel("M3-Wachstum vor 24 Monaten (%)")
axes[0].set_ylabel("Deutsche VPI-Inflation YoY (%)")
axes[0].legend(fontsize=9)

# Subplot B: Residuen im Zeitverlauf (macht 2022 & 2025 sofort sichtbar!)
axes[1].bar(df_m["date"], df_m["residuum"], width=25,
            color=[COL_RED if r > 0 else COL_BLUE for r in df_m["residuum"]], alpha=0.8)
axes[1].axhline(0, color="black", linewidth=1)
axes[1].set_title("B) Residuen über Zeit (Ist minus Modell)", loc="left")
axes[1].set_xlabel("Jahr")
axes[1].set_ylabel("Modellfehler (Prozentpunkte)")
axes[1].annotate("Energie-Schock\n2022 (+2,9 Pp.)", xy=(pd.Timestamp("2022-10-31"), 2.94),
                 xytext=(pd.Timestamp("2018-06-01"), 3.1),
                 arrowprops=dict(arrowstyle="->", color=COL_RED), fontsize=8.5, color=COL_RED, fontweight="bold")
axes[1].annotate("Zähe Inflation\n2025 (+3,4 Pp.)", xy=(pd.Timestamp("2025-09-30"), 3.36),
                 xytext=(pd.Timestamp("2022-09-01"), 3.55),
                 arrowprops=dict(arrowstyle="->", color=COL_RED), fontsize=8.5, color=COL_RED, fontweight="bold")
axes[1].set_ylim(-2.5, 4.3)

# Subplot C: Histogramm der Residuen
axes[2].hist(df_m["residuum"], bins=18, color=COL_GRAY, edgecolor="white", alpha=0.85)
axes[2].axvline(0, color=COL_RED, linestyle="--", linewidth=1.5)
axes[2].set_title("C) Verteilung der Residuen (RMSE = 1,43 Pp.)", loc="left")
axes[2].set_xlabel("Residuum (Prozentpunkte)")
axes[2].set_ylabel("Anzahl Monate")

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.suptitle("Geldmenge M3 erklärt 56,5 % der Inflationsvarianz – Residuen zeigen Schocks 2022 & 2025",
             fontsize=13.5, fontweight="bold", x=0.01, ha="left", y=1.02)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "03_ols_regression_residuals.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 5. CHART 4: DIE KAUFKRAFT-SCHERE (NOMINAL- VS. REALLOHN DEUTSCHLAND)
fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(df_q["date"], df_q["nom_idx_2015"], color=COL_BLUE, linewidth=2.5, marker="o", markersize=3.5,
        label="Nominallohnindex (+51,1 %)")
ax.plot(df_q["date"], df_q["real_idx_2015"], color=COL_GREEN, linewidth=2.5, marker="o", markersize=3.5,
        label="Reallohnindex (+13,5 %)")

# Fläche zwischen Nominal- und Reallohn schattieren (= von Inflation aufgefressener Teil)
ax.fill_between(df_q["date"], df_q["real_idx_2015"], df_q["nom_idx_2015"],
                color=COL_RED, alpha=0.14, label="Inflations-Abzug (Schere: 37,7 Pkt.)")

# Reallohn-Einbruch 2020 -> 2022 markieren
ax.annotate("Reallohn-Einbruch:\n-16,4 % (Q4/2020 bis Q3/2022)",
            xy=(pd.Timestamp("2022-09-30"), df_q.loc[df_q["date"] == "2022-09-30", "real_idx_2015"].iloc[0]),
            xytext=(pd.Timestamp("2018-06-01"), 97),
            arrowprops=dict(arrowstyle="->", color=COL_RED, lw=1.5),
            fontsize=9.5, fontweight="bold", color=COL_RED)

ax.set_title("Nominallöhne stiegen um 51,1 %, doch real blieben nur +13,5 % Kaufkraft übrig", loc="left", pad=12)
ax.set_ylabel("Index (Q1 2015 = 100)")
ax.legend(frameon=True, facecolor="white", loc="upper left")
style_axes(ax, "Quelle: Destatis GENESIS (62361-0010, Quartalsdaten) | Zeitraum: Q1/2015–Q2/2026")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "04_kaufkraft_schere_loehne.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 6. CHART 5: TEIL B – DEUTSCHER WARENKORB IN EURO VS. IN SATOSHIS
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Links: Warenkorb in Euro (linear)
axes[0].plot(df_m["date"], df_m["vpi_idx_2015"], color=COL_RED, linewidth=2.5)
axes[0].fill_between(df_m["date"], 100, df_m["vpi_idx_2015"], color=COL_RED, alpha=0.12)
axes[0].set_title("In Euro gemessen: +36,0 % teurer", loc="left", color=COL_RED)
axes[0].set_ylabel("Warenkorb-Index (Jan 2015 = 100)")

# Rechts: Warenkorb in Satoshis (logarithmische Y-Achse!)
axes[1].plot(df_m["date"], df_m["vpi_sats_idx_2015"], color=COL_ORANGE, linewidth=2.5)
axes[1].set_yscale("log")
axes[1].set_title("In Bitcoin (Satoshis) gemessen: -99,58 % günstiger (Log-Skala)", loc="left", color="#B45309")
axes[1].set_ylabel("Warenkorb-Index in Satoshis (Log-Skala, Jan 2015 = 100)")

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.suptitle("Derselbe deutsche Warenkorb: +36 % Teuerung in Euro vs. -99,6 % Preisrückgang in Satoshis",
             fontsize=13, fontweight="bold", x=0.01, ha="left", y=1.02)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "05_warenkorb_eur_vs_satoshis.png", dpi=200, bbox_inches="tight")
plt.show()


# %% 7. CHART 6: EHRLICHER RISIKO-CHECK (BTC DRAWDOWN & HALTEDAUER)
fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.6, 1]})

# Links: Underwater-/Drawdown-Chart (Tagesbasis)
axes[0].fill_between(df_btc["date"], df_btc["btc_drawdown_pct"], 0, color=COL_RED, alpha=0.35)
axes[0].plot(df_btc["date"], df_btc["btc_drawdown_pct"], color=COL_RED, linewidth=1)
axes[0].axhline(-50, color=COL_GRAY, linestyle="--", linewidth=1)
axes[0].annotate("Max. Drawdown: -82,5 %\n(Dez 2018)", xy=(pd.Timestamp("2018-12-15"), -82.5),
                 xytext=(pd.Timestamp("2020-01-01"), -80),
                 arrowprops=dict(arrowstyle="->", color="black"), fontsize=9, fontweight="bold")
axes[0].set_title("A) Rückgang vom Allzeithoch (Tagesdaten)", loc="left")
axes[0].set_ylabel("Drawdown vom Höchststand (%)")
axes[0].set_ylim(-92, 5)

# Rechts: Anteil Tage im Plus je Haltedauer
halte_labels = ["30 Tage", "1 Jahr\n(365 T.)", "4 Jahre\n(1.460 T.)"]
anteile_plus = [57.1, 71.9, 100.0]
balken_h = axes[1].bar(halte_labels, anteile_plus, color=[COL_RED, COL_ORANGE, COL_GREEN], width=0.55)
for b, wert in zip(balken_h, anteile_plus):
    axes[1].text(b.get_x() + b.get_width() / 2, wert + 2, f"{wert:.1f} %",
                 ha="center", fontweight="bold", fontsize=10.5)
axes[1].set_ylim(0, 115)
axes[1].set_title("B) Anteil positiver Einstiege ab 2015", loc="left")
axes[1].set_ylabel("Historische Gewinn-Wahrscheinlichkeit (%)")

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.suptitle("Kehrseite des Bitcoin-Benchmarks: Bis zu -82,5 % Einbruch, aber 100 % im Plus bei 4 Jahren Haltedauer",
             fontsize=12.5, fontweight="bold", x=0.01, ha="left", y=1.02)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "06_btc_drawdown_und_haltedauer.png", dpi=200, bbox_inches="tight")
plt.show()

print("Alle 6 Grafiken erfolgreich gespeichert in:", FIGURES_DIR.resolve())