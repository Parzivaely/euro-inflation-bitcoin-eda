# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 13:25:00 2026

@author: Parzival
"""

# %% 1. IMPORTS & BEREINIGTE DATEN LADEN
from pathlib import Path
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")

# parse_dates=["date"] liest die Datumsspalte direkt wieder als echtes datetime ein
df_m_full = pd.read_csv(PROCESSED_DIR / "master_monthly.csv", parse_dates=["date"])
df_q_full = pd.read_csv(PROCESSED_DIR / "master_quarterly.csv", parse_dates=["date"])
df_btc    = pd.read_csv(PROCESSED_DIR / "btc_daily_clean.csv", parse_dates=["date"])

# Kern-Analysefenster ab Januar 2015 definieren
START_DATE = "2015-01-01"
df_m = df_m_full.loc[df_m_full["date"] >= START_DATE].copy().reset_index(drop=True)
df_q = df_q_full.loc[df_q_full["date"] >= START_DATE].copy().reset_index(drop=True)

# Lohn-Indizes sauber auf Q1 2015 = 100 normieren (passend zur Monatsbasis 2015)
for col, ziel in [("nominallohn_index", "nom_idx_2015"), ("reallohn_index", "real_idx_2015")]:
    df_q[ziel] = (df_q[col] / df_q[col].iloc[0]) * 100
df_q["kaufkraft_schere_2015"] = df_q["nom_idx_2015"] - df_q["real_idx_2015"]

print(f"Monatsdaten geladen:   {len(df_m)} Monate ({df_m['date'].min().date()} bis {df_m['date'].max().date()})")
print(f"Quartalsdaten geladen: {len(df_q)} Quartale ({df_q['date'].min().date()} bis {df_q['date'].max().date()})")


# %% 2. DESKRIPTIVE KERNKENNZAHLEN ("DAS WAS" FÜR DIE EXECUTIVE SUMMARY)
erste = df_m.iloc[0]
letzte = df_m.iloc[-1]

m3_plus_pct   = (letzte["m3_stocks_mio_eur"] / erste["m3_stocks_mio_eur"] - 1) * 100
vpi_plus_pct  = (letzte["vpi_index"] / erste["vpi_index"] - 1) * 100
btc_plus_pct  = (letzte["btc_eur_mean"] / erste["btc_eur_mean"] - 1) * 100
sats_diff_pct = (letzte["vpi_in_sats"] / erste["vpi_in_sats"] - 1) * 100

# Kaufkraftverlust von 10.000 € Bargeld seit Jan 2015 (real in Preisen von 2015)
realwert_10k_eur = 10000 * (erste["vpi_index"] / letzte["vpi_index"])

# Inflations-Höchststand ermitteln
peak_vpi_zeile = df_m.loc[df_m["vpi_yoy_pct"].idxmax()]

print("=" * 65)
print("1. GESAMTENTWICKLUNG SEIT JANUAR 2015")
print(f"EZB Geldmenge M3:      {erste['m3_stocks_mio_eur']/1e6:.2f} Bio. € -> {letzte['m3_stocks_mio_eur']/1e6:.2f} Bio. € ({m3_plus_pct:+.1f} %)")
print(f"Verbraucherpreise DE:  {vpi_plus_pct:+.1f} % (Peak YoY: {peak_vpi_zeile['vpi_yoy_pct']:.2f} % im {peak_vpi_zeile['date'].strftime('%Y-%m')})")
print(f"Realwert von 10.000 €: {realwert_10k_eur:,.0f} € (realer Kaufkraftverlust: {10000 - realwert_10k_eur:,.0f} €)")
print(f"BTC/EUR Monatsmittel:  {erste['btc_eur_mean']:,.1f} € -> {letzte['btc_eur_mean']:,.1f} € ({btc_plus_pct:+,.0f} %)")
print(f"Warenkorb in Satoshis: {sats_diff_pct:+.2f} % (Index 2015=100 -> {letzte['vpi_sats_idx_2015']:.2f})")


# %% 3. HYPOTHESE 1: SCHEINKORRELATION VS. TIME-LAG-KORRELATION (0 BIS 24 MONATE)
# A) Naive Niveau-Korrelation (Trend gegen Trend -> anfällig für Scheinkorrelation)
r_niveau = df_m["m3_stocks_mio_eur"].corr(df_m["vpi_index"])

# B) Saubere Wachstumsraten-Korrelation über Lags von 0 bis 24 Monaten
# WICHTIG: shift() passiert auf df_m_full (ab 2013), danach schneiden wir ab 2015 zu -> keine Lücken!
lag_ergebnisse = []
for lag in range(0, 25, 3):
    verschoben = df_m_full["m3_growth_yoy_pct"].shift(lag)
    temp = pd.DataFrame({
        "date": df_m_full["date"],
        "m3_lag": verschoben,
        "vpi_yoy": df_m_full["vpi_yoy_pct"]
    })
    temp_ab_2015 = temp.loc[temp["date"] >= START_DATE]
    r_wert = temp_ab_2015["m3_lag"].corr(temp_ab_2015["vpi_yoy"])
    lag_ergebnisse.append({"lag_monate": lag, "pearson_r": r_wert})

df_lags = pd.DataFrame(lag_ergebnisse)
bester_lag = int(df_lags.loc[df_lags["pearson_r"].idxmax(), "lag_monate"])
bestes_r   = df_lags["pearson_r"].max()

print("=" * 65)
print("2. KORRELATIONS-CHECK (SCHEINKORRELATION VS. TIME-LAG)")
print(f"Niveau-Korrelation (M3 Bestand vs. VPI Index): r = {r_niveau:.3f} (Achtung: Trend-Effekt!)")
print("\nWachstumsraten-Korrelation (M3 YoY vs. VPI YoY nach Zeitverzug):")
print(df_lags.to_string(index=False))
print(f"\n-> Stärkster Zusammenhang bei Lag = {bester_lag} Monaten (r = {bestes_r:.3f})")


# %% 4. HYPOTHESE 1B: LINEARE REGRESSION & RESIDUENANALYSE (REINES NUMPY / OLS)
# Exakte Spalte für den stärksten Lag auf df_m_full berechnen und ab 2015 zuweisen
df_m["m3_best_lag"] = df_m_full["m3_growth_yoy_pct"].shift(bester_lag).loc[df_m_full["date"] >= START_DATE].values

x = df_m["m3_best_lag"].values    # Prädiktor: M3-Wachstum zeitverzögert
y = df_m["vpi_yoy_pct"].values    # Zielvariable: Deutsche Inflationsrate (YoY %)

# Geschlossene OLS-Lösung direkt mit NumPy
x_mean = np.mean(x)
y_mean = np.mean(y)
beta_1 = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
beta_0 = y_mean - beta_1 * x_mean

df_m["vpi_yoy_pred"] = beta_0 + beta_1 * x
df_m["residuum"]     = y - df_m["vpi_yoy_pred"]

# Gütemaße (R², RMSE, MAE) direkt mit NumPy
ss_res = np.sum(df_m["residuum"] ** 2)
ss_tot = np.sum((y - y_mean) ** 2)
r2   = 1 - (ss_res / ss_tot)
rmse = np.sqrt(np.mean(df_m["residuum"] ** 2))
mae  = np.mean(np.abs(df_m["residuum"]))

print("=" * 65)
print(f"3. LINEARE REGRESSION (OLS): VPI YoY ~ M3 Growth (Lag {bester_lag} Monate)")
print(f"Gleichung: VPI_hat = {beta_0:.3f} + {beta_1:.3f} * M3_Growth_Lag{bester_lag}")
print(f"R² (Erklärte Varianz): {r2:.3f} ({r2*100:.1f} %)")
print(f"RMSE:                  {rmse:.2f} Prozentpunkte")
print(f"MAE:                   {mae:.2f} Prozentpunkte")

print("\n--- Top 5 positive Residuen (Monate, in denen Inflation deutlich höher war als M3 allein erklärt) ---")
top_residuen = df_m.nlargest(5, "residuum")[["date", "m3_best_lag", "vpi_yoy_pct", "vpi_yoy_pred", "residuum"]]
print(top_residuen.to_string(index=False))

# %% 5. HYPOTHESE 2 & 3: KAUFKRAFT-SCHERE (LÖHNE) & BITCOIN-RISIKO-CHECK
# --- A) Löhne (Quartalsdaten ab 2015) ---
q_ende = df_q.iloc[-1]
real_tief_ab_2020 = df_q.loc[df_q["date"] >= "2020-01-01"].nsmallest(1, "real_idx_2015").iloc[0]
real_hoch_vor_krise = df_q.loc[df_q["date"] <= "2021-12-31"].nlargest(1, "real_idx_2015").iloc[0]
reallohn_einbruch_pct = (real_tief_ab_2020["real_idx_2015"] / real_hoch_vor_krise["real_idx_2015"] - 1) * 100

print("=" * 65)
print("4. HYPOTHESE 2: NOMINAL- VS. REALLÖHNE (DEUTSCHLAND, AB Q1 2015)")
print(f"Nominallohn-Wachstum seit Q1 2015: {q_ende['nom_idx_2015'] - 100:+.1f} %")
print(f"Reallohn-Wachstum seit Q1 2015:    {q_ende['real_idx_2015'] - 100:+.1f} %")
print(f"Kaufkraft-Schere (Differenz):      {q_ende['kaufkraft_schere_2015']:.1f} Indexpunkte")
print(f"Stärkster Reallohn-Einbruch:       {reallohn_einbruch_pct:.1f} % (vom Hoch {real_hoch_vor_krise['date'].date()} zum Tief {real_tief_ab_2020['date'].date()})")

# --- B) Bitcoin Risiko & Zeithorizont (Tagesdaten ab 2015) ---
btc_ab_2015 = df_btc.loc[df_btc["date"] >= START_DATE].copy()
schlimmster_dd = btc_ab_2015.loc[btc_ab_2015["btc_drawdown_pct"].idxmin()]

# Vergleich jährliche Volatilität (Standardabweichung der monatlichen Veränderungsraten)
vol_vpi = df_m["vpi_index"].pct_change().std() * 100
vol_btc = df_m["btc_eur_mean"].pct_change().std() * 100

print("\n" + "=" * 65)
print("5. HYPOTHESE 3: BITCOIN RISIKO-, VOLATILITÄTS- & ZEITHORIZONT-CHECK")
print(f"Maximaler Drawdown (ab 2015): {schlimmster_dd['btc_drawdown_pct']:.1f} % (am {schlimmster_dd['date'].date()}, Kurs: {schlimmster_dd['btc_eur']:,.0f} €)")
print(f"Monatliche Schwankung (Std):  VPI = {vol_vpi:.2f} % vs. BTC/EUR = {vol_btc:.2f} %")

print("\nHistorische Haltedauer-Analyse (alle Einstiegstage ab 2015):")
for label, tage in [("30 Tage", 30), ("1 Jahr (365 T.)", 365), ("4 Jahre (1460 T.)", 1460)]:
    renditen = btc_ab_2015["btc_eur"].pct_change(periods=tage).dropna() * 100
    anteil_plus = (renditen > 0).mean() * 100
    print(f"  {label:<18} | Anteil im Plus: {anteil_plus:5.1f} % | Median: {renditen.median():+7.1f} % | Worst Case: {renditen.min():+6.1f} %")


# %% 6. ERGEBNISSE FÜR DIE VISUALISIERUNGEN (PHASE 7) SPEICHERN
df_m.to_csv(PROCESSED_DIR / "eda_monthly_enriched.csv", index=False)
df_q.to_csv(PROCESSED_DIR / "eda_quarterly_enriched.csv", index=False)
df_lags.to_csv(PROCESSED_DIR / "eda_lag_correlations.csv", index=False)
print("\nAnalyse-Tabellen für Phase 7 erfolgreich in data/processed/ gespeichert!")