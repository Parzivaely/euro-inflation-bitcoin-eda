# -*- coding: utf-8 -*-
"""
### Projekttitel

##  Projekt Kurz Beschreibung
"""

# %% 1. IMPORTS & ORDNER-SETUP
from pathlib import Path
import pandas as pd
from pandas.tseries.offsets import MonthEnd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# %% 2. EZB M3 (STOCKS & WACHSTUMSRATE) BEREINIGEN
m3_stocks_raw = pd.read_csv(RAW_DIR / "ezb_m3_stocks.csv")
m3_stocks = pd.DataFrame({
    "date": pd.to_datetime(m3_stocks_raw["DATE"]) + MonthEnd(0),
    "m3_stocks_mio_eur": m3_stocks_raw.iloc[:, 2],
}).dropna().sort_values("date").reset_index(drop=True)

m3_growth_raw = pd.read_csv(RAW_DIR / "ezb_m3_growth.csv")
m3_growth = pd.DataFrame({
    "date": pd.to_datetime(m3_growth_raw["DATE"]) + MonthEnd(0),
    "m3_growth_yoy_pct": m3_growth_raw.iloc[:, 2],
}).dropna().sort_values("date").reset_index(drop=True)


# %% 3. DESTATIS VPI BEREINIGEN (Monatscodes -> Datum, Sonderzeichen -> NaN)
vpi_raw = pd.read_csv(RAW_DIR / "destatis_vpi.csv", sep=";", encoding="utf-8")

# Nur den reinen Index (2020=100) herausfiltern
vpi = vpi_raw.loc[vpi_raw["value_variable_label"] == "Verbraucherpreisindex"].copy()

# Aus "MONAT03" die Zahl 3 machen und echtes Monatsende-Datum bauen
vpi["monat"] = vpi["1_variable_attribute_code"].str.replace("MONAT", "", regex=False).astype(int)
vpi["date"] = pd.to_datetime({"year": vpi["time"], "month": vpi["monat"], "day": 1}) + MonthEnd(0)

# Deutsche Kommazahlen umwandeln; '-' und '...' werden gezielt zu NaN und entfernt
vpi["vpi_index"] = pd.to_numeric(vpi["value"].str.replace(",", ".", regex=False), errors="coerce")
vpi = vpi[["date", "vpi_index"]].dropna().sort_values("date").reset_index(drop=True)


# %% 4. DESTATIS LÖHNE BEREINIGEN (Quartale -> Datum, Long- zu Wide-Format)
loehne_raw = pd.read_csv(RAW_DIR / "destatis_loehne.csv", sep=";", encoding="utf-8")

loehne = loehne_raw.loc[
    loehne_raw["value_variable_label"].isin(["Nominallohnindex", "Reallohnindex"])
].copy()

# Quartal 1..4 in Quartalsende-Monat 3, 6, 9, 12 umrechnen
loehne["quartal"] = loehne["1_variable_attribute_code"].str.replace("QUART", "", regex=False).astype(int)
loehne["date"] = pd.to_datetime({"year": loehne["time"], "month": loehne["quartal"] * 3, "day": 1}) + MonthEnd(0)
loehne["wert"] = pd.to_numeric(loehne["value"].str.replace(",", ".", regex=False), errors="coerce")

# Long-Format in zwei eigene Spalten drehen (pivot)
loehne = (
    loehne.pivot(index="date", columns="value_variable_label", values="wert")
    .rename(columns={"Nominallohnindex": "nominallohn_index", "Reallohnindex": "reallohn_index"})
    .dropna()
    .sort_index()
    .reset_index()
)
loehne.columns.name = None


# %% 5. BTC/EUR TAGESDATEN BEREINIGEN & DRAWDOWN BERECHNEN
btc_raw = pd.read_csv(RAW_DIR / "btc_eur_daily.csv")

btc_daily = pd.DataFrame({
    "date": pd.to_datetime(btc_raw["Date"], format="%m/%d/%Y"),
    "btc_eur": pd.to_numeric(btc_raw["Price"].str.replace(",", "", regex=False), errors="coerce"),
})
btc_daily = btc_daily.dropna().sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)

# Exakten historischen Rückgang vom bisherigen Allzeithoch (Drawdown in %) auf Tagesbasis berechnen
btc_daily["btc_ath"] = btc_daily["btc_eur"].cummax()
btc_daily["btc_drawdown_pct"] = (btc_daily["btc_eur"] / btc_daily["btc_ath"] - 1) * 100

# Tagesdaten für den Monats-Merge aggregieren (ME = Month End in aktuellem Pandas)
btc_monthly = (
    btc_daily.set_index("date")
    .resample("ME")
    .agg(
        btc_eur_mean=("btc_eur", "mean"),
        btc_eur_close=("btc_eur", "last"),
        btc_max_drawdown_pct=("btc_drawdown_pct", "min"),
    )
    .reset_index()
)


# %% 6. MASTER-TABELLEN ZUSAMMENFÜHREN & FEATURE ENGINEERING
# --- A) Monatliche Master-Tabelle ---
master_monthly = (
    m3_stocks
    .merge(m3_growth, on="date", how="inner")
    .merge(vpi, on="date", how="inner")
    .merge(btc_monthly, on="date", how="left")
    .sort_values("date")
    .reset_index(drop=True)
)

# Vorjahres-Veränderungsraten (YoY %) gegen Scheinkorrelation
master_monthly["vpi_yoy_pct"] = master_monthly["vpi_index"].pct_change(12) * 100
master_monthly["m3_stocks_yoy_pct"] = master_monthly["m3_stocks_mio_eur"].pct_change(12) * 100

# Time-Lags für die Hypothesenprüfung (6, 12, 18, 24 Monate Zeitverzug)
for lag in [6, 12, 18, 24]:
    master_monthly[f"m3_growth_lag_{lag}m"] = master_monthly["m3_growth_yoy_pct"].shift(lag)

# Teil B: Deutscher Warenkorb (VPI) umgerechnet in Satoshis (1 BTC = 100.000.000 Satoshis)
master_monthly["vpi_in_sats"] = (master_monthly["vpi_index"] / master_monthly["btc_eur_mean"]) * 1e8

# Einheitliche Indexierung auf Basis Januar 2015 = 100 für direkte Vergleichbarkeit
basis_zeile = master_monthly.loc[master_monthly["date"] == pd.Timestamp("2015-01-31")].iloc[0]
for quelle, ziel in [
    ("m3_stocks_mio_eur", "m3_idx_2015"),
    ("vpi_index", "vpi_idx_2015"),
    ("btc_eur_mean", "btc_idx_2015"),
    ("vpi_in_sats", "vpi_sats_idx_2015"),
]:
    master_monthly[ziel] = (master_monthly[quelle] / basis_zeile[quelle]) * 100

# --- B) Quartals-Master-Tabelle (inkl. Löhne) ---
macro_quarterly = (
    master_monthly.set_index("date")[["m3_stocks_mio_eur", "m3_growth_yoy_pct", "vpi_index", "vpi_yoy_pct", "btc_eur_mean"]]
    .resample("QE")
    .mean()
    .reset_index()
)

master_quarterly = macro_quarterly.merge(loehne, on="date", how="inner")

# Lohn-Indizes zusätzlich auf Start-Quartal = 100 normieren, um die Kaufkraft-Schere direkt zu messen
for col, new_col in [("nominallohn_index", "nominallohn_idx_start"), ("reallohn_index", "reallohn_idx_start")]:
    master_quarterly[new_col] = (master_quarterly[col] / master_quarterly[col].iloc[0]) * 100
master_quarterly["kaufkraft_luecke_pkt"] = (
    master_quarterly["nominallohn_idx_start"] - master_quarterly["reallohn_idx_start"]
)


# %% 7. SPEICHERN & QUALITÄTS-CHECK
btc_daily.to_csv(PROCESSED_DIR / "btc_daily_clean.csv", index=False)
master_monthly.to_csv(PROCESSED_DIR / "master_monthly.csv", index=False)
master_quarterly.to_csv(PROCESSED_DIR / "master_quarterly.csv", index=False)

print("ERFOLGREICH GESPEICHERT IN:", PROCESSED_DIR.resolve())
print("-" * 65)
print(f"btc_daily_clean:  {btc_daily.shape} | {btc_daily['date'].min().date()} bis {btc_daily['date'].max().date()}")
print(f"master_monthly:   {master_monthly.shape} | {master_monthly['date'].min().date()} bis {master_monthly['date'].max().date()}")
print(f"master_quarterly: {master_quarterly.shape} | {master_quarterly['date'].min().date()} bis {master_quarterly['date'].max().date()}")

print("\n--- Fehlende Werte im Kern-Zeitraum ab 2015 (master_monthly) ---")
kern_ab_2015 = master_monthly.loc[master_monthly["date"] >= "2015-01-01"]
print(kern_ab_2015.isna().sum())

print("\n--- Vorschau master_monthly (letzte 3 Monate) ---")
print(master_monthly[["date", "m3_growth_yoy_pct", "vpi_yoy_pct", "btc_eur_mean", "vpi_sats_idx_2015"]].tail(3))