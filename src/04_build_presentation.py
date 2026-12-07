# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 14:32:06 2026

@author: Parzival
"""

# %% 1. IMPORTS & PFAD-SETUP
from pathlib import Path
import json
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
PRES_DIR      = Path("presentation")
PRES_DIR.mkdir(parents=True, exist_ok=True)


# %% 2. ANALYSE-DATEN LADEN & KENNZAHLEN DYNAMISCH BERECHNEN
df_m    = pd.read_csv(PROCESSED_DIR / "eda_monthly_enriched.csv", parse_dates=["date"])
df_q    = pd.read_csv(PROCESSED_DIR / "eda_quarterly_enriched.csv", parse_dates=["date"])
df_lags = pd.read_csv(PROCESSED_DIR / "eda_lag_correlations.csv")
df_btc  = pd.read_csv(PROCESSED_DIR / "btc_daily_clean.csv", parse_dates=["date"])
df_btc  = df_btc.loc[df_btc["date"] >= "2015-01-01"].copy().reset_index(drop=True)

# Kern-KPIs aus den echten Tabellen berechnen
erste, letzte = df_m.iloc[0], df_m.iloc[-1]
m3_plus_pct   = (letzte["m3_stocks_mio_eur"] / erste["m3_stocks_mio_eur"] - 1) * 100
vpi_plus_pct  = (letzte["vpi_index"] / erste["vpi_index"] - 1) * 100
sats_diff_pct = (letzte["vpi_in_sats"] / erste["vpi_in_sats"] - 1) * 100
realwert_10k  = 10000 * (erste["vpi_index"] / letzte["vpi_index"])
verlust_10k   = 10000 - realwert_10k

# OLS-Gütemaße & Sortierung für die Regressionsgerade
y_true = df_m["vpi_yoy_pct"].values
y_pred = df_m["vpi_yoy_pred"].values
res    = df_m["residuum"].values
r2_pct = (1 - np.sum(res ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)) * 100
rmse   = np.sqrt(np.mean(res ** 2))

df_ols_sorted = df_m.sort_values("m3_best_lag")

# Lohn-Kennzahlen
nom_plus_pct  = df_q["nom_idx_2015"].iloc[-1] - 100
real_plus_pct = df_q["real_idx_2015"].iloc[-1] - 100
q_tief = df_q.loc[df_q["date"] >= "2020-01-01"].nsmallest(1, "real_idx_2015").iloc[0]
q_hoch = df_q.loc[df_q["date"] <= "2021-12-31"].nlargest(1, "real_idx_2015").iloc[0]
lohn_einbruch = (q_tief["real_idx_2015"] / q_hoch["real_idx_2015"] - 1) * 100

# Bitcoin Drawdown & Haltedauer-Check
max_dd = df_btc["btc_drawdown_pct"].min()
halte_labels = ["30 Tage", "1 Jahr (365 T.)", "4 Jahre (1.460 T.)"]
halte_plus, halte_median, halte_worst = [], [], []
for tage in [30, 365, 1460]:
    rend = df_btc["btc_eur"].pct_change(periods=tage).dropna() * 100
    halte_plus.append(round(float((rend > 0).mean() * 100), 1))
    halte_median.append(round(float(rend.median()), 1))
    halte_worst.append(round(float(rend.min()), 1))

# Bestes Lag-Ergebnis
bester_lag = int(df_lags.loc[df_lags["pearson_r"].idxmax(), "lag_monate"])
bestes_r   = float(df_lags["pearson_r"].max())

# Alle Chart-Daten sauber in ein JSON-fähiges Dictionary packen
payload = {
    "kpi": {
        "m3_plus": f"+{m3_plus_pct:.1f} %".replace(".", ","),
        "m3_range": f"{erste['m3_stocks_mio_eur']/1e6:.2f} → {letzte['m3_stocks_mio_eur']/1e6:.2f} Bio. €".replace(".", ","),
        "vpi_plus": f"+{vpi_plus_pct:.1f} %".replace(".", ","),
        "verlust_10k": f"−{verlust_10k:,.0f} €".replace(",", "."),
        "realwert_10k": f"{realwert_10k:,.0f} €".replace(",", "."),
        "best_r": f"r = {bestes_r:.3f}".replace(".", ","),
        "best_lag": f"{bester_lag} Monate (R² = {r2_pct:.1f} %)".replace(".", ","),
        "lohn_split": f"+{nom_plus_pct:.1f} % vs. +{real_plus_pct:.1f} %".replace(".", ","),
        "lohn_einbruch": f"{lohn_einbruch:.1f} %".replace(".", ","),
        "sats_diff": f"{sats_diff_pct:.2f} %".replace(".", ","),
        "max_dd": f"{max_dd:.1f} %".replace(".", ","),
        "rmse": f"{rmse:.2f} Pp.".replace(".", ","),
        "r2": f"{r2_pct:.1f} %".replace(".", ","),
    },
    "monthly": {
        "dates": df_m["date"].dt.strftime("%Y-%m-%d").tolist(),
        "m3_idx": df_m["m3_idx_2015"].round(2).tolist(),
        "m3_bio": (df_m["m3_stocks_mio_eur"] / 1e6).round(2).tolist(),
        "vpi_idx": df_m["vpi_idx_2015"].round(2).tolist(),
        "vpi_yoy": df_m["vpi_yoy_pct"].round(2).tolist(),
        "m3_lag": df_m["m3_best_lag"].round(2).tolist(),
        "residuum": df_m["residuum"].round(2).tolist(),
        "vpi_sats_idx": df_m["vpi_sats_idx_2015"].round(4).tolist(),
        "btc_mean": df_m["btc_eur_mean"].round(1).tolist(),
    },
    "ols_line": {
        "x": df_ols_sorted["m3_best_lag"].round(2).tolist(),
        "y": df_ols_sorted["vpi_yoy_pred"].round(2).tolist(),
    },
    "lags": {
        "labels": [f"{int(m)} M." for m in df_lags["lag_monate"]],
        "r": df_lags["pearson_r"].round(3).tolist(),
    },
    "quarterly": {
        "dates": df_q["date"].dt.strftime("%Y-%m-%d").tolist(),
        "nom": df_q["nom_idx_2015"].round(2).tolist(),
        "real": df_q["real_idx_2015"].round(2).tolist(),
    },
    "btc_daily": {
        "dates": df_btc["date"].dt.strftime("%Y-%m-%d").tolist(),
        "eur": df_btc["btc_eur"].round(1).tolist(),
        "dd": df_btc["btc_drawdown_pct"].round(2).tolist(),
    },
    "holding": {
        "labels": halte_labels,
        "plus": halte_plus,
        "median": halte_median,
        "worst": halte_worst,
    },
}


# %% 3. HTML-PRÄSENTATIONS-VORLAGE (9 FOLIEN MIT INTERAKTIVEM PLOTLY.JS)
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="de">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Euro-Geldmenge, Kaufkraft &amp; Bitcoin-Benchmark (2015–2026)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --navy: #0F172A;
      --blue: #1E3A8A;
      --red: #DC2626;
      --green: #059669;
      --orange: #D97706;
      --gray: #64748B;
      --bg: #F1F5F9;
      --card: #FFFFFF;
      --border: #E2E8F0;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--navy);
      color: var(--navy);
      height: 100vh;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .deck {
      flex: 1;
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px 28px 12px;
      min-height: 0;
    }
    .slide {
      display: none;
      width: 100%;
      max-width: 1280px;
      height: 100%;
      background: var(--card);
      border-radius: 16px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.38);
      padding: 34px 44px 26px;
      flex-direction: column;
      overflow-y: auto;
      animation: fadeIn 0.25s ease;
    }
    .slide.active { display: flex; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }

    /* Titelfolie */
    .slide.title-slide {
      background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #1E293B 100%);
      color: #FFFFFF;
      justify-content: center;
      padding: 56px 68px;
    }
    .tag {
      display: inline-block;
      background: rgba(245, 158, 11, 0.18);
      color: #FCD34D;
      border: 1px solid rgba(245, 158, 11, 0.45);
      padding: 6px 14px;
      border-radius: 999px;
      font-size: 0.85rem;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      margin-bottom: 22px;
      width: fit-content;
    }
    .title-slide h1 { font-size: 2.75rem; line-height: 1.15; margin-bottom: 18px; max-width: 900px; }
    .title-slide p.lead { font-size: 1.2rem; color: #CBD5E1; line-height: 1.55; max-width: 820px; margin-bottom: 34px; }
    .meta-row { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 36px; }
    .meta-pill {
      background: rgba(255, 255, 255, 0.1);
      border: 1px solid rgba(255, 255, 255, 0.18);
      padding: 8px 16px;
      border-radius: 10px;
      font-size: 0.92rem;
      color: #E2E8F0;
    }
    .hint { font-size: 0.88rem; color: #94A3B8; }

    /* Standard-Header je Folie */
    .slide-header {
      border-bottom: 2px solid var(--border);
      padding-bottom: 12px;
      margin-bottom: 18px;
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 16px;
    }
    .slide-header h2 { font-size: 1.5rem; color: var(--navy); line-height: 1.25; }
    .section-badge {
      font-size: 0.78rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--blue);
      background: #EFF6FF;
      padding: 5px 12px;
      border-radius: 999px;
      white-space: nowrap;
    }

    /* KPI-Karten & Layouts */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
      margin-bottom: 18px;
    }
    .kpi-card {
      background: #F8FAFC;
      border: 1px solid var(--border);
      border-left: 5px solid var(--blue);
      border-radius: 10px;
      padding: 16px 18px;
    }
    .kpi-card.red { border-left-color: var(--red); }
    .kpi-card.green { border-left-color: var(--green); }
    .kpi-card.orange { border-left-color: var(--orange); }
    .kpi-label { font-size: 0.82rem; color: var(--gray); font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi-value { font-size: 1.75rem; font-weight: 800; color: var(--navy); margin: 4px 0; }
    .kpi-sub { font-size: 0.86rem; color: #475569; }

    .takeaway-box {
      background: #F8FAFC;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 20px;
      font-size: 0.95rem;
      line-height: 1.5;
      color: #334155;
      margin-top: 10px;
    }
    .takeaway-box strong { color: var(--navy); }
    .takeaway-list { padding-left: 20px; display: grid; gap: 8px; }

    /* Chart-Container */
    .chart-wrap { flex: 1; min-height: 360px; width: 100%; }
    .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; flex: 1; min-height: 350px; }
    .two-col-wide { display: grid; grid-template-columns: 1.55fr 1fr; gap: 18px; flex: 1; min-height: 330px; }
    .chart-box {
      background: #FFFFFF;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px;
      display: flex;
      flex-direction: column;
      min-height: 320px;
    }
    .chart-box .plot { flex: 1; width: 100%; min-height: 300px; }

    /* Tabelle auf Daten-Schmutz-Folie */
    table.clean-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.92rem;
      margin-top: 6px;
    }
    table.clean-table th {
      background: var(--navy);
      color: #FFFFFF;
      text-align: left;
      padding: 11px 14px;
      font-weight: 600;
    }
    table.clean-table td {
      padding: 11px 14px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
      line-height: 1.45;
    }
    table.clean-table tr:nth-child(even) td { background: #F8FAFC; }

    /* Handlungsempfehlungen */
    .rec-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 12px; }
    .rec-card {
      background: #F8FAFC;
      border: 1px solid var(--border);
      border-top: 4px solid var(--blue);
      border-radius: 10px;
      padding: 14px 16px;
      font-size: 0.88rem;
      line-height: 1.45;
    }
    .rec-card.red { border-top-color: var(--red); }
    .rec-card.orange { border-top-color: var(--orange); }
    .rec-card h4 { margin-bottom: 6px; font-size: 0.96rem; color: var(--navy); }

    /* Navigationsleiste unten */
    .nav-bar {
      height: 56px;
      padding: 0 28px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      color: #CBD5E1;
      font-size: 0.9rem;
    }
    .nav-buttons { display: flex; gap: 10px; align-items: center; }
    .nav-btn {
      background: rgba(255, 255, 255, 0.1);
      color: #FFFFFF;
      border: 1px solid rgba(255, 255, 255, 0.2);
      border-radius: 8px;
      padding: 7px 15px;
      cursor: pointer;
      font-weight: 600;
      transition: background 0.15s;
    }
    .nav-btn:hover:not(:disabled) { background: rgba(255, 255, 255, 0.22); }
    .nav-btn:disabled { opacity: 0.35; cursor: not-allowed; }
    .dots { display: flex; gap: 8px; }
    .dot {
      width: 10px; height: 10px; border-radius: 50%;
      background: rgba(255, 255, 255, 0.28);
      cursor: pointer; transition: transform 0.15s, background 0.15s;
    }
    .dot.active { background: #F59E0B; transform: scale(1.25); }
    .source-foot { font-size: 0.8rem; color: var(--gray); margin-top: 8px; }
  </style>
</head>
<body>
  <main class="deck">

    <!-- FOLIE 1: TITEL -->
    <section class="slide title-slide active" data-slide="0">
      <span class="tag">Explorative Datenanalyse (EDA) · DACH &amp; Makro</span>
      <h1>Euro-Geldmenge, Kaufkraft &amp; Bitcoin-Benchmark (2015–2026)</h1>
      <p class="lead">
        Mit welchem Zeitverzug spiegelt sich das EZB-Geldmengenwachstum (M3) in deutschen Verbraucherpreisen
        und Reallöhnen wider – und wie schneidet Bitcoin langfristig als alternative Recheneinheit inklusive Risiko-Check ab?
      </p>
      <div class="meta-row">
        <span class="meta-pill">141 Monatsdaten (EZB &amp; Destatis)</span>
        <span class="meta-pill">46 Quartale (Reallohnindex DE)</span>
        <span class="meta-pill">4.346 BTC/EUR-Tageskurse</span>
        <span class="meta-pill">Python · Pandas · NumPy OLS · Plotly</span>
      </div>
      <p class="hint">Steuerung: Pfeiltasten ← / → oder Klick auf die Navigationsleiste · Alle Diagramme sind interaktiv (Hover &amp; Zoom).</p>
    </section>

    <!-- FOLIE 2: EXECUTIVE SUMMARY -->
    <section class="slide" data-slide="1">
      <div class="slide-header">
        <h2>Executive Summary: Kaufkraftverlust im Euro vs. Risiko-Rendite bei Bitcoin</h2>
        <span class="section-badge">Überblick</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">EZB Geldmenge M3</div>
          <div class="kpi-value" id="kpi-m3-plus"></div>
          <div class="kpi-sub" id="kpi-m3-range"></div>
        </div>
        <div class="kpi-card red">
          <div class="kpi-label">Verbraucherpreise (DE)</div>
          <div class="kpi-value" id="kpi-vpi-plus"></div>
          <div class="kpi-sub">10.000 € (2015) → <strong id="kpi-real10k"></strong> (<span id="kpi-verlust10k"></span>)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Stärkste Lag-Korrelation</div>
          <div class="kpi-value" id="kpi-best-r"></div>
          <div class="kpi-sub" id="kpi-best-lag"></div>
        </div>
        <div class="kpi-card green">
          <div class="kpi-label">Löhne DE (Nominal vs. Real)</div>
          <div class="kpi-value" id="kpi-lohn-split"></div>
          <div class="kpi-sub">Zwischenzeitlicher Reallohn-Einbruch: <strong id="kpi-lohn-einbruch"></strong></div>
        </div>
        <div class="kpi-card orange">
          <div class="kpi-label">Warenkorb in Satoshis</div>
          <div class="kpi-value" id="kpi-sats-diff"></div>
          <div class="kpi-sub">Index 2015 = 100 fällt auf 0,42 (BTC: 215 € → 69.949 €)</div>
        </div>
        <div class="kpi-card red">
          <div class="kpi-label">Bitcoin Risiko (Drawdown)</div>
          <div class="kpi-value" id="kpi-max-dd"></div>
          <div class="kpi-sub">44× höhere Monats-Volatilität · 100 % im Plus ab 4 Jahren</div>
        </div>
      </div>
      <div class="takeaway-box">
        <ul class="takeaway-list">
          <li><strong>Diagnose (Teil A):</strong> Unverzinste Euro-Rücklagen verloren seit 2015 über ein Viertel ihrer Kaufkraft. Geldmengenwachstum (M3) wirkt erst mit <strong>24 Monaten Verzug</strong> am stärksten auf die Inflation – externe Schocks (2022 Energie, 2025 Dienstleistungen) bleiben aber entscheidend.</li>
          <li><strong>Gegenkonzept (Teil B):</strong> Gemessen in Bitcoin verbilligte sich derselbe deutsche Warenkorb drastisch, verlangt aber eine konsequente Haltedauer (mind. 4 Jahre), um Drawdowns bis über −80 % auszusitzen.</li>
        </ul>
      </div>
    </section>

    <!-- FOLIE 3: DATENQUALITÄT & DATEN-SCHMUTZ -->
    <section class="slide" data-slide="2">
      <div class="slide-header">
        <h2>Realer „Daten-Schmutz“: Bereinigung von 5 heterogenen Rohquellen</h2>
        <span class="section-badge">Daten-Pipeline</span>
      </div>
      <table class="clean-table">
        <thead>
          <tr>
            <th style="width: 22%;">Datenquelle</th>
            <th style="width: 38%;">Gefundene Probleme in den Rohdaten</th>
            <th style="width: 40%;">Reproduzierbare Lösung (01_data_cleaning.py)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>EZB Data Portal</strong><br><span style="color:#64748B;">M3 Stocks &amp; Growth</span></td>
            <td>Überlange Serien-Spaltennamen; Datumsangaben als Text-Strings.</td>
            <td>Sprechende Spaltennamen; Normalisierung auf Monatsende via <code>pd.to_datetime() + MonthEnd(0)</code>.</td>
          </tr>
          <tr>
            <td><strong>Destatis GENESIS</strong><br><span style="color:#64748B;">VPI (61111-0002)</span></td>
            <td>Semikolon-Trenner, Kommazahlen, Sonderzeichen <code>"-"</code> &amp; <code>"..."</code> (Spalte als Text), Monatscodes (<code>MONAT01</code>), mehrdeutiges Label <code>"in"</code>.</td>
            <td>Filter auf <code>"Verbraucherpreisindex"</code>, Parsing der Monatscodes, Komma-zu-Punkt mit <code>errors="coerce"</code>, eigene YoY-Berechnung.</td>
          </tr>
          <tr>
            <td><strong>Destatis GENESIS</strong><br><span style="color:#64748B;">Löhne (62361-0010)</span></td>
            <td>Quartalsfrequenz (<code>QUART1</code>–<code>QUART4</code>) statt Monatsdaten; Long-Format (Nominal &amp; Real untereinander).</td>
            <td>Mapping auf Quartalsenden, <code>.pivot()</code> ins Wide-Format, separate Aggregation der Makrodaten per <code>.resample("QE")</code>.</td>
          </tr>
          <tr>
            <td><strong>BTC/EUR Daily</strong><br><span style="color:#64748B;">4.822 Handelstage</span></td>
            <td>Rückwärts sortiert, US-Datumsformat (<code>MM/DD/YYYY</code>), Tausender-Kommas als Text (<code>"54,898.4"</code>), 29 fehlende Volumenwerte.</td>
            <td>Chronologische Sortierung, Zahlenbereinigung, exakte Drawdown-Berechnung auf Tagesbasis vor <code>.resample("ME")</code>.</td>
          </tr>
        </tbody>
      </table>
      <div class="takeaway-box" style="margin-top: 16px;">
        <strong>Ergebnis der Daten-Pipeline:</strong> Alle Rohdaten wurden ab <strong>2013</strong> geladen, damit Time-Lags bis 24 Monate ab Januar 2015 komplett lückenlos bleiben → <strong>0 fehlende Werte (NaN)</strong> über alle 18 Spalten in <code>master_monthly.csv</code> und <code>master_quarterly.csv</code>.
      </div>
    </section>

    <!-- FOLIE 4: CHART 1 - M3 VS VPI -->
    <section class="slide" data-slide="3">
      <div class="slide-header">
        <h2>Euro-Geldmenge M3 wuchs seit 2015 um 70,3 % – Verbraucherpreise um 36,0 %</h2>
        <span class="section-badge">Teil A · Makro</span>
      </div>
      <div id="chart-m3-vpi" class="chart-wrap"></div>
      <div class="takeaway-box">
        <strong>Einordnung:</strong> Während sich die Geldmenge besonders ab 2020 steil ausweitete, zog der deutsche Verbraucherpreisindex zeitverzögert ab 2021/2022 stark nach (Inflations-Peak: <strong>8,82 %</strong> im Oktober 2022). <em>Tipp: Mit der Maus über die Kurven fahren, um M3 in Bio. € je Monat abzulesen.</em>
      </div>
    </section>

    <!-- FOLIE 5: CHART 2 - TIME-LAG -->
    <section class="slide" data-slide="4">
      <div class="slide-header">
        <h2>Schutz vor Scheinkorrelation: Stärkster M3-Zusammenhang erst nach 24 Monaten</h2>
        <span class="section-badge">Teil A · Statistik</span>
      </div>
      <div id="chart-lags" class="chart-wrap"></div>
      <div class="takeaway-box">
        <strong>Warum Wachstumsraten statt Bestände?</strong> Zwei steigende Trends ergeben fast automatisch eine Scheinkorrelation (M3-Bestand vs. VPI-Index: <code>r = 0,939</code>). Erst auf <strong>Vorjahres-Wachstumsraten (YoY %)</strong> zeigt sich der reale Mechanismus: Bei Lag 0 leicht negativ (<code>r = −0,28</code>, da Zinserhöhungen bei hoher Inflation M3 bremsen), Anstieg bis <strong>r = +0,75 bei 24 Monaten Verzug</strong>.
      </div>
    </section>

    <!-- FOLIE 6: CHART 3 - OLS & RESIDUEN -->
    <section class="slide" data-slide="5">
      <div class="slide-header">
        <h2>OLS-Regression erklärt 56,5 % der Varianz – Residuen zeigen Schocks 2022 &amp; 2025</h2>
        <span class="section-badge">Teil A · Modell-Check</span>
      </div>
      <div class="two-col">
        <div class="chart-box"><div id="chart-ols" class="plot"></div></div>
        <div class="chart-box"><div id="chart-res" class="plot"></div></div>
      </div>
      <div class="takeaway-box">
        <strong>Vom „Was“ zum „Warum“ (RMSE = 1,43 Pp.):</strong> Die zeitlichen Residuen belegen, dass Geldmenge allein nicht 100 % erklärt: <strong>Okt. 2022 (+2,94 Pp.)</strong> zeigt den zusätzlichen Energiepreisschock; <strong>Herbst 2025 (+3,36 Pp.)</strong> zeigt zähe Inflation trotz schrumpfender M3-Geldmenge im Jahr 2023.
      </div>
    </section>

    <!-- FOLIE 7: CHART 4 - LÖHNE -->
    <section class="slide" data-slide="6">
      <div class="slide-header">
        <h2>Kaufkraft-Schere: Nominallöhne +51,1 %, doch real blieben nur +13,5 % übrig</h2>
        <span class="section-badge">Teil A · Endverbraucher</span>
      </div>
      <div id="chart-loehne" class="chart-wrap"></div>
      <div class="takeaway-box">
        <strong>Auswirkung auf Privathaushalte:</strong> Zwischen dem Hoch Ende 2020 und Q3/2022 brachen die deutschen Reallöhne um <strong>−16,4 %</strong> ein. Die rote Fläche zeigt den dauerhaften Abstand von <strong>37,7 Indexpunkten</strong> zwischen nominalem Lohnplus und realer Kaufkraft (Destatis 62361-0010).
      </div>
    </section>

    <!-- FOLIE 8: CHART 5 - BITCOIN WARENKORB -->
    <section class="slide" data-slide="7">
      <div class="slide-header">
        <h2>Gegenkonzept Bitcoin: Warenkorb +36,0 % in Euro vs. −99,58 % in Satoshis</h2>
        <span class="section-badge">Teil B · Benchmark</span>
      </div>
      <div class="two-col">
        <div class="chart-box"><div id="chart-vpi-eur" class="plot"></div></div>
        <div class="chart-box"><div id="chart-vpi-sats" class="plot"></div></div>
      </div>
      <div class="takeaway-box">
        <strong>Perspektivwechsel bei festem Geldangebot (21 Mio. BTC):</strong> Misst man exakt denselben deutschen Destatis-Warenkorb in Satoshis (1 BTC = 100 Mio. Sats), fällt der Preisindex von <strong>100 (Jan. 2015) auf 0,42 (Sep. 2026)</strong>. Die logarithmische Skala rechts macht die zyklischen Schwankungen sichtbar.
      </div>
    </section>

    <!-- FOLIE 9: CHART 6 - RISIKO & FAZIT -->
    <section class="slide" data-slide="8">
      <div class="slide-header">
        <h2>Ehrlicher Risiko-Check &amp; datenbasierte Handlungsempfehlungen</h2>
        <span class="section-badge">Teil B · Fazit</span>
      </div>
      <div class="two-col-wide">
        <div class="chart-box"><div id="chart-dd" class="plot"></div></div>
        <div class="chart-box"><div id="chart-hold" class="plot"></div></div>
      </div>
      <div class="rec-grid">
        <div class="rec-card">
          <h4>1. Liquidität trennen</h4>
          Unverzinstes Euro-Bargeld verlor über 26 % Kaufkraft. Notgroschen und langfristigen Wertspeicher klar trennen.
        </div>
        <div class="rec-card red">
          <h4>2. M3 als Frühindikator</h4>
          M3-Wachstum liefert mit 18–24 Monaten Vorlauf ein starkes Signal, muss aber mit Energie- &amp; Angebotsdaten kombiniert werden.
        </div>
        <div class="rec-card orange">
          <h4>3. Zeithorizont bei Bitcoin</h4>
          Zwischenverluste bis −82,5 % machen BTC für &lt; 1 Jahr ungeeignet; historisch erst ab 4 Jahren Haltedauer 100 % im Plus.
        </div>
      </div>
    </section>

  </main>

  <footer class="nav-bar">
    <div id="slide-counter">Folie 1 / 9</div>
    <div class="dots" id="dots"></div>
    <div class="nav-buttons">
      <button class="nav-btn" id="btn-prev">← Zurück</button>
      <button class="nav-btn" id="btn-next">Weiter →</button>
      <button class="nav-btn" id="btn-fs" title="Vollbild (F)">⛶</button>
    </div>
  </footer>

  <script>
    const DATA = __DATA_JSON__;

    // KPI-Karten auf Folie 2 befüllen
    document.getElementById("kpi-m3-plus").textContent = DATA.kpi.m3_plus;
    document.getElementById("kpi-m3-range").textContent = DATA.kpi.m3_range;
    document.getElementById("kpi-vpi-plus").textContent = DATA.kpi.vpi_plus;
    document.getElementById("kpi-real10k").textContent = DATA.kpi.realwert_10k;
    document.getElementById("kpi-verlust10k").textContent = DATA.kpi.verlust_10k;
    document.getElementById("kpi-best-r").textContent = DATA.kpi.best_r;
    document.getElementById("kpi-best-lag").textContent = DATA.kpi.best_lag;
    document.getElementById("kpi-lohn-split").textContent = DATA.kpi.lohn_split;
    document.getElementById("kpi-lohn-einbruch").textContent = DATA.kpi.lohn_einbruch;
    document.getElementById("kpi-sats-diff").textContent = DATA.kpi.sats_diff;
    document.getElementById("kpi-max-dd").textContent = DATA.kpi.max_dd;

    const PLOT_CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
    const BASE_LAYOUT = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#F8FAFC",
      font: { family: "Segoe UI, Roboto, sans-serif", size: 12, color: "#0F172A" },
      margin: { t: 36, r: 24, b: 44, l: 58 },
      hovermode: "x unified",
    };

    const rendered = new Set();

    function renderSlideCharts(idx) {
      if (typeof Plotly === "undefined") return;

      if (idx === 3 && !rendered.has(3)) {
        Plotly.newPlot("chart-m3-vpi", [
          {
            x: DATA.monthly.dates, y: DATA.monthly.m3_idx,
            customdata: DATA.monthly.m3_bio,
            name: "EZB Geldmenge M3 (Index)",
            mode: "lines", line: { color: "#1E3A8A", width: 3 },
            hovertemplate: "M3 Index: <b>%{y:.1f}</b> (%{customdata:.2f} Bio. €)<extra></extra>"
          },
          {
            x: DATA.monthly.dates, y: DATA.monthly.vpi_idx,
            name: "Verbraucherpreisindex DE",
            mode: "lines", line: { color: "#DC2626", width: 3 },
            hovertemplate: "VPI Index: <b>%{y:.1f}</b><extra></extra>"
          }
        ], {
          ...BASE_LAYOUT,
          yaxis: { title: "Index (Januar 2015 = 100)", gridcolor: "#E2E8F0" },
          xaxis: { gridcolor: "#E2E8F0" },
          legend: { orientation: "h", y: 1.08, x: 0 },
          shapes: [{ type: "line", x0: DATA.monthly.dates[0], x1: DATA.monthly.dates[DATA.monthly.dates.length - 1], y0: 100, y1: 100, line: { color: "#94A3B8", dash: "dot" } }]
        }, PLOT_CFG);
        rendered.add(3);
      }

      if (idx === 4 && !rendered.has(4)) {
        const colors = DATA.lags.r.map((val, i) => i === DATA.lags.r.length - 1 ? "#F59E0B" : (val < 0 ? "#DC2626" : "#1E3A8A"));
        Plotly.newPlot("chart-lags", [{
          x: DATA.lags.labels, y: DATA.lags.r, type: "bar",
          marker: { color: colors },
          text: DATA.lags.r.map(v => (v >= 0 ? "+" : "") + v.toFixed(2)),
          textposition: "outside",
          hovertemplate: "Zeitverzug: <b>%{x}</b><br>Pearson r: <b>%{y:.3f}</b><extra></extra>"
        }], {
          ...BASE_LAYOUT,
          hovermode: "closest",
          xaxis: { title: "Zeitverzug (Lag) des EZB-M3-Wachstums gegenüber dem VPI" },
          yaxis: { title: "Pearson-Korrelation (r)", range: [-0.42, 0.92], gridcolor: "#E2E8F0" }
        }, PLOT_CFG);
        rendered.add(4);
      }

      if (idx === 5 && !rendered.has(5)) {
        Plotly.newPlot("chart-ols", [
          {
            x: DATA.monthly.m3_lag, y: DATA.monthly.vpi_yoy, text: DATA.monthly.dates,
            mode: "markers", name: "Monatswerte",
            marker: { color: "#1E3A8A", size: 7, opacity: 0.7 },
            hovertemplate: "Monat: %{text}<br>M3 Lag 24M: <b>%{x:.1f} %</b><br>VPI YoY: <b>%{y:.2f} %</b><extra></extra>"
          },
          {
            x: DATA.ols_line.x, y: DATA.ols_line.y,
            mode: "lines", name: "OLS-Gerade (R² = " + DATA.kpi.r2 + ")",
            line: { color: "#DC2626", width: 3 },
            hovertemplate: "Modell-Prognose: <b>%{y:.2f} %</b><extra></extra>"
          }
        ], {
          ...BASE_LAYOUT,
          hovermode: "closest",
          title: { text: "A) OLS-Modell (VPI YoY ~ M3 Lag 24M)", font: { size: 13 } },
          xaxis: { title: "M3-Wachstum vor 24 Monaten (%)", gridcolor: "#E2E8F0" },
          yaxis: { title: "VPI-Inflation YoY (%)", gridcolor: "#E2E8F0" },
          legend: { orientation: "h", y: -0.22 }
        }, PLOT_CFG);

        Plotly.newPlot("chart-res", [{
          x: DATA.monthly.dates, y: DATA.monthly.residuum, type: "bar",
          marker: { color: DATA.monthly.residuum.map(v => v >= 0 ? "#DC2626" : "#1E3A8A") },
          hovertemplate: "Monat: %{x}<br>Residuum (Ist − Modell): <b>%{y:+.2f} Pp.</b><extra></extra>"
        }], {
          ...BASE_LAYOUT,
          hovermode: "closest",
          title: { text: "B) Residuen im Zeitverlauf (Schocks sichtbar)", font: { size: 13 } },
          xaxis: { gridcolor: "#E2E8F0" },
          yaxis: { title: "Modellfehler (Prozentpunkte)", gridcolor: "#E2E8F0" }
        }, PLOT_CFG);
        rendered.add(5);
      }

      if (idx === 6 && !rendered.has(6)) {
        Plotly.newPlot("chart-loehne", [
          {
            x: DATA.quarterly.dates, y: DATA.quarterly.real,
            name: "Reallohnindex (DE)", mode: "lines+markers",
            line: { color: "#059669", width: 3 }, marker: { size: 5 },
            hovertemplate: "Reallohn: <b>%{y:.1f}</b><extra></extra>"
          },
          {
            x: DATA.quarterly.dates, y: DATA.quarterly.nom,
            name: "Nominallohnindex (DE)", mode: "lines+markers",
            fill: "tonexty", fillcolor: "rgba(220, 38, 38, 0.14)",
            line: { color: "#1E3A8A", width: 3 }, marker: { size: 5 },
            hovertemplate: "Nominallohn: <b>%{y:.1f}</b><extra></extra>"
          }
        ], {
          ...BASE_LAYOUT,
          yaxis: { title: "Index (Q1 2015 = 100)", gridcolor: "#E2E8F0" },
          xaxis: { gridcolor: "#E2E8F0" },
          legend: { orientation: "h", y: 1.08, x: 0 }
        }, PLOT_CFG);
        rendered.add(6);
      }

      if (idx === 7 && !rendered.has(7)) {
        Plotly.newPlot("chart-vpi-eur", [{
          x: DATA.monthly.dates, y: DATA.monthly.vpi_idx,
          mode: "lines", fill: "tozeroy", fillcolor: "rgba(220, 38, 38, 0.12)",
          line: { color: "#DC2626", width: 3 },
          hovertemplate: "Monat: %{x}<br>Warenkorb (EUR): <b>%{y:.1f}</b><extra></extra>"
        }], {
          ...BASE_LAYOUT,
          title: { text: "In Euro gemessen (+36,0 %)", font: { size: 13, color: "#DC2626" } },
          yaxis: { title: "Index (2015 = 100)", range: [95, 142], gridcolor: "#E2E8F0" },
          xaxis: { gridcolor: "#E2E8F0" }
        }, PLOT_CFG);

        Plotly.newPlot("chart-vpi-sats", [{
          x: DATA.monthly.dates, y: DATA.monthly.vpi_sats_idx,
          customdata: DATA.monthly.btc_mean,
          mode: "lines", line: { color: "#D97706", width: 3 },
          hovertemplate: "Monat: %{x}<br>Warenkorb (Sats-Index): <b>%{y:.2f}</b><br>BTC Ø: %{customdata:,.0f} €<extra></extra>"
        }], {
          ...BASE_LAYOUT,
          title: { text: "In Satoshis gemessen (−99,58 %, Log-Skala)", font: { size: 13, color: "#B45309" } },
          yaxis: { title: "Index in Satoshis (Log)", type: "log", gridcolor: "#E2E8F0" },
          xaxis: { gridcolor: "#E2E8F0" }
        }, PLOT_CFG);
        rendered.add(7);
      }

      if (idx === 8 && !rendered.has(8)) {
        Plotly.newPlot("chart-dd", [{
          x: DATA.btc_daily.dates, y: DATA.btc_daily.dd,
          customdata: DATA.btc_daily.eur,
          mode: "lines", fill: "tozeroy", fillcolor: "rgba(220, 38, 38, 0.28)",
          line: { color: "#DC2626", width: 1.3 },
          hovertemplate: "Tag: %{x}<br>Drawdown: <b>%{y:.1f} %</b><br>BTC/EUR: %{customdata:,.0f} €<extra></extra>"
        }], {
          ...BASE_LAYOUT,
          hovermode: "closest",
          title: { text: "A) Bitcoin Rückgang vom Allzeithoch (Tagesdaten)", font: { size: 13 } },
          yaxis: { title: "Drawdown (%)", range: [-92, 4], gridcolor: "#E2E8F0" },
          xaxis: { gridcolor: "#E2E8F0" }
        }, PLOT_CFG);

        Plotly.newPlot("chart-hold", [{
          x: DATA.holding.labels, y: DATA.holding.plus,
          customdata: DATA.holding.median.map((m, i) => [m, DATA.holding.worst[i]]),
          type: "bar", marker: { color: ["#DC2626", "#F59E0B", "#059669"] },
          text: DATA.holding.plus.map(v => v.toFixed(1) + " %"),
          textposition: "outside",
          hovertemplate: "<b>%{x}</b><br>Im Plus: <b>%{y:.1f} %</b><br>Median: %{customdata[0]:+.1f} %<br>Worst Case: %{customdata[1]:+.1f} %<extra></extra>"
        }], {
          ...BASE_LAYOUT,
          hovermode: "closest",
          title: { text: "B) Anteil positiver Einstiege ab 2015", font: { size: 13 } },
          yaxis: { title: "Gewinn-Quote (%)", range: [0, 118], gridcolor: "#E2E8F0" }
        }, PLOT_CFG);
        rendered.add(8);
      }

      // Sicherstellen, dass alle Charts auf der aktiven Folie sauber auf volle Größe skalieren
      setTimeout(() => {
        document.querySelectorAll(".slide.active .js-plotly-plot").forEach(el => Plotly.Plots.resize(el));
      }, 60);
    }

    // Folien-Navigation & Tastatursteuerung
    const slides = Array.from(document.querySelectorAll(".slide"));
    const dotsWrap = document.getElementById("dots");
    const counter = document.getElementById("slide-counter");
    const btnPrev = document.getElementById("btn-prev");
    const btnNext = document.getElementById("btn-next");
    let current = 0;

    slides.forEach((_, i) => {
      const d = document.createElement("span");
      d.className = "dot" + (i === 0 ? " active" : "");
      d.title = "Folie " + (i + 1);
      d.addEventListener("click", () => goTo(i));
      dotsWrap.appendChild(d);
    });
    const dots = Array.from(document.querySelectorAll(".dot"));

    function goTo(index) {
      current = Math.max(0, Math.min(slides.length - 1, index));
      slides.forEach((s, i) => s.classList.toggle("active", i === current));
      dots.forEach((d, i) => d.classList.toggle("active", i === current));
      counter.textContent = "Folie " + (current + 1) + " / " + slides.length;
      btnPrev.disabled = current === 0;
      btnNext.disabled = current === slides.length - 1;
      renderSlideCharts(current);
    }

    btnPrev.addEventListener("click", () => goTo(current - 1));
    btnNext.addEventListener("click", () => goTo(current + 1));
    document.getElementById("btn-fs").addEventListener("click", () => {
      if (!document.fullscreenElement) document.documentElement.requestFullscreen();
      else document.exitFullscreen();
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === " " || e.key === "PageDown") { e.preventDefault(); goTo(current + 1); }
      if (e.key === "ArrowLeft" || e.key === "PageUp") { e.preventDefault(); goTo(current - 1); }
      if (e.key === "Home") goTo(0);
      if (e.key === "End") goTo(slides.length - 1);
      if (e.key.toLowerCase() === "f") document.getElementById("btn-fs").click();
    });

    window.addEventListener("resize", () => {
      document.querySelectorAll(".slide.active .js-plotly-plot").forEach(el => Plotly.Plots.resize(el));
    });
  </script>
</body>
</html>
"""


# %% 4. HTML-PRÄSENTATION ERZEUGEN & SPEICHERN
data_json = json.dumps(payload, ensure_ascii=False)
final_html = HTML_TEMPLATE.replace("__DATA_JSON__", data_json)

output_file = PRES_DIR / "index.html"
output_file.write_text(final_html, encoding="utf-8")

print("Interaktive HTML-Präsentation erfolgreich erstellt!")
print("Pfad:", output_file.resolve())
print("Öffne die Datei jetzt per Doppelklick im Browser (Chrome/Edge/Firefox).")