# EDA – Dokumentation: Euro-Geldmenge, Kaufkraft & Bitcoin-Benchmark (2015–2026)

**IfaDW · Projektwoche · 26.11.2026 · Skripte `src/01_data_cleaning.py` bis `src/04_build_presentation.py`**

> Diese Dokumentation folgt dem Aufbau der Vorlage `eda_doku_vorlage.md` und dokumentiert die vollständige explorative Datenanalyse (EDA) eines zweiteiligen Makro- und Kaufkraft-Projekts für Deutschland: Fragestellung, Signalfluss, jeder Prüf- und Bereinigungsschritt mit konkreten Zahlen, jede methodische Entscheidung mit Begründung sowie jedes Schaubild mit der Frage, die es beantwortet. Alle Kennzahlen stammen aus einem deterministischen Lauf über die unveränderten Rohdateien in `data/raw/` und sind vollständig reproduzierbar.

---

## 1. Zweck und Fragestellung

**Fachliche Frage:** In welchem Umfang und mit welchem zeitlichen Versatz spiegelt sich das Wachstum der Euro-Geldmenge (EZB M3) in den deutschen Verbraucherpreisen (VPI) und der realen Lohnentwicklung wider – und wie schneidet Bitcoin langfristig als alternative Recheneinheit für denselben Warenkorb inklusive realistischer Risiko-Betrachtung ab?

**Entscheidung, die davon abhängt:**

- **Für Finanz- und Liquiditätsplanung (Privat & KMU):** Wie stark erodiert unverzinstes Euro-Cash real über einen 10-Jahres-Horizont, und ab welchem Anlagehorizont ist ein hochvolatiler Wertspeicher-Benchmark (Bitcoin) historisch überhaupt tragfähig?
- **Für Makro-Monitoring:** Eignet sich das EZB-Geldmengenwachstum (M3) als Frühindikator für deutsche Inflationswellen, oder dominieren kurzfristig andere Faktoren?

**Vorfrage, die jede EDA zuerst beantworten muss:** Sind die fünf heterogenen Rohdateien (unterschiedliche Behörden, Formate, Frequenzen und Datumsstandards) fehlerfrei zusammenführbar und statistisch belastbar? Dazu die Pipeline:

| Skript / Zelle   | Frage                                                           | Werkzeug                                                                                            |
| ---------------- | --------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `01` · Zelle 1–2 | Sind alle Rohdateien vorhanden und sauber lesbar?               | `Path`, `read_csv`, `shape`, `dtypes`, `isna`                                                       |
| `01` · Zelle 2–5 | Welche Format-, Sonderzeichen- und Frequenzfehler liegen vor?   | `str.replace`, `to_numeric(errors="coerce")`, `to_datetime`, `MonthEnd`, `pivot`, `drop_duplicates` |
| `01` · Zelle 5–6 | Wie vereinen wir Tages-, Monats- und Quartalsdaten verlustfrei? | `resample("ME")`, `resample("QE")`, `merge`, `pct_change`, `shift`, `cummax`                        |
| `02` · Zelle 1–2 | Was zeigen die deskriptiven Kernkennzahlen ab 2015?             | Indexierung (2015 = 100), `idxmax`, Kaufkraft-Rechnung                                              |
| `02` · Zelle 3   | Scheinkorrelation oder echter Zeitverzug (M3 vs. VPI)?          | `corr` auf Niveaus vs. YoY-Wachstumsraten, Lag-Schleife (0–24 M.)                                   |
| `02` · Zelle 4   | Wie viel Varianz erklärt M3 – und wo versagt das Modell?        | OLS-Regression (NumPy), `R²`, `RMSE`, `MAE`, `nlargest` (Residuen)                                  |
| `02` · Zelle 5   | Wie stark trifft Inflation Löhne – und wie riskant ist Bitcoin? | Kaufkraft-Schere, `std`, täglicher Drawdown, Haltedauer-Check                                       |
| `03` · Zelle 1–7 | Welche Kernaussage beantwortet jedes Schaubild?                 | Matplotlib (`subplots`, `fill_between`, Log-Skala, PNG-Export)                                      |
| `04` · Zelle 1–4 | Wie lassen sich alle Einzelfälle interaktiv explorieren?        | JSON-Export + Plotly.js (`presentation/index.html`)                                                 |

---

## 2. Signalfluss – Gesamtübersicht

```mermaid
flowchart TD
    R1["ezb_m3_stocks.csv<br/>561 × 3 · monatlich"] --> CLN1["01 · Zelle 2<br/>Spaltenkürzung · MonthEnd"]
    R2["ezb_m3_growth.csv<br/>549 × 3 · monatlich"] --> CLN1
    R3["destatis_vpi.csv<br/>504 × 17 · monatlich"] --> CLN2["01 · Zelle 3<br/>Filter PREIS1 · Komma/NaN · MonthEnd"]
    R4["destatis_loehne.csv<br/>Quartals-Flat (2013–2026)"] --> CLN3["01 · Zelle 4<br/>QUART -> MonthEnd · pivot()"]
    R5["btc_eur_daily.csv<br/>4.822 × 7 · täglich"] --> CLN4["01 · Zelle 5<br/>Sortierung · US-Datum · Drawdown"]

    CLN4 --> BTC["btc_daily_clean.csv<br/>4.822 × 4"]
    CLN4 --> BTCM["resample('ME')"]

    CLN1 --> MRG1["01 · Zelle 6<br/>inner/left merge + Feature Eng."]
    CLN2 --> MRG1
    BTCM --> MRG1

    MRG1 --> MM["master_monthly.csv<br/>165 × 18 (ab 2015: 141 × 18, 0 NaN)"]
    MM --> RESQ["resample('QE')"]
    RESQ --> MRG2["01 · Zelle 6B<br/>inner merge mit Löhnen"]
    CLN3 --> MRG2
    MRG2 --> MQ["master_quarterly.csv<br/>54 × 11 (ab 2015: 46 × 11, 0 NaN)"]

    MM --> EDA["02 · Zelle 1–6<br/>KPIs · Lags 0–24M · OLS · Risiko"]
    MQ --> EDA
    BTC --> EDA

    EDA --> ENR["eda_*_enriched.csv &amp;<br/>eda_lag_correlations.csv"]

    ENR --> VIZ["03 · Zelle 1–7<br/>Matplotlib (6 PNGs)"]
    BTC --> VIZ
    VIZ -.-> P1(["01 M3 vs. VPI Index"])
    VIZ -.-> P2(["02 Time-Lag-Korrelation"])
    VIZ -.-> P3(["03 OLS &amp; Residuen ×3"])
    VIZ -.-> P4(["04 Kaufkraft-Schere Löhne"])
    VIZ -.-> P5(["05 Warenkorb EUR vs. Sats"])
    VIZ -.-> P6(["06 BTC Drawdown &amp; Haltedauer"])

    ENR --> PRES["04 · Zelle 1–4<br/>HTML-Generator"]
    BTC --> PRES
    PRES -.-> P7(["presentation/index.html<br/>9 Folien · Plotly.js"])

    style MM fill:#F6F7FB,stroke:#144B6A,stroke-width:2px
    style MQ fill:#F6F7FB,stroke:#144B6A,stroke-width:2px
    style BTC fill:#F6F7FB,stroke:#144B6A,stroke-width:2px
    style ENR fill:#E16A26,color:#fff,stroke:#E16A26
    classDef plot fill:#fff,stroke:#E16A26,stroke-dasharray: 4 2,color:#144B6A
    class P1,P2,P3,P4,P5,P6,P7 plot
```

Durchgezogene Kanten zeigen den Datenfluss zwischen Skripten und gespeicherten Tabellen, gestrichelte Abzweigungen mit abgerundeten Knoten die erzeugten Schaubilder und Reports (Outputs ohne Rückwirkung auf die Daten). Die Zuordnung Bild → Frage steht in Abschnitt 6.

Drei getrennte Zustands-Ebenen sichern die Reproduzierbarkeit:

- **`data/raw/`** — Fünf unveränderte Original-CSVs. Sie werden niemals manuell bearbeitet; jede Bereinigung erfolgt per Code in `01_data_cleaning.py`.
- **`data/processed/master_*.csv` & `btc_daily_clean.csv`** — Bereinigte, zeitlich harmonisierte Basis-Tabellen ab 2013. Der Vorlauf 2013–2014 bleibt bewusst erhalten, damit 24-Monats-Lags (`.shift(24)`) und Vorjahresraten (`.pct_change(12)`) ab Januar 2015 lückenlos ohne `NaN`-Randwerte berechnet werden.
- **`data/processed/eda_*.csv`** — Angereicherte Analyse-Tabellen exakt für das Kernfenster ab `2015-01-01` (inkl. OLS-Prognosen, Residuen und Lag-Korrelationen). Alle Visualisierungen in `03` und `04` greifen ausschließlich auf diese Datenbasis zu.

Die Trennung ist Absicht: Rohdaten bleiben unverfälscht prüfbar, und jede Grafik in Dokumentation und Präsentation stützt sich auf exakt dieselben berechneten Werte.

---

## 3. Voraussetzungen

```python
from pathlib import Path
import json
import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd
import matplotlib.pyplot as plt
```

- **Datenquelle und Zugriff:** Fünf lokale CSV-Exporte in `data/raw/` (ECB Data Portal, Destatis GENESIS-Online, historische BTC/EUR-Tagesdaten). Kein API-Key, kein Live-Scraping zur Laufzeit.
- **Offline-fähig:** Die komplette Daten-, Analyse- und Grafik-Pipeline (`01` bis `03`) läuft zu 100 % offline. Lediglich `presentation/index.html` lädt die JavaScript-Bibliothek Plotly.js (v2.35.2) per CDN im Browser.
- **Reproduzierbarkeit:** Alle Berechnungen sind vollständig deterministisch (kein Zufallsgenerator). Die OLS-Regression wird über die geschlossene skalare Formel in reinem `numpy` statt `scikit-learn` berechnet – das vermeidet zusätzliche Paketabhängigkeiten in der Spyder-Runtime und liefert mathematisch identische Parameter.
- **Abhängigkeiten (`requirements.txt`):** `pandas>=2.0`, `numpy>=1.24`, `matplotlib>=3.7`. Hinweis zu Pandas 2.x/3.x: `.resample("ME")` und `.resample("QE")` verwenden die aktuellen Frequenzkürzel (*Month End* / *Quarter End*).

---

## 4. Datengrundlage

### 4.1 Herkunft und Erhebung

Die Datengrundlage kombiniert drei reale, öffentlich zugängliche Quellen aus der Geldpolitik, der amtlichen deutschen Statistik und dem globalen Finanzmarkt:

1. **Europäische Zentralbank (ECB Data Portal, Datensatz `BSI`):** Monatliche, kalender- und saisonbereinigte Geldmenge M3 im Euroraum — sowohl als absoluter Bestand (`Stocks`, Mio. EUR) als auch als bereinigte jährliche Wachstumsrate auf Basis des *Index of Notional Stocks* (`Annual growth rate`, %). Letztere rechnet statistische Brüche (Wechselkurseffekte, Erweiterung des Euroraums) bereits amtlich heraus.
2. **Statistisches Bundesamt (Destatis GENESIS-Online):**
   - **Verbraucherpreisindex für Deutschland (`61111-0002`, CSV Flat, ohne Qualitätszeichen):** Monatlicher Gesamtindex (Basis `2020 = 100`) von 2013 bis 2026.
   - **Nominal- und Reallohnindex Deutschland (`62361-0010`, CSV Flat, ohne Qualitätszeichen):** Quartalsweise Verdiensterhebung (Basis `2025 = 100`) von 2013 bis 2026.
3. **Historische Marktdaten BTC/EUR (`btc_eur_daily.csv`):** Tägliche Schlusskurse in Euro vom `12.09.2013` bis `24.11.2026` (4.822 Handelstage), einmalig als statische CSV eingefroren.

Alle Quellen wurden bewusst **ab 2013** erhoben, um das Ziel-Analysefenster ab **Januar 2015** ohne Randverluste durch Vorjahresvergleiche und 24-Monats-Verschiebungen abzubilden. Das Ende des Datensatzes (**September 2026** monatlich, **Q2/2026** quartalsweise) umfasst bewusst auch den Bitcoin-Bärenmarkt 2026, um Endpoint-Bias (Cherry-Picking am Bullenmarkt-Hoch 2025) zu vermeiden.

### 4.2 Variablen

Zentrale Variablen der bereinigten Analyse-Tabellen (`master_monthly.csv`, `master_quarterly.csv`, `btc_daily_clean.csv`):

| Spalte                     | Bedeutung                                          | Rolle                     | Typ        | Einheit / Wertebereich                 |
| -------------------------- | -------------------------------------------------- | ------------------------- | ---------- | -------------------------------------- |
| `date`                     | Zeitstempel (Monats-, Quartalsende bzw. Tag)       | Zeit-Index / Merge-Key    | datetime64 | `2013-01-31` bis `2026-11-24`          |
| `m3_stocks_mio_eur`        | EZB-Geldmenge M3 (Bestand, saisonbereinigt)        | Makro-Basis / Prädiktor   | float64    | Mio. EUR (ab 2015: 10,41–17,72 Bio. €) |
| `m3_growth_yoy_pct`        | Bereinigte M3-Wachstumsrate zum Vorjahr            | Prädiktor (Lag 0–24 M.)   | float64    | % (YoY)                                |
| `vpi_index`                | Deutscher Verbraucherpreisindex (Basis 2020 = 100) | Makro-Basis               | float64    | Indexpunkte                            |
| `vpi_yoy_pct`              | Deutsche Inflationsrate (eigene YoY-Berechnung)    | **Ziel (Teil A)**         | float64    | % (Peak: 8,82 % in 10/2022)            |
| `nominallohn_index`        | Deutscher Nominallohnindex (Basis 2025 = 100)      | Vergleichsgröße (Quartal) | float64    | Indexpunkte                            |
| `reallohn_index`           | Deutscher Reallohnindex (inflationsbereinigt)      | **Ziel (Kaufkraft DE)**   | float64    | Indexpunkte                            |
| `btc_eur` / `btc_eur_mean` | BTC/EUR-Tageskurs bzw. Monatsdurchschnitt          | Benchmark-Basis (Teil B)  | float64    | EUR (ab 2015 Ø: 215,1 €–69.948,5 €)    |
| `vpi_in_sats`              | Deutscher VPI-Warenkorb gerechnet in Satoshis      | **Ziel (Teil B)**         | float64    | Satoshis pro VPI-Einheit               |
| `btc_drawdown_pct`         | Täglicher Rückgang vom bisherigen BTC-Allzeithoch  | Risiko-Metrik             | float64    | % (0 % bis −82,5 %)                    |

Zusätzlich erzeugte abgeleitete Spalten (Feature Engineering): einheitliche Basis-Indizes (`*_idx_2015`, Januar/Q1 2015 = 100), zeitverzögerte M3-Spalten (`m3_growth_lag_6m` bis `24m`), `kaufkraft_schere_2015`, `vpi_yoy_pred` und `residuum`.

<div style="page-break-before: always;"></div>

### 4.3 Bekannte Einschränkungen

- **Unterschiedliche Erhebungsfrequenzen:** BTC liegt täglich, M3 und VPI monatlich, Destatis-Löhne nur quartalsweise vor. Eine künstliche Interpolation der Löhne auf Monate würde Scheingenauigkeit erzeugen; daher existieren bewusst zwei getrennte Master-Tabellen (`monthly` und `quarterly`).
- **Durchschnitts-Warenkorb:** Der Destatis-VPI bildet einen durchschnittlichen deutschen Haushalt ab; individuelle Lebenshaltungskosten (z. B. hohe Miet- oder Lebensmittelanteile) weichen davon ab.
- **Univariater Fokus im Modell:** Die OLS-Regression prüft isoliert den Einfluss von M3 (Lag 24 M.). Weitere Inflationstreiber (Energiepreise, Leitzins, Lieferketten, Lohn-Preis-Dynamik) werden nicht als eigene Prädiktoren modelliert, sondern gezielt über die Residuen sichtbar gemacht.
- **Historische Adoptionsphase:** Der Startpunkt Januar 2015 (BTC Ø 215,1 €) umfasst eine starke frühe Adoptionsphase von Bitcoin; historische Trefferquoten sind keine Prognose für zukünftige Renditen.

---

<div style="page-break-before: always;"></div>

## 5. Pipeline im Detail

### 5.1 Erster Überblick (Rohdaten-Inspektion)

Die Erstprüfung der fünf unveränderten Rohdateien lieferte folgendes Bild:

| Rohdatei              | Form (Zeilen × Spalten)      | Zeitraum (roh)                | Auffälligkeiten auf den ersten Blick                                       |
| --------------------- | ---------------------------- | ----------------------------- | -------------------------------------------------------------------------- |
| `ezb_m3_stocks.csv`   | `561 × 3`                    | 1980-01 bis 2026-09           | `0` NaN, `float64`, aber extrem langer Spaltenname; `DATE` als `str`       |
| `ezb_m3_growth.csv`   | `549 × 3`                    | 1981-01 bis 2026-09           | `0` NaN, `float64`, extrem langer Spaltenname; `DATE` als `str`            |
| `destatis_vpi.csv`    | `504 × 17`                   | 2013 bis 2026                 | Long-Format; `value` als `str` statt `float64`; Semikolon & Komma          |
| `destatis_loehne.csv` | Quartals-Flat (`17` Spalten) | 2013 bis 2026                 | Long-Format (Nominal + Real + `%`-Zeilen untereinander); `value` als `str` |
| `btc_eur_daily.csv`   | `4.822 × 7`                  | 2026-11 rückwärts bis 2013-09 | Alle 7 Spalten als `str`; rückwärts sortiert; `29` NaN in `Vol.`           |

*Wichtiger Praxis-Befund während der Beschaffung:* Eine erste heruntergeladene `destatis_loehne.csv` enthielt zunächst nur 80 Zeilen (Standard-Vorauswahl 2022–2026 bei GENESIS), und eine erste BTC-CSV war nur 3 KB groß. Erst die systematische Prüfung mit `.shape`, `.head(3)`, `.tail(3)` und `sorted(df["time"].unique())` deckte beide Zeitraum-Lücken auf, sodass vollständige Rohdateien ab 2013 nachgeladen wurden.

<div style="page-break-before: always;"></div>

### 5.2 Duplikate

```python
btc_daily = btc_daily.dropna().sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)
```

- **EZB & Destatis:** Nach dem Filter auf eindeutige Kennzahlen (`Verbraucherpreisindex`, `Nominallohnindex`, `Reallohnindex`) existieren keine doppelten Zeitstempel; `pivot()` und `merge()` prüfen die Eindeutigkeit implizit.
- **BTC/EUR Daily:** Alle 4.822 Handelstage (`2013-09-12` bis `2026-11-24`) waren nach `drop_duplicates(subset="date")` eindeutig; keine doppelten Datumseinträge gefunden. `reset_index(drop=True)` stellt nach dem Umdrehen der Reihenfolge einen lückenlosen chronologischen Index her.

### 5.3 Missing Values & verdeckte Sonderzeichen

Ein klassischer Fall von „verdeckten Missing Values“ zeigte sich in den Destatis-Dateien: `df.isna().sum()` meldete auf den Rohdateien zunächst **`0` fehlende Werte** – weil GENESIS fehlende oder noch nicht veröffentlichte Randmonate Ende 2026 als Textzeichen statt als leere Zellen exportiert:

| Datei                          | Sichtbare `NaN` (roh) | Verdeckte Platzhalter in `value` | Ursache                                                 |
| ------------------------------ | --------------------- | -------------------------------- | ------------------------------------------------------- |
| `ezb_m3_stocks.csv` & `growth` | `0`                   | keine                            | Lückenlose amtliche Monatsreihe bis 09/2026             |
| `destatis_vpi.csv`             | `0`                   | `'-'`, `'...'`                   | Noch nicht veröffentlichte Monate am Jahresende 2026    |
| `destatis_loehne.csv`          | `0`                   | `'...'`                          | Noch ausstehende Quartale Q3/Q4 2026                    |
| `btc_eur_daily.csv`            | `29` (nur in `Vol.`)  | keine in `Price`                 | Fehlende Handelsvolumen-Angaben in frühen Jahren (2013) |

**Entscheidung:** Die Spalte `Vol.` wird für die Kaufkraft- und Drawdown-Analyse nicht benötigt und verworfen. Die Destatis-Platzhalter `'-'` und `'...'` werden per `pd.to_numeric(..., errors="coerce")` kontrolliert in echte `NaN` umgewandelt und per `.dropna()` entfernt, weil sie ausschließlich noch in der Zukunft liegende bzw. nicht erhobene Randperioden betreffen (kein Datenverlust im analysierbaren Zeitraum).

<div style="page-break-before: always;"></div>

### 5.4 Wertebereich, Konsistenz und Format-Konflikte

Vier systematische Format- und Konsistenzprobleme wurden vor dem Zusammenführen identifiziert:

1. **Mehrdeutiges Label bei Destatis VPI:** Unter `PREIS1` standen sowohl der Index (`Verbraucherpreisindex`, `2020=100`) als auch zwei verschiedene Prozent-Reihen (Vormonat & Vorjahr) unter demselben verkürzten Label `"in"`.
2. **Heterogene Datums-Kodierungen:** EZB nutzt `YYYY-MM-DD` (Monatsende), Destatis trennt Jahr (`time`) und Textcode (`MONAT01`–`MONAT12` bzw. `QUART1`–`QUART4`), BTC nutzt US-Schreibweise `MM/DD/YYYY` in absteigender Reihenfolge.
3. **Zahlenformat-Konflikt:** Destatis nutzt deutsche Kommazahlen (`decimal=","`), während `btc_eur_daily.csv` englische Tausender-Kommas und Dezimalpunkte (`"54,898.4"`) als Text speichert.
4. **Frequenz-Konflikt:** 4.822 BTC-Tage vs. 165 Monatsdaten vs. 54 Quartalsdaten.

<div style="page-break-before: always;"></div>

### 5.5 Bereinigung und Harmonisierung

```python
# Destatis VPI: gezielter Filter, Monatscode -> Monatsende, Komma -> Punkt
vpi = vpi_raw.loc[vpi_raw["value_variable_label"] == "Verbraucherpreisindex"].copy()
vpi["monat"] = vpi["1_variable_attribute_code"].str.replace("MONAT", "", regex=False).astype(int)
vpi["date"] = pd.to_datetime({"year": vpi["time"], "month": vpi["monat"], "day": 1}) + MonthEnd(0)
vpi["vpi_index"] = pd.to_numeric(vpi["value"].str.replace(",", ".", regex=False), errors="coerce")

# BTC/EUR: US-Datum, Tausender-Komma entfernen, Drawdown VOR Resampling berechnen
btc_daily["btc_ath"] = btc_daily["btc_eur"].cummax()
btc_daily["btc_drawdown_pct"] = (btc_daily["btc_eur"] / btc_daily["btc_ath"] - 1) * 100
```

| Regel                                                                                                    | Begründung                                                                                                                 |
| -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Nur `"Verbraucherpreisindex"` filtern und `vpi_yoy_pct` selbst berechnen                                 | Eliminiert das mehrdeutige `"in"`-Label vollständig und garantiert konsistente Vorjahresraten per `.pct_change(12) * 100`. |
| Einheitliche Normierung aller Monats-/Quartalsdaten auf `MonthEnd(0)`                                    | Stellt sicher, dass `pd.merge(..., on="date")` über alle fünf Quellen exakt trifft (z. B. `2022-03-31` für Q1).            |
| Löhne per `.pivot()` ins Wide-Format drehen, Makrodaten auf `"QE"` aggregieren                           | Vermeidet künstliche Interpolation von Quartalslöhnen auf Monate; schützt Korrelationen vor Verzerrung.                    |
| BTC-Drawdown auf **Tagesbasis** vor `.resample("ME")` berechnen                                          | Monatsmittelwerte würden scharfe Intraday-/Monats-Einbrüche glätten und das Risiko unterschätzen.                          |
| Lags (`.shift(lag)`) auf der vollen Reihe ab 2013 berechnen, erst danach auf `>= 2015-01-01` zuschneiden | Garantiert exakt **0 fehlende Werte** über alle 141 Monate im Kernfenster (kein Abschneiden von 2015–2016).                |

**Ergebnis der Bereinigungs-Pipeline:**

- `btc_daily_clean.csv`: `4.822 × 4` (`2013-09-12` bis `2026-11-24`)
- `master_monthly.csv`: `165 × 18` (`2013-01-31` bis `2026-09-30`; Kernzeitraum ab 2015: **`141` Monate, `0` NaN**)
- `master_quarterly.csv`: `54 × 11` (`2013-03-31` bis `2026-06-30`; Kernzeitraum ab 2015: **`46` Quartale, `0` NaN**)

### 5.6 Deskriptive Gesamtschau & Verteilungs-Charakteristik (ab 01/2015)

| Kennzahl                          | Start (01/2015 bzw. Q1/2015) | Ende (09/2026 bzw. Q2/2026) | Veränderung                               |
| --------------------------------- | ---------------------------- | --------------------------- | ----------------------------------------- |
| **EZB Geldmenge M3**              | 10,41 Bio. €                 | 17,72 Bio. €                | **+70,3 %**                               |
| **Verbraucherpreisindex DE**      | Index 100,0                  | Index 136,0                 | **+36,0 %** (Peak YoY: 8,82 % in 10/2022) |
| **Realwert von 10.000 € Bargeld** | 10.000 €                     | 7.354 €                     | **−2.646 €** (−26,5 % Kaufkraft)          |
| **Nominallohnindex DE**           | Index 100,0                  | Index 151,1                 | **+51,1 %**                               |
| **Reallohnindex DE**              | Index 100,0                  | Index 113,5                 | **+13,5 %** (Schere: 37,7 Indexpunkte)    |
| **BTC/EUR (Monatsmittel)**        | 215,1 €                      | 69.948,5 €                  | **+32.413 %**                             |
| **VPI-Warenkorb in Satoshis**     | Index 100,0                  | Index 0,42                  | **−99,58 %**                              |

**Volatilitäts-Vergleich (Streuung der monatlichen Veränderungsraten):** Die monatliche Standardabweichung des deutschen VPI liegt bei **0,42 %**, die des BTC/EUR-Monatsmittels bei **18,67 %** – ein Faktor von rund **44×**. Beide Wertgrößen leben in völlig unterschiedlichen Risikowelten.

![EZB M3 vs. Destatis VPI](reports/figures/01_m3_vs_vpi_index.png)

<div style="page-break-before: always;"></div>

### 5.7 Bivariate Analyse: Scheinkorrelation vs. Time-Lag-Korrelation

Zwei über 11 Jahre gemeinsam steigende Zeitreihen erzeugen auf absoluten Niveaus fast zwangsläufig eine hohe Korrelation: Zwischen `m3_stocks_mio_eur` und `vpi_index` beträgt sie **`r = 0,939`** — methodisch jedoch anfällig für eine **Trend-Scheinkorrelation**.

Daher erfolgt die eigentliche Prüfung auf **stationäreren Vorjahres-Wachstumsraten (YoY %)** über systematische Zeitverzögerungen von 0 bis 24 Monaten (`n = 141` Monate ab 01/2015):

| Zeitverzug (Lag in Monaten)          | 0      | 3      | 6      | 9      | 12     | 15     | 18     | 21     | **24**     |
| ------------------------------------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ | ---------- |
| **Pearson `r` (M3 YoY vs. VPI YoY)** | −0,275 | −0,062 | +0,160 | +0,347 | +0,485 | +0,603 | +0,687 | +0,746 | **+0,752** |

![Time-Lag-Korrelation M3 vs. VPI](reports/figures/02_time_lag_correlation.png)

**Interpretation:**

- Bei **Lag 0** ist der Zusammenhang leicht **negativ (`r = −0,275`)** — ökonomisch plausibel, da die EZB auf akute Inflation mit Zinserhöhungen reagiert und dadurch das laufende Geldmengenwachstum abbremst.
- Mit zunehmendem Vorlauf dreht der Zusammenhang monoton ins Positive und erreicht bei **24 Monaten** sein Maximum (**`r = +0,752`**). Geldmengenschübe schlagen sich erst mit deutlicher Verzögerung in den Endverbraucherpreisen nieder.

<div style="page-break-before: always;"></div>

### 5.8 Regressionsmodell (OLS), Ausreißer und Residuenanalyse

Auf Basis des stärksten Lags (24 Monate) wurde eine einfache lineare Regression per geschlossener OLS-Formel in NumPy geschätzt:

```text
VPI_hat (YoY %) = -0,230 + 0,587 * M3_Growth_Lag24
```

- **Gütemaße (`n = 141`):** Bestimmtheitsmaß **`R² = 0,565`** (56,5 % erklärte Varianz), **`RMSE = 1,43`** Prozentpunkte, **`MAE = 1,21`** Prozentpunkte.

**Top-5 positive Residuen (Monate, in denen die reale Inflation deutlich über der M3-Prognose lag):**

| Monat        | M3-Wachstum (vor 24 M.) | VPI YoY (Ist) | VPI YoY (Modell) | Residuum (Ist − Modell) |
| ------------ | ----------------------- | ------------- | ---------------- | ----------------------- |
| `2025-09-30` | −1,2 %                  | 2,42 %        | −0,93 %          | **+3,36 Pp.**           |
| `2025-08-31` | −1,3 %                  | 2,17 %        | −0,99 %          | **+3,17 Pp.**           |
| `2025-10-31` | −1,0 %                  | 2,33 %        | −0,82 %          | **+3,15 Pp.**           |
| `2025-11-30` | −0,9 %                  | 2,34 %        | −0,76 %          | **+3,09 Pp.**           |
| `2022-10-31` | +10,4 %                 | 8,82 %        | +5,88 %          | **+2,94 Pp.**           |

![OLS-Regression und Residuenanalyse](reports/figures/03_ols_regression_residuals.png)

**Entscheidung zu den Extrem-Residuen: behalten und fachlich interpretieren.** Die Ausreißer sind keine Datenfehler, sondern ökonomische Strukturschocks, die gezielt die Grenzen eines univariaten Geldmengen-Modells offenlegen:

1. **Oktober 2022 (+2,94 Pp.):** Das M3-Wachstum von 2020 (+10,4 %) erklärte bereits 5,88 % Inflation; die zusätzlichen knapp 3 Prozentpunkte spiegeln den externen Energiepreisschock wider.
2. **Herbst 2025 (+3,09 bis +3,36 Pp.):** Weil M3 im Jahr 2023 infolge der Zinswende leicht schrumpfte (−0,9 % bis −1,3 %), prognostizierte das lineare Modell für 2025 leichte Deflation (~−0,9 %). Real blieb die Teuerung jedoch durch zähe Dienstleistungspreise und Lohn-Nachholeffekte über 2 %.

### 5.9 Kaufkraft-Schere (Löhne) & Gegenkonzept Bitcoin (Risiko-Check)

**Teil A – Lohnentwicklung (`master_quarterly.csv`, `n = 46` Quartale):** Während der Nominallohnindex seit Q1/2015 um **+51,1 %** stieg, legte der Reallohnindex lediglich um **+13,5 %** zu (dauerhafte Schere von **37,7 Indexpunkten**). Vom Vorkrisen-Hoch (`2020-12-31`) bis zum Tiefpunkt (`2022-09-30`) brachen die deutschen Reallöhne um **−16,4 %** ein.

![Kaufkraft-Schere Löhne Deutschland](reports/figures/04_kaufkraft_schere_loehne.png)

**Teil B – Warenkorb in Satoshis & Haltedauer-Risiko (`btc_daily_clean.csv` ab 2015):** In Bitcoin-Untereinheiten gerechnet fiel derselbe Destatis-Warenkorb von Index `100` auf `0,42` (**−99,58 %**). Dem steht ein maximaler täglicher Drawdown vom Allzeithoch von **−82,5 %** (`2018-12-15`, Kurs `2.823 €`) gegenüber.

![Warenkorb in Euro vs. Satoshis](reports/figures/05_warenkorb_eur_vs_satoshis.png)

**Historische Haltedauer-Analyse (alle Einstiegstage ab 01/2015):**

| Haltedauer               | Anteil positiver Einstiege | Median-Rendite | Worst Case  |
| ------------------------ | -------------------------- | -------------- | ----------- |
| **30 Tage**              | 57,1 %                     | +2,8 %         | −61,7 %     |
| **1 Jahr (365 Tage)**    | 71,9 %                     | +73,7 %        | −82,4 %     |
| **4 Jahre (1.460 Tage)** | **100,0 %**                | **+479,5 %**   | **+34,6 %** |

![Bitcoin Drawdown und Haltedauer](reports/figures/06_btc_drawdown_und_haltedauer.png)

### 5.10 Interaktive Exploration (HTML-Präsentation)

Das Skript `04_build_presentation.py` serialisiert alle bereinigten Zeitreihen als JSON direkt in `presentation/index.html` (9 Folien mit Plotly.js). Über Hover-Tooltips und Zoom lassen sich einzelne Extremmonate (z. B. der Oktober-2022-Peak, die negativen M3-Phasen 2023/2025 sowie einzelne BTC-Crash-Tage) direkt im Browser ohne Python-Installation nachprüfen.

---

<div style="page-break-before: always;"></div>

## 6. Schaubilder – Eingang und Frage

```mermaid
flowchart LR
    SRC["data/processed/<br/>Analyse-Tabellen"]

    subgraph Eingang["Eingangsspalten"]
        A["eda_monthly:<br/>m3_idx_2015, vpi_idx_2015"]
        B["eda_lag_correlations:<br/>lag_monate, pearson_r"]
        C["eda_monthly:<br/>m3_best_lag, vpi_yoy_pct, residuum"]
        D["eda_quarterly:<br/>nom_idx_2015, real_idx_2015"]
        E["eda_monthly:<br/>vpi_idx_2015, vpi_sats_idx_2015"]
        F["btc_daily_clean:<br/>btc_eur, btc_drawdown_pct"]
    end

    subgraph Schaubild["Schaubild (03_visualizations.py)"]
        P1["01 M3 vs. VPI Index"]
        P2["02 Time-Lag-Korrelation"]
        P3["03 OLS &amp; Residuen ×3"]
        P4["04 Kaufkraft-Schere Löhne"]
        P5["05 Warenkorb EUR vs. Sats"]
        P6["06 BTC Drawdown &amp; Haltedauer"]
    end

    SRC --> A --> P1
    SRC --> B --> P2
    SRC --> C --> P3
    SRC --> D --> P4
    SRC --> E --> P5
    SRC --> F --> P6

    style SRC fill:#144B6A,color:#fff,stroke:#144B6A
```

| Datei (`reports/figures/`)           | Typ                                            | Eingangsspalten                          | Frage, die das Bild beantwortet                                                                 |
| ------------------------------------ | ---------------------------------------------- | ---------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `01_m3_vs_vpi_index.png`             | Doppel-Linienchart (Basis 100)                 | `m3_idx_2015`, `vpi_idx_2015`            | Wie stark wuchsen Euro-Geldmenge und deutsche Verbraucherpreise seit 2015?                      |
| `02_time_lag_correlation.png`        | Balkendiagramm (0–24 M.)                       | `lag_monate`, `pearson_r`                | Nach wie vielen Monaten korreliert M3-Wachstum am stärksten mit dem VPI?                        |
| `03_ols_regression_residuals.png`    | 3-fach Panel (Scatter/OLS, Zeit-Balken, Hist.) | `m3_best_lag`, `vpi_yoy_pct`, `residuum` | Wie gut erklärt M3 (Lag 24 M.) die Inflation, und in welchen Phasen versagt das Modell?         |
| `04_kaufkraft_schere_loehne.png`     | Flächen-Linienchart (Quartale)                 | `nom_idx_2015`, `real_idx_2015`          | Wie viel der nominalen Lohnsteigerungen wurde real durch die Inflation aufgezehrt?              |
| `05_warenkorb_eur_vs_satoshis.png`   | 2-fach Panel (linear vs. Log-Skala)            | `vpi_idx_2015`, `vpi_sats_idx_2015`      | Wie verändert sich der Preis desselben Warenkorbs in Euro vs. in Satoshis?                      |
| `06_btc_drawdown_und_haltedauer.png` | 2-fach Panel (Underwater + Balken)             | `btc_drawdown_pct`, rollierende Renditen | Wie hoch ist das Zwischenverlust-Risiko bei Bitcoin, und ab welcher Haltedauer glättet es sich? |

Alle Matplotlib-Figuren folgen dem einheitlichen Muster `plt.rcParams.update(...)` → `fig, ax = plt.subplots(...)` → `style_axes(...)` → `plt.tight_layout()` → `plt.savefig(..., dpi=200, bbox_inches="tight")`.

---

<div style="page-break-before: always;"></div>

## 7. Befunde

**Datenqualität**

- 5 heterogene Rohdateien (EZB, Destatis, BTC) wurden ohne manuelle Excel-Eingriffe bereinigt; verdeckte Sonderzeichen (`'-'`, `'...'`), mehrdeutige Labels (`"in"`), US-Datumsformate und Tausender-Kommas sind reproduzierbar behoben.
- Durch den Rohdaten-Vorlauf ab 2013 weisen `master_monthly.csv` (141 Monate ab 01/2015) und `master_quarterly.csv` (46 Quartale ab Q1/2015) **0 fehlende Werte** auf.

**Makro & Geldmenge (Teil A)**

- Die EZB-Geldmenge M3 stieg seit 01/2015 um **+70,3 %** (10,41 → 17,72 Bio. €), der deutsche VPI um **+36,0 %** (Kaufkraftverlust von 10.000 € Bargeld: **−2.646 €**).
- Die naive Niveau-Korrelation (`r = 0,939`) überschätzt den direkten Zusammenhang; auf YoY-Wachstumsraten steigt die Korrelation erst bei **24 Monaten Verzug** auf **`r = 0,752`** (`R² = 56,5 %`, `RMSE = 1,43 Pp.`).
- Die Residuen belegen zwei deutliche externe Sondereffekte außerhalb von M3: Energiepreisschock **10/2022 (+2,94 Pp.)** und zähe Inflation **Herbst 2025 (+3,36 Pp.)** trotz schrumpfendem M3 zwei Jahre zuvor.

**Löhne & Endverbraucher (Teil A)**

- Nominallöhne stiegen um **+51,1 %**, Reallöhne nur um **+13,5 %** (Schere: **37,7 Indexpunkte**).
- Zwischen Q4/2020 und Q3/2022 erlitten deutsche Arbeitnehmer einen Reallohn-Einbruch von **−16,4 %**.

**Bitcoin-Benchmark & Risiko (Teil B)**

- In Satoshis verbilligte sich derselbe deutsche Warenkorb um **−99,58 %** (Index 100 → 0,42) – selbst inklusive des Bärenmarkts 2026.
- Kehrseite: **44-fach höhere monatliche Volatilität** (18,67 % vs. 0,42 %) und maximaler Drawdown von **−82,5 %**. Historisch waren erst Haltedauern ab **4 Jahren** zu **100,0 %** im Plus (Median: +479,5 %, Worst Case: +34,6 %).

---

<div style="page-break-before: always;"></div>

## 8. Offene Fragen und Risiken

| Frage                                                                                        | Bezug / Adressat                 | Risiko bei Nichtklärung                                                                                    |
| -------------------------------------------------------------------------------------------- | -------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Wie stark verschiebt sich das Lag-Modell bei Einbezug von Energiepreisen und EZB-Leitzins?   | Makro-Modellierung (Ökonometrie) | Univariates M3-Modell unterschätzt Angebotsschocks (2022) und Preisrigiditäten (2025) um > 3 Prozentpunkte |
| Welche Rolle spielt die Umlaufgeschwindigkeit des Geldes (Velocity)?                         | Volkswirtschaftliche Einordnung  | Bei sinkender Umlaufgeschwindigkeit verpufft M3-Wachstum teilweise in Vermögenspreisen statt im VPI        |
| Wie stark weicht die individuelle Inflation (z. B. Lebensmittel, Mieten) vom Gesamt-VPI ab?  | Destatis COICOP-Teilkörbe        | Durchschnittlicher VPI unterschätzt Kaufkraftverluste einkommensschwächerer Haushalte                      |
| Bleibt die 4-Jahres-Gewinnquote von Bitcoin nach Abflachen der frühen Adoptionsphase stabil? | Risiko-Management                | Übertragung historischer Renditen (Start 215 €) auf künftige Zyklen führt zu überzogenen Erwartungen       |
| Sind die Residuen im OLS-Modell autokorreliert?                                              | Zeitreihen-Statistik             | Autokorrelation verzerrt Standardfehler und Signifikanztests bei klassischen OLS-Modellen                  |

**Unbestätigte Annahmen:** Der statistische Zusammenhang bei Lag 24 Monaten (`r = 0,752`) belegt eine starke zeitliche Assoziation, aber keinen isolierten Kausalitätsbeweis. Die Bewertung der 2022er- und 2025er-Residuen als Energie- bzw. Dienstleistungs-Effekt beruht auf makroökonomischem Kontextwissen und müsste durch zusätzliche Datenreihen (z. B. Energie-Subindex) quantitativ geprüft werden.

---

<div style="page-break-before: always;"></div>

## 9. Nächste Schritte

1. **Multivariate Erweiterung:** Destatis-Energiepreisindex und EZB-Leitzins als zusätzliche Prädiktoren aufnehmen, um zu prüfen, ob sich die großen positiven Residuen 2022 und 2025 reduzieren lassen.
2. **Zeitreihen-Diagnose:** Stationaritätstest (Augmented Dickey-Fuller) und Autokorrelationsprüfung (Durbin-Watson / ACF auf Residuen) ergänzen, bevor ein Prognosemodell gebaut wird.
3. **Granularere Warenkörbe:** Analyse um Destatis-COICOP-01 (Lebensmittel) und den Häuserpreisindex ergänzen, um Vermögenspreis- und Supermarkt-Inflation getrennt sichtbar zu machen.
4. **Benchmark-Erweiterung:** Bitcoin in Teil B zusätzlich gegen Gold (EUR), DAX und Bundesbank-Tagesgeldzinsen in einem monatlichen Sparplan-Backtest (Cost-Average-Effekt) vergleichen.
5. **Deployment:** Repository auf GitHub veröffentlichen und `presentation/index.html` über GitHub Pages live bereitstellen.

---

<div style="page-break-before: always;"></div>

## 10. Fazit

Die EDA hat ihre fachliche Frage differenziert beantwortet: Unverzinste Euro-Rücklagen verloren zwischen 2015 und 2026 gut ein Viertel ihrer Kaufkraft (**−2.646 €** je 10.000 €), und selbst deutliche Nominallohn-Steigerungen (+51,1 %) wurden größtenteils aufgezehrt (+13,5 % real). Das EZB-Geldmengenwachstum (M3) liefert mit **24 Monaten Vorlauf** ein starkes Makro-Signal (`r = 0,752`), erklärt aber bewusst nur 56,5 % der Inflationsvarianz. Bitcoin lieferte im untersuchten Zeitraum als fest begrenzter Gegenentwurf einen drastischen Kaufkraftgewinn (−99,58 % Warenkorbpreis in Satoshis), ist jedoch wegen Drawdowns bis −82,5 % kurzfristig hoch riskant und erst ab langen Anlagehorizonten (historisch ≥ 4 Jahre) tragfähig.

Drei methodische Leistungen der EDA, die eine schnelle Standard-Auswertung übersehen hätte:

- **Verdeckte Datenfehler statt blinder `isna()`-Prüfung aufgedeckt.** Erst die Detailprüfung der Destatis-Spalten machte `'-'`, `'...'`, das mehrdeutige `"in"`-Label und die zunächst zu kurzen Rohzeiträume sichtbar.
- **Scheinkorrelation aktiv entlarvt.** Der Sprung von Niveau-Trends (`r = 0,939`) auf Wachstumsraten deckte auf, dass M3 bei Lag 0 sogar negativ korreliert (`r = −0,275`) und erst verzögert wirkt.
- **Grenzen des eigenen Modells und Risiken der Gegenthese ehrlich offengelegt.** Die Residuen 2022/2025, der bewusst eingeschlossene Bärenmarkt 2026 und die 44-fache Volatilität verhindern einseitiges Confirmation Bias.

Der wichtigste methodische Einzelbefund: Wer bei Zeitreihen nur auf Niveaus statt auf Wachstumsraten und Residuen schaut, übersieht sowohl die 24-monatige Verzögerung als auch die entscheidenden externen Preisschocks.

---

<div style="page-break-before: always;"></div>

## 11. Ausblick

Was bei mehr Zeit oder erweiterter Datengrundlage zusätzlich möglich wäre — gegliedert nach dem jeweiligen Aufwand:

```mermaid
flowchart TD
    ROOT["Ausblick: Mögliche Erweiterungen"]

    subgraph Jetzt["1. Vorhandene Daten"]
        T1["Lag-Feinraster<br/>1–36 Monate"]
        T2["Stationarität &amp; ACF<br/>ADF, Durbin-Watson"]
        T3["DCA-Sparplan-Backtest<br/>100 €/Monat BTC vs. Cash"]
        T4["Regime-Check<br/>2015–19 vs. 2020–26"]
    end

    subgraph Mehr["2. Mehr Historie"]
        M1["M3 vs. VPI ab 1999<br/>ganzer Euro-Zeitraum"]
        M2["Zyklen-Vergleich<br/>mehrere Zinswenden"]
    end

    subgraph Besser["3. Mehr Quellen"]
        B1["DACH-Vergleich<br/>SNB (CHF) &amp; AT"]
        B2["COICOP-01 &amp; Immo<br/>Lebensmittel, Mieten"]
        B3["Multi-Asset-Benchmark<br/>Gold, DAX, Tagesgeld"]
    end

    ROOT --> T1
    ROOT --> M1
    ROOT --> B1

    T1 --- T2
    T2 --- T3
    T3 --- T4
    M1 --- M2
    B1 --- B2
    B2 --- B3

    linkStyle 3,4,5,6,7,8 stroke-width:0px
    style ROOT fill:#144B6A,color:#fff,stroke:#144B6A
    style Jetzt fill:#F6F7FB,stroke:#144B6A
    style Mehr fill:#F6F7FB,stroke:#1B618C
    style Besser fill:#F6F7FB,stroke:#E16A26
```

**Mit den vorhandenen Daten**

- **Erweitertes Lag-Fenster (1–36 Monate):** Prüfen, ob die Korrelation nach 24 Monaten bereits wieder abfällt oder bei 27–30 Monaten ihr exaktes globales Maximum erreicht.
- **Zeitreihen-Tests:** Augmented-Dickey-Fuller-Test auf Stationarität und Autokorrelationsfunktion (ACF) der OLS-Residuen.
- **Cost-Average-Simulation (DCA):** Aus `btc_daily_clean.csv` lässt sich ohne neue Daten ein monatlicher 100-€-Sparplan über rollierende 4-Jahres-Fenster gegen unverzinstes Bargeld simulieren.
- **Regime-Vergleich:** Getrennte Korrelationsrechnung für die Niedrigzinsphase (2015–2019) versus Pandemie- und Inflationsphase (2020–2026).

**Mit mehr Zeilen / längerer Historie**

- **Voller Euro-Zeitraum ab 1999:** Die EZB-M3-Reihen reichen bis 1980/1981 zurück; in Kombination mit längerem Destatis-VPI ließe sich die Stabilität des 24-Monats-Lags über mehrere geldpolitische Zyklen prüfen.

**Mit mehr Spalten / zusätzlichen Quellen**

- **DACH-Währungsvergleich:** Einbindung der Schweizerischen Nationalbank (SNB M3 & HVPI Schweiz) sowie Eurostat Österreich, um Euro- und Franken-Kaufkraft direkt gegenüberzustellen.
- **Lebensnahe Teil-Warenkörbe:** Destatis COICOP-01 (Lebensmittel), Energiepreise und Häuserpreisindex zur Erklärung der 2022/2025-Residuen.
- **Multi-Asset-Benchmark:** Hinzunahme von Gold (EUR), DAX und Bundesbank-Einlagenzinsen für einen breiteren Wertspeicher-Vergleich neben Bitcoin.

---

<div style="page-break-before: always;"></div>

## 12. Quellen & Ausführung

### Datenquellen

- **EZB Data Portal** — Monetary aggregate M3, Stocks (`BSI.M.U2.Y.V.M30.X.1.U2.2300.Z01.E`) & Annual growth rate (`BSI.M.U2.Y.V.M30.X.I.U2.2300.Z01.A`): https://data.ecb.europa.eu/
- **Statistisches Bundesamt (Destatis GENESIS-Online)** — Verbraucherpreisindex für Deutschland, Monate (`61111-0002`) & Reallohnindex / Nominallohnindex, Quartale (`62361-0010`): https://www-genesis.destatis.de/
- **BTC/EUR Historische Tageskurse** — Abruf `2013-09-12` bis `2026-11-24`, gespeichert unter `data/raw/btc_eur_daily.csv`

### Technische Referenzen & Skripte

- pandas `DataFrame.resample` & `DataFrame.merge`: https://pandas.pydata.org/docs/reference/
- NumPy Dokumentation (OLS & Metriken): https://numpy.org/doc/stable/
- Matplotlib Dokumentation: https://matplotlib.org/stable/
- Plotly.js (v2.35.2, eingebettet in `presentation/index.html`): https://plotly.com/javascript/
- Eigene Projekt-Pipeline (`src/`): `01_data_cleaning.py` → `02_eda_analysis.py` → `03_visualizations.py` → `04_build_presentation.py`

### Reproduzierbare Ausführung

```bash
pip install -r requirements.txt
python src/01_data_cleaning.py
python src/02_eda_analysis.py
python src/03_visualizations.py
python src/04_build_presentation.py
```




---

## Hinweis & Haftungsausschluss (Disclaimer)

- **Keine Anlage- oder Finanzberatung:** Dieses Projekt dient ausschließlich zu Informations-, Bildungs- und Portfoliozwecken. Alle Analysen, Kennzahlen und Schlussfolgerungen beruhen auf historischen Daten (2013–2026) und stellen weder eine Anlageberatung noch eine Empfehlung zum Kauf oder Verkauf von Finanzinstrumenten oder Kryptowährungen dar. Vergangene Wertentwicklungen sind kein verlässlicher Indikator für zukünftige Ergebnisse.
- **Datenquellen & Gewähr:** Die verwendeten Rohdaten stammen aus öffentlich zugänglichen Quellen (EZB Data Portal, Destatis GENESIS-Online, historische Marktdaten). Trotz sorgfältiger Bereinigung und Prüfung wird keine Gewähr für Vollständigkeit, Aktualität oder Fehlerfreiheit übernommen.
- **KI-gestützter Workflow (Transparenzhinweis):** Bei der technischen Umsetzung (u. a. Code-Strukturierung, Matplotlib-/Plotly-Boilerplate und sprachlicher Feinschliff der Dokumentation) wurde generative KI unterstützend eingesetzt. Fachliche Fragestellung, Datenauswahl, kritische Plausibilitätsprüfung, Ausführung sowie Verantwortung für Methodik und Ergebnisse liegen vollständig beim Autor.