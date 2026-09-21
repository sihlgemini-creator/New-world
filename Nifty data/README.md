# 📈 NIFTY 50 Multi-Timeframe (1m - 20m) Data Downloader & Engine (Dhan API)

Yeh project **Dhan API v2** ka use karke **NIFTY 50** ka 1-minute historical OHLC + Volume data pull karta hai aur usko **1m se 20m ki har timeframe** (1m, 2m, 3m, 4m, 5m, 6m, 7m, 8m, 9m, 10m, 11m, 12m, 13m, 14m, 15m, 16m, 17m, 18m, 19m, 20m) me resample karke proper CSV files aur SQLite Database me save karta hai.

---

## 📁 File Structure

```
e:\Nifty data\
├── config.py                 # API Credentials, Dhan Client ID & Access Token config
├── nifty_dhan_fetcher.py     # Main Python script (Data puller, cleaner & 1m-20m resampler)
├── app.py                    # Streamlit Interactive Dashboard (Candlestick charts & download)
├── nifty_timeframes.db       # SQLite Database containing nifty_1m to nifty_20m tables
└── data_timeframes/          # Folder storing all 20 individual timeframe CSV files:
    ├── NIFTY_50_1m.csv
    ├── NIFTY_50_2m.csv
    ├── NIFTY_50_3m.csv
    ├── ...
    └── NIFTY_50_20m.csv
```

---

## 🚀 How to Run

### 1. Terminal / Command Prompt se Script Run kare:
```bash
python nifty_dhan_fetcher.py
```
Yeh script automatically Dhan API se 90 days ka NIFTY 50 1-minute data fetch karega aur saare 20 timeframes resample karke CSV & SQLite Database me save kar dega.

### 2. Interactive Web Dashboard Run kare:
```bash
streamlit run app.py
```
Isse browser me ek interactive dashboard open hoga jahan aap har timeframe ka **Candlestick Chart + Volume Subplot** dekh sakte hain, custom date range fetch kar sakte hain aur CSV files download kar sakte hain.

---

## ⚙️ Features

- **Dhan API v2 Integration**: Uses `dhanhq` SDK with your active JWT Access Token.
- **Session-Aware Resampling**: Indian Market Trading hours (09:15 AM to 03:30 PM IST) ke according strictly single session per bar resample hota hai taaki bars midnight/session boundary cross na karein.
- **All 20 Timeframes**: Generates 1m, 2m, 3m, 4m, 5m, 6m, 7m, 8m, 9m, 10m, 11m, 12m, 13m, 14m, 15m, 16m, 17m, 18m, 19m, 20m cleanly.
- **Dual Export Format**: Individual `.csv` files inside `data_timeframes/` and `nifty_timeframes.db` SQLite database.
