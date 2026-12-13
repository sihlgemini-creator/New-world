# Algotest Configuration Guide for Strategy Selection: S3_44 (Row 280)

This guide provides the exact parameters and settings required to replicate the backtest of Trial **S3_44** (Row 280) on the **Algotest.in** platform.

````carousel
![Algotest Light Setup Dashboard](algotest_ui_dashboard.png)
<!-- slide -->
![Algotest Dark Setup Dashboard](algotest_setup_mockup.png)
````

---

## ⚙️ Strategy Core Settings

| Setting Field | Value / Choice | Notes |
| :--- | :--- | :--- |
| **Index** | **Nifty** | Underlyings |
| **DTE** | **0** | Intraday (Same Day Expiry) |
| **Start Time (Entry)** | **09:25 AM** | Start evaluating entries at this time |
| **End Time (Exit)** | **03:25 PM** | Square-off time |
| **No New Entry After** | **02:30 PM** | Do not trigger new re-entries after this time |

---

## 🦵 Strategy Leg Configurations

This strategy runs with **4 legs**: 2 Main Legs and 2 Lazy Legs (triggered on SL hit of the main legs).

### Leg 1 & 2: Main Legs (Short Straddle Strangle Style)

* **Leg 1 (CE)**:
  * **Action**: Sell
  * **Option Type**: CE
  * **Lots**: 1
  * **Strike Selection**: **Closest Premium** ➡️ Value: **50**
  * **Stop Loss (SL)**: **Points** ➡️ Value: **5**
  * **Target (TP)**: **Percentage (%)** ➡️ Value: **110%**
  * **Re-entry Type**: **Re-execute (Momentum)**
  * **Re-entry Limit**: **4 times**
  * **Momentum Value**: **8 points**

* **Leg 2 (PE)**:
  * **Action**: Sell
  * **Option Type**: PE
  * **Lots**: 1
  * **Strike Selection**: **Closest Premium** ➡️ Value: **50**
  * **Stop Loss (SL)**: **Points** ➡️ Value: **5**
  * **Target (TP)**: **Percentage (%)** ➡️ Value: **110%**
  * **Re-entry Type**: **Re-execute (Momentum)**
  * **Re-entry Limit**: **4 times**
  * **Momentum Value**: **8 points**

---

### Leg 3 & 4: Lazy Legs (Triggered Legs)
In Algotest, you configure these legs as **Conditional / Triggered** legs.

* **Leg 3 (PE - Triggered by Leg 1 CE SL)**:
  * **Action**: Sell
  * **Option Type**: PE
  * **Lots**: 1
  * **Trigger Condition**: **On Stop Loss of Leg 1 (CE)**
  * **Strike Selection**: **Closest Premium** ➡️ Value: **40**
  * **Stop Loss (SL)**: **Points** ➡️ Value: **18**
  * **Target (TP)**: **Points** ➡️ Value: **35**
  * **Re-entry Type**: **Re-execute (ASAP)**
  * **Re-entry Limit**: **4 times**
  * **Momentum Value**: **4 points** (inactive since type is ASAP, but set if needed)

* **Leg 4 (CE - Triggered by Leg 2 PE SL)**:
  * **Action**: Sell
  * **Option Type**: CE
  * **Lots**: 1
  * **Trigger Condition**: **On Stop Loss of Leg 2 (PE)**
  * **Strike Selection**: **Closest Premium** ➡️ Value: **40**
  * **Stop Loss (SL)**: **Points** ➡️ Value: **18**
  * **Target (TP)**: **Points** ➡️ Value: **35**
  * **Re-entry Type**: **Re-execute (ASAP)**
  * **Re-entry Limit**: **4 times**
  * **Momentum Value**: **4 points** (inactive since type is ASAP, but set if needed)

---

## 💼 Portfolio Settings & Risk Controls

Configure these controls in the overall portfolio settings of Algotest:

| Risk Control Field | Setting Value | Notes |
| :--- | :--- | :--- |
| **Max Loss (Stop Loss)** | **Rs. 2,500** | Overall portfolio stop-loss (converted at 50x Nifty lot multiplier) |
| **Max Profit (Target)** | **Rs. 500** | Overall portfolio profit target |
| **Trail Profit (Locking)** | **Trigger: Rs. 20 \| Lock: Rs. 5** | Trailing lock mechanism |
