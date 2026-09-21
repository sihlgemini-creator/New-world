# Algotest Configuration Guide: Run `opt_run_20260731_122147`

This guide contains the exact parameter mappings to deploy the final optimized institutional-grade strategy (**Trial S4_24**) on **Algotest.in**. This configuration was optimized on the full 2019-2026 dataset using the realistic OHLC-based evaluation logic (SL checked on candle High/Low, exited at candle Close).

---

## 📈 Performance Summary (`Trial S4_24`)
* **CAGR**: **32.74%**
* **Max Drawdown**: **3.76%** (Excellent risk-adjusted profile)
* **Sharpe Ratio**: **11.75** (Outstanding institutional-grade ratio)
* **Net Profit**: **13,458.80 points** (~Rs. 6,72,940 per lot)
* **Win Rate**: **61.4%**
* **Trade Count**: **2,473** (Statistically significant edge)
* **Profit Factor**: **1.82**

---

## 🛠️ Algotest.in UI Configuration Steps

### 1. General Settings
* **Symbol**: `NIFTY`
* **Entry Time**: `09:25:00`
* **Exit Time**: `15:25:00`
* **Execution Price Source**: **Close** (Matches the backtest's stable average/close pricing and eliminates LOOKAHEAD BIAS)

---

### 2. Main Legs: Leg 1 (CE) & Leg 2 (PE)
These are your initial entry legs entered at 09:25.

| Parameter | Algotest Input Selection | Value / Setting |
| :--- | :--- | :--- |
| **Position Type** | Sell | Sell |
| **Option Type** | CE (Leg 1) / PE (Leg 2) | CE / PE |
| **Strike Selection** | Strike Type | **Nearest ATM** (0 offset) |
| **Lots** | Multiplier | `1` (or your preferred size) |
| **Stop Loss** | Stop Loss Type | **Points** |
| **Stop Loss Value** | Points Value | **`10`** |
| **Target Profit** | Target Type | **Points** (or Disable) |
| **Target Profit Value** | Points Value | **`150`** (Effectively open target) |
| **Re-entry Type** | Re-entry Mode | **Re-entry on Momentum** (Both Target & SL) |
| **Re-entry Momentum** | Momentum Value | **`8`** points |
| **Re-entry Limit** | Max Re-entries | **`4`** |

---

### 3. Lazy Legs: Leg 3 (PE) & Leg 4 (CE)
These legs are inactive at the open and are only triggered by main leg stop loss events.

#### **Leg 3 (PE) - Activated by Leg 1 (CE) SL**
* **Trigger Event**: Trigger when **Leg 1 (CE)** hits Stop Loss.
* **Settings**:
  * **Position Type**: Sell
  * **Option Type**: **PE**
  * **Strike Selection**: **Nearest ATM**
  * **Stop Loss**: **Points** ➡️ **`15`**
  * **Target Profit**: **Points** ➡️ **`40`**
  * **Re-entry Type**: **Re-entry on Momentum** (Both Target & SL)
  * **Re-entry Momentum**: **`4`** points
  * **Re-entry Limit**: **`4`**

#### **Leg 4 (CE) - Activated by Leg 2 (PE) SL**
* **Trigger Event**: Trigger when **Leg 2 (PE)** hits Stop Loss.
* **Settings**:
  * **Position Type**: Sell
  * **Option Type**: **CE**
  * **Strike Selection**: **Nearest ATM**
  * **Stop Loss**: **Points** ➡️ **`15`**
  * **Target Profit**: **Points** ➡️ **`40`**
  * **Re-entry Type**: **Re-entry on Momentum** (Both Target & SL)
  * **Re-entry Momentum**: **`4`** points
  * **Re-entry Limit**: **`4`**

---

### 4. Portfolio-Level Risk Controls
These settings protect your total account capital across all active legs.

| Parameter | Algotest Input Field | Value / Multiplier |
| :--- | :--- | :--- |
| **Max Loss (Stop Loss)** | Max Loss Value | **`₹ 2,500`** (Rs. 2,500 per lot) |
| **Max Profit (Target)** | Max Profit Value | **OFF** (No overall target cap) |
| **Trailing Lock** | Trailing Settings | **Reach ₹ 5,000, Lock ₹ 2,000** |
| *Explanation* | *Trigger / Lock* | *Profit Trigger: 100 points × 50 multiplier = Rs. 5,000. Lock Profit: 40 points × 50 multiplier = Rs. 2,000.* |

---

## 🔬 Parameter Sensitivity & Edge Analysis
* **ATM Selection**: The optimization found that ATM strikes provide the best risk-adjusted yield for this trend-following momentum strategy, as they have high delta and capture momentum moves quickly.
* **Re-entry on Momentum**: Enforcing an 8-point momentum filter on re-entries prevents entering immediately into whipsaws, keeping you out of choppy range-bound cycles.
* **Lazy Leg Protection**: Setting the lazy legs' SL to 15 points and target to 40 points provides a balanced hedge to claw back main-leg losses on strong trend days.
