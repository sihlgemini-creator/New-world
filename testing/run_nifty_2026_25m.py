import csv
import math
import openpyxl

# ── Pine Script v6 helpers ───────────────────────────────────────────────────

def is_na(x):
    """True if x is None or NaN (Pine Script na)."""
    if x is None:
        return True
    if isinstance(x, float) and math.isnan(x):
        return True
    return False


def nz(x, y=0.0):
    """Pine Script nz(x, y). If x is na, return y; else return x as float."""
    if is_na(x):
        return float(y)
    return float(x)


def ps_max(a, b):
    """Pine Script math.max: if either arg is na, result is na."""
    if is_na(a) or is_na(b):
        return float('nan')
    return max(a, b)


def ps_min(a, b):
    """Pine Script math.min: if either arg is na, result is na."""
    if is_na(a) or is_na(b):
        return float('nan')
    return min(a, b)


def ps_div(a, b):
    """Pine Script division: na if either operand is na or divisor is 0."""
    if is_na(a) or is_na(b) or b == 0.0:
        return float('nan')
    return a / b


def ps_abs(a):
    if is_na(a):
        return float('nan')
    return abs(a)


def ta_highest(source, i, length):
    """Pine Script ta.highest: last `length` bars, ignoring na."""
    start = max(0, i - length + 1)
    window = source[start:i + 1]
    non_na = [v for v in window if not is_na(v)]
    if not non_na:
        return float('nan')
    return max(non_na)


def ta_lowest(source, i, length):
    """Pine Script ta.lowest: last `length` bars, ignoring na."""
    start = max(0, i - length + 1)
    window = source[start:i + 1]
    non_na = [v for v in window if not is_na(v)]
    if not non_na:
        return float('nan')
    return min(non_na)


def ta_sma(source, i, length):
    """Pine Script ta.sma: simple mean of last `length` non-na values."""
    start = max(0, i - length + 1)
    window = source[start:i + 1]
    non_na = [v for v in window if not is_na(v)]
    if not non_na:
        return float('nan')
    return sum(non_na) / len(non_na)


def ta_tr(high, low, close_prev):
    """Pine Script ta.tr. First bar uses high-low only."""
    if is_na(close_prev):
        return high - low
    a = high - low
    b = abs(high - close_prev)
    c = abs(low - close_prev)
    return max(a, b, c)
import openpyxl

# ── Load data ───────────────────────────────────────────────────────────────

INPUT_FILE = "nifty 2026 data 25m.xlsx"
OUTPUT_FILE = "vma_pinescript_exact_nifty_2026_25m.csv"

wb = openpyxl.load_workbook(INPUT_FILE, data_only=True)
ws = wb.active

rows = []
for row in ws.iter_rows(min_row=1, values_only=True):
    if row[0] is None:
        continue
    datetime_val, open_val, high_val, low_val, close_val = row
    rows.append({
        "time": datetime_val,
        "open": float(open_val),
        "high": float(high_val),
        "low": float(low_val),
        "close": float(close_val),
    })

wb.close()

n = len(rows)

bar_index = list(range(n))
datetime = [r["time"] for r in rows]
open_p = [r["open"] for r in rows]
high_p = [r["high"] for r in rows]
low_p = [r["low"] for r in rows]
close_p = [r["close"] for r in rows]
hl2 = [(high_p[i] + low_p[i]) / 2.0 for i in range(n)]
hl2 = [(high_p[i] + low_p[i]) / 2.0 for i in range(n)]

# ── User VMA (length = 7) ─────────────────────────────────────────────────────

USER_LEN = 7
USER_K = 1.0 / USER_LEN

pdm = [float('nan')] * n
mdm = [float('nan')] * n
pdmS = [float('nan')] * n
mdmS = [float('nan')] * n
s = [float('nan')] * n
pdi = [float('nan')] * n
mdi = [float('nan')] * n
pdiS = [float('nan')] * n
mdiS = [float('nan')] * n
d = [float('nan')] * n
s1 = [float('nan')] * n
eff = [float('nan')] * n
iS = [float('nan')] * n
hhv = [float('nan')] * n
llv = [float('nan')] * n
d1 = [float('nan')] * n
vI = [float('nan')] * n
vma = [float('nan')] * n

for i in range(n):
    # pdm / mdm
    prev_close = close_p[i - 1] if i > 0 else float('nan')
    pdm[i] = ps_max(close_p[i] - prev_close, 0.0)
    mdm[i] = ps_max(prev_close - close_p[i], 0.0)

    # smoothed DM
    pdmS[i] = (1.0 - USER_K) * nz(pdmS[i - 1]) + USER_K * pdm[i]
    mdmS[i] = (1.0 - USER_K) * nz(mdmS[i - 1]) + USER_K * mdm[i]

    # total movement
    s[i] = pdmS[i] + mdmS[i]

    # directional indicators (na when s=0)
    pdi[i] = ps_div(pdmS[i], s[i])
    mdi[i] = ps_div(mdmS[i], s[i])

    # smoothed PDI/MDI
    pdiS[i] = (1.0 - USER_K) * nz(pdiS[i - 1]) + USER_K * pdi[i]
    mdiS[i] = (1.0 - USER_K) * nz(mdiS[i - 1]) + USER_K * mdi[i]

    # efficiency components
    d[i] = ps_abs(pdiS[i] - mdiS[i])
    s1[i] = pdiS[i] + mdiS[i]

    # raw efficiency ratio (na when s1=0)
    eff[i] = ps_div(d[i], s1[i])

    # smoothed efficiency (iS)
    iS[i] = (1.0 - USER_K) * nz(iS[i - 1]) + USER_K * eff[i]

    # hhv / llv over vmalength bars
    hhv[i] = ta_highest(iS, i, USER_LEN)
    llv[i] = ta_lowest(iS, i, USER_LEN)

    # efficiency range
    d1[i] = hhv[i] - llv[i] if not (is_na(hhv[i]) or is_na(llv[i])) else float('nan')

    # volatility index (na when d1=0, NO clamping in Pine Script)
    vI[i] = ps_div(iS[i] - llv[i], d1[i])

    # final VMA (vI is NOT wrapped by nz in Pine Script)
    vma[i] = (1.0 - USER_K * vI[i]) * nz(vma[i - 1]) + USER_K * vI[i] * close_p[i]

# VMA colors (na-aware booleans)
vmaGreen = [False] * n
vmaRed = [False] * n
vmaYellow = [False] * n
for i in range(n):
    if i == 0 or is_na(vma[i]) or is_na(vma[i - 1]):
        vmaGreen[i] = False
        vmaRed[i] = False
        vmaYellow[i] = False
    else:
        vmaGreen[i] = vma[i] > vma[i - 1]
        vmaRed[i] = vma[i] < vma[i - 1]
        vmaYellow[i] = vma[i] == vma[i - 1]

# ── MD VMA (length = 4) ─────────────────────────────────────────────────────

MD_LEN = 4
MD_K = 1.0 / MD_LEN

MD_pdm = [float('nan')] * n
MD_mdm = [float('nan')] * n
MD_pdmS = [float('nan')] * n
MD_mdmS = [float('nan')] * n
MD_s = [float('nan')] * n
MD_pdi = [float('nan')] * n
MD_mdi = [float('nan')] * n
MD_pdiS = [float('nan')] * n
MD_mdiS = [float('nan')] * n
MD_d = [float('nan')] * n
MD_s1 = [float('nan')] * n
MD_iS = [float('nan')] * n
MD_hhv = [float('nan')] * n
MD_llv = [float('nan')] * n
MD_d1 = [float('nan')] * n
MD_vI = [float('nan')] * n
MD_vma = [float('nan')] * n

for i in range(n):
    prev_close = close_p[i - 1] if i > 0 else float('nan')
    MD_pdm[i] = ps_max(close_p[i] - prev_close, 0.0)
    MD_mdm[i] = ps_max(prev_close - close_p[i], 0.0)

    MD_pdmS[i] = (1.0 - MD_K) * nz(MD_pdmS[i - 1]) + MD_K * MD_pdm[i]
    MD_mdmS[i] = (1.0 - MD_K) * nz(MD_mdmS[i - 1]) + MD_K * MD_mdm[i]

    MD_s[i] = MD_pdmS[i] + MD_mdmS[i]
    MD_pdi[i] = ps_div(MD_pdmS[i], MD_s[i])
    MD_mdi[i] = ps_div(MD_mdmS[i], MD_s[i])

    MD_pdiS[i] = (1.0 - MD_K) * nz(MD_pdiS[i - 1]) + MD_K * MD_pdi[i]
    MD_mdiS[i] = (1.0 - MD_K) * nz(MD_mdiS[i - 1]) + MD_K * MD_mdi[i]

    MD_d[i] = ps_abs(MD_pdiS[i] - MD_mdiS[i])
    MD_s1[i] = MD_pdiS[i] + MD_mdiS[i]

    MD_iS[i] = (1.0 - MD_K) * nz(MD_iS[i - 1]) + MD_K * ps_div(MD_d[i], MD_s1[i])

    MD_hhv[i] = ta_highest(MD_iS, i, MD_LEN)
    MD_llv[i] = ta_lowest(MD_iS, i, MD_LEN)
    MD_d1[i] = MD_hhv[i] - MD_llv[i] if not (is_na(MD_hhv[i]) or is_na(MD_llv[i])) else float('nan')
    MD_vI[i] = ps_div(MD_iS[i] - MD_llv[i], MD_d1[i])
    MD_vma[i] = (1.0 - MD_K * MD_vI[i]) * nz(MD_vma[i - 1]) + MD_K * MD_vI[i] * close_p[i]

# ── 18 SMA ───────────────────────────────────────────────────────────────────

maMD = [ta_sma(close_p, i, 18) for i in range(n)]

# ── Micro Dot Supertrend ─────────────────────────────────────────────────────

MD_Multiplier = 1.1   # 25m timeframe default
MD_Periods = 10       # 25m timeframe default

tr_values = [ta_tr(high_p[i], low_p[i], close_p[i - 1] if i > 0 else float('nan')) for i in range(n)]
MD_atr = [ta_sma(tr_values, i, MD_Periods) for i in range(n)]

MD_up = [float('nan')] * n
MD_dn = [float('nan')] * n
MD_trend = [0] * n

for i in range(n):
    MD_src = hl2[i]
    raw_up = MD_src - MD_Multiplier * MD_atr[i]
    raw_dn = MD_src + MD_Multiplier * MD_atr[i]

    if i == 0:
        MD_up[i] = raw_up
        MD_dn[i] = raw_dn
        MD_trend[i] = 1
    else:
        # Pine Script smoothing with nz(x, y)
        nz_prev_up = nz(MD_up[i - 1], raw_up)
        nz_prev_dn = nz(MD_dn[i - 1], raw_dn)

        if close_p[i - 1] > nz_prev_up:
            MD_up[i] = ps_max(raw_up, nz_prev_up)
        else:
            MD_up[i] = raw_up

        if close_p[i - 1] < nz_prev_dn:
            MD_dn[i] = ps_min(raw_dn, nz_prev_dn)
        else:
            MD_dn[i] = raw_dn

        prev_trend = nz(MD_trend[i - 1], 1)
        if prev_trend == -1 and close_p[i] > nz_prev_dn:
            MD_trend[i] = 1
        elif prev_trend == 1 and close_p[i] < nz_prev_up:
            MD_trend[i] = -1
        else:
            MD_trend[i] = prev_trend

# ── Micro dot conditions ─────────────────────────────────────────────────────

microUp = [False] * n
microDown = [False] * n
for i in range(n):
    trendUp = MD_up[i] if MD_trend[i] == 1 else float('nan')
    trendDown = MD_dn[i] if MD_trend[i] == -1 else float('nan')

    vmaUp = MD_vma[i] < close_p[i] if not is_na(MD_vma[i]) else False
    vmaDown = MD_vma[i] > close_p[i] if not is_na(MD_vma[i]) else False
    maUp = close_p[i] > maMD[i] if not is_na(maMD[i]) else False
    maDown = close_p[i] < maMD[i] if not is_na(maMD[i]) else False

    microUp[i] = vmaUp and maUp and not is_na(trendUp) and not vmaDown
    microDown[i] = vmaDown and maDown and not is_na(trendDown) and not vmaUp

# ── Signals ──────────────────────────────────────────────────────────────────

inDateRange = [True] * n  # no date filter in this script
useHTF = False

buySignal = [False] * n
sellSignal = [False] * n
exitLong = [False] * n
exitShort = [False] * n

for i in range(n):
    # Pine Script: (not useHTF or dClose > dSMA). With useHTF=False, this is always true.
    htf_ok = not useHTF

    buySignal[i] = vmaGreen[i] and microUp[i] and not vmaYellow[i] and inDateRange[i] and htf_ok
    sellSignal[i] = vmaRed[i] and microDown[i] and not vmaYellow[i] and inDateRange[i] and htf_ok

    exitLong[i] = vmaYellow[i] and vmaRed[i]  # simplified: exitOnYellow or opposite color
    exitShort[i] = vmaYellow[i] and vmaGreen[i]

# Strategy simulation (entries/exits)
entry_long = [False] * n
entry_short = [False] * n
exit_long = [False] * n
exit_short = [False] * n
position = 0

for i in range(n):
    if position == 0:
        if buySignal[i]:
            entry_long[i] = True
            position = 1
        elif sellSignal[i]:
            entry_short[i] = True
            position = -1
    elif position == 1:
        # Exit long: yellow, or red, or opposite color exit
        if vmaYellow[i] or vmaRed[i]:
            exit_long[i] = True
            position = 0
    elif position == -1:
        # Exit short: yellow, or green, or opposite color exit
        if vmaYellow[i] or vmaGreen[i]:
            exit_short[i] = True
            position = 0

    # Re-entry if just exited and same bar has a new signal
    if position == 0:
        if buySignal[i]:
            entry_long[i] = True
            position = 1
        elif sellSignal[i]:
            entry_short[i] = True
            position = -1

# ── Output CSV ───────────────────────────────────────────────────────────────

with open(OUTPUT_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "bar_index", "datetime", "close",
        "pdm", "mdm", "pdmS", "mdmS", "s", "pdi", "mdi", "pdiS", "mdiS",
        "d", "s1", "eff", "iS", "hhv", "llv", "d1", "vI", "vma",
        "vmaGreen", "vmaRed", "vmaYellow",
        "MD_vma", "MD_trend", "microUp", "microDown",
        "buySignal", "sellSignal", "entry_long", "entry_short", "exit_long", "exit_short"
    ])
    for i in range(n):
        writer.writerow([
            bar_index[i], datetime[i], close_p[i],
            pdm[i], mdm[i], pdmS[i], mdmS[i], s[i], pdi[i], mdi[i], pdiS[i], mdiS[i],
            d[i], s1[i], eff[i], iS[i], hhv[i], llv[i], d1[i], vI[i], vma[i],
            vmaGreen[i], vmaRed[i], vmaYellow[i],
            MD_vma[i], MD_trend[i], microUp[i], microDown[i],
            buySignal[i], sellSignal[i], entry_long[i], entry_short[i], exit_long[i], exit_short[i]
        ])

# ── Summary ──────────────────────────────────────────────────────────────────

def fmt(x):
    """Format value, show 'na' for NaN."""
    if is_na(x):
        return "na"
    return f"{x:.10f}".rstrip('0').rstrip('.')

print("=" * 70)
print("PINE SCRIPT v6 EXACT VMA CALCULATION")
print("=" * 70)
print(f"Input file:        {INPUT_FILE}")
print(f"Output file:       {OUTPUT_FILE}")
print(f"Total bars:        {n}")
print()
print("First 10 bars (User VMA line):")
print(f"{'bar':>4} {'close':>12} {'iS':>12} {'hhv':>12} {'llv':>12} {'vI':>12} {'vma':>12} {'color':>8}")
for i in range(min(10, n)):
    color = "G" if vmaGreen[i] else "R" if vmaRed[i] else "Y" if vmaYellow[i] else "-"
    print(f"{i:>4} {fmt(close_p[i]):>12} {fmt(iS[i]):>12} {fmt(hhv[i]):>12} {fmt(llv[i]):>12} {fmt(vI[i]):>12} {fmt(vma[i]):>12} {color:>8}")
print()
print(f"vmaGreen = True:   {sum(vmaGreen)}")
print(f"vmaRed = True:     {sum(vmaRed)}")
print(f"vmaYellow = True:  {sum(vmaYellow)}")
print(f"Buy signals:       {sum(buySignal)}")
print(f"Sell signals:      {sum(sellSignal)}")
print(f"Entry long:        {sum(entry_long)}")
print(f"Entry short:       {sum(entry_short)}")
print(f"Exit long:         {sum(exit_long)}")
print(f"Exit short:        {sum(exit_short)}")
print("=" * 70)
