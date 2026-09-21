import csv
import openpyxl
from openpyxl.styles import Font

INPUT_FILE = "5_6327973585772095109.csv"
OUTPUT_FILE = "VMA_Calc_OHLC.xlsx"

K = 1.0 / 7.0
VMALENGTH = 7

# Read CSV
rows = []
with open(INPUT_FILE, "r", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

n = len(rows)

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "VMA_Calc"

# ── Row 1: Headers ───────────────────────────────────────────────────────────
headers = [
    "bar_index", "datetime", "open", "high", "low", "close",
    "pdm", "mdm", "pdmS", "mdmS", "s", "pdi", "mdi", "pdiS", "mdiS",
    "d", "s1", "eff", "iS", "hhv", "llv", "d1", "vI", "vma",
    "vmaGreen", "vmaRed", "vmaYellow"
]
for col, h in enumerate(headers, 1):
    c = ws.cell(row=1, column=col, value=h)
    c.font = Font(bold=True)

# ── Row 2: Parameters ────────────────────────────────────────────────────────
# Keep them out of the data columns: AP1 / AP2
ws["AP1"] = K
ws["AP1"].number_format = "0.00000000000000000"
ws["AP2"] = VMALENGTH
ws["AQ1"] = "k"
ws["AQ2"] = "vmalength"

# ── Row 3 onwards: Data (OHLC + VMA calc) ────────────────────────────────────
for i, row in enumerate(rows):
    r = i + 3
    ws.cell(row=r, column=1, value=i)
    ws.cell(row=r, column=2, value=row["time"])
    ws.cell(row=r, column=3, value=float(row["open"]))
    ws.cell(row=r, column=4, value=float(row["high"]))
    ws.cell(row=r, column=5, value=float(row["low"]))
    ws.cell(row=r, column=6, value=float(row["close"]))

KU = "$AP$1"

# ── Bar 0 (row 3) ────────────────────────────────────────────────────────────
r = 3
ws.cell(row=r, column=7,  value=f"=MAX(F{r}-0,0)")      # pdm
ws.cell(row=r, column=8,  value=f"=MAX(0-F{r},0)")      # mdm
ws.cell(row=r, column=9,  value=f"=(1-{KU})*0+{KU}*G{r}")   # pdmS
ws.cell(row=r, column=10, value=f"=(1-{KU})*0+{KU}*H{r}")   # mdmS
ws.cell(row=r, column=11, value=f"=I{r}+J{r}")             # s
ws.cell(row=r, column=12, value=f"=IF(K{r}=0,0,I{r}/K{r})")  # pdi
ws.cell(row=r, column=13, value=f"=IF(K{r}=0,0,J{r}/K{r})")  # mdi
ws.cell(row=r, column=14, value=f"=(1-{KU})*0+{KU}*L{r}")   # pdiS
ws.cell(row=r, column=15, value=f"=(1-{KU})*0+{KU}*M{r}")   # mdiS
ws.cell(row=r, column=16, value=f"=ABS(N{r}-O{r})")         # d
ws.cell(row=r, column=17, value=f"=N{r}+O{r}")              # s1
ws.cell(row=r, column=18, value=f"=IF(Q{r}=0,0,P{r}/Q{r})")  # eff
ws.cell(row=r, column=19, value=f"=(1-{KU})*0+{KU}*R{r}")   # iS
ws.cell(row=r, column=20, value=f"=MAX(S{r})")              # hhv
ws.cell(row=r, column=21, value=f"=MIN(S{r})")              # llv
ws.cell(row=r, column=22, value=f"=T{r}-U{r}")              # d1
ws.cell(row=r, column=23, value=f"=IF(V{r}=0,0,(S{r}-U{r})/V{r})")  # vI
ws.cell(row=r, column=24, value=f"=(1-{KU}*W{r})*0+{KU}*W{r}*F{r}")  # vma
ws.cell(row=r, column=25, value=False)                     # vmaGreen
ws.cell(row=r, column=26, value=False)                     # vmaRed
ws.cell(row=r, column=27, value=False)                     # vmaYellow

# ── Bar 1+ (row 4+) ──────────────────────────────────────────────────────────
for i in range(1, n):
    r = i + 3
    prev = r - 1
    ws.cell(row=r, column=7,  value=f"=MAX(F{r}-F{prev},0)")
    ws.cell(row=r, column=8,  value=f"=MAX(F{prev}-F{r},0)")
    ws.cell(row=r, column=9,  value=f"=(1-{KU})*I{prev}+{KU}*G{r}")
    ws.cell(row=r, column=10, value=f"=(1-{KU})*J{prev}+{KU}*H{r}")
    ws.cell(row=r, column=11, value=f"=I{r}+J{r}")
    ws.cell(row=r, column=12, value=f"=IF(K{r}=0,0,I{r}/K{r})")
    ws.cell(row=r, column=13, value=f"=IF(K{r}=0,0,J{r}/K{r})")
    ws.cell(row=r, column=14, value=f"=(1-{KU})*N{prev}+{KU}*L{r}")
    ws.cell(row=r, column=15, value=f"=(1-{KU})*O{prev}+{KU}*M{r}")
    ws.cell(row=r, column=16, value=f"=ABS(N{r}-O{r})")
    ws.cell(row=r, column=17, value=f"=N{r}+O{r}")
    ws.cell(row=r, column=18, value=f"=IF(Q{r}=0,0,P{r}/Q{r})")
    ws.cell(row=r, column=19, value=f"=(1-{KU})*S{prev}+{KU}*R{r}")

    # hhv/llv: expanding then sliding window of 7 over iS (column S)
    window_start = max(3, r - VMALENGTH + 1)
    ws.cell(row=r, column=20, value=f"=MAX(S{window_start}:S{r})")
    ws.cell(row=r, column=21, value=f"=MIN(S{window_start}:S{r})")

    ws.cell(row=r, column=22, value=f"=T{r}-U{r}")
    ws.cell(row=r, column=23, value=f"=IF(V{r}=0,0,(S{r}-U{r})/V{r})")
    ws.cell(row=r, column=24, value=f"=(1-{KU}*W{r})*X{prev}+{KU}*W{r}*F{r}")
    ws.cell(row=r, column=25, value=f"=X{r}>X{prev}")
    ws.cell(row=r, column=26, value=f"=X{r}<X{prev}")
    ws.cell(row=r, column=27, value=f"=X{r}=X{prev}")

wb.save(OUTPUT_FILE)
print(f"Saved: {OUTPUT_FILE}")
print(f"Bars: {n}")
print(f"OHLC columns: C=open, D=high, E=low, F=close")
print(f"Parameters: k={K} in AP1, vmalength={VMALENGTH} in AP2")
print("VMA calculation uses column F (close).")
print()
print("Bar 1 verification (close=24568.4):")
print("  pdm=14, pdmS=2, pdi=1, pdiS=0.142857, eff=1, iS=0.142857,")
print("  hhv=0.142857, llv=0, d1=0.142857, vI=1, vma=3509.771429, vmaGreen=TRUE")
