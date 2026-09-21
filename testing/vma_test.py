import csv
import math

# Reuse the exact implementation from vma_calc.py

def nz(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 0.0
    return float(x)

def compute_vma(close_values, length, k):
    n = len(close_values)
    pdm = [0.0] * n
    mdm = [0.0] * n
    pdmS = [0.0] * n
    mdmS = [0.0] * n
    s = [0.0] * n
    pdi = [0.0] * n
    mdi = [0.0] * n
    pdiS = [0.0] * n
    mdiS = [0.0] * n
    d = [0.0] * n
    s1 = [0.0] * n
    eff = [0.0] * n
    iS = [0.0] * n
    hhv = [0.0] * n
    llv = [0.0] * n
    d1 = [0.0] * n
    vI = [0.0] * n
    vma = [0.0] * n
    vmaGreen = [False] * n

    for i in range(n):
        if i == 0:
            pdm[i] = 0.0
            mdm[i] = 0.0
        else:
            pdm[i] = max(close_values[i] - close_values[i - 1], 0.0)
            mdm[i] = max(close_values[i - 1] - close_values[i], 0.0)

        pdmS[i] = (1.0 - k) * nz(pdmS[i - 1] if i > 0 else 0.0) + k * pdm[i]
        mdmS[i] = (1.0 - k) * nz(mdmS[i - 1] if i > 0 else 0.0) + k * mdm[i]
        s[i] = pdmS[i] + mdmS[i]

        if s[i] != 0.0:
            pdi[i] = pdmS[i] / s[i]
            mdi[i] = mdmS[i] / s[i]
        else:
            pdi[i] = 0.0
            mdi[i] = 0.0

        pdiS[i] = (1.0 - k) * nz(pdiS[i - 1] if i > 0 else 0.0) + k * pdi[i]
        mdiS[i] = (1.0 - k) * nz(mdiS[i - 1] if i > 0 else 0.0) + k * mdi[i]

        d[i] = abs(pdiS[i] - mdiS[i])
        s1[i] = pdiS[i] + mdiS[i]

        if s1[i] != 0.0:
            eff[i] = d[i] / s1[i]
        else:
            eff[i] = 0.0

        iS[i] = (1.0 - k) * nz(iS[i - 1] if i > 0 else 0.0) + k * eff[i]

        window_start = max(0, i - length + 1)
        window = iS[window_start:i + 1]
        hhv[i] = max(window)
        llv[i] = min(window)

        d1[i] = hhv[i] - llv[i]

        if d1[i] != 0.0:
            vI[i] = (iS[i] - llv[i]) / d1[i]
        else:
            vI[i] = 0.0
        if vI[i] < 0.0:
            vI[i] = 0.0
        if vI[i] > 1.0:
            vI[i] = 1.0

        vma[i] = (1.0 - k * vI[i]) * nz(vma[i - 1] if i > 0 else 0.0) + k * vI[i] * close_values[i]

        if i > 0:
            vmaGreen[i] = vma[i] > vma[i - 1]

    return pdmS, mdmS, pdiS, mdiS, eff, iS, hhv, llv, d1, vI, vma, vmaGreen


# Test data from prompt Part 8
closes = [
    24620.00, 24650.00, 24680.00, 24710.00, 24740.00,
    24735.00, 24733.00, 24733.00, 24733.00, 24732.00,
    24730.00
]

k = 1.0 / 7.0
pdmS, mdmS, pdiS, mdiS, eff, iS, hhv, llv, d1, vI, vma, vmaGreen = compute_vma(closes, 7, k)

expected = [
    # bar 0
    {"pdmS": 0.0, "mdmS": 0.0, "iS": 0.0, "d1": 0.0, "vI": 0.0, "vma": 0.0, "vmaGreen": None},
    # bar 1
    {"pdmS": 4.285714, "mdmS": 0.0, "pdiS": 0.142857, "mdiS": 0.0, "eff": 1.0, "iS": 0.142857,
     "hhv": 0.142857, "llv": 0.0, "d1": 0.142857, "vI": 1.0, "vma": 3521.428571, "vmaGreen": True},
    # bar 2
    {"pdmS": 7.959184, "pdiS": 0.265306, "iS": 0.265306, "hhv": 0.265306, "llv": 0.0,
     "d1": 0.265306, "vI": 1.0, "vma": 6544.081633, "vmaGreen": True},
    # bar 3
    {"pdmS": 11.107872, "pdiS": 0.370262, "iS": 0.370262, "hhv": 0.370262, "llv": 0.0,
     "d1": 0.370262, "vI": 1.0, "vma": 9139.212828, "vmaGreen": True},
    # bar 4
    {"pdmS": 13.664796, "pdiS": 0.460227, "mdiS": 0.0, "eff": 1.0, "iS": 0.460227,
     "hhv": 0.460227, "llv": 0.0, "d1": 0.460227, "vI": 1.0, "vma": 11367.896694, "vmaGreen": True},
    # bar 5
    {"pdmS": 11.712682, "mdmS": 0.714286, "pdiS": 0.526623, "mdiS": 0.008219,
     "eff": 0.969265, "iS": 0.454484, "hhv": 0.460227, "llv": 0.0, "d1": 0.460227,
     "vI": 0.987306, "vma": 13277.482918, "vmaGreen": True},
    # bar 6
    {"pdmS": 10.039442, "mdmS": 0.918367, "pdiS": 0.594891, "mdiS": 0.019028,
     "eff": 0.938011, "iS": 0.523556, "hhv": 0.523556, "llv": 0.142857, "d1": 0.380699,
     "vI": 1.0, "vma": 14913.556838, "vmaGreen": True},
    # bar 7
    {"pdmS": 8.605236, "mdmS": 0.787172, "pdiS": 0.652891, "mdiS": 0.028024,
     "eff": 0.917656, "iS": 0.579903, "hhv": 0.579903, "llv": 0.265306, "d1": 0.314597,
     "vI": 1.0, "vma": 16301.240244, "vmaGreen": True},
    # bar 8
    {"pdmS": 7.375917, "mdmS": 0.674862, "pdiS": 0.700478, "mdiS": 0.035449,
     "eff": 0.903716, "iS": 0.626203, "hhv": 0.626203, "llv": 0.370262, "d1": 0.255941,
     "vI": 1.0, "vma": 17500.348780, "vmaGreen": True},
    # bar 9
    {"pdmS": 6.322215, "mdmS": 0.778453, "pdiS": 0.727565, "mdiS": 0.046007,
     "eff": 0.881054, "iS": 0.662480, "hhv": 0.662480, "llv": 0.454484, "d1": 0.207996,
     "vI": 1.0, "vma": 18536.013240, "vmaGreen": True},
    # bar 10
    {"pdmS": 5.419041, "mdmS": 0.895389, "pdiS": 0.741256, "mdiS": 0.059685,
     "eff": 0.851212, "iS": 0.688390, "hhv": 0.688390, "llv": 0.523556, "d1": 0.164834,
     "vI": 1.0, "vma": 19414.296960, "vmaGreen": True},
]

print("VMA validation against prompt test cases")
print("=" * 60)
tol = 0.0001
all_ok = True
for i, exp in enumerate(expected):
    for key, exp_val in exp.items():
        if exp_val is None:
            continue
        actual = locals()[key][i]
        ok = abs(actual - exp_val) < tol
        status = "OK" if ok else "FAIL"
        print(f"Bar {i:2d} {key:10s}: actual={actual:12.6f} expected={exp_val:12.6f} [{status}]")
        if not ok:
            all_ok = False

print("=" * 60)
print("VALIDATION PASSED" if all_ok else "VALIDATION FAILED")
