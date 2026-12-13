import pandas as pd

df = pd.read_csv('multi_timeframe_supertrend_results.csv')

# The 21 rows from the user's screenshot:
screenshot_targets = [
    # (tf, conf, buy, sell, exp, sup)
    (3, 1702, 803, 899, 560, 4),
    (3, 1449, 676, 773, 813, 0),
    (3, 1539, 720, 819, 723, 0),
    (3, 1526, 748, 778, 736, 0),
    (3, 1777, 872, 905, 485, 0),
    (4, 1715, 847, 868, 545, 58),
    (4, 1497, 745, 752, 765, 0),
    (5, 1575, 754, 821, 686, 92),
    (7, 1709, 829, 880, 553, 10),
    (7, 1584, 792, 792, 676, 104),
    (8, 1621, 796, 825, 639, 83),
    (8, 1634, 817, 817, 475, 280),
    (9, 1789, 884, 905, 287, 284),
    (9, 1667, 820, 847, 593, 84),
    (10, 1720, 845, 875, 423, 208),
    (11, 1649, 835, 814, 576, 132),
    (11, 1554, 802, 752, 663, 169),
    (13, 1633, 847, 786, 626, 40),
    (15, 1389, 694, 695, 571, 646),
    (15, 1495, 769, 726, 559, 428),
    (15, 1621, 860, 761, 376, 452)
]

matched = []
for idx, (tf, conf, buy, sell, exp, sup) in enumerate(screenshot_targets, 1):
    m = df[(df['timeframe'] == tf) & 
           (df['confirmed_total'] == conf) & 
           (df['confirmed_buy'] == buy) & 
           (df['confirmed_sell'] == sell) & 
           (df['expired'] == exp) & 
           (df['superseded'] == sup)]
    if not m.empty:
        r = m.iloc[0]
        matched.append((int(r['timeframe']), int(r['atr_length']), float(r['multiplier']), int(r['wait_candles'])))
        print(f"Setting {idx:2d}: {int(r['timeframe']):2d}M ATR {int(r['atr_length']):2d} Mult {float(r['multiplier']):4.2f} Wait {int(r['wait_candles']):2d} | Conf={int(r['confirmed_total'])} (Buy={int(r['confirmed_buy'])}, Sell={int(r['confirmed_sell'])}) | Match OK!")
    else:
        print(f"Setting {idx:2d}: TF {tf} Conf {conf} NOT FOUND")

print(f"\nTotal verified configurations: {len(matched)} / 21")
