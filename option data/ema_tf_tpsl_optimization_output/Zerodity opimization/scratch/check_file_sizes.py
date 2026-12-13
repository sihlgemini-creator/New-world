import os
import re
import datetime
from engine.expiry_engine import ExpiryEngine

ee = ExpiryEngine()
rx = re.compile(r'GFDLNFO_(OPTIONS|BACKADJUSTED)_(\d{2})(\d{2})(\d{4})\.csv', re.IGNORECASE)
holidays = ee.holidays

def get_expiry(d):
    target = 3 if d <= datetime.date(2025, 9, 1) else 1
    scheduled = d + datetime.timedelta(days=target - d.weekday())
    return holidays.get(scheduled, scheduled)

files = []
for root, _, filenames in os.walk('Option data'):
    for f in filenames:
        m = rx.match(f)
        if m:
            day = int(m.group(2))
            month = int(m.group(3))
            year = int(m.group(4))
            d = datetime.date(year, month, day)
            if d == get_expiry(d):
                files.append(os.path.join(root, f))

sizes = [os.path.getsize(f) for f in files]
print(f"Total expiry files: {len(files)}")
print(f"Average file size: {sum(sizes)/len(sizes)/1024:.2f} KB")
print(f"Total file size: {sum(sizes)/1024/1024:.2f} MB")
