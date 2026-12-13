import re

with open(r'e:\FINBRIDGE EXPO\SIHL_Cinematic_Presentation.html', 'r', encoding='utf-8') as f:
    content = f.read()

# Extract SIHL logo base64 (from cine-logo img tag)
logo_match = re.search(r'class="cine-logo" src="data:image/png;base64,([^"]+)"', content)
logo_b64 = logo_match.group(1) if logo_match else ''
print('Logo found:', len(logo_b64) > 0, 'len:', len(logo_b64))

# Extract background image base64
bg_match = re.search(r'url\("data:image/jpeg;base64,([^"]+)"\)', content)
bg_b64 = bg_match.group(1) if bg_match else ''
print('BG found:', len(bg_b64) > 0, 'len:', len(bg_b64))

with open(r'e:\FINBRIDGE EXPO\assets_logo.txt', 'w') as f:
    f.write(logo_b64)
with open(r'e:\FINBRIDGE EXPO\assets_bg.txt', 'w') as f:
    f.write(bg_b64)

print('Saved assets OK')

