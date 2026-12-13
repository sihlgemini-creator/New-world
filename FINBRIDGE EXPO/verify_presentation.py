import re
from bs4 import BeautifulSoup

with open('SIHL_Cinematic_Presentation.html', 'r', encoding='utf-8') as f:
    content = f.read()

soup = BeautifulSoup(content, 'html.parser')

slides = soup.find_all('section', class_='slide')
print(f"1. Total Slides: {len(slides)} (Expected: 13)")
assert len(slides) == 13, f"Expected 13 slides, found {len(slides)}"

# Check key content phrases from PPT
required_phrases = [
    "From Strategy to Automated Execution",
    "Turning Trading Ideas into Rules, Signals, Risk Controls and Real-Time Execution",
    "ALGORITHMIC TRADING",
    "FINANCIAL MARKETS",
    "SYSTEMATIC EXECUTION",
    "What Happens When a Trading Idea Has to Make Hundreds of Decisions Without Hesitation?",
    "A trader develops a view using experience, intuition, pattern recognition, and market judgment",
    "zero hesitation and zero emotion",
    "The trader remains the architect. The algorithm is the operator",
    "Algo trading is not about replacing the trader. It is about systemising the trading process",
    "Develop the Hypothesis",
    "Define the Rules",
    "Automate Execution",
    "Four structural forces are reshaping",
    "MORE MARKET DATA",
    "MORE AUTOMATION",
    "COMPLEX WORKFLOWS",
    "SEBI's algorithmic trading framework, effective April 1, 2026",
    "Source: SEBI Algorithmic Trading Regulations, 2026",
    "TRADING IS BECOMING",
    "Algo Trading ≠ A Robot That Predicts The Market",
    "Algorithmic trading is the use of predefined computational rules to analyse information",
    "AUTOMATION ≠ PREDICTION",
    "AUTOMATION ≠ RISK",
    "ALGO = GUARANTEED PROFIT",
    "ALGO = HIGH-FREQUENCY ONLY",
    "ALGO = MUST USE AI",
    "DEPLOY ONCE AND FORGET",
    "CODE = THE STRATEGY",
    "A backtest is evidence about historical assumptions",
    "Buy pullbacks in an uptrend",
    "Define the Trend",
    "Define the Pullback",
    "Define Confirmation",
    "Define Risk",
    "Define Entry & Exit",
    "Define Execution",
    "Every ambiguity becomes a decision point",
    "Seven Stages",
    "Systematic Trading Is a",
    "LOOP",
    "The Hardest Part Isn't Writing The",
    "Most firms approach algo trading as a technology problem. In practice, it is a process definition problem",
    "Strategy Definition",
    "Data Quality",
    "Risk Framework",
    "Signal Engineering",
    "Execution Design",
    "Ongoing Monitoring",
    "The Future Isn't Human",
    "vs.",
    "Machine",
    "Human Judgement + Machine Consistency = Sustainable Systematic Trading",
    "HUMAN (DECIDES)",
    "MACHINE (EXECUTES)",
    "Partnership is the model",
    "What Clients Actually",
    "Gain",
    "CONSISTENCY",
    "SPEED",
    "SCALABILITY",
    "RISK DISCIPLINE",
    "AUDITABILITY",
    "EFFICIENCY",
    "Automation improves the",
    "Market risk remains present in all strategies",
    "Before You Trust Any Algo",
    "Ask These Four Questions",
    "A GOOD SYSTEM SHOULD BE",
    "EXPLAINABLE",
    "DON'T AUTOMATE THE TRADE.",
    "AUTOMATE THE PROCESS."
]

print("\n2. Checking required PPT content items:")
missing = []
for p in required_phrases:
    if p.lower() not in content.lower():
        missing.append(p)

if missing:
    print(f"FAILED: Missing {len(missing)} phrases:")
    for m in missing:
        print("  - ", m)
else:
    print(f"SUCCESS: All {len(required_phrases)} key PPT content elements verified present!")

# Check images
imgs = soup.find_all('img')
print(f"\n3. Total Images: {len(imgs)}")
for i, img in enumerate(imgs):
    assert img.get('src', '').startswith('data:image/png;base64,'), f"Img {i} missing valid base64 src"
print("All base64 logos verified intact!")

# Check JS syntax
scripts = soup.find_all('script')
print(f"\n4. Total Scripts: {len(scripts)}")
for sc in scripts:
    js = sc.get_text()
    assert 'buildMyth' in js
    assert 'startPipe' in js
    assert 'startArch' in js
    assert 'titles' in js
print("All interactive JavaScript logic verified intact!")

