"""
navigation.py
-------------
Production navigation for AlgoTest Simulator.

Handles:
  - Historical year jumps (2020-2026)
  - Split-column time picker (HH | MM)
  - Calendar popover management
  - Confirm and Done buttons
  - State validation after every action
  - Expiry tab selection

Do not modify: delta_scraper, strike_selector, expiry_utils, excel_handler, main
"""

import datetime
import json
import logging
import re
import time
from pathlib import Path
from playwright.sync_api import Page, TimeoutError as PWTimeout

logger = logging.getLogger(__name__)

SIMULATOR_URL = "https://algotest.in/simulator"

MONTH_ABBR = [
    "JAN",
    "FEB",
    "MAR",
    "APR",
    "MAY",
    "JUN",
    "JUL",
    "AUG",
    "SEP",
    "OCT",
    "NOV",
    "DEC",
]

MONTH_FULL = [
    "JANUARY",
    "FEBRUARY",
    "MARCH",
    "APRIL",
    "MAY",
    "JUNE",
    "JULY",
    "AUGUST",
    "SEPTEMBER",
    "OCTOBER",
    "NOVEMBER",
    "DECEMBER",
]

MONTH_MAP = {abbr: idx + 1 for idx, abbr in enumerate(MONTH_ABBR)}
MONTH_MAP.update({full: idx + 1 for idx, full in enumerate(MONTH_FULL)})

MONTH_TOKENS = MONTH_ABBR + [m for m in MONTH_FULL if m not in MONTH_ABBR]
MONTH_REGEX = re.compile(r"\b(" + "|".join(MONTH_TOKENS) + r")\b", re.I)
TIME_REGEX = re.compile(r"^\d{2}:\d{2}$")

MONTHS_JS = json.dumps(MONTH_MAP)
MONTH_REGEX_JS = "|".join(re.escape(t) for t in MONTH_TOKENS)

CALENDAR_HEADER_FN = f"""
() => {{
    const MONTHS = {MONTHS_JS};
    const monthRegex = new RegExp("\\\\b({MONTH_REGEX_JS})\\\\b", "i");
    const confirm = Array.from(document.querySelectorAll('button'))
        .find(b => (b.innerText || '').trim().toUpperCase() === 'CONFIRM' && b.offsetParent !== null);
    const confirmRect = confirm ? confirm.getBoundingClientRect() : null;
    const elements = Array.from(document.querySelectorAll('div,span,button,h2,h3'));
    const candidates = [];

    for (const el of elements) {{
        const text = (el.innerText || '').trim().toUpperCase();
        if (!text || text.length > 40) continue;
        const yearMatch = text.match(/\\b(20\\d{{2}})\\b/);
        if (!yearMatch) continue;
        if (!monthRegex.test(text)) continue;

        let monthNum = null;
        for (const key in MONTHS) {{
            if (text.includes(key)) {{
                monthNum = MONTHS[key];
                break;
            }}
        }}
        if (!monthNum) continue;

        const rect = el.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) continue;

        if (confirmRect) {{
            if (rect.bottom > confirmRect.top) continue;
            const distance = confirmRect.top - rect.bottom;
            if (distance > 600) continue;
            candidates.push({{ month: monthNum, year: parseInt(yearMatch[1], 10), distance }});
        }} else {{
            candidates.push({{ month: monthNum, year: parseInt(yearMatch[1], 10), distance: rect.top }});
        }}
    }}

    if (!candidates.length) return null;
    candidates.sort((a, b) => a.distance - b.distance);
    return {{ month: candidates[0].month, year: candidates[0].year }};
}}
"""


# -----------------------------------------------------------------------------
# PUBLIC API
# -----------------------------------------------------------------------------

def navigate_to_simulator(page: Page) -> None:
    """Ensure simulator is loaded and the toolbar is ready."""
    if SIMULATOR_URL not in page.url:
        logger.info("Navigating to simulator...")
        page.goto(SIMULATOR_URL, wait_until="networkidle", timeout=30000)

    try:
        page.get_by_text("NIFTY", exact=True).first.wait_for(state="visible", timeout=20000)
    except PWTimeout:
        logger.warning("NIFTY text not visible within 20s. Proceeding anyway.")

    _wait_for_toolbar_ready(page)


def set_date_and_time(
    page: Page,
    target_date: datetime.date,
    target_time: datetime.time,
    max_retries: int = 3,
    skip_calendar: bool = False
) -> bool:
    """
    Move the AlgoTest simulator to an exact historical date and time using hybrid logic.
    """
    logger.info("╔═ SET DATE AND TIME ═════════════════════════════════")
    logger.info("║ Target: %s %s (Skip Date: %s)", target_date.isoformat(), target_time.strftime("%H:%M"), skip_calendar)
    
    # Safety: Disable Autoplay if active
    _disable_autoplay(page)

    for attempt in range(1, max_retries + 1):
        try:
            logger.info("║ [Attempt %d/%d]", attempt, max_retries)
            
            if not skip_calendar:
                _dismiss_any_popover(page)
                # Date
                logger.info("║ ├─ Opening date picker...")
                _open_date_picker(page)
                logger.info("║ ├─ Navigating to month...")
                _navigate_calendar_to_month(page, target_date)
                logger.info("║ ├─ Clicking day %d...", target_date.day)
                _click_calendar_day(page, target_date)
                logger.info("║ ├─ Clicking Confirm...")
                _click_confirm(page)
            else:
                logger.info("║ ├─ Skipping date picker (Same Day optimization)")

            # Time Navigation: Hybrid Logic
            _navigate_time_hybrid(page, target_time)

            logger.info("║ └─ Validating toolbar state...")
            if _validate_state(page, target_date, target_time):
                logger.info("╚═ SUCCESS ══════════════════════════════════════════")
                return True

            if skip_calendar:
                logger.warning("║ Validation failed in skip mode. Returning False to trigger full reload.")
                return False

            logger.warning("║ Validation failed. Retrying...")

        except Exception as exc:
            logger.warning("║ Attempt %d raised: %s", attempt, exc)
"""
navigation.py
-------------
Production navigation for AlgoTest Simulator.

Handles:
  - Historical year jumps (2020-2026)
  - Split-column time picker (HH | MM)
  - Calendar popover management
  - Confirm and Done buttons
  - State validation after every action
  - Expiry tab selection

Do not modify: delta_scraper, strike_selector, expiry_utils, excel_handler, main
"""

import datetime
import json
import logging
import re
import time
from pathlib import Path
from playwright.sync_api import Page, TimeoutError as PWTimeout

logger = logging.getLogger(__name__)

SIMULATOR_URL = "https://algotest.in/simulator"

MONTH_ABBR = [
    "JAN",
    "FEB",
    "MAR",
    "APR",
    "MAY",
    "JUN",
    "JUL",
    "AUG",
    "SEP",
    "OCT",
    "NOV",
    "DEC",
]

MONTH_FULL = [
    "JANUARY",
    "FEBRUARY",
    "MARCH",
    "APRIL",
    "MAY",
    "JUNE",
    "JULY",
    "AUGUST",
    "SEPTEMBER",
    "OCTOBER",
    "NOVEMBER",
    "DECEMBER",
]

MONTH_MAP = {abbr: idx + 1 for idx, abbr in enumerate(MONTH_ABBR)}
MONTH_MAP.update({full: idx + 1 for idx, full in enumerate(MONTH_FULL)})

MONTH_TOKENS = MONTH_ABBR + [m for m in MONTH_FULL if m not in MONTH_ABBR]
MONTH_REGEX = re.compile(r"\b(" + "|".join(MONTH_TOKENS) + r")\b", re.I)
TIME_REGEX = re.compile(r"^\d{2}:\d{2}$")

MONTHS_JS = json.dumps(MONTH_MAP)
MONTH_REGEX_JS = "|".join(re.escape(t) for t in MONTH_TOKENS)

CALENDAR_HEADER_FN = f"""
() => {{
    const MONTHS = {MONTHS_JS};
    const monthRegex = new RegExp("\\\\b({MONTH_REGEX_JS})\\\\b", "i");
    const confirm = Array.from(document.querySelectorAll('button'))
        .find(b => (b.innerText || '').trim().toUpperCase() === 'CONFIRM' && b.offsetParent !== null);
    const confirmRect = confirm ? confirm.getBoundingClientRect() : null;
    const elements = Array.from(document.querySelectorAll('div,span,button,h2,h3'));
    const candidates = [];

    for (const el of elements) {{
        const text = (el.innerText || '').trim().toUpperCase();
        if (!text || text.length > 40) continue;
        const yearMatch = text.match(/\\b(20\\d{{2}})\\b/);
        if (!yearMatch) continue;
        if (!monthRegex.test(text)) continue;

        let monthNum = null;
        for (const key in MONTHS) {{
            if (text.includes(key)) {{
                monthNum = MONTHS[key];
                break;
            }}
        }}
        if (!monthNum) continue;

        const rect = el.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) continue;

        if (confirmRect) {{
            if (rect.bottom > confirmRect.top) continue;
            const distance = confirmRect.top - rect.bottom;
            if (distance > 600) continue;
            candidates.push({{ month: monthNum, year: parseInt(yearMatch[1], 10), distance }});
        }} else {{
            candidates.push({{ month: monthNum, year: parseInt(yearMatch[1], 10), distance: rect.top }});
        }}
    }}

    if (!candidates.length) return null;
    candidates.sort((a, b) => a.distance - b.distance);
    return {{ month: candidates[0].month, year: candidates[0].year }};
}}
"""


# -----------------------------------------------------------------------------
# PUBLIC API
# -----------------------------------------------------------------------------

def navigate_to_simulator(page: Page) -> None:
    """Ensure simulator is loaded and the toolbar is ready."""
    if SIMULATOR_URL not in page.url:
        logger.info("Navigating to simulator...")
        page.goto(SIMULATOR_URL, wait_until="networkidle", timeout=30000)

    try:
        page.get_by_text("NIFTY", exact=True).first.wait_for(state="visible", timeout=20000)
    except PWTimeout:
        logger.warning("NIFTY text not visible within 20s. Proceeding anyway.")

    _wait_for_toolbar_ready(page)


def set_date_and_time(
    page: Page,
    target_date: datetime.date,
    target_time: datetime.time,
    max_retries: int = 3,
    skip_calendar: bool = False
) -> bool:
    """
    Move the AlgoTest simulator to an exact historical date and time using hybrid logic.
    """
    logger.info("╔═ SET DATE AND TIME ═════════════════════════════════")
    logger.info("║ Target: %s %s (Skip Date: %s)", target_date.isoformat(), target_time.strftime("%H:%M"), skip_calendar)
    
    # Safety: Disable Autoplay if active
    _disable_autoplay(page)

    for attempt in range(1, max_retries + 1):
        try:
            logger.info("║ [Attempt %d/%d]", attempt, max_retries)
            
            if not skip_calendar:
                _dismiss_any_popover(page)
                # Date
                logger.info("║ ├─ Opening date picker...")
                _open_date_picker(page)
                logger.info("║ ├─ Navigating to month...")
                _navigate_calendar_to_month(page, target_date)
                logger.info("║ ├─ Clicking day %d...", target_date.day)
                _click_calendar_day(page, target_date)
                logger.info("║ ├─ Clicking Confirm...")
                _click_confirm(page)
            else:
                logger.info("║ ├─ Skipping date picker (Same Day optimization)")

            # Time Navigation: Hybrid Logic
            _navigate_time_hybrid(page, target_time)

            logger.info("║ └─ Validating toolbar state...")
            if _validate_state(page, target_date, target_time):
                logger.info("╚═ SUCCESS ══════════════════════════════════════════")
                return True

            if skip_calendar:
                logger.warning("║ Validation failed in skip mode. Returning False to trigger full reload.")
                return False

            logger.warning("║ Validation failed. Retrying...")

        except Exception as exc:
            logger.warning("║ Attempt %d raised: %s", attempt, exc)
            _screenshot(page, f"nav_fail_attempt{attempt}")
            _dismiss_any_popover(page)

    logger.error("╚═ ALL ATTEMPTS FAILED ══════════════════════════════")
    return False

def _disable_autoplay(page: Page) -> None:
    """Ensure simulator autoplay is paused."""
    try:
        page.evaluate("""
        () => {
            const btns = Array.from(document.querySelectorAll('button'));
            const playBtn = btns.find(b => 
                (b.innerText || '').includes('Autoplay') || 
                b.querySelector('svg[data-icon="play"]') ||
                b.querySelector('svg[data-icon="pause"]')
            );
            if (playBtn && (playBtn.innerText.includes('Pause') || playBtn.querySelector('svg[data-icon="pause"]'))) {
                playBtn.click();
            }
        }
        """)
    except: pass


def _navigate_time_hybrid(page: Page, target_time: datetime.time) -> None:
    """
    STRICT TOOLBAR-ONLY TIME NAVIGATION WITH ROBUST MANUAL POLLING AND PROGRESSIVE RETRIES.
    """
    logger.info("║ ├─ Using toolbar time navigation only")
    
    _dismiss_any_popover(page)
    _disable_autoplay(page)
    
    target_total = target_time.hour * 60 + target_time.minute
    
    for iteration in range(500):
        state = _read_toolbar_state(page)
        cur_text = state.get("timeText")
        if not cur_text:
            raise RuntimeError("Could not read toolbar time from top toolbar buttons")
            
        cur_hh, cur_mm = map(int, cur_text.split(":"))
        current_total = cur_hh * 60 + cur_mm
        
        if abs(current_total - target_total) <= 1:
            logger.info(f"║ ├─ Time reached: {cur_text}")
            return
            
        diff = target_total - current_total
        if current_total >= 15 * 60 + 35 and target_total <= 9 * 60 + 30:
            # 15:40 wrap-around detected when targeting 09:15 -> click +5m to jump directly to 09:20!
            btn = "+5m"
        elif diff > 0:
            if diff >= 60:   btn = "+1h"
            elif diff >= 30: btn = "+30m"
            elif diff >= 15: btn = "+15m"
            elif diff >= 5:  btn = "+5m"
            else:            btn = "+1m"
        else:
            abs_diff = abs(diff)
            if current_total <= 9 * 60 + 25:
                # Near market open 09:15 -> use -1m to avoid overshooting into 15:40 wrap!
                btn = "-1m"
            elif abs_diff >= 60:   btn = "-1h"
            elif abs_diff >= 30: btn = "-30m"
            elif abs_diff >= 15: btn = "-15m"
            elif abs_diff >= 5:  btn = "-5m"
            else:                btn = "-1m"
            
        logger.info(f"║ ├─ Clicking toolbar button: {btn} (current: {cur_text}, target: {target_time.strftime('%H:%M')})")
        
        toolbar_btn = page.locator("button:visible").filter(
            has_text=re.compile(rf"^{re.escape(btn)}$", re.I)
        ).first
        
        if not toolbar_btn.is_visible():
            raise RuntimeError(f"Toolbar button not visible: {btn}")
            
        box = toolbar_btn.bounding_box()
        if not box or box["y"] > 180:
            raise RuntimeError(f"Toolbar button {btn} found outside top toolbar (y > 180)")
            
        clicked_ok = False
        for click_attempt in range(1, 4):
            _dismiss_any_popover(page)
            _disable_autoplay(page)
            
            try:
                page.locator('[class*="spinner"], [class*="loading"], [class*="Loader"]').wait_for(state="hidden", timeout=1000)
            except:
                pass
                
            before = cur_text
            
            if click_attempt == 1:
                toolbar_btn.click()
            elif click_attempt == 2:
                logger.info(f"║ ├─ Retrying click with force=True on toolbar button: {btn}")
                toolbar_btn.click(force=True)
            elif click_attempt == 3:
                logger.info(f"║ ├─ Attempting force JS click on toolbar button: {btn}")
                page.evaluate("(btnText) => { "
                              "  const btn = Array.from(document.querySelectorAll('button'))"
                              "    .find(b => b.offsetParent !== null && (b.innerText || '').trim() === btnText && b.getBoundingClientRect().top < 180);"
                              "  if (btn) btn.click();"
                              "}", btn)
                
            updated = False
            for poll in range(40):
                page.wait_for_timeout(150)
                new_state = _read_toolbar_state(page)
                new_time = new_state.get("timeText")
                if new_time and new_time != before:
                    updated = True
                    cur_text = new_time
                    break
                    
            if updated:
                clicked_ok = True
                break
                
        if not clicked_ok:
            logger.error(f"║ ├─ Stepping button {btn} failed after click retries and JS click. Reloading simulator...")
            page.reload()
            page.wait_for_timeout(5000)
            _wait_for_toolbar_ready(page)
            raise RuntimeError(f"Toolbar time button {btn} failed to change time. Simulator reloaded.")
            
        page.wait_for_timeout(100)
        
    raise RuntimeError("Toolbar time navigation exceeded max iterations.")


def select_expiry_tab(
    page: Page,
    expiry_date: datetime.date,
    max_retries: int = 3,
) -> bool:
    """Click the option-chain expiry chip matching the target date (e.g. '09 JAN')."""
    target = expiry_date.strftime("%d %b").upper()
    target_day = int(expiry_date.strftime("%d"))
    target_mon = expiry_date.strftime("%b").upper()
    logger.info("Selecting expiry tab: %s", target)

    for attempt in range(1, max_retries + 1):
        state_before = _read_expiry_strip_state(page)
        if state_before.get("selected_key") == target:
            logger.info(
                "Expiry tab already active: %s (selected=%s)",
                target,
                state_before.get("selected_label"),
            )
            return True

        try:
            clicked = page.evaluate(
                """
                (args) => {
                    const targetDay = Number(args.day || 0);
                    const targetMon = String(args.mon || '').toUpperCase().trim();
                    if (!targetDay || !targetMon) return null;

                    function normKey(txt) {
                        const up = String(txt || '').toUpperCase().replace(/\s+/g, ' ').trim();
                        const m = up.match(/\b(\d{1,2})\s*([A-Z]{3})\b/);
                        if (!m) return null;
                        const day = String(parseInt(m[1], 10)).padStart(2, '0');
                        return `${day} ${m[2]}`;
                    }

                    const chipRegex = /\b\d{1,2}\s*[A-Z]{3}\b.*\(\s*\d+\s*d\s*\)/i;
                    const elements = Array.from(document.querySelectorAll('button,div,span,a'));
                    const candidates = [];

                    for (const el of elements) {
                        const txt = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                        if (!txt) continue;
                        if (txt.length > 24) continue;              // reject container text blocks
                        if (!chipRegex.test(txt)) continue;          // only chain expiry chips
                        if (/\\b20\\d{2}\\b/.test(txt)) continue;     // reject modal rows like "30 Jan 20 (7 days)"

                        const key = normKey(txt);
                        if (!key) continue;
                        const targetKey = `${String(targetDay).padStart(2, '0')} ${targetMon}`;
                        if (key !== targetKey) continue;

                        const r = el.getBoundingClientRect();
                        if (r.width <= 8 || r.height <= 8) continue;
                        if (r.top < 120 || r.top > 360) continue;   // expiry-strip zone
                        if (r.left < 0 || r.right > window.innerWidth) continue;

                        const cls = (el.className || '').toLowerCase();
                        let score = 0;
                        if (/(tab|chip|expiry|segment|pill|option)/.test(cls)) score += 4;
                        if (/\\(\\d+d\\)/i.test(txt)) score += 3;
                        if (el.tagName === 'BUTTON' || el.tagName === 'A') score += 2;
                        if (el.onclick) score += 1;
                        if (window.getComputedStyle(el).cursor === 'pointer') score += 1;
                        score -= Math.abs(r.top - 230) / 100;

                        candidates.push({ el, txt, score, left: r.left, top: r.top, width: r.width });
                    }

                    if (!candidates.length) return null;
                    candidates.sort((a, b) => b.score - a.score || b.width - a.width || a.left - b.left);
                    const picked = candidates[0];
                    picked.el.click();
                    return picked.txt;
                }
                """,
                {"day": target_day, "mon": target_mon},
            )

            if clicked:
                page.wait_for_timeout(1100)
                state_after = _read_expiry_strip_state(page)
                if state_after.get("selected_key") == target:
                    logger.info(
                        "Expiry tab selected: %s (clicked=%s, selected=%s)",
                        target,
                        clicked,
                        state_after.get("selected_label"),
                )
                    return True
                logger.warning(
                    "Expiry click did not activate target. target=%s clicked=%s selected=%s labels=%s",
                    target,
                    clicked,
                    state_after.get("selected_label"),
                    state_after.get("labels"),
                )
        except Exception:
            pass

        # Fallback: direct viewport-center mouse click on exact chip text.
        try:
            chip_pattern = re.compile(
                rf"^\s*{re.escape(target)}\s*\(\s*\d+\s*d\s*\)\s*$",
                re.I,
            )
            chips = page.get_by_text(chip_pattern)
            for idx in range(chips.count()):
                chip = chips.nth(idx)
                if not chip.is_visible():
                    continue
                box = chip.bounding_box()
                if not box:
                    continue
                if box["y"] < 120 or box["y"] > 360:
                    continue
                page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                page.wait_for_timeout(900)
                state_after = _read_expiry_strip_state(page)
                if state_after.get("selected_key") == target:
                    logger.info(
                        "Expiry tab selected: %s (via=mouse, selected=%s)",
                        target,
                        state_after.get("selected_label"),
                    )
                    return True
        except Exception:
            pass

        visible = _debug_visible_expiry_labels(page)
        if visible:
            logger.info("Visible expiry labels: %s", visible)
        logger.warning("Expiry tab %s not active (attempt %s).", target, attempt)
        page.wait_for_timeout(900)
        try:
            page.keyboard.press("Escape")
        except Exception:
            pass

    logger.error("Could not activate expiry tab for %s", target)
    return False


def _debug_visible_expiry_labels(page: Page) -> str:
    """Return visible expiry-like labels for diagnostics."""
    try:
        labels = page.evaluate(
            """
            () => {
                const monthRegex = /(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)/i;
                const els = Array.from(document.querySelectorAll('button,div,span,a'));
                const out = [];
                for (const el of els) {
                    const txt = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                    if (!txt) continue;
                    if (txt.length > 24) continue;
                    if (!monthRegex.test(txt)) continue;
                    const r = el.getBoundingClientRect();
                    if (r.width <= 8 || r.height <= 8) continue;
                    if (r.top < 120 || r.top > 360) continue;
                    out.push(txt);
                }
                return Array.from(new Set(out)).slice(0, 20);
            }
            """
        )
        if isinstance(labels, list):
            return " | ".join([str(x) for x in labels if str(x).strip()])
    except Exception:
        return ""
    return ""


def get_selected_expiry_label(page: Page) -> str | None:
    """Read selected/active option-chain expiry chip label."""
    state = _read_expiry_strip_state(page)
    selected = state.get("selected_label")
    if isinstance(selected, str) and selected.strip():
        return selected.strip()
    return None


def _read_expiry_strip_state(page: Page) -> dict:
    """Read option-chain expiry strip chips and selected chip with strict filtering."""
    try:
        state = page.evaluate(
            """
            () => {
                function normKey(txt) {
                    const up = String(txt || '').toUpperCase().replace(/\\s+/g, ' ').trim();
                    const m = up.match(/\\b(\\d{1,2})\\s*([A-Z]{3})\\b/);
                    if (!m) return null;
                    const day = String(parseInt(m[1], 10)).padStart(2, '0');
                    return `${day} ${m[2]}`;
                }

                const chipRegex = /\\b\\d{1,2}\\s*[A-Z]{3}\\b.*\\(\\s*\\d+\\s*d\\s*\\)/i;
                const nodes = Array.from(document.querySelectorAll('button,div,span,a'));
                const chips = [];

                for (const el of nodes) {
                    const text = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                    if (!text) continue;
                    if (text.length > 24) continue;                 // reject container text blocks
                    if (!chipRegex.test(text)) continue;            // only "DD MON (Xd)"
                    if (/\\b20\\d{2}\\b/.test(text)) continue;      // reject dropdown rows with year

                    const r = el.getBoundingClientRect();
                    if (r.width <= 8 || r.height <= 8) continue;
                    if (r.top < 120 || r.top > 360) continue;       // expiry-strip zone
                    if (r.left < 0 || r.right > window.innerWidth) continue;

                    const cls = (el.className || '').toLowerCase();
                    const style = window.getComputedStyle(el);
                    let score = 0;
                    if ((el.getAttribute('aria-selected') || '').toLowerCase() === 'true') score += 7;
                    if ((el.getAttribute('aria-pressed') || '').toLowerCase() === 'true') score += 5;
                    if (/(active|selected|current)/.test(cls)) score += 4;
                    if (style.fontWeight && parseInt(style.fontWeight, 10) >= 600) score += 1;
                    if (parseFloat(style.borderBottomWidth || '0') >= 1) score += 1;
                    if (parseFloat(style.borderTopWidth || '0') >= 1) score += 1;
                    if (parseFloat(style.borderLeftWidth || '0') >= 1) score += 1;
                    if (parseFloat(style.borderRightWidth || '0') >= 1) score += 1;

                    chips.push({
                        label: text,
                        key: normKey(text),
                        score,
                        left: r.left,
                    });
                }

                chips.sort((a, b) => a.left - b.left);
                const labels = chips.map(c => c.label);
                const selected = chips
                    .slice()
                    .sort((a, b) => b.score - a.score || a.left - b.left)[0] || null;

                return {
                    labels,
                    selected_label: selected ? selected.label : null,
                    selected_key: selected ? selected.key : null,
                    selected_score: selected ? selected.score : 0,
                };
            }
            """
        )
        if isinstance(state, dict):
            return state
    except Exception:
        pass
    return {"labels": [], "selected_label": None, "selected_key": None, "selected_score": 0}


# -----------------------------------------------------------------------------
# DATE PICKER
# -----------------------------------------------------------------------------

def _open_date_picker(page: Page) -> None:
    """
    Robust top-toolbar DATE picker opener.

    Finds the visible simulator date button like:
    'Fri 08 May 26'

    Avoids:
    - hidden buttons
    - detached nodes
    - time buttons
    - sidebar buttons
    """

    logger.debug("Opening date picker...")

    for stage in range(1, 4):
        _dismiss_any_popover(page)

        # Guard: on slow loads, skeleton UI appears and toolbar isn't ready yet.
        try:
            page.wait_for_function(
                """
                () => {
                    const hasTime = Array.from(document.querySelectorAll('button'))
                        .some(b => b.offsetParent !== null
                            && /^\\d{2}:\\d{2}$/.test((b.textContent || '').trim())
                            && b.getBoundingClientRect().top < 220);
                    const hasDate = Array.from(document.querySelectorAll('button,span,div'))
                        .some(el => {
                            if (!el || !el.textContent) return false;
                            const t = (el.textContent || '').trim();
                            if (!t || t.includes(':')) return false;
                            if (!/(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)/i.test(t)) return false;
                            const r = el.getBoundingClientRect();
                            return r.width > 0 && r.height > 0 && r.top < 220;
                        });
                    return hasTime && hasDate;
                }
                """,
                timeout=12000,
            )
        except PWTimeout:
            logger.warning("Date picker stage %d: toolbar not ready yet.", stage)
            if stage < 3:
                page.reload(wait_until="domcontentloaded")
                page.wait_for_timeout(1800)
                continue
            raise RuntimeError("Failed to locate/open top-toolbar date picker.")

        # STRICT toolbar date button detection first
        date_button = page.locator(
            "button:visible"
        ).filter(
            has_text=re.compile(
                r"(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)",
                re.I
            )
        )

        count = date_button.count()
        logger.debug(f"Found {count} candidate date buttons")

        for i in range(count):
            try:
                btn = date_button.nth(i)

                text = btn.text_content(timeout=2000)
                if not text:
                    continue

                text = text.strip()
                logger.debug(f"[DATE BTN] Candidate: {text}")

                if ":" in text:
                    continue
                if not MONTH_REGEX.search(text):
                    continue
                if not re.search(r"\b\d{2,4}\b", text):
                    continue

                box = btn.bounding_box()
                if not box:
                    continue
                if box["y"] > 220:
                    continue

                btn.scroll_into_view_if_needed()
                page.wait_for_timeout(200)

                logger.info(f"Opening date picker using: {text}")
                btn.click(force=True)
                _wait_for_visible_button(page, "Confirm", timeout=5000)
                logger.info("Date picker opened successfully")
                return
            except Exception as e:
                logger.debug(f"Date button candidate failed: {e}")
                continue

        # Fallback: click top toolbar date-like element via JS (React wrappers can hide button text)
        js_clicked = page.evaluate(
            """
            () => {
                const candidates = Array.from(document.querySelectorAll('button,div,span'))
                    .map(el => {
                        const text = (el.textContent || '').trim();
                        if (!text || text.includes(':')) return null;
                        if (!/(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)/i.test(text)) return null;
                        if (!/\\b\\d{2,4}\\b/.test(text)) return null;
                        const r = el.getBoundingClientRect();
                        if (r.width <= 0 || r.height <= 0 || r.top > 220) return null;
                        return { el, text, top: r.top, left: r.left };
                    })
                    .filter(Boolean)
                    .sort((a, b) => a.top - b.top || a.left - b.left);

                if (!candidates.length) return null;
                const chosen = candidates[0];
                chosen.el.click();
                return chosen.text;
            }
            """
        )

        if js_clicked:
            try:
                logger.info(f"Opening date picker using JS fallback: {js_clicked}")
                _wait_for_visible_button(page, "Confirm", timeout=5000)
                logger.info("Date picker opened successfully")
                return
            except Exception:
                pass

        if stage < 3:
            logger.warning("Date picker stage %d failed. Reloading simulator and retrying...", stage)
            page.reload(wait_until="domcontentloaded")
            page.wait_for_timeout(1800)

    raise RuntimeError("Failed to locate/open top-toolbar date picker.")


# -----------------------------------------------------------------------------
# TIME PICKER
# -----------------------------------------------------------------------------

# Time navigation functions have been replaced by toolbar stepping.


# -----------------------------------------------------------------------------
# CALENDAR NAVIGATION
# -----------------------------------------------------------------------------

def _navigate_calendar_to_month(page: Page, target_date: datetime.date) -> None:
    """Navigate the calendar popover to the target month/year."""
    target_month = target_date.month
    target_year = target_date.year

    for step in range(1, 121):
        header = _read_calendar_header(page)
        if not header:
            raise RuntimeError("Calendar header not found.")

        cur_month, cur_year = header
        logger.debug("Calendar header: %s-%02d", cur_year, cur_month)

        if cur_month == target_month and cur_year == target_year:
            return

        direction = -1 if (cur_year, cur_month) > (target_year, target_month) else 1
        if not _click_calendar_nav(page, direction):
            raise RuntimeError("Calendar navigation button not found.")

        _wait_for_calendar_header_change(page, cur_month, cur_year)

    raise RuntimeError("Calendar navigation exceeded max steps.")


def _read_calendar_header(page: Page):
    """Return (month_int, year_int) from the open calendar header."""
    result = page.evaluate(CALENDAR_HEADER_FN)
    if not result:
        return None
    return result.get("month"), result.get("year")


def _wait_for_calendar_header_change(page: Page, prev_month: int, prev_year: int) -> None:
    """Wait until the calendar header changes after a nav click."""
    script = "(prev) => { const header = (" + CALENDAR_HEADER_FN + ")(); " \
             "return header && (header.month !== prev.month || header.year !== prev.year); }"
    page.wait_for_function(script, arg={"month": prev_month, "year": prev_year}, timeout=5000)


def _click_calendar_nav(page: Page, direction: int) -> bool:
    """Click the prev/next month arrow in the calendar popover."""
    clicked = page.evaluate(
        f"""
        (dir) => {{
            const MONTHS = {MONTHS_JS};
            const monthRegex = new RegExp("\\\\b({MONTH_REGEX_JS})\\\\b", "i");

            function hasMonthYear(node) {{
                if (!node || !node.querySelectorAll) return false;
                const els = Array.from(node.querySelectorAll('div,span,button,h2,h3'));
                return els.some(el => {{
                    const text = (el.innerText || '').trim().toUpperCase();
                    if (!text || text.length > 40) return false;
                    return /\\b(20\\d{{2}})\\b/.test(text) && monthRegex.test(text);
                }});
            }}

            function findPanel(start) {{
                let node = start;
                for (let i = 0; i < 6 && node; i++) {{
                    if (hasMonthYear(node)) return node;
                    node = node.parentElement;
                }}
                return start.parentElement || document.body;
            }}

            function findHeader(panel) {{
                const els = Array.from(panel.querySelectorAll('div,span,button,h2,h3'));
                for (const el of els) {{
                    const text = (el.innerText || '').trim().toUpperCase();
                    if (!text || text.length > 40) continue;
                    if (!/\\b(20\\d{{2}})\\b/.test(text)) continue;
                    if (!monthRegex.test(text)) continue;
                    return el;
                }}
                return null;
            }}

            const confirm = Array.from(document.querySelectorAll('button'))
                .find(b => (b.innerText || '').trim().toUpperCase() === 'CONFIRM' && b.offsetParent !== null);
            if (!confirm) return false;

            const panel = findPanel(confirm);
            const header = findHeader(panel);
            const headerRect = header ? header.getBoundingClientRect() : null;

            const buttons = Array.from(panel.querySelectorAll('button'))
                .filter(b => b.offsetParent !== null);
            const candidates = buttons.filter(b => {{
                const text = (b.innerText || '').trim();
                const label = (b.getAttribute('aria-label') || '').toLowerCase();
                const rect = b.getBoundingClientRect();
                const iconLike = text === '' || text === '<' || text === '>' || label.includes('prev') || label.includes('next');
                const sameRow = headerRect ? Math.abs(rect.top - headerRect.top) < 40 : rect.top < 250;
                return iconLike && sameRow && rect.width > 0 && rect.height > 0;
            }});

            if (!candidates.length) return false;
            candidates.sort((a, b) => a.getBoundingClientRect().left - b.getBoundingClientRect().left);
            const btn = dir < 0 ? candidates[0] : candidates[candidates.length - 1];
            btn.click();
            return true;
        }}
        """,
        direction,
    )
    return bool(clicked)


# -----------------------------------------------------------------------------
# DAY SELECTION
# -----------------------------------------------------------------------------

def _click_calendar_day(page: Page, target_date: datetime.date) -> None:
    """Click the specific day in the calendar grid."""
    day_str = str(target_date.day)
    logger.debug("Clicking day: %s", day_str)

    clicked = page.evaluate(
        f"""
        (day) => {{
            const monthRegex = new RegExp("\\\\b({MONTH_REGEX_JS})\\\\b", "i");

            function hasMonthYear(node) {{
                if (!node || !node.querySelectorAll) return false;
                const els = Array.from(node.querySelectorAll('div,span,button,h2,h3'));
                return els.some(el => {{
                    const text = (el.innerText || '').trim().toUpperCase();
                    if (!text || text.length > 40) return false;
                    return /\\b(20\\d{{2}})\\b/.test(text) && monthRegex.test(text);
                }});
            }}

            function findPanel(start) {{
                let node = start;
                for (let i = 0; i < 6 && node; i++) {{
                    if (hasMonthYear(node)) return node;
                    node = node.parentElement;
                }}
                return start.parentElement || document.body;
            }}

            function findHeader(panel) {{
                const els = Array.from(panel.querySelectorAll('div,span,button,h2,h3'));
                for (const el of els) {{
                    const text = (el.innerText || '').trim().toUpperCase();
                    if (!text || text.length > 40) continue;
                    if (!/\\b(20\\d{{2}})\\b/.test(text)) continue;
                    if (!monthRegex.test(text)) continue;
                    return el;
                }}
                return null;
            }}

            const confirm = Array.from(document.querySelectorAll('button'))
                .find(b => (b.innerText || '').trim().toUpperCase() === 'CONFIRM' && b.offsetParent !== null);
            if (!confirm) return false;

            const panel = findPanel(confirm);
            const header = findHeader(panel);
            const headerRect = header ? header.getBoundingClientRect() : null;

            const buttons = Array.from(panel.querySelectorAll('button'))
                .filter(b => b.offsetParent !== null);
            const candidates = buttons.filter(b => {{
                const text = (b.innerText || '').trim();
                if (text !== day) return false;
                if (b.disabled || b.getAttribute('aria-disabled') === 'true') return false;
                const rect = b.getBoundingClientRect();
                if (rect.width === 0 || rect.height === 0) return false;
                if (headerRect && rect.top <= headerRect.bottom) return false;
                return true;
            }});

            if (!candidates.length) return false;
            candidates.sort((a, b) => a.getBoundingClientRect().top - b.getBoundingClientRect().top);
            candidates[0].click();
            return true;
        }}
        """,
        day_str,
    )

    if not clicked:
        raise RuntimeError(f"Day {day_str} not found in calendar grid.")


# -----------------------------------------------------------------------------
# CONFIRM / DONE
# -----------------------------------------------------------------------------

def _click_confirm(page: Page) -> None:
    """Click the blue Confirm button in the calendar popover."""
    logger.debug("Clicking Confirm button...")
    _wait_for_visible_button(page, "Confirm", timeout=5000)
    confirm = _get_visible_button_by_label(page, "Confirm")
    if not confirm:
        raise RuntimeError("Visible Confirm button not found.")
    confirm.click()
    _wait_for_no_visible_button(page, "Confirm", timeout=5000)
    page.wait_for_timeout(1500)


def _click_done(page: Page) -> None:
    """Click the Done button in the time picker popover."""
    logger.debug("Clicking Done button...")
    _wait_for_visible_button(page, "Done", timeout=5000)
    done = _get_visible_button_by_label(page, "Done")
    if not done:
        raise RuntimeError("Visible Done button not found.")
    done.click()
    _wait_for_no_visible_button(page, "Done", timeout=5000)


# -----------------------------------------------------------------------------
# TIME SELECTION
# -----------------------------------------------------------------------------

def _move_to_target_time_via_toolbar(page: Page, target_time: datetime.time) -> None:
    """
    Optimized greedy algorithm to reach target time using toolbar stepping.
    """
    target_str = target_time.strftime("%H:%M")
    target_total = target_time.hour * 60 + target_time.minute

    # Max 300 iterations to avoid infinite loops, though it should be < 20 steps usually
    for step in range(300):
        state = _read_toolbar_state(page)
        cur_text = state.get("timeText", "")
        if not cur_text:
            raise RuntimeError("Could not read toolbar time")

        if cur_text == target_str:
            return

        cur_hh, cur_mm = map(int, cur_text.split(":"))
        cur_total = cur_hh * 60 + cur_mm
        diff = target_total - cur_total
        
        if diff == 0: break

        btn_name = ""
        if diff >= 60:   btn_name = "+1h"
        elif diff >= 30: btn_name = "+30m"
        elif diff >= 15: btn_name = "+15m"
        elif diff >= 5:  btn_name = "+5m"
        elif diff >= 1:  btn_name = "+1m"
        elif diff <= -1: btn_name = "-1m"
        else: break

        # Fast button lookup
        btn = page.locator("button:visible").filter(has_text=re.compile(rf"^{re.escape(btn_name)}$", re.I)).first
        if not btn.is_visible():
            # Fallback to +1m if large steps missing
            btn = page.locator("button:visible").filter(has_text=re.compile(rf"^[+-]1m$", re.I)).first

        if not btn.is_visible():
            raise RuntimeError(f"Step button {btn_name} not found")

        btn.click(force=True)
        
        # Poll for update instead of static wait
        for _ in range(10):
             page.wait_for_timeout(50)
             new_state = _read_toolbar_state(page)
             if new_state.get("timeText") != cur_text:
                 break


# -----------------------------------------------------------------------------
# STATE VALIDATION
# -----------------------------------------------------------------------------

def _validate_state(page: Page, target_date: datetime.date, target_time: datetime.time) -> bool:
    """Verify simulator toolbar reflects the intended date and time."""
    _wait_for_toolbar_ready(page)

    state = _read_toolbar_state(page)
    if not state:
        logger.warning("Toolbar state not readable.")
        return False

    date_text = state.get("dateText")
    time_text = state.get("timeText")
    if not date_text or not time_text:
        logger.warning("Toolbar missing date/time. Texts: %s", state.get("texts"))
        return False

    parsed_date = _parse_toolbar_date(date_text)
    if not parsed_date:
        logger.warning("Failed to parse toolbar date: %s", date_text)
        return False

    cur_hh, cur_mm = map(int, time_text.split(":"))
    cur_total = cur_hh * 60 + cur_mm
    tgt_total = target_time.hour * 60 + target_time.minute

    if parsed_date != target_date or abs(cur_total - tgt_total) > 1:
        logger.warning(
            "Validation mismatch. Expected %s %s, got %s %s. Toolbar: %s",
            target_date,
            target_time.strftime("%H:%M"),
            parsed_date,
            time_text,
            state.get("texts"),
        )
        return False

    logger.info("State validated: %s %s", parsed_date, time_text)
    return True


def _read_toolbar_state(page: Page):
    """Read toolbar date/time texts from visible top-row buttons."""
    script = f"""
        () => {{
            const monthRegex = new RegExp("\\\\b({MONTH_REGEX_JS})\\\\b", "i");
            const buttons = Array.from(document.querySelectorAll('button'))
                .filter(b => b.offsetParent !== null)
                .map(b => ({{ text: (b.textContent || '').trim(), top: b.getBoundingClientRect().top }}))
                .filter(b => b.text && b.top < 180);
            const texts = buttons.map(b => b.text);
            const timeText = texts.find(t => /^\\d{{2}}:\\d{{2}}$/.test(t)) || null;
            const dateText = texts.find(t => monthRegex.test(t) && !t.includes(':')) || null;
            return {{ dateText, timeText, texts }};
        }}
    """
    return page.evaluate(script)


def _parse_toolbar_date(date_text: str):
    """
    Parse toolbar date text like:

    Tue07 Jan 20
    Tue 07 Jan 20
    Friday07 January 20

    into datetime.date
    """

    if not date_text:
        return None

    text = date_text.upper().strip()

    # -------------------------------------------------
    # INSERT SPACE BETWEEN WEEKDAY + DATE
    # Example:
    # Tue07 Jan 20 -> Tue 07 Jan 20
    # -------------------------------------------------

    text = re.sub(
        r"^([A-Z]{3,9})(\d{1,2})",
        r"\1 \2",
        text
    )

    # Normalize spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove weekday
    text = re.sub(
        r"^[A-Z]{3,9}\s+",
        "",
        text
    )

    # -------------------------------------------------
    # Extract:
    # 07 JAN 20
    # -------------------------------------------------

    match = re.search(
        r"\b(\d{1,2})\s+([A-Z]{3,9})\s+(\d{2,4})\b",
        text
    )

    if not match:
        return None

    day = int(match.group(1))
    month_token = match.group(2).upper()
    year_val = int(match.group(3))

    month = MONTH_MAP.get(month_token)

    if not month:
        return None

    if year_val < 100:
        year_full = 2000 + year_val
    else:
        year_full = year_val

    try:
        return datetime.date(
            year_full,
            month,
            day
        )

    except ValueError:
        return None


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------

def _dismiss_any_popover(page: Page) -> None:
    """Press Escape to close any open popover before opening a new one."""
    try:
        page.keyboard.press("Escape")
    except Exception:
        return

    for name in ("Confirm", "Done"):
        _wait_for_no_visible_button(page, name, timeout=1000)


def _wait_for_toolbar_ready(page: Page) -> None:
    """Wait until the toolbar shows a time button."""
    try:
        page.wait_for_function(
            """
            () => {
                return Array.from(document.querySelectorAll('button'))
                    .some(b => b.offsetParent !== null
                        && /^\\d{2}:\\d{2}$/.test((b.textContent || '').trim())
                        && b.getBoundingClientRect().top < 180);
            }
            """,
            timeout=10000,
        )
    except PWTimeout:
        logger.debug("Toolbar time button not detected yet.")


def _wait_for_visible_button(page: Page, label: str, timeout: int = 3000) -> None:
    """Wait until a visible button with the exact label exists."""
    page.wait_for_function(
        """
        (label) => {
            const target = label.trim().toLowerCase();
            return Array.from(document.querySelectorAll('button'))
                .some(b => b.offsetParent !== null
                    && (b.textContent || '').trim().toLowerCase() === target);
        }
        """,
        arg=label,
        timeout=timeout,
    )


def _wait_for_no_visible_button(page: Page, label: str, timeout: int = 3000) -> None:
    """Wait until no visible button with the exact label exists."""
    try:
        page.wait_for_function(
            """
            (label) => {
                const target = label.trim().toLowerCase();
                return !Array.from(document.querySelectorAll('button'))
                    .some(b => b.offsetParent !== null
                        && (b.innerText || '').trim().toLowerCase() === target);
            }
            """,
            arg=label,
            timeout=timeout,
        )
    except PWTimeout:
        pass


def _get_visible_button_by_label(page: Page, label: str):
    """Return the first visible button locator matching the exact label."""
    locator = page.locator("button")
    count = locator.count()
    target = label.strip().lower()
    for idx in range(count):
        candidate = locator.nth(idx)
        try:
            if not candidate.is_visible():
                continue
            text = candidate.text_content().strip().lower()
            if text == target:
                return candidate
        except Exception:
            continue
    return None


def _screenshot(page: Page, name: str) -> None:
    """Save a debug screenshot."""
    try:
        shots_dir = Path(__file__).parent / "screenshots"
        shots_dir.mkdir(exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = shots_dir / f"{name}_{ts}.png"
        page.screenshot(path=str(path))
        logger.info("Screenshot saved: %s", path)
    except Exception:
        pass
