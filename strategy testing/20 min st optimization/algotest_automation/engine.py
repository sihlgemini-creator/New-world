"""Playwright browser engine for the AlgoTest Simulator automation.

Session model: a persistent Chromium profile (BROWSER_PROFILE_DIR) keeps you
logged in between runs. First run opens a visible window — log in manually —
and every later run reuses that session. No credentials are stored or handled
by this code.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime

from playwright.sync_api import sync_playwright

from config import (BROWSER_PROFILE_DIR, CHAIN_LOAD_TIMEOUT_MS, HEADLESS,
                    PAGE_TIMEOUT_MS, SIMULATOR_URL)
from greeks_select import ChainRow
from selectors import Sim

log = logging.getLogger("AlgoTest")

MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


class Simulator:
    def __init__(self, pw, headless: bool | None = None):
        self.ctx = pw.chromium.launch_persistent_context(
            BROWSER_PROFILE_DIR,
            headless=HEADLESS if headless is None else headless,
            viewport={"width": 1600, "height": 1000},
            args=["--disable-blink-features=AutomationControlled"],
        )
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()
        self.page.set_default_timeout(PAGE_TIMEOUT_MS)

    # ------------------------------------------------------------------
    def open(self):
        self.page.goto(SIMULATOR_URL, wait_until="networkidle")
        self.page.wait_for_timeout(3000)
        self.dismiss_paywall()

    def dismiss_paywall(self):
        """Close the 'Access the full power of Simulator' modal if present."""
        try:
            if self.page.locator(f"text={Sim.PAYWALL_TEXT}").first.is_visible(timeout=1500):
                self.page.keyboard.press("Escape")
                self.page.wait_for_timeout(500)
        except Exception:
            pass

    def is_logged_in(self) -> bool:
        """Heuristic: the top-nav 'Login' button disappears when authenticated."""
        try:
            return not self.page.locator("button:has-text('Login')").first.is_visible(timeout=3000)
        except Exception:
            return True

    def wait_for_manual_login(self, timeout_s: int = 600):
        log.info("=" * 60)
        log.info("MANUAL LOGIN REQUIRED: log into your AlgoTest account in the")
        log.info("browser window that just opened. The session is saved to disk;")
        log.info("you only need to do this once. Waiting up to %ds ...", timeout_s)
        log.info("=" * 60)
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.is_logged_in():
                log.info("Login detected - session saved. Continuing.")
                return True
            time.sleep(3)
        raise TimeoutError("Login was not completed within the time limit.")

    # ------------------------------------------------------------------
    def current_datetime_label(self) -> str:
        btn = self._visible(Sim.DATE_BUTTON)
        return btn.inner_text().strip() if btn else ""

    def _visible(self, selector: str):
        loc = self.page.locator(selector)
        for i in range(loc.count()):
            if loc.nth(i).is_visible():
                return loc.nth(i)
        return None

    def navigate_to_datetime(self, target: datetime):
        """Open the date picker and go to `target`.

        TODO_POST_LOGIN: the exact picker controls are verified during the first
        authenticated inspection run and refined in selectors.Sim if needed.
        """
        btn = self._visible(Sim.DATE_BUTTON)
        if btn is None:
            raise RuntimeError("date button not found")
        btn.click()
        self.page.wait_for_timeout(1200)

        # if the paywall appears here, traversal is locked -> not logged in
        if self.page.locator(f"text={Sim.PAYWALL_TEXT}").first.is_visible():
            raise RuntimeError("PAYWALL: date traversal locked - login required")

        # The picker shows a 'GO TO' panel with a date and time field.
        date_str = target.strftime("%d %b %y")          # e.g. '12 Mar 20'
        time_str = target.strftime("%I:%M %p")          # e.g. '09:16 AM'
        date_str_alt = target.strftime("%d-%m-%Y")

        filled = False
        for sel in ("input[type='date']", "input[placeholder*='date' i]"):
            loc = self.page.locator(sel)
            for i in range(loc.count()):
                if loc.nth(i).is_visible():
                    loc.nth(i).fill(target.strftime("%Y-%m-%d"))
                    filled = True
                    break
            if filled:
                break
        if not filled:
            # fallback: clickable date text in the picker
            for cand in (date_str, date_str_alt):
                loc = self.page.locator(f"text={cand}")
                if loc.count() and loc.first.is_visible():
                    loc.first.click()
                    filled = True
                    break

        for sel in ("input[type='time']", "input[placeholder*='time' i]"):
            loc = self.page.locator(sel)
            for i in range(loc.count()):
                if loc.nth(i).is_visible():
                    loc.nth(i).fill(target.strftime("%H:%M"))
                    break

        go = self.page.locator("button:has-text('GO TO')")
        if go.count() and go.first.is_visible():
            go.first.click()
        else:
            self.page.keyboard.press("Enter")
        self.page.wait_for_timeout(1500)

        # verify we landed on the requested date
        label = self.current_datetime_label()
        if target.strftime("%d %b %y").lower() not in label.lower():
            raise RuntimeError(f"date navigation failed: wanted {date_str}, page shows '{label}'")
        self._wait_chain_loaded()

    def _wait_chain_loaded(self):
        self.page.wait_for_selector(f"text={Sim.CHAIN_HEADER_STRIKE}",
                                    timeout=CHAIN_LOAD_TIMEOUT_MS)
        self.page.wait_for_timeout(800)   # let async delta/LTP values settle

    # ------------------------------------------------------------------
    def list_expiries(self) -> list[str]:
        out = []
        loc = self.page.locator("button", has_text=re.compile(Sim.EXPIRY_TAB_REGEX))
        for i in range(loc.count()):
            t = loc.nth(i).inner_text().strip().replace("\n", " ")
            if re.match(Sim.EXPIRY_TAB_REGEX, t):
                out.append(t)
        return out

    def select_expiry(self, rule: str = "nearest") -> str:
        """Select an expiry tab. 'nearest' = first (nearest) expiry tab."""
        loc = self.page.locator("button", has_text=re.compile(Sim.EXPIRY_TAB_REGEX))
        tabs = []
        for i in range(loc.count()):
            if loc.nth(i).is_visible():
                tabs.append(loc.nth(i))
        if not tabs:
            raise RuntimeError("no expiry tabs found - chain may not have loaded")
        tabs[0].click()                       # nearest expiry
        self.page.wait_for_timeout(1000)
        self._wait_chain_loaded()
        return tabs[0].inner_text().strip().replace("\n", " ")

    def read_spot(self) -> float | None:
        try:
            loc = self.page.locator("text=/^\\d{5}\\.\\d{2}$/").first
            return float(loc.inner_text()) if loc.is_visible() else None
        except Exception:
            return None

    def read_chain(self) -> list[ChainRow]:
        """Parse the option-chain table: Delta | Call LTP | Lots | Strike | IV | Lots | Put LTP | Delta."""
        rows = self.page.evaluate(
            """() => {
                const out = [];
                document.querySelectorAll('table tr').forEach(tr => {
                    const tds = [...tr.querySelectorAll('td')];
                    if (tds.length < 8) return;
                    const txt = tds.map(td => td.innerText.trim());
                    const num = s => { const v = parseFloat(s.replace(/[^0-9.\\-]/g, '')); return isNaN(v) ? null : v; };
                    out.push({call_delta: num(txt[0]), call_ltp: num(txt[1]),
                              strike: num(txt[3]), put_ltp: num(txt[6]), put_delta: num(txt[7])});
                });
                return out;
            }""")
        return [ChainRow(strike=r["strike"], call_delta=r["call_delta"],
                         put_delta=r["put_delta"], call_ltp=r["call_ltp"],
                         put_ltp=r["put_ltp"]) for r in rows if r["strike"] is not None]

    def close(self):
        self.ctx.close()
