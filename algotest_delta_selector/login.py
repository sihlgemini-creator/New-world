"""
login.py
--------
Handles AlgoTest login using Playwright.
Login happens ONCE and the browser context is reused for all rows.
"""

import logging
import time as _time
from playwright.sync_api import Page, TimeoutError as PWTimeout

logger = logging.getLogger(__name__)

ALGOTEST_URL   = "https://algotest.in/simulator"
NAV_TIMEOUT    = 30_000


def login_algotest(page: Page, phone: str, password: str) -> bool:
    """
    Perform full login to AlgoTest using phone number.
    Returns True on success, False on failure.
    """
    try:
        # 1. If we are already on an AlgoTest page, check if we are logged in first
        if "algotest.in" in page.url:
            if _is_logged_in(page):
                logger.info("Already logged in on current page – skipping login page navigation entirely.")
                if "/simulator" not in page.url:
                    page.goto(ALGOTEST_URL, wait_until="networkidle", timeout=NAV_TIMEOUT)
                return True

        logger.info("Navigating to login page...")
        login_url = "https://algotest.in/login?redirect_to=%2Fsimulator"
        page.goto(login_url, wait_until='networkidle', timeout=NAV_TIMEOUT)
        page.wait_for_timeout(2000)

        # 2. Check if already logged in / interstitial screen
        if _is_logged_in(page):
            logger.info("Already logged in – skipping login flow.")
            if "/simulator" not in page.url:
                page.goto(ALGOTEST_URL, wait_until="networkidle", timeout=NAV_TIMEOUT)
            return True

        # 3. Enter credentials
        logger.info("Not logged in. Entering credentials...")
        
        # Phone Number selector
        phone_selector = 'input[placeholder*="Phone"], input[type="tel"], input[name="phone"], #phone'
        try:
            phone_input = page.locator(phone_selector).first
            phone_input.wait_for(state="visible", timeout=15000)
            phone_input.fill(phone)
            logger.info("Entered phone number.")
        except Exception as exc:
            logger.error(f"Could not find phone number input field: {exc}")
            _screenshot(page, "phone_input_missing")
            return False

        # Password selector
        password_selector = 'input[placeholder*="Password"], input[type="password"]'
        try:
            password_input = page.locator(password_selector).first
            password_input.wait_for(state="visible", timeout=10000)
            password_input.fill(password)
            logger.info("Entered password.")
        except Exception as exc:
            logger.error(f"Could not find password input field: {exc}")
            _screenshot(page, "password_input_missing")
            return False
        
        # Click Login
        try:
            login_btn = page.locator('button:has-text("Login"), button[type="submit"]').first
            login_btn.wait_for(state="visible", timeout=5000)
            login_btn.click()
            logger.info("Clicked Login button.")
        except Exception as exc:
            logger.error(f"Could not click Login button: {exc}")
            return False
        
        # Wait for simulator to load
        logger.info("Credentials submitted. Waiting for simulator...")
        page.wait_for_timeout(8000)

        if _is_logged_in(page):
            logger.info("Login successful.")
            if "/simulator" not in page.url:
                page.goto(ALGOTEST_URL, wait_until="networkidle", timeout=NAV_TIMEOUT)
            return True
        else:
            logger.error("Login failed. Check credentials or if OTP is required.")
            _screenshot(page, "login_failed")
            return False

    except Exception as exc:
        logger.error(f"Login exception: {exc}", exc_info=True)
        _screenshot(page, "login_exception")
        return False


def _is_logged_in(page: Page) -> bool:
    """
    Check if user is already logged in.
    """
    try:
        # Check for the "You are already logged in" interstitial
        if page.get_by_text("You are already logged in", exact=False).is_visible():
            logger.info("Detected 'Already logged in' interstitial. Navigating to simulator...")
            page.goto(ALGOTEST_URL, wait_until="networkidle", timeout=NAV_TIMEOUT)
            return True

        # Check simulator-specific indicators
        if page.locator("text=Option Chain").count() > 0 or \
           page.locator("text=NIFTY").count() > 0 or \
           page.locator("text=Credits").count() > 0:
            return True
            
        # Check profile / logout button
        if page.locator('button:has-text("Logout"), a:has-text("Logout"), [class*="profile"], [class*="avatar"]').count() > 0:
            return True

        # Check if login fields are absent and we aren't on the login page
        if not page.locator('input[placeholder="Phone Number"]').is_visible():
            if "login" not in page.url.lower():
                return True
    except:
        pass
    return False


def _screenshot(page: Page, name: str) -> None:
    """Save a screenshot for debugging."""
    try:
        from pathlib import Path
        shots_dir = Path(__file__).parent / 'screenshots'
        shots_dir.mkdir(exist_ok=True)
        ts = _time.strftime('%Y%m%d_%H%M%S')
        path = shots_dir / f"{name}_{ts}.png"
        page.screenshot(path=str(path))
        logger.info(f"Screenshot saved: {path}")
    except Exception:
        pass
