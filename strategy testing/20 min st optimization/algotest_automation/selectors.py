"""Central selector map for the AlgoTest Simulator UI.

Every selector here was confirmed against the live site during inspection
(2026-11-11) or is marked TODO_POST_LOGIN for elements that only appear in the
authenticated state (date/time traversal is locked behind login). After your
first login, run `python main.py inspect` to verify/adjust these.
"""


class Sim:
    # --- page ---
    URL_FRAGMENT = "/feature/simulator"

    # --- top navigation bar ---
    # date button: two instances exist (mobile hidden + desktop visible);
    # always pick the VISIBLE one
    DATE_BUTTON = '[data-testid="calendar-view-show-button"]'
    # time dropdown sits immediately right of the date button
    TIME_BUTTON_TEXT_HINT = "09:"        # time shown like "09:16"
    # step buttons (text): -1d SOD -1h -30m -15m -5m -1m +1m +5m +15m +30m +1h EOD +1d
    STEP_BUTTONS = True

    # --- underlying / instrument ---
    UNDERLYING_DROPDOWN_TEXT = "NIFTY (Lot size:"   # e.g. "NIFTY (Lot size: 65)"

    # --- expiry tabs ---
    # expiry buttons look like "17 NOV (6d)"; container has < > scroll arrows
    EXPIRY_TAB_REGEX = r"^\d{2} [A-Z]{3}"           # matches "17 NOV", "01 DEC"...

    # --- option chain table ---
    # header columns: Delta | Call LTP | Lots | Strike | IV | Lots | Put LTP | Delta
    CHAIN_HEADER_STRIKE = "Strike"
    CHAIN_HEADER_CALL_DELTA = "Delta"               # first Delta column = calls
    CHAIN_HEADER_PUT_DELTA = "Delta"                # last Delta column = puts

    # --- tabs ---
    TAB_OPTION_CHAIN = "Option Chain"
    TAB_POSITIONS = "Positions"

    # --- paywall modal ---
    PAYWALL_TEXT = "Access the full power of Simulator"
    PAYWALL_CLOSE = "button:has-text('✕'), [aria-label='Close']"

    # --- TODO_POST_LOGIN: confirm these after first authenticated inspection ---
    # date picker panel (opened by DATE_BUTTON once logged in)
    DATE_INPUT = "input[placeholder*='date' i], input[type='date']"  # TODO verify
    GOTO_BUTTON = "button:has-text('GO TO'), text=GO TO"             # TODO verify
    TIME_INPUT = "input[placeholder*='time' i], input[type='time']"  # TODO verify


# column names accepted in the input Excel (first match wins, case-insensitive)
INPUT_COLUMNS = {
    "signal_time": ["signal_time", "signal time"],
    "signal_direction": ["signal_direction", "signal direction", "direction"],
    "decision": ["decision"],
    "execution_type": ["execution_type", "execution", "execution type"],
    "confirmation_time": ["confirmation_time", "confirmation time"],
    "execution_time": ["execution_time", "execution time"],
    "signal_open": ["signal_open"],
    "signal_high": ["signal_high"],
    "signal_low": ["signal_low"],
    "signal_close": ["signal_close"],
    "st10_color": ["st10_color"],
    "htf_color": ["htf_color"],
    "confirmation_candles": ["confirmation_candles"],
}
