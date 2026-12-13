"""
delta_scraper.py
----------------
Precision strike-lock engine for AlgoTest option chain.

This module does not build the full option chain. It reads only visible
numeric cells, groups them by visual row, validates that strike/delta/LTP belong
to the same row, and stops as soon as the first <0.35 and first <0.15 deltas are
locked.
"""

import logging
import time as _time
from dataclasses import dataclass
from typing import Optional

from playwright.sync_api import Page, TimeoutError as PWTimeout

logger = logging.getLogger(__name__)

LONG_WAIT = 10_000
SHORT_WAIT = 1_500
CHAIN_READY_PAUSE = 300
SCAN_SCROLL_PIXELS = 225
SCROLL_WAIT_MS = 60
MAX_ANCHOR_STEPS = 8
MAX_SCAN_STEPS = 12


@dataclass
class OptionRow:
    strike: float
    delta: float
    ltp: Optional[float]
    option_type: str
    confidence: float = 0.0
    row_y: Optional[float] = None

    def __repr__(self) -> str:
        delta_str = f"{self.delta:.4f}" if self.delta is not None else "None"
        return (
            f"OptionRow(strike={self.strike}, delta={delta_str}, "
            f"ltp={self.ltp}, type={self.option_type}, "
            f"confidence={self.confidence:.1f})"
        )


def scrape_option_chain(
    page: Page,
    option_type: str,
    sell_target: float = 0.35,
    buy_target: float = 0.15,
    max_retries: int = 3,
) -> list[OptionRow]:
    """
    Extract only the two target rows for option_type.

    Returns rows in lock order:
      [row nearest to sell_target, row nearest to buy_target]
    (nearest by |abs(delta) - target|, either side of the target)

    If row consistency is uncertain, the row is skipped. Wrong data is worse
    than missing data.
    """
    max_retries = max(1, max_retries)

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Scraping option chain for {option_type} (attempt {attempt})")
            _wait_for_option_chain(page)

            rows = _extract_targets(page, option_type, sell_target, buy_target)
            if rows:
                return rows

            logger.warning(f"No valid targets found on attempt {attempt}. Retrying...")
            page.wait_for_timeout(SHORT_WAIT)

        except Exception as exc:
            logger.warning(f"Scrape attempt {attempt} error: {exc}")
            _screenshot(page, f"scrape_fail_attempt{attempt}")
            page.wait_for_timeout(SHORT_WAIT)

    logger.critical("ALL scraper extraction attempts failed! Returning empty rows.")
    return []


def ensure_option_chain_open(page: Page) -> None:
    try:
        if page.locator("text=Strike").count() > 0:
            logger.info("Option chain already visible.")
            return
    except Exception:
        pass

    import re

    try:
        btn = page.locator("button").filter(has_text=re.compile(r"Option Chain")).first
        btn.wait_for(timeout=5000)
        btn.scroll_into_view_if_needed()
        btn.click(force=True)
        page.wait_for_timeout(3000)
        logger.info("Option Chain forced open.")
    except Exception as exc:
        logger.error(f"Failed to open option chain: {exc}")


def _wait_for_option_chain(page: Page) -> None:
    """Wait until the option chain surface is visible."""
    ensure_option_chain_open(page)

    table_selectors = [
        "text=Strike",
        "text=LTP",
        "text=Delta",
        "table",
    ]
    for sel in table_selectors:
        try:
            page.wait_for_selector(sel, timeout=LONG_WAIT)
            page.wait_for_timeout(CHAIN_READY_PAUSE)
            logger.debug(f"Option chain detected via: {sel}")
            return
        except PWTimeout:
            continue

    raise RuntimeError("Option chain table did not load within timeout.")


def _nearer(prev: Optional[OptionRow], cur: OptionRow, target: float) -> OptionRow:
    """Nearest-to-target pick between the last row at/above target and the
    first row below it (delta descends monotonically along the scan)."""
    if prev is None:
        return cur
    return min(prev, cur, key=lambda r: abs(abs(r.delta) - target))


def _extract_targets(page: Page, option_type: str,
                     sell_target: float, buy_target: float) -> list[OptionRow]:
    """
    Sequentially scan visible rows (high |delta| -> low |delta|) and lock, for
    each target, the boundary pair (last row >= target, first row < target) and
    keep whichever is NEARER to the target.

    CE scan direction is top-to-bottom. PE scan direction is bottom-to-top,
    matching strike-side progression from higher absolute delta toward lower
    absolute delta without sorting by delta.
    """
    target_sell: Optional[OptionRow] = None
    target_buy: Optional[OptionRow] = None
    sell_prev: Optional[OptionRow] = None   # last row with |delta| >= sell_target
    buy_prev: Optional[OptionRow] = None    # last row with |delta| >= buy_target
    seen_high_side_for_sell = False

    _anchor_to_high_delta_side(page, option_type, sell_target)

    scan_scroll = SCAN_SCROLL_PIXELS if option_type == "CE" else -SCAN_SCROLL_PIXELS

    for step in range(1, MAX_SCAN_STEPS + 1):
        logger.info(f"[TARGET_SCAN] step={step}/{MAX_SCAN_STEPS}")
        visible_rows = _order_visible_rows(_extract_via_js(page, option_type), option_type)

        for row in visible_rows:
            _log_scanned_row(row)

            abs_delta = abs(row.delta)

            if target_sell is None:
                if abs_delta >= sell_target:
                    sell_prev = row
                    seen_high_side_for_sell = True
                    continue

                if not seen_high_side_for_sell and abs_delta < sell_target - 0.15:
                    logger.info(
                        "[SKIP_UNSAFE_SELL] strike=%s delta=%.2f "
                        "already far below target before any high-side row",
                        _fmt_strike(row.strike),
                        row.delta,
                    )
                    continue

                target_sell = _nearer(sell_prev, row, sell_target)
                _log_lock("SELL", row)
                if target_sell is sell_prev and sell_prev is not None:
                    logger.info("[LOCK_SELL] nearer row is ABOVE target: strike=%s delta=%.2f",
                                _fmt_strike(sell_prev.strike), sell_prev.delta)
                continue

            if target_buy is None:
                if abs_delta >= buy_target:
                    buy_prev = row
                    continue

                cand = _nearer(buy_prev, row, buy_target)
                if int(round(cand.strike)) == int(round(target_sell.strike)):
                    logger.info(
                        "[SKIP_SAME_STRIKE_BUY] strike=%s already locked for SELL leg",
                        _fmt_strike(row.strike),
                    )
                    continue

                target_buy = cand
                _log_lock("BUY", target_buy)
                logger.info("[TARGETS_FOUND]\nStopping parser immediately.")
                return [target_sell, target_buy]

        if target_sell is not None and target_buy is not None:
            logger.info("[TARGETS_FOUND]\nStopping parser immediately.")
            return [target_sell, target_buy]

        if not _scroll_chain(page, scan_scroll):
            logger.info("[SCAN_STOP] No further scroll movement detected.")
            break

    if target_sell is not None or target_buy is not None:
        logger.info(f"[PARTIAL_TARGETS_LOCKED] sell={target_sell} buy={target_buy}")
        return [target_sell, target_buy]

    return []


def _anchor_to_high_delta_side(page: Page, option_type: str, sell_target: float = 0.35) -> bool:
    """
    Move toward the high-absolute-delta side before scanning.

    This prevents locking a far-OTM row just because the virtualized grid opened
    in the middle of the chain.
    """
    anchor_scroll = -SCAN_SCROLL_PIXELS if option_type == "CE" else SCAN_SCROLL_PIXELS

    for step in range(1, MAX_ANCHOR_STEPS + 1):
        rows = _order_visible_rows(
            _extract_via_js(page, option_type, log_debug=False),
            option_type,
        )

        if rows and abs(rows[0].delta) >= sell_target:
            logger.info(
                "[ANCHOR_READY] step=%s first_delta=%.2f strike=%s",
                step,
                rows[0].delta,
                _fmt_strike(rows[0].strike),
            )
            return True

        if rows:
            logger.info(
                "[ANCHOR_SHIFT] step=%s first_delta=%.2f strike=%s",
                step,
                rows[0].delta,
                _fmt_strike(rows[0].strike),
            )
        else:
            logger.info("[ANCHOR_SHIFT] step=%s no valid visible rows", step)

        if not _scroll_chain(page, anchor_scroll):
            break

    rows = _order_visible_rows(
        _extract_via_js(page, option_type, log_debug=False),
        option_type,
    )
    if rows:
        logger.warning(
            "[ANCHOR_UNCERTAIN] first_delta=%.2f strike=%s; unsafe early rows "
            "will be skipped until a high-side delta is seen",
            rows[0].delta,
            _fmt_strike(rows[0].strike),
        )
    else:
        logger.warning("[ANCHOR_UNCERTAIN] no valid visible rows found")
    return False


def _order_visible_rows(rows: list[OptionRow], option_type: str) -> list[OptionRow]:
    ordered = sorted(
        rows,
        key=lambda r: (
            r.row_y if r.row_y is not None else 0,
            r.strike,
        ),
    )
    if option_type == "PE":
        ordered.reverse()
    return ordered


def _extract_via_js(
    page: Page,
    option_type: str,
    log_debug: bool = True,
) -> list[OptionRow]:
    payload = page.evaluate(
        """
    (optionType) => {
        const CONFIDENCE_THRESHOLD = 10;

        function clean(t) {
            if (!t) return '';
            return String(t).replace(/,/g, '').trim();
        }

        function oneNumber(t) {
            const m = clean(t).match(/-?\\d+(?:\\.\\d+)?/g);
            if (!m || m.length !== 1) return null;
            const v = parseFloat(m[0]);
            return Number.isFinite(v) ? v : null;
        }

        function isIntegerish(v) {
            return Math.abs(v - Math.round(v)) < 1e-6;
        }

        function isStrikeValue(v) {
            return (
                v >= 5000 &&
                v <= 100000 &&
                isIntegerish(v) &&
                Math.round(v / 50) * 50 === Math.round(v)
            );
        }

        function isDeltaValue(v, optionType) {
            const a = Math.abs(v);
            if (a < 0.01 || a > 0.99) return false;
            if (optionType === 'CE') return v > 0;
            return v < 0;
        }

        function isAnyDeltaValue(v) {
            const a = Math.abs(v);
            return a >= 0.01 && a <= 0.99;
        }

        function isLtpValue(v, strike) {
            return (
                v >= 1 &&
                v <= 50000 &&
                !isAnyDeltaValue(v) &&
                Math.abs(v - strike) > 1e-6
            );
        }

        function visible(el) {
            const r = el.getBoundingClientRect();
            const s = getComputedStyle(el);
            return (
                r.width > 3 &&
                r.height > 3 &&
                r.bottom > 0 &&
                r.right > 0 &&
                r.top < window.innerHeight &&
                r.left < window.innerWidth &&
                s.visibility !== 'hidden' &&
                s.display !== 'none' &&
                Number.parseFloat(s.opacity || '1') > 0
            );
        }

        function findChainContainer() {
            const explicit = document.querySelector("div[scrollable='true']");
            if (explicit && visible(explicit)) return explicit;

            const all = Array.from(document.querySelectorAll('*'));
            const candidates = [];

            for (const el of all) {
                if (!visible(el)) continue;
                if (el.scrollHeight <= el.clientHeight + 20) continue;

                const r = el.getBoundingClientRect();
                if (r.width < 500 || r.height < 180) continue;

                const text = (el.innerText || el.textContent || '').slice(0, 3000);
                const hasChainText = /Strike|Delta|LTP/i.test(text);
                const score = (hasChainText ? 1000000 : 0) + (r.width * r.height);
                candidates.push({ el, score });
            }

            candidates.sort((a, b) => b.score - a.score);
            return candidates.length ? candidates[0].el : document.body;
        }

        const container = findChainContainer();
        const rect = container.getBoundingClientRect();
        const usingBody = container === document.body || container === document.documentElement;
        const minX = Math.max(0, usingBody ? 0 : rect.left);
        const maxX = Math.min(window.innerWidth, usingBody ? window.innerWidth : rect.right);
        const minY = Math.max(0, usingBody ? 120 : rect.top + 25);
        const maxY = Math.min(window.innerHeight, usingBody ? window.innerHeight : rect.bottom);
        const chainCenterX = (minX + maxX) / 2;

        const nodes = usingBody
            ? Array.from(document.querySelectorAll('*'))
            : Array.from(container.querySelectorAll('*'));

        const raw = [];

        for (const el of nodes) {
            if (!visible(el)) continue;
            if (el.children && el.children.length > 0) continue;

            const txt = clean(el.innerText || el.textContent);
            if (!txt || txt.length > 24 || !/[0-9]/.test(txt)) continue;

            const value = oneNumber(txt);
            if (value === null) continue;

            const r = el.getBoundingClientRect();
            const x = Math.round((r.left + r.right) / 2);
            const y = Math.round((r.top + r.bottom) / 2);

            if (x < minX || x > maxX || y < minY || y > maxY) continue;

            raw.push({
                text: txt,
                value,
                x,
                y,
                w: Math.round(r.width),
                h: Math.round(r.height)
            });
        }

        raw.sort((a, b) => a.y - b.y || a.x - b.x);

        const grouped = [];
        for (const item of raw) {
            let row = grouped.find(g => Math.abs(g.y - item.y) <= 5);
            if (!row) {
                row = { y: item.y, items: [] };
                grouped.push(row);
            }
            row.items.push(item);
            row.y = Math.round(
                row.items.reduce((sum, i) => sum + i.y, 0) / row.items.length
            );
        }

        for (const row of grouped) {
            row.items.sort((a, b) => a.x - b.x);
        }

        function scorePair(strikeItem, deltaItem, ltpItem, optionType) {
            const strike = Math.round(strikeItem.value);
            const ys = [strikeItem.y, deltaItem.y, ltpItem.y];
            const ySpread = Math.max(...ys) - Math.min(...ys);
            const correctOrder = optionType === 'CE'
                ? deltaItem.x < ltpItem.x && ltpItem.x < strikeItem.x
                : strikeItem.x < ltpItem.x && ltpItem.x < deltaItem.x;

            let confidence = 0;
            if (isStrikeValue(strike)) confidence += 3;
            if (isDeltaValue(deltaItem.value, optionType)) confidence += 3;
            if (isLtpValue(ltpItem.value, strike)) confidence += 2;
            if (correctOrder) confidence += 2;
            if (ySpread <= 4) confidence += 2;
            else if (ySpread <= 7) confidence += 1;

            return {
                confidence,
                ySpread,
                correctOrder,
                deltaLtpGap: Math.abs(deltaItem.x - ltpItem.x)
            };
        }

        const parsed = [];

        for (const row of grouped) {
            const items = row.items.filter(i => Number.isFinite(i.value));
            if (items.length < 3) continue;

            const strikeCandidates = items.filter(i => isStrikeValue(i.value));
            if (!strikeCandidates.length) continue;

            const strikeItem = strikeCandidates.reduce((best, item) => {
                return Math.abs(item.x - chainCenterX) < Math.abs(best.x - chainCenterX)
                    ? item
                    : best;
            });

            const strike = Math.round(strikeItem.value);
            const sideItems = optionType === 'CE'
                ? items.filter(i => i.x < strikeItem.x)
                : items.filter(i => i.x > strikeItem.x);

            const deltaCandidates = sideItems.filter(i => isDeltaValue(i.value, optionType));
            const ltpCandidates = sideItems.filter(i => isLtpValue(i.value, strike));
            if (!deltaCandidates.length || !ltpCandidates.length) continue;

            const pairCandidates = [];
            for (const deltaItem of deltaCandidates) {
                for (const ltpItem of ltpCandidates) {
                    if (deltaItem === ltpItem) continue;
                    const score = scorePair(strikeItem, deltaItem, ltpItem, optionType);
                    if (!score.correctOrder) continue;
                    pairCandidates.push({ deltaItem, ltpItem, score });
                }
            }

            if (!pairCandidates.length) continue;

            pairCandidates.sort((a, b) => {
                if (b.score.confidence !== a.score.confidence) {
                    return b.score.confidence - a.score.confidence;
                }
                return a.score.deltaLtpGap - b.score.deltaLtpGap;
            });

            const best = pairCandidates[0];
            if (best.score.confidence < CONFIDENCE_THRESHOLD) continue;

            parsed.push({
                strike,
                delta: best.deltaItem.value,
                ltp: best.ltpItem.value,
                confidence: best.score.confidence,
                y: row.y,
                ySpread: best.score.ySpread
            });
        }

        parsed.sort((a, b) => a.y - b.y || a.strike - b.strike);

        return {
            rows: parsed,
            debug: [
                `VISIBLE_NUMBERS=${raw.length}`,
                `GROUPED_ROWS=${grouped.length}`,
                `VALID_VISIBLE_ROWS=${parsed.length}`
            ]
        };
    }
    """,
        option_type,
    )

    if log_debug:
        for line in payload.get("debug", []):
            logger.info(f"[GRID DEBUG] {line}")

    rows: list[OptionRow] = []
    for row in payload.get("rows", []):
        try:
            rows.append(
                OptionRow(
                    strike=float(row["strike"]),
                    delta=float(row["delta"]),
                    ltp=float(row["ltp"]),
                    option_type=option_type,
                    confidence=float(row.get("confidence", 0.0)),
                    row_y=float(row.get("y")) if row.get("y") is not None else None,
                )
            )
        except Exception:
            continue

    return rows


def _scroll_chain(page: Page, pixels: int) -> bool:
    try:
        result = page.evaluate(
            """
        (pixels) => {
            function visible(el) {
                const r = el.getBoundingClientRect();
                const s = getComputedStyle(el);
                return (
                    r.width > 3 &&
                    r.height > 3 &&
                    r.bottom > 0 &&
                    r.right > 0 &&
                    r.top < window.innerHeight &&
                    r.left < window.innerWidth &&
                    s.visibility !== 'hidden' &&
                    s.display !== 'none'
                );
            }

            function findScrollTarget() {
                const explicit = document.querySelector("div[scrollable='true']");
                if (explicit && visible(explicit)) return explicit;

                const candidates = [];
                for (const el of Array.from(document.querySelectorAll('*'))) {
                    if (!visible(el)) continue;
                    if (el.scrollHeight <= el.clientHeight + 20) continue;
                    const r = el.getBoundingClientRect();
                    if (r.width < 500 || r.height < 180) continue;
                    const text = (el.innerText || el.textContent || '').slice(0, 3000);
                    const hasChainText = /Strike|Delta|LTP/i.test(text);
                    const score = (hasChainText ? 1000000 : 0) + (r.width * r.height);
                    candidates.push({ el, score });
                }
                candidates.sort((a, b) => b.score - a.score);
                return candidates.length ? candidates[0].el : document.scrollingElement;
            }

            const target = findScrollTarget();
            if (!target) return { moved: false };

            const before = target === document.scrollingElement
                ? window.scrollY
                : target.scrollTop;

            if (target === document.scrollingElement) {
                window.scrollBy(0, pixels);
            } else {
                target.scrollTop = target.scrollTop + pixels;
            }

            const after = target === document.scrollingElement
                ? window.scrollY
                : target.scrollTop;

            return { moved: Math.abs(after - before) > 2 };
        }
        """,
            pixels,
        )
        page.wait_for_timeout(SCROLL_WAIT_MS)
        if result and result.get("moved"):
            return True
    except Exception as exc:
        logger.debug(f"JS scroll error: {exc}")

    try:
        box = page.evaluate(
            """
        () => {
            const explicit = document.querySelector("div[scrollable='true']");
            const el = explicit || document.body;
            const r = el.getBoundingClientRect();
            return {
                x: Math.max(10, Math.min(window.innerWidth - 10, (r.left + r.right) / 2)),
                y: Math.max(10, Math.min(window.innerHeight - 10, (r.top + r.bottom) / 2))
            };
        }
        """
        )
        page.mouse.move(box["x"], box["y"])
        page.mouse.wheel(0, pixels)
        page.wait_for_timeout(SCROLL_WAIT_MS)
        return True
    except Exception as exc:
        logger.debug(f"Mouse wheel scroll error: {exc}")
        return False


def _log_scanned_row(row: OptionRow) -> None:
    side = "call" if row.option_type == "CE" else "put"
    logger.info(
        "ROW:\nstrike=%s\n%s_ltp=%.2f\n%s_delta=%.2f\nconfidence=%.1f",
        _fmt_strike(row.strike),
        side,
        row.ltp if row.ltp is not None else 0.0,
        side,
        row.delta,
        row.confidence,
    )
    logger.info(
        "[SCAN] delta=%.2f strike=%s",
        row.delta,
        _fmt_strike(row.strike),
    )


def _log_lock(target: str, row: OptionRow) -> None:
    logger.info(
        "[LOCK_%s]\nstrike=%s\ndelta=%.2f\npremium=%.2f",
        target,
        _fmt_strike(row.strike),
        row.delta,
        row.ltp if row.ltp is not None else 0.0,
    )


def _fmt_strike(strike: float) -> str:
    if float(strike).is_integer():
        return str(int(strike))
    return f"{strike}"


def _screenshot(page: Page, name: str) -> None:
    try:
        from pathlib import Path

        shots_dir = Path(__file__).parent / "screenshots"
        shots_dir.mkdir(exist_ok=True)
        ts = _time.strftime("%Y%m%d_%H%M%S")
        path = shots_dir / f"{name}_{ts}.png"
        page.screenshot(path=str(path))
        logger.info(f"Screenshot saved: {path}")
    except Exception:
        pass
