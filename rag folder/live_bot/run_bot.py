"""Entry point: STGY live intraday MONITOR bot (paper mode by default).

MONITOR-ONLY: no orders are ever sent. At every completed 2M candle close the
bot drives the full Section C2/C4/5.3 flow: supertrend confirmation (with
PENDING_ST C1..C4 watch) -> immediate 3-point trigger arming -> spread polling
-> 15M Hawkes gate -> on trigger fire, Kelly sizing + Section 5.3 strike
selection are computed and reported as "would execute", then the bot resets
and keeps watching. Every event is appended to logs/bot_audit.jsonl and pushed
to Telegram when configured.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows console is cp1252
sys.stderr.reconfigure(encoding="utf-8")

from livebot.config import Settings
from livebot.constants import (
    BASE_DELTA,
    HAWKES_ALPHA,
    HAWKES_BETA,
    HAWKES_BLOCK_LEVEL,
    HAWKES_EVENT_RANGE_K,
    HAWKES_MU,
    HEDGE_DELTA,
)
from livebot.indicators import hawkes_events, hawkes_intensity, supertrend_direction
from livebot.ist import completed_closes, is_after_squareoff, is_market_open
from livebot.notify import Notifier
from livebot.providers.paper import PaperProvider
from livebot.strategy import StrategyEngine, spread_from_chain
from livebot.strikes import NoValidSpread, position_qty, section_53_select


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="STGY live intraday monitor bot (MONITOR-ONLY: no orders)")
    p.add_argument("--mode", choices=["paper", "fyers"], default="paper")
    p.add_argument("--scenario", default=None, help="paper scenario: trending/ranging/choppy")
    p.add_argument("--fast", action="store_true", help="no real-time sleeping (demo/test)")
    p.add_argument("--cycles", type=int, default=0, help="2M closes to process (0 = until market close)")
    p.add_argument("--capital", type=float, default=None)
    p.add_argument("--poll-seconds", type=float, default=None)
    return p.parse_args()


def build_provider(args, settings):
    if args.mode == "fyers":
        from livebot.providers.fyers import FyersProvider

        return FyersProvider(settings.fyers_client_id, settings.fyers_access_token)
    return PaperProvider(scenario=args.scenario or settings.scenario,
                         fast=args.fast or settings.fast)


async def run(args, settings) -> int:
    provider = build_provider(args, settings)
    notifier = Notifier(settings.telegram_bot_token, settings.telegram_chat_id)
    os.makedirs(settings.log_dir, exist_ok=True)
    audit_path = os.path.join(settings.log_dir, "bot_audit.jsonl")

    poll = args.poll_seconds or settings.poll_seconds
    engine = StrategyEngine(capital=args.capital or settings.capital)

    events: list[dict] = []

    def on_event(ev: dict) -> None:
        events.append(ev)
        notifier.alert(f"{ev['type']}: " + ", ".join(
            f"{k}={v}" for k, v in ev.items() if k not in ("type",)))

    engine._emit = on_event

    with open(audit_path, "a", encoding="utf-8") as audit:
        closes_seen: set = set()
        processed = 0
        # In fast mode we replay the session close-by-close; in real time we
        # wait for each new completed 2M close on the wall clock.
        fast_closes = completed_closes(2, provider.now()) if args.fast else None
        while True:
            if args.fast:
                pending = [c for c in fast_closes if c not in closes_seen]
                if not pending:
                    break
                now = pending[0]
            else:
                now = provider.now()
                if not is_market_open(now):
                    print(f"[stop] market closed at {now:%H:%M IST}.")
                    break
                pending = [c for c in completed_closes(2, now) if c not in closes_seen]
                if not pending:
                    await asyncio.sleep(min(poll, 5))
                    continue
                now = pending[0]
            closes_seen.add(now)
            processed += 1
            if args.cycles and processed > args.cycles:
                break

            spot = provider.spot(now)
            bars10 = provider.candles_10m(now)
            bars15 = provider.candles_15m(now)
            st_dir = supertrend_direction(bars10)[-1] if bars10 else None

            # 1) signal state machine at this 2M close
            engine.on_2m_close(st_dir, now)

            # 2) opposite-confirmed-signal exit for directional positions
            if engine.position and engine.position["kind"] == "DIRECTIONAL":
                side = engine.confirmed_side()
                chain_now = provider.option_chain(spot, now)
                right = "PE" if engine.position["side"] == "BULL" else "CE"
                spread = spread_from_chain(
                    chain_now, engine.position["short_strike"],
                    engine.position["long_strike"], right)
                if engine.close_on_opposite_signal(side, spread, now):
                    engine.consume_confirmed_signal()

            # 3) arm the trigger immediately at the confirmation boundary
            if (engine.confirmed_side() and engine.trigger is None
                    and engine.position is None):
                chain = provider.option_chain(spot, now)
                try:
                    engine.arm_trigger(chain, spot, now, BASE_DELTA, HEDGE_DELTA)
                except NoValidSpread as exc:
                    on_event({"type": "ARM_SKIPPED", "reason": str(exc), "at": now.isoformat()})

            # 4) poll the armed trigger on the locked pair's live spread
            if engine.trigger is not None:
                t = engine.trigger
                chain = provider.option_chain(spot, now)
                spread = spread_from_chain(chain, t["base_strike"], t["hedge_strike"], t["base_right"])

                events_idx = hawkes_events(bars15, HAWKES_EVENT_RANGE_K)
                intensity = (hawkes_intensity(events_idx, len(bars15) - 1, HAWKES_MU,
                                              HAWKES_ALPHA, HAWKES_BETA) if bars15 else 0.0)
                result = engine.poll_trigger(spread, now, intensity >= HAWKES_BLOCK_LEVEL)

                if result == "FIRED":
                    # 5) MONITOR-ONLY: size and select what WOULD have traded,
                    # report it, then reset and keep watching. No orders.
                    try:
                        plan = section_53_select(chain, t["side"], spot)
                    except NoValidSpread as exc:
                        on_event({"type": "EXECUTION_SKIPPED", "reason": str(exc), "at": now.isoformat()})
                        engine.clear_trigger()
                        engine.signal = {"side": None, "status": "NONE", "since": None, "st_watch": 0}
                        continue
                    qty = position_qty(engine.equity, plan["spread_value"], engine.trade_history)
                    print(
                        f"\n[MONITOR] TRIGGER FIRED at {now:%H:%M:%S} IST — "
                        f"would execute {plan['spread_type']} "
                        f"short {plan['short_strike']}/long {plan['long_strike']} "
                        f"x {qty} @ spread {plan['spread_value']} "
                        f"(entry trigger spread {t['initial_spread']} -> target {t['target_spread']})\n"
                    )
                    on_event({
                        "type": "EXECUTION_WOULD_FIRE",
                        "spread_type": plan["spread_type"],
                        "short_strike": plan["short_strike"],
                        "long_strike": plan["long_strike"],
                        "qty": qty,
                        "spread_value": plan["spread_value"],
                        "at": now.isoformat(),
                    })
                    engine.clear_trigger()
                    engine.signal = {"side": None, "status": "NONE", "since": None, "st_watch": 0}

            snapshot = engine.snapshot(now)
            audit.write(json.dumps(snapshot) + "\n")
            audit.flush()
            print(f"[{now:%H:%M}] spot {spot:.0f} | st {st_dir} | "
                  f"signal {engine.signal['side']}/{engine.signal['status']} | "
                  f"trigger {'ARMED' if engine.trigger else '-'} | "
                  f"hawkes {intensity if engine.trigger else '-'}")

            if is_after_squareoff(now) and engine.position is None and not args.fast:
                print("[stop] past 15:15 square-off, no open position.")
                break
            if not args.fast:
                await asyncio.sleep(min(poll, 5))

    snap = engine.snapshot(provider.now())
    print(f"[done] trades={snap['trades']} daily_pnl={snap['daily_pnl']:+.2f} "
          f"equity={snap['equity']:.2f}  audit -> {audit_path}")
    return 0


def main() -> None:
    args = parse_args()
    settings = Settings()
    if args.scenario:
        settings.scenario = args.scenario
    try:
        asyncio.run(run(args, settings))
    except KeyboardInterrupt:
        print("\n[shutdown] interrupted by operator.")


if __name__ == "__main__":
    main()
