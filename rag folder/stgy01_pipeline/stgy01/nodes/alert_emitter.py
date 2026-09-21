"""Emit new alerts to logs/alerts.log, stdout, and Telegram (if configured).

Telegram delivery is best-effort: failures are logged, never raised.
"""

from __future__ import annotations

from .. import runtime
from . import now_ist_iso

TELEGRAM_LIMIT = 4000


def alert_emitter(state: dict) -> dict:
    alerts = list(state.get("alerts") or [])
    emitted = int(state.get("alerts_emitted_count", 0))
    new_alerts = alerts[emitted:]

    logs_dir = runtime.get_settings().logs_dir
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "alerts.log"

    for alert in new_alerts:
        line = f"{now_ist_iso()} | CYCLE {state.get('cycle', '?')} | {alert}"
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        print(f"[ALERT] {line}")

    if new_alerts:
        notifier = runtime.get_notifier()
        if notifier.configured:
            message = (
                f"STGY-01 MONITOR | cycle {state.get('cycle', '?')} | {now_ist_iso()}\n\n"
                + "\n".join(new_alerts)
            )
            if len(message) > TELEGRAM_LIMIT:
                message = message[: TELEGRAM_LIMIT - 15] + " ...[truncated]"
            notifier.send(message)

    return {
        "alerts_emitted_count": emitted + len(new_alerts),
        "decision_path": ["alert_emitter"],
    }
