"""One-time Telegram setup helper.

Usage:
    1. Open Telegram, find @BotFather, send /newbot, follow the prompts.
    2. Copy the token (looks like 123456:ABC-DEF...).
    3. Run:  python scripts/setup_telegram.py --token <TOKEN>
    4. Open your new bot in Telegram and send it any message (e.g. "hi").
    5. Re-run the script — it prints your chat id.
    6. Put both values in .env: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID
"""

from __future__ import annotations

import argparse
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from stgy01.notify.telegram import fetch_updates, get_me


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Resolve your Telegram chat ID for STGY-01 alerts")
    parser.add_argument("--token", help="Bot token from @BotFather (or set TELEGRAM_BOT_TOKEN env)")
    args = parser.parse_args()

    token = args.token or __import__("os").environ.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        parser.error("provide --token or set TELEGRAM_BOT_TOKEN")

    me = get_me(token)
    if not me:
        print("ERROR: token invalid or network unreachable.")
        sys.exit(1)
    print(f"Bot OK: @{me.get('username')} ({me.get('first_name')})")

    updates = fetch_updates(token)
    chats = {}
    for upd in updates:
        msg = upd.get("message") or upd.get("my_chat_member") or {}
        chat = msg.get("chat") or {}
        if chat.get("id") is not None:
            label = chat.get("username") or f"{chat.get('first_name', '')} {chat.get('last_name', '')}".strip()
            chats[str(chat["id"])] = label or "unknown"

    if not chats:
        print("\nNo messages received yet.")
        print("1. Open your bot in Telegram and press Start (or send any message).")
        print("2. Run this script again — your chat id will appear below.")
        sys.exit(0)

    print("\nChats that messaged this bot:")
    for cid, label in chats.items():
        print(f"  chat_id = {cid}   ({label})")
    print("\nAdd to .env:")
    print(f"  TELEGRAM_BOT_TOKEN={token}")
    print(f"  TELEGRAM_CHAT_ID={next(iter(chats))}")


if __name__ == "__main__":
    main()
