#!/usr/bin/env python3
"""
FYERS v3 Access Token Generator (Fast Flask Local Redirect Server)
==================================================================
1. Starts a local Flask redirect server on http://127.0.0.1:5000/
2. Opens the Fyers auth URL in the browser automatically.
3. After login, Fyers redirects with an auth_code.
4. Exchanges the auth_code for an access_token using SHA-256 appIdHash.
5. Automatically saves the fresh ACCESS_TOKEN across all project .env files.

Run:
    python get_access_token.py
"""
from __future__ import annotations

import hashlib
import os
import sys
import webbrowser
import urllib.parse
import requests
from pathlib import Path
from flask import Flask, request
from dotenv import load_dotenv, set_key

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

if not ENV_PATH.exists() and (BASE_DIR / ".env.example").exists():
    load_dotenv(BASE_DIR / ".env.example")
else:
    load_dotenv(ENV_PATH, override=True)

# -----------------------------------------------------------------------------
# Config from environment (Supports both APP_ID/FYERS_APP_ID & SECRET_ID/FYERS_SECRET_KEY)
# -----------------------------------------------------------------------------
APP_ID = (os.getenv("APP_ID") or os.getenv("FYERS_APP_ID") or "").strip()
SECRET_ID = (os.getenv("SECRET_ID") or os.getenv("FYERS_SECRET_KEY") or "").strip()
REDIRECT_URI = (os.getenv("REDIRECT_URI") or os.getenv("FYERS_REDIRECT_URI") or "http://127.0.0.1:5000/").strip()

if not APP_ID:
    print("ERROR: APP_ID / FYERS_APP_ID not found in .env")
    sys.exit(1)

if not SECRET_ID:
    print("ERROR: SECRET_ID / FYERS_SECRET_KEY not found in .env")
    sys.exit(1)

# -----------------------------------------------------------------------------
# Flask app
# -----------------------------------------------------------------------------
app = Flask(__name__)
received = {"done": False, "code": None}


@app.route("/", methods=["GET"])
def callback():
    auth_code = request.args.get("auth_code", "")
    status = request.args.get("s", "")
    state = request.args.get("state", "")

    if not auth_code and status == "ok":
        auth_code = request.args.get("authorization_code", "")

    if auth_code:
        received["code"] = auth_code
        received["done"] = True
        print(f"\nAuth code received: {auth_code[:30]}...")

        try:
            token = exchange_auth_code_for_token(auth_code)
            if token:
                save_token(token)
                return """
                <html><body style="font-family:sans-serif; text-align:center; padding-top:50px; background-color:#f0f9ff;">
                    <h2 style="color:#0284c7;">✅ Token fetched and saved to .env</h2>
                    <p>All project .env files have been updated with the fresh FYERS token.</p>
                    <p>You can close this tab and return to your terminal.</p>
                </body></html>
                """
            else:
                return """
                <html><body style="font-family:sans-serif; text-align:center; padding-top:50px; background-color:#fff1f2;">
                    <h2 style="color:#e11d48;">❌ Token exchange failed</h2>
                    <p>Check the terminal for errors.</p>
                </body></html>
                """
        except Exception as e:
            print(f"Token exchange error: {e}")
            return f"""
            <html><body style="font-family:sans-serif; text-align:center; padding-top:50px;">
                <h2>❌ Token exchange error</h2>
                <p>{e}</p>
            </body></html>
            """

    return f"""
    <html><body style="font-family:sans-serif; text-align:center; padding-top:50px;">
        <h2>No auth_code received</h2>
        <p>Query params: {dict(request.args)}</p>
    </body></html>
    """


def app_id_hash(app_id: str, secret_id: str) -> str:
    """FYERS v3 expects appIdHash = SHA-256(APP_ID:SECRET_ID) in hex."""
    return hashlib.sha256(f"{app_id}:{secret_id}".encode("utf-8")).hexdigest()


def exchange_auth_code_for_token(auth_code: str) -> dict:
    """Exchange Fyers auth_code for access_token and refresh_token."""
    url = "https://api-t1.fyers.in/api/v3/validate-authcode"
    payload = {
        "grant_type": "authorization_code",
        "appIdHash": app_id_hash(APP_ID, SECRET_ID),
        "code": auth_code,
    }

    print(f"\nExchanging auth code with Fyers v3...")
    response = requests.post(url, json=payload, timeout=30)
    print(f"Token response status: {response.status_code}")
    response.raise_for_status()

    data = response.json()
    if data.get("s") != "ok" or "access_token" not in data:
        raise RuntimeError(f"Fyers token exchange failed: {data}")

    return data


def save_token(token_data: dict) -> None:
    """Write ACCESS_TOKEN, USER_ID and all FYERS token aliases across all workspace .env files."""
    access_token = token_data["access_token"]
    user_id = token_data.get("fy_id", "")
    if not user_id and access_token:
        try:
            import base64
            import json
            payload_b64 = access_token.split(".")[1]
            payload_b64 += "=" * (-len(payload_b64) % 4)
            payload = json.loads(base64.b64decode(payload_b64).decode("utf-8"))
            user_id = payload.get("fy_id", "")
        except Exception:
            pass

    prefixed_token = f"{APP_ID}:{access_token}" if APP_ID else access_token

    # List of all target .env files across engines & workspaces
    target_envs = [
        ENV_PATH,
        Path(r"D:\5 lakh etf\.env"),
        Path(r"D:\Bull bear automation\.env"),
        Path(r"D:\3 min nifty advisory intraday\.env"),
        Path(r"D:\equity final live\live_fyers_engine\.env"),
        Path(r"D:\equity final live\saral_live_engine\.env"),
        Path(r"D:\equity final live\whatsapp\.env"),
    ]

    print("\nUpdating environment files...")
    for env_file in target_envs:
        if env_file.exists():
            try:
                set_key(env_file, "ACCESS_TOKEN", access_token)
                set_key(env_file, "USER_ID", user_id)
                set_key(env_file, "FYERS_ACCESS_TOKEN", prefixed_token)
                set_key(env_file, "FYERS_TOKEN", prefixed_token)
                set_key(env_file, "FYERS_RAW_ACCESS_TOKEN", access_token)
                set_key(env_file, "FYERS_USER_ID", user_id)
                print(f"  [✓] Updated: {env_file}")
            except Exception as ex:
                print(f"  [✗] Failed to update {env_file}: {ex}")

    print("\n" + "=" * 60)
    print("SUCCESS: All workspace .env files updated automatically")
    print(f"USER_ID   : {user_id}")
    print(f"TOKEN     : {prefixed_token[:30]}...")
    print("=" * 60)


def build_auth_url() -> str:
    params = {
        "client_id": APP_ID,
        "redirect_uri": REDIRECT_URI,
        "response_type": "code",
        "state": "None",
    }
    return f"https://api-t1.fyers.in/api/v3/generate-authcode?{urllib.parse.urlencode(params)}"


def main() -> int:
    print("=" * 60)
    print("FYERS v3 Access Token Generator (Local Flask Redirect Server)")
    print("=" * 60)
    print(f"APP_ID    : {APP_ID}")
    print(f"REDIRECT  : {REDIRECT_URI}")
    print()

    auth_url = build_auth_url()

    print("1. Open the following URL in your browser and log in to FYERS:\n")
    print(auth_url)
    print()

    try:
        webbrowser.open(auth_url)
    except Exception:
        pass

    print("2. Approve the app. The browser will redirect to 127.0.0.1:5000/")
    print("3. The token will be fetched and saved to .env automatically.\n")

    app.run(host="127.0.0.1", port=5000, debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
