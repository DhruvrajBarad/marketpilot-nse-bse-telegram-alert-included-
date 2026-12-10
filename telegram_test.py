import os
import requests

token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
if not token or not chat_id:
    raise SystemExit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID as environment variables first.")
r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                  data={"chat_id": chat_id, "text": "MarketPilot Telegram connection test: successful."}, timeout=20)
r.raise_for_status()
payload = r.json()
if not payload.get("ok"):
    raise SystemExit(str(payload))
print("Telegram test message sent.")
