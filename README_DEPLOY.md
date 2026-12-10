# MarketPilot + Telegram alerts (free deployment path)

This package keeps the existing MarketPilot Streamlit analyzer and adds a separate GitHub Actions worker. The worker runs on a 15-minute schedule on weekdays; it is independent of Streamlit Community Cloud sleeping. GitHub scheduled jobs can start late, so this is not a guaranteed exact-time delivery service.

## Included

- `app.py`: your uploaded `app2.py`, retained as the Streamlit app (existing scanner, stock analysis, Gemini, risk calculator, backtest, journal and manual Telegram alert are preserved).
- `telegram_bot.py`: scheduled news + technical alert worker.
- `.github/workflows/telegram-alerts.yml`: 15-minute weekday workflow (UTC schedule; worker applies India market-hour gate for technical checks).
- `bot_watchlist.txt`: separate bot watchlist. Add one NSE symbol per line, or a Yahoo ticker such as `INFY.BO` for BSE. Plain symbols default to NSE.
- `seen_state.json`: deduplication state, updated by the workflow so headlines/signals are not repeatedly sent.

## 1. Upload files to GitHub

Copy the contents of this folder into the root of your existing MarketPilot repository. Keep your other existing files unless a file here has the same name. The `app.py` here is based on your uploaded `app2.py`. If your Streamlit app currently points to another filename, set the Streamlit entry point to `app.py`.

Commit and push the files, including the `.github/workflows/telegram-alerts.yml` workflow.

## 2. Add GitHub Actions secrets

In GitHub: repository → **Settings → Secrets and variables → Actions → New repository secret**. Add:

- `TELEGRAM_BOT_TOKEN` — your bot token
- `TELEGRAM_CHAT_ID` — destination chat/group ID
- `GEMINI_API_KEY` — optional; required only for Gemini summaries of important headlines

Never put real keys in Python files, `bot_watchlist.txt`, commits, screenshots or this chat. If you also want the existing manual **Send Telegram alert** button inside Streamlit to work, add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` to Streamlit Community Cloud → your app → **Settings → Secrets** as well. Those are separate secret stores: GitHub Actions secrets are for the scheduled worker; Streamlit Secrets are for the app UI.

Optional: under **Settings → Secrets and variables → Actions → Variables**, add `GEMINI_MODEL` with your known-working model name. If omitted, the worker uses `gemini-3.5-flash-lite`.

## 3. Configure your personal watchlist

Edit `bot_watchlist.txt`, one symbol per line, e.g. `RELIANCE`, `TCS`, `INFY.BO`. The worker covers the current Nifty 500 constituents plus these symbols. The Streamlit app's `watchlists.json` is separate because GitHub Actions cannot read the live Streamlit container's local storage.

## 4. Enable and test

Open the repository **Actions** tab, select **MarketPilot Telegram Alerts**, and choose **Run workflow**. This sends a test/initial digest if new qualifying headlines or technical events exist. To verify the bot credentials immediately, use the optional `telegram_test.py` locally or run the workflow and inspect its log.

Scheduled workflows are available on the repository's default branch. GitHub may delay cron starts, and the worker only evaluates technical setups during NSE market hours (09:15–15:30 India time); news feeds are checked on each scheduled run. `workflow_dispatch` can be used for a manual run.

## Alert rules

- Breaking: high-urgency market/company headlines.
- Company: broad Nifty 500/company headlines plus symbols in `bot_watchlist.txt`.
- Sector: Indian sector / policy / commodity-impact headlines.
- Global: global markets, central banks, crude, currencies and major overseas-market headlines.
- Technical: new rule-based bullish breakout / momentum setups using 15-minute Yahoo Finance candles. A symbol is not repeatedly alerted while its BUY state remains active.
- Gemini: only headlines classified as important are sent for a short Gujarati context summary. If the key is absent or quota is unavailable, the source headline still goes out without the AI summary.

## Important limitations

- The uploaded app uses Yahoo Finance. Its prices and 15-minute candles may be delayed, incomplete or rate-limited; they are not an exchange-live feed.
- Google News RSS is a discovery feed, not a complete official exchange filing feed. Confirm material events from NSE/BSE/company disclosures.
- Nifty constituents are downloaded from the Nifty Indices CSV; if that feed is unavailable, the worker skips the index scan and still processes the personal watchlist/news.
- A 500-stock scan every 15 minutes can be slow or rate-limited. The worker downloads in batches and has a 12-minute job limit. For consistent technical coverage, reduce `bot_watchlist.txt` to priority names if Yahoo starts throttling.
- GitHub Actions free usage limits depend on whether the repository is public/private and your account quota. The workflow is designed to be lightweight, but no platform guarantees zero usage limits.
- This is an informational alert bot only. It does not place orders or provide guaranteed trading signals.
