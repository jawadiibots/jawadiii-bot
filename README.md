# Enhanced TradingView Analyzer & Telegram Monitor Bot (v2)

This repository contains an enhanced version of the Telegram trading assistant with:
- Multi-timeframe confirmations (15m, 1h, 4h)
- EMA(50/200), RSI, MACD checks
- ATR-based SL and multi-TPs
- Trailing SL (move to breakeven after TP1) and partial profit handling
- Background monitoring and alerts with screenshots
- Simple backtest command

## Deployment
1. Add BOT_TOKEN in environment variables on Railway/Heroku.
2. (Optional) set CCXT_EXCHANGE, POLL_INTERVAL, ATR_PERIOD.
3. Push to GitHub and connect to Railway. Railway will install dependencies from `requirements.txt`.

## Important notes
- No system guarantees can be made about signal accuracy. Do NOT expect 96% accuracy; always backtest.
- Exchange symbols differ; test symbols first.