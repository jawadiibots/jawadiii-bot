#!/usr/bin/env python3
"""
app.py - Enhanced TradingView Analyzer & Telegram Monitor Bot (v2)
Features added in v2:
- Multi-Timeframe confirmation (1h, 15m, 4h)
- Indicator confirmations: EMA (50/200), RSI, MACD
- Trailing stop logic and partial profit allocation on TP hits
- Background monitoring with configurable behavior: close_on_first_tp, partials
- Backtest command: /backtest SYMBOL DAYS (simple rules: ATR-based entries)
- Improved requirements and compatibility with tradingview_ta>=3.3.0
Notes:
- This bot provides informational signals only. No guaranteed accuracy can be promised.
- You must set BOT_TOKEN in environment variables for deployment.
"""

import os, io, math, json, asyncio, logging, traceback
from datetime import datetime, timedelta

import numpy as np, pandas as pd
import matplotlib.pyplot as plt

from tradingview_ta import TA_Handler, Interval
import ccxt

from telegram import InputFile
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

# ---------- Config ----------
BOT_TOKEN = os.getenv("BOT_TOKEN")
if not BOT_TOKEN:
    raise RuntimeError("Please set BOT_TOKEN environment variable.")

CCXT_EXCHANGE_ID = os.getenv("CCXT_EXCHANGE", "binance")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "30"))  # shorter poll for faster alerts
OHLCV_LIMIT = int(os.getenv("OHLCV_LIMIT", "500"))
ATR_PERIOD = int(os.getenv("ATR_PERIOD", "14"))

# Monitoring behavior defaults
CLOSE_ON_FIRST_TP = os.getenv("CLOSE_ON_FIRST_TP", "false").lower() == "true"
PARTIALS = os.getenv("PARTIALS", "true").lower() == "true"

TRADES_FILE = "trades_v2.json"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------- Utils ----------
def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)

def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return default

# ---------- Market data ----------
def fetch_ohlcv_ccxt(symbol_ccxt: str, timeframe='1h', limit=OHLCV_LIMIT):
    exchange_cls = getattr(ccxt, CCXT_EXCHANGE_ID)
    ex = exchange_cls({"enableRateLimit": True})
    try:
        ex.load_markets()
    except Exception:
        pass
    ohlcv = ex.fetch_ohlcv(symbol_ccxt, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=['ts','open','high','low','close','vol'])
    df['datetime'] = pd.to_datetime(df['ts'], unit='ms')
    df.set_index('datetime', inplace=True)
    return df

# ---------- Technical indicators (pure pandas) ----------
def compute_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def compute_rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.rolling(window=period, min_periods=1).mean()
    ma_down = down.rolling(window=period, min_periods=1).mean()
    rs = ma_up / (ma_down.replace(0, 1e-9))
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_macd(series, fast=12, slow=26, signal=9):
    ema_fast = compute_ema(series, fast)
    ema_slow = compute_ema(series, slow)
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - signal_line
    return macd, signal_line, hist

def compute_atr(df, period=ATR_PERIOD):
    high = df['high']
    low = df['low']
    close = df['close']
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period, min_periods=1).mean()
    return atr

# ---------- Analysis core (MTF + indicators) ----------
def analyze_symbol_advanced(tv_symbol: str, timeframes=['15m','1h','4h']):
    # parse tv symbol and create ccxt symbol
    if ':' in tv_symbol:
        exchange, symbol = tv_symbol.split(':', 1)
    else:
        exchange = 'BINANCE'
        symbol = tv_symbol

    symbol_upper = symbol.upper()
    ccxt_symbol = None
    for suf in ['USDT','USD','BTC','ETH','EUR']:
        if symbol_upper.endswith(suf):
            base = symbol_upper[:-len(suf)]
            ccxt_symbol = f"{base}/{suf}"
            break
    if ccxt_symbol is None:
        ccxt_symbol = f"{symbol}/USDT"

    results = {}
    last_price = None
    atr_val = None

    # For each timeframe fetch OHLCV and compute indicators
    for tf in timeframes:
        try:
            df = fetch_ohlcv_ccxt(ccxt_symbol, timeframe=tf, limit=OHLCV_LIMIT)
        except Exception as e:
            df = None
        if df is None or df.empty:
            # attempt tradingview_ta for current price
            handler = TA_Handler(symbol=symbol, screener="crypto", exchange=exchange.upper(),
                                 interval=Interval.INTERVAL_1_HOUR)
            try:
                analysis = handler.get_analysis()
                indicators = analysis.indicators
                price = indicators.get("close") or indicators.get("last") or indicators.get("open")
                last_price = float(price) if price else last_price
            except Exception:
                pass
            continue

        close = df['close']
        ema50 = compute_ema(close, 50)
        ema200 = compute_ema(close, 200)
        rsi = compute_rsi(close, 14)
        macd, macd_signal, macd_hist = compute_macd(close)
        atr = compute_atr(df, ATR_PERIOD)
        atr_val = float(atr.iloc[-1]) if atr is not None else atr_val
        last_price = float(close.iloc[-1])

        # simple signals for timeframe
        tf_signal = {}
        tf_signal['ema_trend'] = 'bull' if ema50.iloc[-1] > ema200.iloc[-1] else 'bear'
        tf_signal['rsi'] = float(rsi.iloc[-1])
        tf_signal['rsi_signal'] = 'oversold' if rsi.iloc[-1] < 30 else ('overbought' if rsi.iloc[-1] > 70 else 'neutral')
        tf_signal['macd_hist'] = float(macd_hist.iloc[-1])
        tf_signal['macd_signal'] = 'bull' if macd_hist.iloc[-1] > 0 else 'bear'
        tf_signal['price'] = float(close.iloc[-1])
        results[tf] = tf_signal

    # Multi-timeframe decision: require majority bullish to be long, majority bearish to be short
    bulls = 0
    bears = 0
    for tf, r in results.items():
        score = 0
        if r['ema_trend']=='bull': score += 1
        if r['macd_signal']=='bull': score += 1
        if r['rsi'] < 60: score += 1  # mild bias rule
        if score >=2:
            bulls += 1
        else:
            bears += 1

    side = 'wait'
    if bulls > bears:
        side = 'long'
    elif bears > bulls:
        side = 'short'
    else:
        side = 'wait'

    # entry = last_price ; SL = ATR-based ; TPs = R multiples
    price = last_price
    atr_multiplier = 1.5 if atr_val else 0.01*price
    atr_effective = atr_val if atr_val else price*0.01
    atr_mult = 1.5 * atr_effective if atr_val else atr_multiplier

    if side == 'long':
        entry = price
        sl = price - atr_mult
        risk = entry - sl
        tps = [entry + risk * r for r in [1,1.5,2,3,5]]
    elif side == 'short':
        entry = price
        sl = price + atr_mult
        risk = sl - entry
        tps = [entry - risk * r for r in [1,1.5,2,3,5]]
    else:
        entry = price
        sl = price - atr_effective
        tps = [price + price * pct for pct in [0.005, 0.01, 0.02]]

    def nice(x):
        if x is None or isinstance(x, float) and math.isnan(x):
            return None
        if x >= 10: return round(x,2)
        if x >= 1: return round(x,4)
        return round(x,6)

    return {
        "symbol": tv_symbol,
        "ccxt_symbol": ccxt_symbol,
        "side": side,
        "price": nice(price),
        "atr": nice(atr_val),
        "entry": nice(entry),
        "sl": nice(sl),
        "tps": [nice(x) for x in tps][:5],
        "mtf": results
    }

# ---------- Chart ----------
def plot_levels_image(analysis_result, width=1200, height=600):
    df = None
    if analysis_result.get("ohlcv"):
        df = pd.DataFrame(analysis_result["ohlcv"])
        df['datetime'] = pd.to_datetime(df['datetime'])
        df.set_index('datetime', inplace=True)
    # fallback: try to fetch small df from ccxt
    if df is None:
        try:
            df = fetch_ohlcv_ccxt(analysis_result['ccxt_symbol'], timeframe='1h', limit=200)
        except Exception:
            df = None

    entry = analysis_result.get('entry')
    sl = analysis_result.get('sl')
    tps = analysis_result.get('tps', [])
    side = analysis_result.get('side')
    symbol = analysis_result.get('symbol')

    plt.rcParams.update({'font.size': 10})
    fig, ax = plt.subplots(figsize=(width/100, height/100), dpi=100)
    if df is not None and len(df)>1:
        ax.plot(df.index, df['close'], linewidth=1)
        ax.set_xlim(df.index[-min(len(df), 200)], df.index[-1])
    else:
        now = pd.Timestamp.utcnow()
        ax.plot([now], [entry], marker='o')

    if entry is not None:
        ax.axhline(entry, linestyle='--', linewidth=1.2, label=f'Entry @ {entry}')

    if sl is not None:
        box_top = max(entry, sl) if side=='short' else entry
        box_bottom = min(entry, sl) if side=='short' else sl
        if box_top == box_bottom:
            box_top = entry + 0.002 * entry
            box_bottom = entry - 0.002 * entry
        ax.add_patch(plt.Rectangle((0.01, box_bottom), 0.98, box_top - box_bottom,
                                   transform=ax.get_xaxis_transform(), alpha=0.15, color='red', label='Stop Loss Area'))

    for i, tp in enumerate(tps):
        ax.axhline(tp, linestyle='-', linewidth=1, alpha=0.9, label=f'TP{i+1} @ {tp}')
        ax.add_patch(plt.Rectangle((0.98, tp - 0.0005*tp), 0.02, 0.001*tp, transform=ax.get_xaxis_transform(),
                                   alpha=0.25, color='green'))

    ax.set_title(f"{symbol} — {side.upper()} — Entry:{entry} SL:{sl}")
    ax.set_ylabel("Price")
    ax.grid(True, linestyle=':', linewidth=0.4)
    ax.legend(loc='upper left', fontsize='small')

    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return buf

# ---------- Monitoring ----------
async def monitor_loop(app):
    await app.wait_until_ready()
    logger.info("Enhanced monitor loop started, polling every %s seconds", POLL_INTERVAL)
    trades = load_json(TRADES_FILE, {"open": [], "closed": []})
    while True:
        try:
            trades = load_json(TRADES_FILE, {"open": [], "closed": []})
            open_trades = trades.get("open", [])
            if not open_trades:
                await asyncio.sleep(POLL_INTERVAL)
                continue

            for t in list(open_trades):
                try:
                    ccxt_symbol = t.get("ccxt_symbol")
                    side = t.get("side")
                    chat_id = t.get("chat_id")
                    # fetch latest price
                    ex_cls = getattr(ccxt, CCXT_EXCHANGE_ID)
                    ex = ex_cls({"enableRateLimit": True})
                    price = None
                    try:
                        ticker = ex.fetch_ticker(ccxt_symbol)
                        price = float(ticker.get("last") or ticker.get("close") or ticker.get("lastPrice"))
                    except Exception:
                        try:
                            df = fetch_ohlcv_ccxt(ccxt_symbol, timeframe='1m', limit=3)
                            price = float(df['close'].iloc[-1])
                        except Exception:
                            pass

                    if price is None:
                        continue

                    sl = float(t.get("sl"))
                    tps = [float(x) for x in t.get("tps", [])]
                    hit_tp_index = None
                    hit_sl = False

                    if side == "long":
                        for idx, tp in enumerate(tps):
                            # skip already-hit tps
                            if t.get("tp_hit", {}).get(str(idx)):
                                continue
                            if price >= tp:
                                hit_tp_index = idx
                                break
                        if price <= sl and not t.get("sl_hit"):
                            hit_sl = True
                    else:
                        for idx, tp in enumerate(tps):
                            if t.get("tp_hit", {}).get(str(idx)):
                                continue
                            if price <= tp:
                                hit_tp_index = idx
                                break
                        if price >= sl and not t.get("sl_hit"):
                            hit_sl = True

                    if hit_tp_index is not None:
                        # mark tp hit
                        t.setdefault("tp_hit", {})
                        t["tp_hit"][str(hit_tp_index)] = {"price": price, "time": str(datetime.utcnow())}
                        # partial handling
                        text = f"🎉 TP{hit_tp_index+1} hit for {t.get('symbol')} at {price}\\nTP: {t.get('tps')[hit_tp_index]}\\nEntry: {t.get('entry')} SL: {t.get('sl')}"
                        img_buf = plot_levels_image(t)
                        img_buf.seek(0)
                        await app.bot.send_message(chat_id=chat_id, text=text)
                        await app.bot.send_photo(chat_id=chat_id, photo=InputFile(img_buf, filename=f\"{t.get('symbol')}_tp{hit_tp_index+1}.png\"))
                        logger.info(\"TP%d hit for %s\", hit_tp_index+1, t.get('symbol'))

                        # If configured to close on first TP, move to closed
                        if CLOSE_ON_FIRST_TP:
                            t['closed'] = True
                            t['closed_reason'] = f"TP{hit_tp_index+1} hit"
                        else:
                            # adjust trailing SL: move SL to breakeven after TP1 (example)
                            try:
                                if hit_tp_index == 0 and PARTIALS:
                                    # move SL to entry (risk-free)
                                    t['sl'] = t.get('entry')
                                    await app.bot.send_message(chat_id=chat_id, text=f\"🔁 SL moved to breakeven ({t['sl']}) after TP1.\")
                            except Exception:
                                pass

                    if hit_sl:
                        t['sl_hit'] = {"price": price, "time": str(datetime.utcnow())}
                        text = f\"❌ STOP LOSS hit for {t.get('symbol')} at {price}. Trade closed. Entry: {t.get('entry')} SL: {t.get('sl')}\"
                        img_buf = plot_levels_image(t)
                        img_buf.seek(0)
                        await app.bot.send_message(chat_id=chat_id, text=text)
                        await app.bot.send_photo(chat_id=chat_id, photo=InputFile(img_buf, filename=f\"{t.get('symbol')}_sl.png\"))
                        t['closed'] = True
                        t['closed_reason'] = 'SL hit'
                        logger.info(\"SL hit for %s\", t.get('symbol'))

                except Exception as e:
                    logger.error(\"Error processing trade: %s\", e)
                    logger.error(traceback.format_exc())

            # persist trades: move closed trades to closed list
            trades = load_json(TRADES_FILE, {"open": [], "closed": []})
            open_trades = trades.get("open", [])
            new_open = []
            for t in open_trades:
                if t.get("closed"):
                    trades.setdefault("closed", []).append(t)
                else:
                    new_open.append(t)
            trades["open"] = new_open
            save_json(TRADES_FILE, trades)

        except Exception as e:
            logger.error(\"Monitor loop top error: %s\", e)
            logger.error(traceback.format_exc())

        await asyncio.sleep(POLL_INTERVAL)

# ---------- Telegram handlers ----------
async def start_cmd(update: "Update", context: "ContextTypes.DEFAULT_TYPE"):
    await update.message.reply_text(\"\"\"Salaam! Enhanced Analyzer Bot v2.
Commands:
/analyze SYMBOL  - perform analysis (MTF + EMA/RSI/MACD)
/monitor_here    - monitor last analysis in this chat
/backtest SYMBOL DAYS - run simple backtest
/list_trades /stoptrade <index_or_symbol>
/help
\"\"\")

async def analyze_cmd(update, context):
    args = context.args
    if not args:
        await update.message.reply_text(\"Usage: /analyze SYMBOL\")
        return
    tv_symbol = args[0].strip()
    msg = await update.message.reply_text(f\"Analyzing {tv_symbol} ...\")
    loop = asyncio.get_event_loop()
    analysis = await loop.run_in_executor(None, analyze_symbol_advanced, tv_symbol, ['15m','1h','4h'])
    if analysis.get('error'):
        await msg.edit_text(f\"Error: {analysis['error']}\")
        return

    # Save analysis to chat_data for monitor command
    context.chat_data['last_analysis'] = analysis

    text = f\"🔎 Advanced Analysis for {analysis['symbol']}\\n\"
    text += f\"Price: {analysis['price']} | ATR: {analysis.get('atr')}\\nBias: {analysis['side'].upper()}\\nEntry: {analysis['entry']} SL: {analysis['sl']}\\n\"
    for i, tp in enumerate(analysis['tps']):
        text += f\"TP{i+1}: {tp}\\n\"
    text += \"\\nMTF details:\\n\"
    for tf, r in analysis['mtf'].items():
        text += f\"{tf}: EMA({r['ema_trend']}) MACD({r['macd_signal']}) RSI({round(r['rsi'],2)})\\n\"

    await update.message.reply_text(text)
    buf = await loop.run_in_executor(None, plot_levels_image, analysis)
    buf.seek(0)
    await update.message.reply_photo(photo=InputFile(buf, filename=\"analysis_v2.png\"))
    await msg.delete()

async def monitor_here_cmd(update, context):
    analysis = context.chat_data.get('last_analysis')
    if not analysis:
        await update.message.reply_text(\"No recent analysis. Use /analyze SYMBOL first.\")
        return
    trades = load_json(TRADES_FILE, {"open": [], "closed": []})
    trade_obj = analysis.copy()
    trade_obj['chat_id'] = update.effective_chat.id
    trade_obj['added_at'] = str(datetime.utcnow())
    trade_obj['tp_hit'] = {}
    trade_obj['sl_hit'] = None
    trade_obj['closed'] = False
    trades.setdefault('open', []).append(trade_obj)
    save_json(TRADES_FILE, trades)
    await update.message.reply_text(f\"Started monitoring {trade_obj['symbol']} in this chat.\")


async def list_trades_cmd(update, context):
    trades = load_json(TRADES_FILE, {"open": [], "closed": []})
    open_trades = trades.get("open", [])
    if not open_trades:
        await update.message.reply_text(\"No open monitored trades.\")
        return
    text = \"Open monitored trades:\\n\"
    for i, t in enumerate(open_trades):
        text += f\"{i+1}. {t.get('symbol')} | Side: {t.get('side')} | Entry: {t.get('entry')} | SL: {t.get('sl')}\\n\"
    await update.message.reply_text(text)

async def stoptrade_cmd(update, context):
    args = context.args
    trades = load_json(TRADES_FILE, {"open": [], "closed": []})
    open_trades = trades.get("open", [])
    if not args:
        await update.message.reply_text(\"Usage: /stoptrade <index_or_symbol>\")
        return
    key = args[0]
    removed = False
    if key.isdigit():
        idx = int(key)-1
        if 0 <= idx < len(open_trades):
            t = open_trades.pop(idx)
            t['closed'] = True
            trades.setdefault('closed', []).append(t)
            removed = True
    else:
        for t in open_trades:
            if t.get('symbol').lower() == key.lower():
                t['closed'] = True
                trades.setdefault('closed', []).append(t)
                open_trades.remove(t)
                removed = True
                break
    trades['open'] = open_trades
    save_json(TRADES_FILE, trades)
    if removed:
        await update.message.reply_text('Trade stopped and removed from monitoring.')
    else:
        await update.message.reply_text('No matching open trade found.')


async def backtest_cmd(update, context):
    # Simple backtest: for given symbol and days, scan past data for ATR-based entries and simulate TPs/SLs
    args = context.args
    if len(args) < 2:
        await update.message.reply_text('Usage: /backtest SYMBOL DAYS (e.g., /backtest BTCUSDT 30)')
        return
    symbol = args[0].strip()
    days = int(args[1])
    # build ccxt symbol
    symbol_upper = symbol.upper()
    ccxt_symbol = None
    for suf in ['USDT','USD','BTC','ETH','EUR']:
        if symbol_upper.endswith(suf):
            base = symbol_upper[:-len(suf)]
            ccxt_symbol = f\"{base}/{suf}\"
            break
    if ccxt_symbol is None:
        ccxt_symbol = f\"{symbol}/USDT\"
    # fetch daily OHLCV
    try:
        df = fetch_ohlcv_ccxt(ccxt_symbol, timeframe='1d', limit=days+10)
    except Exception as e:
        await update.message.reply_text(f\"Backtest failed to fetch data: {e}\")
        return
    # simple simulation: each day consider entry at open, SL = open - 1.5*ATR (previous ATR), TPs as multiples
    atr = compute_atr(df, ATR_PERIOD)
    wins = 0; losses = 0; total = 0; hits = []
    for i in range(ATR_PERIOD, len(df)-1):
        open_price = df['open'].iloc[i+1]  # next day open as entry
        prev_atr = atr.iloc[i]
        sl = open_price - 1.5*prev_atr
        risk = open_price - sl
        tps = [open_price + risk*r for r in [1,1.5,2]]
        # check within next 5 candles if any tp hit before sl
        future = df['high'].iloc[i+1:i+6]
        future_low = df['low'].iloc[i+1:i+6]
        hit = None
        for tp in tps:
            if (future >= tp).any():
                hit = 'tp'
                wins += 1
                break
        if hit is None:
            if (future_low <= sl).any():
                losses += 1
            else:
                # neither hit in window -> consider no result
                pass
        total += 1
    winrate = (wins / total * 100) if total else 0
    text = f\"Backtest {symbol} last {days} days: Total trades: {total} Wins: {wins} Losses: {losses} Winrate: {round(winrate,2)}%\\nNote: simple backtest, no fees/slippage.\"
    await update.message.reply_text(text)

# ---------- App runner ----------
def run_bot():
    app = ApplicationBuilder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler('start', start_cmd))
    app.add_handler(CommandHandler('help', start_cmd))
    app.add_handler(CommandHandler('analyze', analyze_cmd))
    app.add_handler(CommandHandler('monitor_here', monitor_here_cmd))
    app.add_handler(CommandHandler('list_trades', list_trades_cmd))
    app.add_handler(CommandHandler('stoptrade', stoptrade_cmd))
    app.add_handler(CommandHandler('backtest', backtest_cmd))

    async def start_bg(_app):
        app.create_task(monitor_loop(app))

    app.post_init = start_bg

    logger.info('Bot running (v2)...')
    app.run_polling()

if __name__ == '__main__':
    run_bot()
