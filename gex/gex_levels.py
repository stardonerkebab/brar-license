#!/usr/bin/env python3
"""
Gold GEX Levels
GLD options chain -> gamma exposure (GEX) per strike -> XAUUSD levels
-> gex_levels.csv (+ optional ntfy push).

Run:  pip install yfinance numpy pandas
      python gex_levels.py
Env:  NTFY_TOPIC (optional) - ntfy.sh topic for the push message.
"""

import datetime as dt
import json
import math
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------- config ----------------
MAX_DAYS     = 45      # only expiries within this many days
STRIKE_BAND  = 0.12    # only strikes within +/-12% of spot
RISK_FREE    = 0.045   # risk-free rate for BS gamma
CONTRACT     = 100     # shares per option contract
TOP_POS      = 3       # +GEX walls to publish
TOP_NEG      = 2       # -GEX pockets to publish
CSV_PATH     = os.environ.get("GEX_CSV", "gex_levels.csv")
NTFY_TOPIC   = os.environ.get("NTFY_TOPIC", "").strip()


# ---------------- math ----------------
def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_gamma(spot: float, strike: float, t_years: float, iv: float,
             r: float = RISK_FREE) -> float:
    """Black-Scholes gamma. Returns 0 for degenerate inputs."""
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return 0.0
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t_years) / (iv * math.sqrt(t_years))
    return _norm_pdf(d1) / (spot * iv * math.sqrt(t_years))


def compute_gex(spot: float, chain: pd.DataFrame) -> pd.DataFrame:
    """
    chain columns: strike, oi, iv, typ ('C'/'P'), t_years.
    Returns DataFrame indexed by strike with column 'gex' =
    net dealer dollar-gamma per 1% move (calls +, puts -).
    """
    lo, hi = spot * (1 - STRIKE_BAND), spot * (1 + STRIKE_BAND)
    chain = chain[(chain["strike"] >= lo) & (chain["strike"] <= hi)].copy()
    chain = chain[(chain["oi"] > 0) & (chain["iv"] > 0.01) & (chain["iv"] < 3.0)]
    if chain.empty:
        raise RuntimeError("No usable option rows after filtering")

    gammas = chain.apply(
        lambda r: bs_gamma(spot, r["strike"], r["t_years"], r["iv"]), axis=1)
    dollar = gammas * chain["oi"] * CONTRACT * spot * spot * 0.01
    signed = np.where(chain["typ"] == "C", dollar, -dollar)
    out = pd.DataFrame({"strike": chain["strike"], "gex": signed})
    return out.groupby("strike", as_index=True).sum().sort_index()


def gamma_flip(per_strike: pd.DataFrame, spot: float):
    """Strike where cumulative net GEX crosses zero (nearest to spot)."""
    strikes = per_strike.index.to_numpy(dtype=float)
    cum = per_strike["gex"].cumsum().to_numpy(dtype=float)
    crossings = []
    for i in range(1, len(cum)):
        if cum[i - 1] == 0 or (cum[i - 1] < 0) == (cum[i] < 0):
            continue
        # linear interpolation between strikes[i-1] and strikes[i]
        frac = abs(cum[i - 1]) / (abs(cum[i - 1]) + abs(cum[i]))
        crossings.append(strikes[i - 1] + frac * (strikes[i] - strikes[i - 1]))
    if not crossings:
        return None
    return min(crossings, key=lambda k: abs(k - spot))


def pick_walls(per_strike: pd.DataFrame):
    pos = per_strike[per_strike["gex"] > 0].nlargest(TOP_POS, "gex")
    neg = per_strike[per_strike["gex"] < 0].nsmallest(TOP_NEG, "gex")
    scale = per_strike["gex"].abs().max() or 1.0
    pos_list = [(k, abs(v) / scale) for k, v in pos["gex"].items()]
    neg_list = [(k, abs(v) / scale) for k, v in neg["gex"].items()]
    return pos_list, neg_list


# ---------------- data fetch ----------------
def _last_price(ticker: yf.Ticker) -> float:
    try:
        p = float(ticker.fast_info["last_price"])
        if p > 0:
            return p
    except Exception:
        pass
    h = ticker.history(period="5d")["Close"].dropna()
    return float(h.iloc[-1])


def fetch_gld_chain():
    gld = yf.Ticker("GLD")
    spot = _last_price(gld)
    today = dt.date.today()
    rows = []
    for exp in gld.options:
        days = (dt.date.fromisoformat(exp) - today).days
        if days < 1 or days > MAX_DAYS:
            continue
        try:
            ch = gld.option_chain(exp)
        except Exception as e:
            print(f"skip {exp}: {e}", file=sys.stderr)
            continue
        t_years = days / 365.0
        for df, typ in ((ch.calls, "C"), (ch.puts, "P")):
            sub = df[["strike", "openInterest", "impliedVolatility"]].fillna(0)
            for strike, oi, iv in sub.itertuples(index=False):
                rows.append({"strike": float(strike), "oi": float(oi),
                             "iv": float(iv), "typ": typ, "t_years": t_years})
    if not rows:
        raise RuntimeError("No option data fetched (Yahoo down? retry later)")
    return spot, pd.DataFrame(rows)


def fetch_spot_xau() -> float:
    """Spot gold USD/oz (matches broker XAUUSD charts).
    gold-api spot first; GC=F futures only as a last-resort fallback
    (futures trade ~$15-25 above spot, so spot is preferred)."""
    try:
        with urllib.request.urlopen("https://api.gold-api.com/price/XAU",
                                    timeout=10) as r:
            p = float(json.loads(r.read()).get("price", 0))
        if p > 100:
            return p
    except Exception as e:
        print(f"spot fetch failed, falling back to GC=F: {e}", file=sys.stderr)
    return _last_price(yf.Ticker("GC=F"))


def gld_to_xau_ratio(gld_spot: float) -> float:
    return fetch_spot_xau() / gld_spot


# ---------------- output ----------------
def write_csv(path, updated, spot_xau, ratio, net_bn, regime,
              flip_xau, pos_xau, neg_xau):
    lines = [
        f"UPDATED,{updated}",
        f"SPOT,{spot_xau:.2f}",
        f"RATIO,{ratio:.4f}",
        f"NET_GEX_BN,{net_bn:.3f}",
        f"REGIME,{regime}",
    ]
    if flip_xau is not None:
        lines.append(f"FLIP,{flip_xau:.1f}")
    for lvl, w in pos_xau:
        lines.append(f"POS,{lvl:.1f},{w:.2f}")
    for lvl, w in neg_xau:
        lines.append(f"NEG,{lvl:.1f},{w:.2f}")
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def tv_paste(pos_xau, neg_xau, flip_xau) -> str:
    p = ",".join(f"{l:.1f}" for l, _ in pos_xau)
    n = ",".join(f"{l:.1f}" for l, _ in neg_xau)
    f = f"{flip_xau:.1f}" if flip_xau is not None else ""
    return f"POS:{p}|NEG:{n}|FLIP:{f}"


def send_ntfy(topic, title, body):
    if not topic:
        return
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{topic}", data=body.encode("utf-8"),
            headers={"Title": title, "Tags": "chart_with_upwards_trend"})
        urllib.request.urlopen(req, timeout=15)
        print("ntfy sent")
    except Exception as e:
        print(f"ntfy failed: {e}", file=sys.stderr)


# ---------------- main ----------------
def main():
    spot_gld, chain = fetch_gld_chain()
    ratio = gld_to_xau_ratio(spot_gld)
    spot_xau = spot_gld * ratio

    per_strike = compute_gex(spot_gld, chain)
    net = float(per_strike["gex"].sum())
    net_bn = net / 1e9
    regime = "PINNING" if net > 0 else "SLIPPERY"
    flip = gamma_flip(per_strike, spot_gld)
    pos, neg = pick_walls(per_strike)

    flip_xau = flip * ratio if flip is not None else None
    pos_xau = [(k * ratio, w) for k, w in pos]
    neg_xau = [(k * ratio, w) for k, w in neg]

    updated = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    write_csv(CSV_PATH, updated, spot_xau, ratio, net_bn, regime,
              flip_xau, pos_xau, neg_xau)
    print(f"wrote {CSV_PATH}")

    paste = tv_paste(pos_xau, neg_xau, flip_xau)
    body_lines = [
        f"XAUUSD ~{spot_xau:.1f} | Net GEX {net_bn:+.2f}bn -> {regime}",
    ]
    if flip_xau is not None:
        body_lines.append(f"Flip: {flip_xau:.1f} "
                          f"({'above=pin' if spot_xau > flip_xau else 'below=slip'})")
    if pos_xau:
        body_lines.append("+GEX walls: " + ", ".join(f"{l:.1f}" for l, _ in pos_xau))
    if neg_xau:
        body_lines.append("-GEX pockets: " + ", ".join(f"{l:.1f}" for l, _ in neg_xau))
    body_lines.append(f"TV paste: {paste}")
    body = "\n".join(body_lines)
    print(body)
    send_ntfy(NTFY_TOPIC, f"Gold GEX {regime}", body)


if __name__ == "__main__":
    main()
