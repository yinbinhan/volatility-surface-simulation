"""Black-Scholes round-trip consistency of jointly generated (log-IV, C/S) surfaces.

(a) price error  |C_BS(sigma) / S - c| / c          (generated IV priced by BS vs generated price)
(b) IV error     |IV(c) - sigma| / sigma            (generated price inverted vs generated IV)

Relative call price on moneyness m = K/S (Black-Scholes formula with S = 1):
    c = N(d1) - m exp(-r tau) N(d2),  d1 = (-ln m + (r + sigma^2/2) tau) / (sigma sqrt(tau)).
r is the put-call-parity net carry from data/implied_rate.csv (implied_rate.rate_lookup, default 0),
the same convention as backtest_diffusion.py / hedging_backtest_utils._bs_price.
IV(c) is inverted by bisection on [1e-4, 5]; a price outside the no-arbitrage range
((1 - m e^{-r tau})_+, 1) has no implied volatility and is counted as invalid.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hedging.implied_rate import load_rate_table, rate_lookup

LO, HI, ITERS = 1e-4, 5.0, 100
TV_MIN = 1e-4


def bs_call_over_s(sigma, m, tau, r):
    sq = np.sqrt(tau)
    d1 = (-np.log(m) + (r + 0.5 * sigma**2) * tau) / (sigma * sq)
    d2 = d1 - sigma * sq
    return ndtr(d1) - m * np.exp(-r * tau) * ndtr(d2)


def implied_vol(c, m, tau, r):
    lower = np.maximum(1.0 - m * np.exp(-r * tau), 0.0)
    valid = (c > lower) & (c < 1.0)
    lo = np.full(c.shape, LO)
    hi = np.full(c.shape, HI)
    for _ in range(ITERS):  # BS call price is increasing in sigma
        mid = 0.5 * (lo + hi)
        up = bs_call_over_s(mid, m, tau, r) < c
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    iv = 0.5 * (lo + hi)
    valid &= (iv > 1.01 * LO) & (iv < 0.99 * HI)
    return np.where(valid, iv, np.nan), valid


def node_errors(sig, c, m, tau, r):
    """Absolute and relative BS round-trip errors per node: {"abs": (price, iv), "rel": (price, iv)}."""
    iv, _ = implied_vol(c, m, tau, r)
    pa = np.abs(bs_call_over_s(sig, m, tau, r) - c)
    pos = c > 0
    ia = np.abs(iv - sig)
    return {"abs": (pa, ia), "rel": (np.where(pos, pa / np.where(pos, c, 1.0), np.nan), ia / sig)}


def node_median(e):
    """Median over surfaces per node; NaN where more than half of the entries are undefined."""
    med = np.nanmedian(e, axis=0)
    med[np.isnan(e).mean(axis=0) > 0.5] = np.nan
    return med


def summarize(e):
    finite = np.isfinite(e)
    n_drop = int((~finite).sum())
    e = e[finite]
    if e.size == 0:
        return {"n": 0, "n_nonfinite_dropped": n_drop}
    return {"n": int(e.size), "n_nonfinite_dropped": n_drop, "median": float(np.median(e)), "mean": float(np.mean(e)),
            "p95": float(np.percentile(e, 95)), "p99": float(np.percentile(e, 99))}


def evaluate(log_iv, call, dates, r_table, m_grid, tau_grid):
    """log_iv, call: (n, 9, 11) with axes (tau, moneyness); dates: (n,) target dates."""
    tau = np.asarray(tau_grid)[None, :, None]
    m = np.asarray(m_grid)[None, None, :]
    r = np.array([rate_lookup(r_table, pd.Timestamp(str(d))) for d in dates])[:, None, None]
    sigma = np.exp(log_iv)
    pos = call > 0  # relative price error is defined for positive prices only
    price_err = np.where(pos, np.abs(bs_call_over_s(sigma, m, tau, r) - call) / np.where(pos, call, 1.0), np.nan)
    iv, valid = implied_vol(call, m, tau, r)
    iv_err = np.abs(iv - sigma) / sigma
    time_value = call - np.maximum(1.0 - m * np.exp(-r * tau), 0.0)
    return price_err, iv_err, valid, time_value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", help="adseq samples (M, 22, 297); row i continues test row i mod n_test")
    p.add_argument("--data", required=True, help="adseq data dir with test.npy, test_dates.npy, info.json")
    p.add_argument("--rate-table", default="data/implied_rate.csv")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = Path(a.data)
    info = json.loads((d / "info.json").read_text())
    test = np.load(d / "test.npy")
    dates = np.load(d / "test_dates.npy")[:, -1]
    table = load_rate_table(Path(a.rate_table))
    mg, tg = info["moneyness_grid"], info["tau_grid"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = {"data_test": (test[:, -1], dates)}  # training-format test targets (price channel as built)
    if a.samples:
        s = np.load(a.samples)
        sets["generated"] = (s[:, -1], dates[np.arange(s.shape[0]) % test.shape[0]])
    res, arrays = {}, {}
    for name, (x, dt) in sets.items():
        x = x.reshape(-1, 3, *info["grid_shape"]).astype(np.float64)
        pe, ie, valid, tv = evaluate(x[:, 0], x[:, 1], dt, table, mg, tg)
        near = (np.asarray(tg)[:, None] >= 1 / 12 - 1e-12) & (np.abs(np.asarray(mg)[None, :] - 1.0) <= 0.1 + 1e-12)
        near = np.broadcast_to(near, pe.shape)
        ident = tv >= TV_MIN  # sigma identifiable from the price: time value above float32 resolution
        res[name] = {"price_rel_err": summarize(pe), "iv_rel_err": summarize(ie),
                     "near_money": {"price_rel_err": summarize(pe[near]), "iv_rel_err": summarize(ie[near])},
                     "time_value_ge_1e-4": {"frac_nodes": float(ident.mean()),
                                            "price_rel_err": summarize(pe[ident]), "iv_rel_err": summarize(ie[ident])},
                     "frac_no_implied_vol": float(1 - valid.mean()),
                     "price_rel_err_median_by_node": np.nanmedian(pe, axis=0).round(6).tolist(),
                     "iv_rel_err_median_by_node": np.nanmedian(ie, axis=0).round(6).tolist()}
        arrays[name] = (pe.ravel(), ie.ravel())
        np.savez_compressed(out / f"{name}_errors.npz", price_rel_err=pe, iv_rel_err=ie, valid=valid)
    res["grid"] = {"axes": "[tau_idx][m_idx]", "tau_grid": tg, "moneyness_grid": mg}
    (out / "bs_consistency.json").write_text(json.dumps(res, indent=2))
    for k in sets:
        print(k, json.dumps({q: res[k][q] for q in ("price_rel_err", "iv_rel_err", "frac_no_implied_vol", "near_money", "time_value_ge_1e-4")}))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, j, title in zip(axes, (0, 1), ("price: |C_BS(σ)/S − c| / c", "IV: |IV(c) − σ| / σ")):
            for name, (pe, ie) in arrays.items():
                e = np.sort((pe, ie)[j][np.isfinite((pe, ie)[j])])
                e = np.clip(e, 1e-8, None)
                ax.step(e, 1 - np.arange(e.size) / e.size, where="post", label=name)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title)
            ax.set_xlabel("relative error x"); ax.set_ylabel("P(error > x)"); ax.grid(alpha=0.3)
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(out / "bs_consistency_ccdf.png", dpi=200)
    except ImportError:
        print("matplotlib unavailable; figure skipped")


if __name__ == "__main__":
    main()
