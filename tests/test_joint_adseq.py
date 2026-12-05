"""Guards the joint AD-Seq data layout and date split, and the Black-Scholes consistency check."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "joint"))

from eval_bs_consistency import bs_call_over_s, evaluate  # noqa: E402

M_GRID = [0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4]
TAU_GRID = [1 / 365, 1 / 52, 2 / 52, 1 / 12, 1 / 6, 1 / 4, 1 / 2, 3 / 4, 1.0]


def test_consistency_errors_vanish_on_black_scholes_prices():
    rng = np.random.default_rng(0)
    sigma = rng.uniform(0.1, 0.6, size=(2, len(TAU_GRID), len(M_GRID)))
    dates = np.array(["2019-01-02", "2019-01-03"])
    table = {pd.Timestamp("2019-01-02"): 0.02}  # the second date falls back to r = 0
    tau = np.asarray(TAU_GRID)[None, :, None]
    m = np.asarray(M_GRID)[None, None, :]
    r = np.array([0.02, 0.0])[:, None, None]
    call = bs_call_over_s(sigma, m, tau, r)
    price_err, iv_err, valid, time_value = evaluate(np.log(sigma), call, dates, table, M_GRID, TAU_GRID)
    priced = call > 1e-6  # sigma passes through exp(log(.)); tinier prices amplify that rounding
    assert np.isfinite(price_err[priced]).all() and price_err[priced].max() < 1e-9
    identified = valid & (time_value >= 1e-4)
    assert identified.sum() > 0.5 * identified.size
    assert np.isfinite(iv_err[identified]).all() and iv_err[identified].max() < 1e-6


def test_joint_data_layout_and_date_split(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    targets = ["2018-06-16", "2018-06-20", "2018-07-01", "2023-02-28", "2023-03-01"]
    n, seq = len(targets), 22
    x = np.random.default_rng(1).normal(size=(n, seq, 3, len(TAU_GRID), len(M_GRID))).astype(np.float32)
    dates = np.array([[f"2000-01-{d + 1:02d}" for d in range(seq - 1)] + [t] for t in targets])
    np.save(src / "shared_grid_30d_logiv_call_return.npy", x)
    np.save(src / "shared_grid_30d_dates.npy", dates)
    meta = {"channels": ["log_iv", "call_mid_over_s", "log_return_broadcast"],
            "tau_grid": TAU_GRID, "moneyness_grid": M_GRID}
    (src / "shared_grid_30d_metadata.json").write_text(json.dumps(meta))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "data" / "make_adseq_joint_data.py"), "--src", str(src), "--out", str(out)],
                   check=True, capture_output=True)
    train, test = np.load(out / "train.npy"), np.load(out / "test.npy")
    assert train.shape == (1, seq, 297) and test.shape == (2, seq, 297)
    flat = x.reshape(n, seq, 297)
    assert np.array_equal(train[0], flat[0]) and np.array_equal(test, flat[[2, 3]])
    c, h, w = 2, 4, 7
    assert test[0, 5, c * 99 + h * 11 + w] == x[2, 5, c, h, w]
    assert list(np.load(out / "test_dates.npy")[:, -1]) == ["2018-07-01", "2023-02-28"]
