"""Flatten 3-channel shared-grid windows to adseq format (N, 22, 3*99) and split by target date.

Channels: log implied volatility, smoothed market call mid C/S, SPX log return (broadcast over the grid).
Train: target date <= 2018-06-16. Test: target date in [2018-07-01, 2023-02-28].
Feature index = channel * 99 + tau_idx * 11 + m_idx (layout N,S,C,H=tau,W=moneyness).
"""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--src", default="data/joint_22")
p.add_argument("--out", default="data/joint_22_adseq")
a = p.parse_args()
src = Path(a.src)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
x = np.load(src / "shared_grid_30d_logiv_call_return.npy")  # (N, 22, 3, 9, 11)
dates = np.load(src / "shared_grid_30d_dates.npy")  # (N, 22)
meta = json.loads((src / "shared_grid_30d_metadata.json").read_text())
assert meta["channels"] == ["log_iv", "call_mid_over_s", "log_return_broadcast"], meta["channels"]
N, S, C, H, W = x.shape
assert (C, H, W) == (3, len(meta["tau_grid"]), len(meta["moneyness_grid"])), x.shape
assert dates.shape == (N, S), dates.shape
flat = x.reshape(N, S, C * H * W).astype(np.float32)
target = dates[:, -1]
train = target <= "2018-06-16"
test = (target >= "2018-07-01") & (target <= "2023-02-28")
np.save(out / "train.npy", flat[train])
np.save(out / "test.npy", flat[test])
np.save(out / "test_dates.npy", dates[test])
info = {"source": str(src), "channels": meta["channels"], "grid_shape": [H, W],
        "moneyness_grid": meta["moneyness_grid"], "tau_grid": meta["tau_grid"],
        "feature_index": "channel*99 + tau_idx*11 + m_idx", "n_train": int(train.sum()),
        "n_test": int(test.sum()), "train_last_target": str(sorted(target[train])[-1]),
        "test_first_target": str(sorted(target[test])[0]), "test_last_target": str(sorted(target[test])[-1])}
(out / "info.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info))
