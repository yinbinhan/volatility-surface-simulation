"""Figures and pooled numbers for a joint (log-IV, C/S, return) AD-Seq run.

Data: realized test targets (window target day). AD-Seq: one-step-ahead samples; row s*n + j continues
test window j. Errors: price |c - C_BS(sigma)/S| and IV |IV(c) - sigma| (eval_bs_consistency formulas),
r = put-call-parity carry from the rate table; grid read from the data's info.json.

    python scripts/joint/make_joint_figures.py --run runs/joint22 --data data/joint_22_adseq --out results/joint22
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Rectangle

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_bs_consistency import node_errors, node_median
from hedging.implied_rate import load_rate_table, rate_lookup

COVID = (pd.Timestamp("2020-02-13"), pd.Timestamp("2020-07-21"))


def plot_heatmaps(panels, m, tau, title, col_names, kind, path):
    """2x2 per-node heatmaps: rows price / IV error, columns col_names; panels[col][row] is (n_tau, n_m)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
    row_names = ["price error" + (" |c − C_BS(σ)/S| / c" if kind == "rel" else " |c − C_BS(σ)/S|"),
                 "IV error" + (" |IV(c) − σ| / σ" if kind == "rel" else " |IV(c) − σ|")]
    for i in range(2):
        mats = [panels[j][i] for j in range(2)]
        vals = np.concatenate([x[np.isfinite(x)].ravel() for x in mats])
        pos = vals[vals > 0]
        vmax = vals.max()
        vmin = max(pos.min(), vmax * 1e-10) if pos.size else 1e-12  # color floor; annotations stay exact
        use_log = vmax / vmin > 100
        norm = LogNorm(vmin=vmin, vmax=vmax) if use_log else Normalize(vmin=0, vmax=vmax)
        for j in range(2):
            ax = axes[i, j]
            x = mats[j]
            show = np.where(np.isfinite(x), np.maximum(x, vmin) if use_log else x, np.nan)
            cmap = plt.get_cmap("viridis").copy()
            cmap.set_bad("lightgray")
            im = ax.imshow(show, origin="lower", aspect="auto", cmap=cmap, norm=norm)
            for (a, b), v in np.ndenumerate(x):
                if np.isfinite(v):
                    rgba = im.cmap(im.norm(show[a, b]))
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    ax.text(b, a, f"{v:.1e}" if (v < 1e-2 or v >= 100) else f"{v:.3f}", ha="center",
                            va="center", fontsize=6.5, color="black" if lum > 0.5 else "white")
                else:
                    ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, hatch="///",
                                           edgecolor="gray", linewidth=0))
            ax.set_xticks(range(len(m)), [f"{v:.2f}" for v in m], fontsize=8)
            ax.set_yticks(range(len(tau)), [f"{v:.3g}" for v in tau], fontsize=8)
            ax.set_xlabel("moneyness K/S")
            ax.set_ylabel("maturity τ (years)")
            ax.set_title(f"{col_names[j]} — {row_names[i]}", fontsize=10)
        fig.colorbar(im, ax=axes[i, :], shrink=0.9, label=("log scale, floor at 1e-10 x max" if use_log else "linear scale"))
    fig.suptitle(title + "\n(median per node; hatched gray = undefined for > 50% of entries)", fontsize=11)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def stats(e, mask):
    v = e[np.broadcast_to(mask, e.shape) & np.isfinite(e)]
    return {"mean": float(v.mean()), "median": float(np.median(v)), "n": int(v.size)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run dir with test_samples.npy and metrics.jsonl")
    p.add_argument("--data", required=True, help="adseq data dir with test.npy, test_dates.npy, info.json")
    p.add_argument("--out", required=True)
    p.add_argument("--rate-table", default="data/implied_rate.csv")
    p.add_argument("--day0", default="2019-03-04", help="first of the three consecutive test days in the surface plots")
    a = p.parse_args()
    run, data, out = Path(a.run), Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((data / "info.json").read_text())
    mg, tg = np.array(info["moneyness_grid"]), np.array(info["tau_grid"])
    shape = tuple(info["grid_shape"])
    test = np.load(data / "test.npy")[:, -1].reshape(-1, 3, *shape).astype(np.float64)
    dates = np.load(data / "test_dates.npy")[:, -1]
    gen = np.load(run / "test_samples.npy", mmap_mode="r")[:, -1].reshape(-1, 3, *shape).astype(np.float64)
    n = test.shape[0]
    if gen.shape[0] % n:
        raise ValueError(f"{gen.shape[0]} samples is not a multiple of {n} test windows")
    k = gen.shape[0] // n
    table = load_rate_table(Path(a.rate_table))
    ru = {d: rate_lookup(table, pd.Timestamp(str(d))) for d in np.unique(dates)}
    r_test = np.array([ru[d] for d in dates])[:, None, None]
    r_gen = r_test[np.arange(gen.shape[0]) % n]
    M, T = mg[None, None, :], tg[None, :, None]
    E = {"Data": node_errors(np.exp(test[:, 0]), test[:, 1], M, T, r_test),
         "AD-Seq": node_errors(np.exp(gen[:, 0]), gen[:, 1], M, T, r_gen)}
    near = (tg[:, None] >= 1 / 12 - 1e-12) & (np.abs(mg[None, :] - 1.0) <= 0.1 + 1e-12)
    every = np.ones(shape, bool)

    # pooled absolute errors and nonpositive prices
    pooled = {}
    for name, x in (("Data", test), ("AD-Seq", gen)):
        pa, ia = E[name]["abs"]
        pooled[name] = {"price_abs": {"all": stats(pa, every), "near_money": stats(pa, near)},
                        "iv_abs": {"all": stats(ia, every), "near_money": stats(ia, near)},
                        "frac_price_le_0": {"all": float((x[:, 1] <= 0).mean()),
                                            "near_money": float((x[:, 1][:, near] <= 0).mean())},
                        "frac_no_iv": float(np.isnan(ia).mean())}
    (out / "pooled_abs.json").write_text(json.dumps(pooled, indent=2))
    print(json.dumps(pooled))

    # loss curve
    rec = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if '"loss"' in l]
    steps = np.array([r["step"] for r in rec])
    loss = np.array([r["loss"] for r in rec])
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(steps, loss, lw=0.6, alpha=0.5, label="logged loss")
    w = 20
    if len(loss) > w:
        ax.plot(steps[w - 1:], np.convolve(loss, np.ones(w) / w, mode="valid"), lw=1.6, label=f"moving average ({w} logs)")
    ax.set_yscale("log"); ax.set_xlabel("optimizer step"); ax.set_ylabel("training loss")
    ax.set_title(f"AD-Seq joint training loss ({run.name})"); ax.grid(alpha=0.3); ax.legend()
    fig.savefig(out / "joint_loss.png", dpi=200); plt.close(fig)

    # 3D surfaces: realized vs AD-Seq, three consecutive test days
    j0 = int(np.searchsorted(dates.astype(str), a.day0))
    if j0 + 3 > n:
        raise ValueError(f"--day0 {a.day0} leaves fewer than three test days")
    Mg, Tg = np.meshgrid(mg, tg)
    for ch, label, fname in ((0, "implied volatility", "joint_samples_iv.png"), (1, "call price C/S", "joint_samples_price.png")):
        fig = plt.figure(figsize=(15, 8.6), constrained_layout=True)
        rows = (("Realized", test), ("AD-Seq (one-step-ahead sample)", gen))
        surf = lambda x, d: np.exp(x[j0 + d, 0]) if ch == 0 else x[j0 + d, 1]
        vals = [surf(x, d) for _, x in rows for d in range(3)]
        zmin, zmax = min(v.min() for v in vals), max(v.max() for v in vals)
        for i, (rn, x) in enumerate(rows):
            for d in range(3):
                ax = fig.add_subplot(2, 3, 3 * i + d + 1, projection="3d")
                ax.plot_surface(Mg, Tg, surf(x, d), cmap="viridis" if ch == 0 else "plasma", vmin=zmin, vmax=zmax,
                                edgecolor="none")
                ax.set_zlim(zmin, zmax); ax.set_xlabel("moneyness"); ax.set_ylabel("maturity"); ax.view_init(25, -60)
                ax.set_title(f"{rn}\n{dates[j0 + d]}", fontsize=10)
        fig.suptitle(f"SPX {label}: realized vs AD-Seq on three consecutive test days", fontsize=12)
        fig.savefig(out / fname, dpi=200); plt.close(fig)

    # per-surface mean absolute error by test date and its distribution
    t = pd.to_datetime([str(d) for d in dates])
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    for i, q in enumerate(("price |C/S − C_BS(σ)/S|", "IV |IV(C) − σ|")):
        per = {name: np.nanmean(E[name]["abs"][i].reshape(E[name]["abs"][i].shape[0], -1), axis=1)
               for name in ("Data", "AD-Seq")}
        g = per["AD-Seq"].reshape(k, n)
        axes[i, 0].plot(t, per["Data"], color="gray", lw=0.9, label=f"Data (mean {np.nanmean(per['Data']):.4f})")
        axes[i, 0].plot(t, np.nanmean(g, axis=0), color="C0", lw=0.9,
                        label=f"AD-Seq, mean of {k} samples (mean {np.nanmean(g):.4f})")
        axes[i, 0].fill_between(t, np.nanpercentile(g, 5, axis=0), np.nanpercentile(g, 95, axis=0), color="C0",
                                alpha=0.2, lw=0)
        axes[i, 0].axvspan(*COVID, color="red", alpha=0.1)
        axes[i, 0].set_ylabel("mean absolute error per surface"); axes[i, 0].set_title(f"{q} by test date")
        axes[i, 0].legend(fontsize=8)
        allv = np.concatenate([per["Data"], per["AD-Seq"]])
        allv = allv[np.isfinite(allv)]
        bins = np.linspace(allv.min(), allv.max(), 50)
        for name, col in (("Data", "gray"), ("AD-Seq", "C0")):
            axes[i, 1].hist(per[name][np.isfinite(per[name])], bins=bins, density=True, alpha=0.5, color=col, label=name)
        axes[i, 1].set_xlabel("per-surface mean absolute error"); axes[i, 1].set_ylabel("density")
        axes[i, 1].set_title(f"{q}: distribution over surfaces"); axes[i, 1].legend()
    fig.suptitle("Black–Scholes consistency of the joint (IV, price) surfaces: data vs AD-Seq (r = put–call-parity carry)")
    fig.savefig(out / "joint_consistency_days.png", dpi=200); plt.close(fig)

    # per-node median error heatmaps
    for kind in ("abs", "rel"):
        plot_heatmaps([[node_median(e) for e in E[nm][kind]] for nm in ("Data", "AD-Seq")], mg, tg,
                      f"Joint run {run.name}: data ({n} test windows) vs AD-Seq ({gen.shape[0]} one-step-ahead test samples)",
                      ["Data (test)", "AD-Seq (generated)"], kind, out / f"joint_heat_{kind}.png")


if __name__ == "__main__":
    main()
