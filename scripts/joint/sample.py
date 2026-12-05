"""Generate sequences from a checkpoint.

    python scripts/sample.py --ckpt runs/x/checkpoints/latest.pt --out samples.npy [--num_samples 1024]
        [--steps 50] [--eta 0] [--horizon H] [--prefix_path P.npy --prefix_len k] [--raw_weights]
        [--fp32] [--no_compile]

On CUDA the denoising step runs in bf16 and is compiled into a CUDA graph unless disabled.

Samples are returned in data units (the stored normalization is inverted). With a prefix, row ``i``
of the output continues row ``i mod n`` of the prefix file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from adseq.config import RunConfig  # noqa: E402
from adseq.data import load_sequences  # noqa: E402
from adseq.generate import generate  # noqa: E402
from adseq.trainer import model_from_state  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num_samples", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--eta", type=float, default=None)
    p.add_argument("--solver", choices=["dpmpp2m", "ddim"], default=None)
    p.add_argument("--horizon", type=int, default=None, help="generated positions (default: training length)")
    p.add_argument("--prefix_path", type=str, default=None)
    p.add_argument("--prefix_len", type=int, default=None)
    p.add_argument("--raw_weights", action="store_true", help="use raw instead of EMA weights")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--fp32", action="store_true", help="disable bf16 autocast (CUDA uses bf16 by default)")
    p.add_argument("--no_compile", action="store_true", help="disable the CUDA-graph denoising step")
    args = p.parse_args(argv)

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    ckpt = Path(args.ckpt).resolve()
    state = torch.load(ckpt, map_location="cpu", weights_only=True)  # read once: latest.pt may be replaced
    sc = RunConfig.from_dict(state["config"]).sample
    use_ema = sc.use_ema and not args.raw_weights
    model, schedule, normalizer, cfg = model_from_state(state, use_ema=use_ema, device=device)

    num = sc.num_samples if args.num_samples is None else args.num_samples
    bs = sc.batch_size if args.batch_size is None else args.batch_size
    steps = sc.steps if args.steps is None else args.steps
    eta = sc.eta if args.eta is None else args.eta
    solver = sc.solver if args.solver is None else args.solver
    if eta > 0 and solver != "ddim":
        p.error("--eta > 0 requires --solver ddim")
    seed = sc.seed if args.seed is None else args.seed
    prefix_path = sc.prefix_path if args.prefix_path is None else args.prefix_path
    k = (sc.prefix_len if args.prefix_len is None else args.prefix_len) if prefix_path else 0
    train_len = state["data"]["shape"][1]
    horizon = sc.horizon if args.horizon is None else args.horizon
    if horizon is None:
        horizon = train_len - k

    if num < 1 or bs < 1 or steps < 1 or horizon < 0:
        p.error("num_samples, batch_size and steps must be positive and horizon non-negative")
    if prefix_path and k <= 0:
        p.error("--prefix_len must be positive when a prefix file is given")
    if args.prefix_len and not prefix_path:
        p.error("--prefix_len requires --prefix_path")
    if normalizer.mode == "per_position" and k + horizon > train_len:
        p.error(f"per_position normalization covers {train_len} positions; prefix + horizon = {k + horizon}")

    prefix_all = None
    if prefix_path:
        seqs = load_sequences(prefix_path)
        if k > seqs.shape[1]:
            p.error(f"--prefix_len {k} exceeds the {seqs.shape[1]} positions in {prefix_path}")
        prefix_all = normalizer.transform(seqs[:, :k])

    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for start in range(0, num, bs):
        n = min(bs, num - start)
        prefix = None
        if prefix_all is not None:
            idx = torch.arange(start, start + n) % prefix_all.shape[0]
            prefix = prefix_all[idx].to(device)
        x = generate(model, schedule, cfg.diffusion.parameterization, horizon=horizon,
                     batch_size=None if prefix is not None else n, prefix=prefix, steps=steps, eta=eta,
                     generator=g, device=device, solver=solver, compile=cuda and not args.no_compile,
                     autocast_dtype=torch.bfloat16 if cuda and not args.fp32 else None)
        out.append(normalizer.inverse(x).cpu())
    samples = torch.cat(out).numpy()
    if samples.shape[-1] == 1:
        samples = samples[..., 0]
    np.save(args.out, samples)
    meta = {"ckpt": str(ckpt), "weights": "ema" if use_ema else "raw",
            "bf16": cuda and not args.fp32, "compiled": cuda and not args.no_compile,
            "num_samples": num, "steps": steps, "solver": solver, "eta": eta, "horizon": horizon,
            "prefix_path": prefix_path,
            "prefix_len": k if prefix_path else 0, "seed": seed, "shape": list(samples.shape)}
    Path(str(args.out) + ".json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
