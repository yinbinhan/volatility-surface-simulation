# Diffusion-Generated Volatility Surfaces for Option Hedging

Official implementation of the paper: [Diffusion Models for Dynamic Volatility Surface Generation and Data-Driven Hedging](https://arxiv.org/abs/2609.13402)

Research code for conditional simulation of daily SPX implied-volatility surfaces and their use in sparse, transaction-cost-aware option hedging.

## Repository map

| Path | Contents |
|---|---|
| `adapted_sequential_diffusion/` | Adapted sequential diffusion model, LoRA fine-tuning, and `config.py` defaults |
| `hedging/` | Instrument panels, LASSO solver, backtest utilities, delta-grid marking, and put-call-parity net carry |
| `scripts/data/` | Convert raw SPX option quotes into daily 11 × 9 surfaces, surfaces into rolling windows, and joint windows into AD-Seq format |
| `scripts/diffusion/` | Base training, LoRA fine-tuning, LoRA folding, and sampling from a LoRA checkpoint |
| `scripts/hedging/` | Diffusion, unhedged, delta, and delta-vega backtests, result tables, and window diagnostics |
| `scripts/figures/` | Hedging, market-surface, and static-arbitrage figures |
| `scripts/joint/` | Joint IV and call-price AD-Seq training, sampling, Black-Scholes consistency evaluation, and figures |
| `adseq/` | Vendored AD-Seq package, unmodified (upstream commit in `adseq/UPSTREAM_COMMIT`) |
| `configs/` | AD-Seq run configs |
| `tests/` | CPU tests |

## Installation

Install a PyTorch build compatible with the local CUDA runtime, then:

~~~bash
git clone https://github.com/yinbinhan/volatility-surface-simulation.git
cd volatility-surface-simulation
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

## Tests

These checks run without data or checkpoints:

~~~bash
python -m hedging.implied_rate --self-check
python -m hedging.hedging --solver-self-check
python -m hedging.hedging --scenario-adapter-self-check
python -m hedging.hedging --backtest-self-check
python -m hedging.hedging --paper-output-self-check
python -m pip install pytest
python -m pytest tests
~~~

## Data

The SPX option data are licensed OptionMetrics data and are not included. Place them as:

~~~text
data/optionmetrics_spx_20000103_20230228/
  raw_options/
    spx_options_YYYY.csv.gz
  underlying/
    spx_secprd_YYYY.csv.gz
  vol_surface_delta_grid/
    spx_vsurfd_YYYY.csv.gz
~~~

## Diffusion workflow

### 1. Build daily surfaces

~~~bash
python scripts/data/shared_grid_preprocessing.py \
  --data-root data/optionmetrics_spx_20000103_20230228 \
  --output-dir data/processed_shared_grid_11x9 \
  --self-check
~~~

### 2. Build 22-day rolling windows

~~~bash
python scripts/data/prepare_shared_grid_data.py \
  --processed-dir data/processed_shared_grid_11x9 \
  --output-dir data/shared_grid_iv_22 \
  --channel-mode iv \
  --seq-len 22 \
  --conditioning-length 21 \
  --self-check
~~~

### 3. Train the base model

~~~bash
python scripts/diffusion/train.py \
  --data_path data/shared_grid_iv_22/shared_grid_30d_logiv_return.npy \
  --conditioning_path data/shared_grid_iv_22/shared_grid_30d_conditioning.npy \
  --conditioning_length 21 \
  --window_length 22 \
  --epochs 1000 \
  --seed 20260623 \
  --gpu 0
~~~

### 4. Fine-tune with the IV-based arbitrage reward

~~~bash
python scripts/diffusion/fine_tune.py \
  --checkpoint model_results/BASE_RUN/model-epoch-1000.pt \
  --data_path data/shared_grid_iv_22/shared_grid_30d_logiv_return.npy \
  --reward_mode iv_bs \
  --steps 200 \
  --batch_size 32 \
  --lr 1e-4 \
  --kl_weight 0.1 \
  --lora_rank 8 \
  --transition_chunk_size 50 \
  --grad_checkpoint 1 \
  --save_path ft_lora_final.pt \
  --save_every 25
~~~

Fold the LoRA checkpoint before backtesting:

~~~bash
python scripts/diffusion/fold_lora.py \
  --in model_results/fine_tuning/FT_RUN/model-step-200.pt \
  --out model_results/fine_tuning/FT_RUN/model-step-200-folded.pt \
  --rank 8 \
  --alpha 16
~~~

## Hedging workflow

### 1. Estimate daily net carry

~~~bash
python -m hedging.implied_rate \
  --data-root data/optionmetrics_spx_20000103_20230228 \
  --start-year 2017 \
  --end-year 2022 \
  --out data/implied_rate.csv \
  --self-check
~~~

### 2. Run diffusion hedging

~~~bash
python scripts/hedging/backtest_diffusion.py \
  --checkpoint model_results/BASE_RUN/model-epoch-1000.pt \
  --train-data data/shared_grid_iv_22/shared_grid_30d_logiv_return.npy \
  --processed-dir data/processed_shared_grid_11x9 \
  --prepared-dir data/processed_shared_grid_11x9 \
  --data-dir data/optionmetrics_spx_20000103_20230228 \
  --m0 1.1 \
  --n-scenarios 100 \
  --n-val 100 \
  --rate-table data/implied_rate.csv \
  --output results/diffusion_m1p1.csv
~~~

For the fine-tuned evaluation, pass the folded checkpoint. Add `--all-m0` to pool the six reference moneyness values and `--exclude-covid` for the COVID-excluded evaluation.

## Joint IV and call-price workflow

Joint generation of log implied volatility, relative call price C/S, and SPX log return, with a Black-Scholes consistency check of the generated surfaces.

~~~bash
python scripts/data/prepare_shared_grid_data.py \
  --processed-dir data/processed_shared_grid_11x9 \
  --output-dir data/joint_22 \
  --channel-mode paper \
  --seq-len 22 \
  --conditioning-length 21 \
  --self-check
python scripts/data/make_adseq_joint_data.py --src data/joint_22 --out data/joint_22_adseq
python scripts/joint/train.py --config configs/joint22.yaml
python scripts/joint/sample.py --ckpt runs/joint22/checkpoints/latest.pt --out runs/joint22/test_samples.npy
python scripts/joint/eval_bs_consistency.py --data data/joint_22_adseq --samples runs/joint22/test_samples.npy --out results/joint22
python scripts/joint/make_joint_figures.py --run runs/joint22 --data data/joint_22_adseq --out results/joint22
~~~

## References

- Haoyang Cao, Minshuo Chen, Yinbin Han, and Renyuan Xu. [*Diffusion Models for Adaptive Sequential Data Generation*](https://arxiv.org/abs/2606.06007), 2026.
- Rama Cont and Milena Vuletić. [*Data-driven hedging with generative models*](https://doi.org/10.1007/s10479-025-06867-3), *Annals of Operations Research*, 2025.

## License

The repository is released under the [MIT License](LICENSE).

## Citation

If you find this code useful, please cite:

```bibtex
@inproceedings{han2026diffusion,
  title={Diffusion Models for Dynamic Volatility Surface Generation and Data-Driven Hedging},
  author={Han, Yinbin and Zhang, Jack Yuxiang and Torres, Manuel and Acero, Fernando and Xu, Renyuan},
  booktitle={ACM International Conference on AI in Finance (ICAIF)},
  year={2026}
}
```
