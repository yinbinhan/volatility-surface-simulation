# Diffusion-Generated Volatility Surfaces for Option Hedging

Official implementation of the paper: [Diffusion Models for Dynamic Volatility Surface Generation and Data-Driven Hedging](https://arxiv.org/abs/2609.13402)

Research code for conditional simulation of daily SPX implied-volatility surfaces and their use in sparse, transaction-cost-aware option hedging.

## Repository map

| Path | Purpose |
|---|---|
| `shared_grid_preprocessing.py` | Convert raw SPX option quotes into daily 11 × 9 surfaces |
| `prepare_shared_grid_data.py` | Convert daily surfaces into rolling diffusion tensors |
| `adapted_sequential_diffusion/` | Adapted sequential diffusion implementation |
| `config/config.py` | Model, optimization, and sampling defaults |
| `train.py` | Base training, conditional sampling, and run metadata |
| `fine_tune.py` | Online LoRA fine-tuning |
| `fold_lora.py` | Merge LoRA weights into a plain diffusion checkpoint |
| `sample_lora.py` | Sample directly from a LoRA checkpoint |
| `hedging.py` | Instrument panels, LASSO solver, scenario adapters, and self-checks |
| `hedging_backtest_utils.py` | Model-neutral pricing and backtest utilities |
| `delta_surface.py` | Delta-grid interpolation and Black-Scholes marking |
| `implied_rate.py` | Put-call-parity net-carry estimator |
| `backtest_diffusion.py` | Diffusion, unhedged, delta, and delta-vega evaluation |
| `plot_surface_data.py` | Market-surface spread and arbitrage-diagnostic figures |
| `summarize_hedging_results.py` | Aggregate hedging metrics and tables |
| `plot_hedging_figures.py` | Hedging figures |
| `sanity_check.py` | Window-set and result diagnostics |
| `build_CD.py` | Build selected tables and figures from a local result bundle |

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
python implied_rate.py --self-check
python hedging.py --solver-self-check
python hedging.py --scenario-adapter-self-check
python hedging.py --backtest-self-check
python hedging.py --paper-output-self-check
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
python shared_grid_preprocessing.py \
  --data-root data/optionmetrics_spx_20000103_20230228 \
  --output-dir data/processed_shared_grid_11x9 \
  --self-check
~~~

### 2. Build 22-day rolling windows

~~~bash
python prepare_shared_grid_data.py \
  --processed-dir data/processed_shared_grid_11x9 \
  --output-dir data/shared_grid_iv_22 \
  --channel-mode iv \
  --seq-len 22 \
  --conditioning-length 21 \
  --self-check
~~~

### 3. Train the base model

~~~bash
python train.py \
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
python fine_tune.py \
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
python fold_lora.py \
  --in model_results/fine_tuning/FT_RUN/model-step-200.pt \
  --out model_results/fine_tuning/FT_RUN/model-step-200-folded.pt \
  --rank 8 \
  --alpha 16
~~~

## Hedging workflow

### 1. Estimate daily net carry

~~~bash
python implied_rate.py \
  --data-root data/optionmetrics_spx_20000103_20230228 \
  --start-year 2017 \
  --end-year 2022 \
  --out data/implied_rate.csv \
  --self-check
~~~

### 2. Run diffusion hedging

~~~bash
python backtest_diffusion.py \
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

## References

- Minshuo Chen, Renyuan Xu, Yumin Xu, and Ruixun Zhang. [*Diffusion Factor Models: Generating High-Dimensional Returns with Factor Structure*](https://arxiv.org/abs/2504.06566), 2025. [Upstream implementation](https://github.com/xuym/diffusion-factor-model).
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
