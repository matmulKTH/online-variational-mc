# Efficient Online Variational Estimation via Monte Carlo Sampling

Reference implementation of **RMCVI (Recursive Monte Carlo Variational Inference)**, the online variational learning algorithm for state-space models introduced in:

> *Efficient Online Variational Estimation via Monte Carlo Sampling*
> M. Chagneux, M. Müller, P. Gloaguen, S. Le Corff, J. Olsson
> ICML 2026.

This repository contains the JAX implementation of RMCVI together with reproducible notebooks for the linear-Gaussian, chaotic-RNN and real-data (air quality) experiments of the paper.

## Installation

We recommend a fresh virtual environment (`venv` or `conda`).

```shell
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

### JAX

For CPU-only use:
```shell
pip install --upgrade "jax[cpu]"
```

For GPU (Linux only):
```shell
# CUDA 12
pip install --upgrade "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

### Remaining dependencies

```shell
pip install -r requirements.txt
```

## Repository layout

```
.
├── src/                          RMCVI implementation
│   ├── online_smoothing.py         online ELBO and score-gradient estimator (Algorithm 2 / 3)
│   ├── training.py                 training loop (SVITrainer), shared by all 3 experiments
│   ├── stats/                      HMM, Kalman, kernels, real-data HMM
│   ├── variational/                variational families and inference nets
│   └── utils/                      miscellaneous helpers, real-data loading
├── data/AirQualityUCI.csv        UCI Air Quality dataset (real-data experiment)
├── linear_gaussian.ipynb         linear-Gaussian experiment (Section 6.1)
├── chaotic_rnn.ipynb             chaotic-RNN experiment (Section 6.2)
└── real_data_air_quality.ipynb   real-data air-quality experiment
```

The three experiments share a single `SVITrainer` / `online_smoothing.py` implementation; experiment-specific behavior (which generative model, which parameter-recovery metric, whether observations are masked) is selected via constructor arguments rather than separate copies of the code.

## Reproducing the experiments

The three notebooks at the root are self-contained and run end-to-end.

- `linear_gaussian.ipynb` — RMCVI on the linear-Gaussian SSM (Section 6.1).
- `chaotic_rnn.ipynb` — RMCVI on the chaotic recurrent neural network (Section 6.2).
- `real_data_air_quality.ipynb` — RMCVI on the UCI Air Quality dataset, including an ESS diagnostic, a cumulative-RMSE comparison against an online LSTM baseline, and a demonstration of smoothing through a simulated sensor outage.

## ELBO and training modes

Several ELBO computation modes are exposed via the `elbo_mode` argument:

- `score,resampling,bptt_depth_2` — online ELBO and gradient using the score-function estimator with resampling and truncated backpropagation (depth 2). This is the main setting used in the paper. Removing `resampling` gives heavier updates with similar performance.
- `score,truncated,resampling,bptt_depth_2` — non-amortized setting with $G_{t-1} = 0$ (see Appendix).

Training modes via `training_mode`:

- `reset,<length>,<num_grad_steps>` — offline / batch mode; ELBO gradients are reset every `<length>` steps. The paper uses `<num_grad_steps>=1`.
- `streaming,<num_grad_steps>` or `streaming,<num_grad_steps>,difference` — online mode. The `difference` flag uses the update $\nabla(\mathcal{L}_t^\phi - \mathcal{L}_{t-1}^\phi)$ as in Algorithm 2 of the paper.

## License

MIT — see [LICENSE](LICENSE).

## Citation

```bibtex
@inproceedings{chagneux2026rmcvi,
  title     = {Efficient Online Variational Estimation via Monte Carlo Sampling},
  author    = {Chagneux, Mathis and M\"uller, Mathias and Gloaguen, Pierre and Le Corff, Sylvain and Olsson, Jimmy},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```
