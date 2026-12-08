# Efficient Online Variational Estimation via Monte Carlo Sampling

Reference implementation of **RMCVI (Recursive Monte Carlo Variational Inference)**, the online variational learning algorithm for state-space models introduced in:

> *Efficient Online Variational Estimation via Monte Carlo Sampling*
> M. Chagneux, M. Müller, P. Gloaguen, S. Le Corff, J. Olsson
> [ICML 2026 proceedings](https://proceedings.mlr.press/v306/chagneux26a.html).

This repository contains the JAX implementation of RMCVI, a reproduction of the paper's chaotic-RNN Figure 4, and companion experiments for the linear-Gaussian and air-quality settings.

## Installation

We recommend a fresh virtual environment (`venv` or `conda`).

```shell
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For accelerator wheels, see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html). The CPU validation environment for this revision used JAX and jaxlib 0.10.2, Optax 0.2.8, and Haiku 0.0.17.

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
├── chaotic_rnn.ipynb             chaotic-RNN experiment (Section 6.2)
└── real_data_air_quality.ipynb   real-data air-quality experiment
```

All two notebooks use `src.training.SVITrainer` through the same interface with experiment-specific settings.

## Experiment coverage

Launch Jupyter from the repository root so the notebooks can import `src` and locate the data files.

| Notebook | Coverage |
| --- | --- |
| [Chaotic RNN](chaotic_rnn.ipynb) | The three panels of Figure 4 through step 50,000, including smoothing on a separate test sequence. The full run was checked against the curves in the published PDF. Set `FINAL_TIMESTEP` to `10_000` for a shorter check. |
| [Air quality](real_data_air_quality.ipynb) | Figure 5 experiment with the implementation choices below. The notebook simulates a CO sensor that keeps sending its last reading and scores one-step-ahead predictions on the five pollutant channels. |

### Air-quality implementation and results

The outage panel holds the CO reading from step 4600 through step 4700. Both models train on the corrupted stream and treat the held values as measurements. The RMCVI curve uses a backward smoother after fitting the stream, and the dashed LSTM curve shows one-step-ahead predictions. RMCVI's reconstruction RMSE is 0.3011 on the 97 recorded CO targets inside this outage.

| Method | Final cumulative forecast RMSE |
| --- | ---: |
| RMCVI | 0.4984 |
| Online LSTM | 0.4952 |
| OVSMC, bundled reference | 0.5318 |
| Published RMCVI, approximate endpoint from Figure 5(b) | 0.4864 |

The bundled OVSMC array contains cumulative scores for the filled-series evaluation.

### Dataset attribution

Saverio Vito (2008), *Air Quality*, UCI Machine Learning Repository. [Dataset citation and terms](https://doi.org/10.24432/C59K5F). UCI lists the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The air-quality notebook preprocesses the bundled CSV at runtime.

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
