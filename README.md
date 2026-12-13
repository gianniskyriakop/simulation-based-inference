# Simulation-based inference with normalizing flows

**How much can we trust the uncertainty a neural network reports?** A conditional normalizing flow learns to infer parameters from simulated observations. Three experiments test its answers against an exact posterior, the shape of a reconstructed signal and the frequency with which its intervals contain the truth.

[01 · Linear regression](notebooks/01_linear_regression.ipynb) · [02 · Gravitational waves](notebooks/02_gravitational_waves.ipynb) · [03 · Model validation](notebooks/03_model_validation.ipynb)

## How often did a 90% interval contain the true value?

For 500 simulated signals, the flow's nominal 90% time intervals contained the injected coalescence time **81.0%** of the time. When the measurement noise doubled, coverage fell to **49.4%**. The typical timing error grew while the intervals got slightly narrower.

![Coverage curves for log amplitude and coalescence time. Both fall below the ideal diagonal, especially when test noise doubles.](figures/coverage.png)

| Parameter | Matched noise | Double noise SD | Change in coverage |
| --- | ---: | ---: | ---: |
| Log amplitude | 351/500 · 70.2% | 214/500 · 42.8% | −27.4 percentage points |
| Coalescence time | 405/500 · 81.0% | 247/500 · 49.4% | −31.6 percentage points |

Each pair shares the same parameters and noise realisation. Only the noise scale changes. One flow trained with a pool of 8,000 noisy waveforms produced 512 posterior draws per observation. The shaded regions show pointwise 95% Wilson intervals. [Notebook 03](notebooks/03_model_validation.ipynb) also estimates uncertainty on the paired differences with a bootstrap.

These results describe one fitted model and marginal coverage averaged over its prior. The simulated noise is independent and Gaussian. Real detector data have a different noise structure.

## Why start with a straight line?

A line can look convincing even when its parameter uncertainties are wrong. For this symmetric grid, a bounded uniform prior and known Gaussian noise give exact, truncated normal posteriors for the slope and intercept. This provides a direct check on both PyMC's No-U-Turn Sampler and the neural estimate.

![Twenty measurements and a fitted line, followed by slope and intercept distributions. The flow is wider than PyMC and the exact density.](figures/regression.png)

| Baseline 95% interval width | Exact | PyMC | Neural flow |
| --- | ---: | ---: | ---: |
| Slope | 0.1444 | 0.1393 | 0.2255 |
| Intercept | 0.0877 | 0.0881 | 0.1609 |

The neural slope interval was **1.56 times** the exact width in the baseline. With five very precise measurements, that ratio grew to **9.40**. [Notebook 01](notebooks/01_linear_regression.ipynb) derives the reference distribution, checks four MCMC chains and compares six designs that vary the number of observations, noise, prior bounds and measurement range.

## Why check the reconstructed waveform?

The second experiment uses a simplified, noiseless gravitational-wave model with 321 frequency bins from 20 to 40 Hz. Log amplitude sets the envelope and coalescence time controls the phase. The flow learns from 2,000 simulated examples and produces 10,000 parameter draws for the illustrated signal.

![A clean injected waveform and the flow's shifted reconstruction, with oscillating residuals and a two-dimensional posterior plot.](figures/waveform.png)

The injected time was 468.00 ms. The flow median was 471.89 ms. At 30 Hz that **3.89 ms** difference shifts the phase by about **0.73 radians**, enough to explain the oscillating residuals. The pointwise median waveform had a relative L2 error of 65.38%.

[Notebook 02](notebooks/02_gravitational_waves.ipynb) uses the flow's parameter medians to initialise bounded least squares. The local fit recovered 468.00 ms in this clean example. That check uses the known forward model and improves the point estimate. The separate noisy experiment above tests whether the neural uncertainty estimates are reliable.

## Run the notebooks

The notebooks include saved outputs and can be read directly on GitHub. Each runs independently and generates its own synthetic data. The saved runs used Python 3.12 on CPU.

```bash
git clone https://github.com/gianniskyriakop/simulation-based-inference.git
cd simulation-based-inference
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. For a CPU-only PyTorch installation on Linux or Windows, run `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu` before installing the requirements.

Open a notebook and select **Run All Cells**. Each run retrains its models and refreshes the corresponding PNG in [figures](figures/). Save the notebook to retain the inline plots. The code fixes random seeds and limits PyTorch to one CPU thread. Small numerical differences across systems can change the early-stopping epoch and the estimates.

## Methods and attribution

This project reimplements the regression and waveform experiments from [katetheod's Simulation-Based Inference with Normalizing Flows](https://github.com/katetheod/simulation-based-inference-normalizing-flows/tree/13331bd9b43494b67a85ec63b452c510147a56ec), under the [MIT license](LICENSE). The new implementation gives each simulated line independent noise, matches the bounded prior across methods, checks waveform residuals with local refinement and adds the paired noise-shift study. All figures come from the runs saved here.

- [sbi](https://github.com/sbi-dev/sbi) and [Zuko](https://github.com/probabilists/zuko) implement neural posterior estimation and conditional masked autoregressive flows.
- [PyMC](https://github.com/pymc-devs/pymc) and [ArviZ](https://github.com/arviz-devs/arviz) provide sampling and chain diagnostics.
- [Masked Autoregressive Flow for Density Estimation](https://arxiv.org/abs/1705.07057) explains the density estimator used in the notebooks.
