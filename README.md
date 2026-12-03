# Regime-aware factor exposures in Indian equities

Code for the paper *Regime-Aware Adaptive Estimation of Fama–French–Carhart Factor Exposures in Indian Equities: A Signal-Processing and Machine-Learning Framework* (Makwana, Joshi, Sah, Patel and Kshatriya).

## What is here

| Path | Purpose |
|---|---|
| `src/factor_pipeline.py` | Main pipeline: rolling OLS, EWMA and Kalman-filter exposure estimators, GMM volatility regimes, adaptive Laguerre–Kalman factor timing, GRS tests. |
| `src/prep_core.py` | Reads the CMIE Prowess parquet extract and the IIMA factor file into the pipeline's input format. |
| `src/robustness.py` | Referee checks: factor-by-factor decomposition of the Kalman gain (H2), hidden-Markov-model regimes, and regimes estimated on NIFTY 50. |
| `notebooks/Factor_Paper_Table3_Run.ipynb` | Google Colab notebook that produced the stock-level results. |
| `notebooks/Factor_Paper_Robustness_Run.ipynb` | Google Colab notebook for the robustness checks. |

## Data

* **CMIE Prowess dx** daily stock data (1993–2025). Licensed; it cannot be redistributed and is not in this repository. In our extract, `nse_returns` holds gross returns (P_t / P_t−1) rounded to about 1%; `prep_core.py` detects this and rebuilds daily returns from market capitalisation, falling back to the gross return on corporate-action days.
* **IIMA Indian Fama–French–Momentum library**, release 2025-12, daily survivorship-bias-adjusted factors and portfolios. Public: <https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/>
* **NIFTY 50** daily closes (robustness check only), from <https://www.niftyindices.com/>. If no NIFTY file is supplied, the robustness notebook falls back to Yahoo Finance (`^NSEI`), whose history starts in September 2007.

## Running

```bash
pip install -r requirements.txt
cd src
python factor_pipeline.py --demo                 # synthetic data, checks the code runs
python factor_pipeline.py --write-config my.json # template; edit paths and column names
python factor_pipeline.py --config my.json
```

The demo uses synthetic data, and nothing it prints may be reported. For the Colab route, open a notebook in Google Colab and follow the instructions in its first cell.

## Design notes

* All out-of-sample tests use filtered (not smoothed) states. Kalman noise variances, the number of regimes and the timing-rule hyperparameters are chosen on 1993–2008 data only.
* Regimes are refitted monthly on an expanding window. The regime for day *t* uses information up to day *t − 1*.
* Random seeds are fixed (`seed = 42`).
