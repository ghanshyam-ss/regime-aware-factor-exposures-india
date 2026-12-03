#!/usr/bin/env python3
"""
factor_pipeline.py
==================
Estimation pipeline for the paper
  "Regime-Aware Adaptive Estimation of Fama-French-Carhart Factor Exposures
   in Indian Equities: A Signal-Processing and Machine-Learning Framework"

It produces every number needed for Tables 1-4 and the GRS tests, from
  * CMIE Prowess dx daily prices, market cap and volume (long format)
  * CMIE Prowess annual financials (book equity)
  * IIMA daily Fama-French-Momentum factors
  * NIFTY 50 daily closes

Usage
-----
  pip install numpy pandas scipy scikit-learn pyarrow      # required
  pip install hmmlearn                                     # optional (HMM regimes)

  python factor_pipeline.py --write-config config.json     # write a template, then edit it
  python factor_pipeline.py --config config.json           # run on your data
  python factor_pipeline.py --demo                         # synthetic smoke test only

The --demo mode generates SYNTHETIC data to check that the code runs.
Its output must never be reported in the paper.

Outputs (in out_dir)
--------------------
  results.md           all tables, formatted to paste into the paper
  table1_baseline.csv  table2_estimators.csv  table3_regimes.csv
  table4_timing.csv    grs_tests.csv          regimes_hmm.csv (if hmmlearn)
  sanity.txt           unit / alignment checks (read this first)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.mixture import GaussianMixture

FACTORS = ["MKT", "SMB", "HML", "WML"]
K_REG = 1 + len(FACTORS)  # intercept + 4 factors

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    # ---- file paths (.parquet or .csv) ----
    "prices_path": "data/prowess_daily.parquet",
    "fin_path": "data/prowess_annual.parquet",
    "factors_path": "data/iima_daily_factors.csv",
    "nifty_path": "data/nifty50.csv",
    "out_dir": "out",
    # ---- column names in YOUR files (edit these) ----
    "price_cols": {
        "code": "co_code",
        "date": "co_stkdate",
        "close": "nse_closing_price",   # must be split/bonus adjusted if ret_source == "close"
        "ret": "nse_returns",           # used only if ret_source == "ret"
        "mcap": "nse_market_cap",
        "volume": ["nse_traded_qty", "bse_traded_qty"],
    },
    "ret_source": "ret",        # "ret" = use Prowess return column, "close" = compute from adjusted close
    "ret_unit": "percent",      # unit of the Prowess return column: "percent" or "decimal"
    "date_format": "%Y%m%d",    # null for ISO dates
    "fin_cols": {"code": "co_code", "fy_end": "co_finance_date", "book_equity": "net_worth"},
    "fin_lag_months": 6,        # accounting data usable 6 months after fiscal year end
    "factor_cols": {"date": "Date", "MKT": "MF-RF", "SMB": "SMB", "HML": "HML", "WML": "WML", "RF": "RF"},
    "factor_unit": "percent",   # IIMA publishes percent
    "factor_date_format": None,
    "nifty_cols": {"date": "Date", "close": "Close"},
    "nifty_date_format": None,
    # ---- sample ----
    "sample_start": "1993-10-01",
    "train_end": "2008-12-31",
    "sample_end": "2023-03-31",
    "table1_start": "2000-01-01",
    # ---- universe filters ----
    "min_trade_days_per_week": 3,
    "microcap_pct": 10,
    # ---- estimators ----
    "windows": [63, 250, 500],
    "baseline_window": 250,
    "min_obs_frac": 0.8,
    "ewma_halflife": 63,
    "kf_mle_max_stocks": 1000,
    "kf_burn": 20,
    "kf_prior_days": 25,       # strength of the Kalman prior, in days of data
    "eval_burn": 250,          # a stock enters the evaluation after 250 valid days
    # ---- regimes ----
    "regime_k_candidates": [2, 3, 4],
    "regime_vol_window": 21,
    "regime_min_history_days": 500,
    # ---- factor timing ----
    "timing_factors": ["WML", "HML", "SMB", "MKT"],
    "costs_bps": [10, 25, 50],
    "main_cost_bps": 25,
    "alf_grid": {"n": [10, 20, 40, 80], "m": [3, 5, 9], "G": [50, 200, 500, 1000, 2000]},
    "vm_window": 126,
    "vm_cap": 2.0,
    # ---- GRS portfolios ----
    "form_month": 9,           # size/BM portfolios formed at end-September (Indian fiscal alignment)
    "seed": 42,
}

LOG: list[str] = []


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.append(line)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def read_any(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(p)
    return pd.read_csv(p)


def to_dates(s: pd.Series, fmt) -> pd.Series:
    if fmt:
        return pd.to_datetime(s.astype(str).str.slice(0, 8) if "%Y%m%d" == fmt else s.astype(str), format=fmt)
    return pd.to_datetime(s)


def load_factors(cfg) -> pd.DataFrame:
    c = cfg["factor_cols"]
    df = read_any(cfg["factors_path"])
    out = pd.DataFrame({k: pd.to_numeric(df[v], errors="coerce") for k, v in c.items() if k != "date"})
    out.index = to_dates(df[c["date"]], cfg["factor_date_format"])
    out = out.sort_index()
    out = out[~out.index.duplicated()]
    if cfg["factor_unit"] == "percent":
        out = out / 100.0
    out = out.loc[cfg["sample_start"]:cfg["sample_end"]].dropna()
    return out


def load_prices(cfg, dates: pd.DatetimeIndex):
    c = cfg["price_cols"]
    vol_cols = c["volume"] if isinstance(c["volume"], list) else [c["volume"]]
    need = [c["code"], c["date"], c["mcap"]] + vol_cols
    need += [c["close"]] if cfg["ret_source"] == "close" else [c["ret"]]
    df = read_any(cfg["prices_path"])[need].copy()
    df["date"] = to_dates(df[c["date"]], cfg["date_format"])
    df["code"] = df[c["code"]]
    df["mcap"] = pd.to_numeric(df[c["mcap"]], errors="coerce")
    df["volume"] = sum(pd.to_numeric(df[v], errors="coerce").fillna(0.0) for v in vol_cols)
    df = df.drop_duplicates(["code", "date"]).sort_values(["code", "date"])
    if cfg["ret_source"] == "close":
        px = pd.to_numeric(df[c["close"]], errors="coerce")
        df["ret"] = px.groupby(df["code"]).pct_change(fill_method=None)
    else:
        df["ret"] = pd.to_numeric(df[c["ret"]], errors="coerce")
        if cfg["ret_unit"] == "percent":
            df["ret"] = df["ret"] / 100.0
    df = df[df["date"].isin(dates)]
    R = df.pivot(index="date", columns="code", values="ret").reindex(dates)
    M = df.pivot(index="date", columns="code", values="mcap").reindex(dates)
    V = df.pivot(index="date", columns="code", values="volume").reindex(dates)
    # Guard against gross returns or percent returns slipping through
    med = np.nanmedian(np.abs(R.values))
    if med > 0.5:
        raise ValueError(f"Median |daily return| = {med:.3f}. Returns look like gross price relatives or percent. "
                         "Check ret_source / ret_unit.")
    return R, M, V


def load_book(cfg, dates: pd.DatetimeIndex, codes) -> pd.DataFrame:
    c = cfg["fin_cols"]
    df = read_any(cfg["fin_path"])[[c["code"], c["fy_end"], c["book_equity"]]].copy()
    df.columns = ["code", "fy_end", "be"]
    df["fy_end"] = to_dates(df["fy_end"], cfg["date_format"])
    df["be"] = pd.to_numeric(df["be"], errors="coerce")
    df["avail"] = df["fy_end"] + pd.DateOffset(months=cfg["fin_lag_months"])
    df = df.dropna().sort_values(["code", "avail"]).drop_duplicates(["code", "avail"], keep="last")
    wide = df.pivot(index="avail", columns="code", values="be")
    idx = wide.index.union(dates)
    wide = wide.reindex(idx).sort_index().ffill().reindex(dates)
    return wide.reindex(columns=codes)


def load_nifty(cfg, dates) -> pd.Series:
    c = cfg["nifty_cols"]
    df = read_any(cfg["nifty_path"])
    s = pd.Series(pd.to_numeric(df[c["close"]], errors="coerce").values,
                  index=to_dates(df[c["date"]], cfg["nifty_date_format"])).sort_index()
    s = s[~s.index.duplicated()]
    return s.reindex(dates).ffill()


# ---------------------------------------------------------------------------
# Universe construction (Section III.2)
# ---------------------------------------------------------------------------
def build_universe(cfg, R, M, V, B) -> pd.DataFrame:
    traded = (V.fillna(0) > 0) & R.notna()
    freq = traded.astype(float).rolling(250, min_periods=120).mean().shift(1)
    freq_ok = freq >= cfg["min_trade_days_per_week"] / 5.0

    years = R.index.year
    mc_year = M.groupby(years).mean()
    thr = mc_year.quantile(cfg["microcap_pct"] / 100.0, axis=1)
    ok_year = mc_year.ge(thr, axis=0)
    ok_prev = ok_year.shift(1)
    ok_prev.iloc[0] = ok_year.iloc[0]          # first year: no prior year available
    ok_prev = ok_prev.fillna(False).astype(bool)
    size_ok = pd.DataFrame(ok_prev.loc[years].values, index=R.index, columns=R.columns)

    book_ok = B > 0
    mask = freq_ok & size_ok & book_ok & R.notna()
    log(f"Universe: {R.shape[1]} stocks; mean eligible stocks/day = {mask.sum(axis=1).mean():.0f}")
    return mask


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def nw_se_mean(x: np.ndarray, lags: int = 5) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    e = x - x.mean()
    s = e @ e / T
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / T
    return math.sqrt(s / T)


def perf_stats(r: pd.Series, pos: pd.Series | None = None) -> dict:
    r = r.dropna()
    ann = 252
    mu, sd = r.mean(), r.std(ddof=1)
    down = np.sqrt(np.mean(np.minimum(r.values, 0.0) ** 2))
    wealth = (1 + r).cumprod()
    mdd = (wealth / wealth.cummax() - 1).min()
    out = {
        "ann_return_pct": mu * ann * 100,
        "ann_vol_pct": sd * math.sqrt(ann) * 100,
        "sharpe": mu / sd * math.sqrt(ann) if sd > 0 else np.nan,
        "sortino": mu / down * math.sqrt(ann) if down > 0 else np.nan,
        "max_dd_pct": mdd * 100,
    }
    if pos is not None:
        p = pos.reindex(r.index)
        years = len(r) / ann
        out["turnover_pa"] = p.diff().abs().sum() / years
    return out


def deflated_sharpe(r_test: np.ndarray, sr_trials: np.ndarray, n_trials: int) -> float:
    """Bailey & Lopez de Prado (2014). Returns DSR = P(true SR > SR0). p-value = 1 - DSR."""
    r = np.asarray(r_test, float)
    r = r[np.isfinite(r)]
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    if n_trials > 1:
        emc = 0.5772156649
        v = np.var(sr_trials, ddof=1)
        sr0 = math.sqrt(v) * ((1 - emc) * stats.norm.ppf(1 - 1 / n_trials)
                              + emc * stats.norm.ppf(1 - 1 / (n_trials * math.e)))
    else:
        sr0 = 0.0
    denom = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(T - 1) / denom))


def grs_test(Rex: np.ndarray, F: np.ndarray) -> dict:
    """Gibbons, Ross & Shanken (1989). Rex: T x N excess returns; F: T x L factors."""
    T, N = Rex.shape
    L = F.shape[1]
    X = np.column_stack([np.ones(T), F])
    Bh, *_ = np.linalg.lstsq(X, Rex, rcond=None)
    E = Rex - X @ Bh
    a = Bh[0]
    Sig = E.T @ E / (T - L - 1)
    mu = F.mean(0)
    Om = np.cov(F, rowvar=False, ddof=1).reshape(L, L)
    stat = (T / N) * ((T - N - L) / (T - L - 1)) * (a @ np.linalg.solve(Sig, a)) / (1 + mu @ np.linalg.solve(Om, mu))
    p = 1 - stats.f.cdf(stat, N, T - N - L)
    return {"GRS": stat, "p_value": p, "mean_abs_alpha_pct_pa": np.mean(np.abs(a)) * 252 * 100,
            "T": T, "N": N, "L": L}


# ---------------------------------------------------------------------------
# Estimators (Sections III.3 - III.5)
# ---------------------------------------------------------------------------
def rolling_ols_stock(X, y, N, min_obs):
    """Rolling OLS for one stock using cumulative sums. Returns b (T,k), r2 (T,), t (T,k)."""
    T, k = X.shape
    v = ~np.isnan(y)
    Xv = X * v[:, None]
    yv = np.where(v, y, 0.0)

    def wsum(a):
        c = np.cumsum(a, axis=0)
        out = c.copy()
        out[N:] -= c[:-N]
        return out

    XX = wsum(Xv[:, :, None] * Xv[:, None, :])
    Xy = wsum(Xv * yv[:, None])
    yy = wsum(yv ** 2)
    sy = wsum(yv)
    n = wsum(v.astype(float))
    b = np.full((T, k), np.nan)
    r2 = np.full(T, np.nan)
    tt = np.full((T, k), np.nan)
    ok = n >= min_obs
    if not ok.any():
        return b, r2, tt
    XXo = XX[ok] + 1e-14 * np.eye(k)
    bo = np.linalg.solve(XXo, Xy[ok][..., None])[..., 0]
    ssr = yy[ok] - 2 * np.einsum("tj,tj->t", bo, Xy[ok]) + np.einsum("tj,tjk,tk->t", bo, XXo, bo)
    sst = yy[ok] - sy[ok] ** 2 / n[ok]
    s2 = ssr / (n[ok] - k)
    dinv = np.diagonal(np.linalg.inv(XXo), axis1=1, axis2=2)
    b[ok] = bo
    r2[ok] = 1 - ssr / sst
    tt[ok] = bo / np.sqrt(np.maximum(dinv * s2[:, None], 1e-300))
    return b, r2, tt


class EvalStore:
    """Collects predictive errors on the evaluation sample for each estimator."""

    def __init__(self, Y: np.ndarray, ev: np.ndarray):
        self.Y = Y
        self.ev = ev                      # boolean rows in evaluation period
        self.Yev = Y[ev]
        self.err = {}                     # name -> (Tev, S) float32 predictive errors
        self.fit_sse = {}                 # name -> in-sample (filtered) SSE and SST
        self.bmkt = {}

    def add(self, name, pred, fit, bmkt_pred):
        pe = (self.Yev - pred[self.ev]).astype(np.float32)
        self.err[name] = pe
        fe = self.Yev - fit[self.ev]
        m = np.isfinite(fe)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ybar = np.nanmean(np.where(m, self.Yev, np.nan), axis=0)
        sst = np.nansum(np.where(m, (self.Yev - ybar) ** 2, np.nan))
        self.fit_sse[name] = 1 - np.nansum(fe[m] ** 2) / sst
        bm = bmkt_pred[self.ev]
        self.bmkt[name] = float(np.nanmean(np.where(np.isfinite(pe), bm, np.nan)))


def run_rolling(X, Y, N, min_frac, store: EvalStore | None, name: str, keep_baseline=False):
    T, S = Y.shape
    pred = np.full((T, S), np.nan, np.float32)
    fit = np.full((T, S), np.nan, np.float32)
    bmkt = np.full((T, S), np.nan, np.float32)
    base = None
    if keep_baseline:
        base = {"r2": np.full((T, S), np.nan, np.float32),
                "t": np.full((T, S, K_REG), np.nan, np.float32),
                "b": np.full((T, S, K_REG), np.nan, np.float32)}
    for j in range(S):
        y = Y[:, j]
        if np.isfinite(y).sum() < N * min_frac:
            continue
        b, r2, tt = rolling_ols_stock(X, y, N, int(N * min_frac))
        bprev = np.vstack([np.full((1, K_REG), np.nan), b[:-1]])
        pred[:, j] = np.einsum("tk,tk->t", X, bprev)
        fit[:, j] = np.einsum("tk,tk->t", X, b)
        bmkt[:, j] = bprev[:, 1]
        if keep_baseline:
            base["r2"][:, j] = r2
            base["t"][:, j] = tt
            base["b"][:, j] = b
    if store is not None:
        store.add(name, pred, fit, bmkt)
    return base


def run_ewma(X, Y, halflife, store: EvalStore, name: str):
    T, S = Y.shape
    k = X.shape[1]
    lam = 0.5 ** (1.0 / halflife)
    A = np.zeros((S, k, k))
    c = np.zeros((S, k))
    neff = np.zeros(S)
    pred = np.full((T, S), np.nan, np.float32)
    fit = np.full((T, S), np.nan, np.float32)
    bmkt = np.full((T, S), np.nan, np.float32)
    ridge = 1e-12 * np.eye(k)
    xx = X[:, :, None] * X[:, None, :]
    for t in range(T):
        x = X[t]
        ok = neff >= halflife
        if ok.any():
            b = np.linalg.solve(A[ok] + ridge, c[ok][..., None])[..., 0]
            pred[t, ok] = b @ x
            bmkt[t, ok] = b[:, 1]
        y = Y[t]
        v = np.isfinite(y)
        A *= lam
        c *= lam
        neff *= lam
        A[v] += xx[t]
        c[v] += x * y[v][:, None]
        neff[v] += 1
        ok2 = v & (neff >= halflife)
        if ok2.any():
            b2 = np.linalg.solve(A[ok2] + ridge, c[ok2][..., None])[..., 0]
            fit[t, ok2] = b2 @ x
    store.add(name, pred, fit, bmkt)


def kf_pass(X, Y, q, qmult, P0t, b0, burn, store_out=False):
    """
    Kalman filter run on all stocks at once.
    Q_i = R_i * diag(q)  (common signal-to-noise ratios, stock-specific noise R_i),
    so R_i can be concentrated out of the likelihood.
    Returns concentrated log-likelihood and, optionally, predictions/fits.
    """
    T, S = Y.shape
    k = X.shape[1]
    b = np.tile(b0, (S, 1)).astype(float)
    P = np.tile(P0t, (S, 1, 1)).astype(float)
    started = np.zeros(S, bool)
    nobs = np.zeros(S, int)
    slogF = np.zeros(S)
    sv2F = np.zeros(S)
    cnt = np.zeros(S)
    diag = np.arange(k)
    if store_out:
        pred = np.full((T, S), np.nan, np.float32)
        fit = np.full((T, S), np.nan, np.float32)
        bmkt = np.full((T, S), np.nan, np.float32)
    for t in range(T):
        x = X[t]
        y = Y[t]
        v = np.isfinite(y)
        new = v & ~started
        if new.any():
            b[new] = b0
            P[new] = P0t
            started |= new
        qt = q * (qmult[t] if qmult is not None else 1.0)
        P[:, diag, diag] += qt[None, :] * started[:, None]
        yhat = b @ x
        if store_out:
            pred[t, started] = yhat[started]
            bmkt[t, started] = b[started, 1]
        if v.any():
            Pu = P[v]
            Px = np.einsum("sij,j->si", Pu, x)
            F = Px @ x + 1.0
            e = y[v] - yhat[v]
            K = Px / F[:, None]
            b[v] += K * e[:, None]
            Pu -= K[:, :, None] * Px[:, None, :]
            P[v] = 0.5 * (Pu + np.transpose(Pu, (0, 2, 1)))
            nobs[v] += 1
            idx = np.flatnonzero(v)
            use = nobs[idx] > burn
            iu = idx[use]
            slogF[iu] += np.log(F[use])
            sv2F[iu] += e[use] ** 2 / F[use]
            cnt[iu] += 1
            if store_out:
                fit[t, v] = b[v] @ x
    m = cnt > 0
    Rhat = sv2F[m] / cnt[m]
    ll = -0.5 * np.sum(cnt[m] * (np.log(2 * np.pi) + np.log(Rhat) + 1) + slogF[m])
    if store_out:
        return ll, pred, fit, bmkt
    return ll


def fit_kf(X, Y, tr_rows, cfg, qmult=None, regime_flag=None):
    """Maximum-likelihood estimation of q (and regime multiplier kappa) on the training period."""
    rng = np.random.default_rng(cfg["seed"])
    Ytr = Y[tr_rows]
    nob = np.isfinite(Ytr).sum(0)
    cand = np.flatnonzero(nob >= 500)
    if len(cand) > cfg["kf_mle_max_stocks"]:
        cand = rng.choice(cand, cfg["kf_mle_max_stocks"], replace=False)
    Ytr = Ytr[:, cand]
    Xtr = X[tr_rows]
    k = X.shape[1]
    XX = Xtr[:250].T @ Xtr[:250]
    P0t = np.linalg.inv(XX) * (250.0 / cfg["kf_prior_days"])
    b0 = np.zeros(k)
    b0[1] = 1.0
    use_regime = regime_flag is not None

    def unpack(th):
        q = np.concatenate([[0.0], np.exp(th[:k - 1])])
        qm = np.exp(th[-1] * regime_flag[tr_rows]) if use_regime else None
        return q, qm

    def obj(th):
        q, qm = unpack(th)
        return -kf_pass(Xtr, Ytr, q, qm, P0t, b0, cfg["kf_burn"])

    th0 = np.log(np.full(k - 1, 0.1))
    if use_regime:
        th0 = np.append(th0, 0.0)
    log(f"  KF MLE on {Ytr.shape[1]} stocks x {Ytr.shape[0]} days ({'regime' if use_regime else 'constant'} Q)")
    res = optimize.minimize(obj, th0, method="Nelder-Mead",
                            options={"maxiter": 800, "xatol": 1e-3, "fatol": 1e-2})
    q = np.concatenate([[0.0], np.exp(res.x[:k - 1])])
    kappa = float(res.x[-1]) if use_regime else 0.0
    log(f"  KF q = {np.round(q[1:], 5).tolist()}, kappa = {kappa:.3f}, converged = {res.success}")
    return q, kappa, P0t, b0



def cached_fit_kf(X, Y, tr, cfg, key, regime_flag=None):
    """fit_kf with an optional JSON cache (cfg['kf_cache']), so a crashed run need not redo the MLE."""
    path = cfg.get("kf_cache")
    store = {}
    if path and os.path.exists(path):
        store = json.loads(Path(path).read_text())
    if key in store:
        d = store[key]
        log(f"  KF parameters ({key}) loaded from cache: q = {np.round(d['q'][1:], 5).tolist()}, kappa = {d['kappa']:.3f}")
        return np.array(d["q"]), d["kappa"], np.array(d["P0t"]), np.array(d["b0"])
    q, kappa, P0t, b0 = fit_kf(X, Y, tr, cfg, regime_flag=regime_flag)
    if path:
        store[key] = {"q": q.tolist(), "kappa": kappa, "P0t": P0t.tolist(), "b0": b0.tolist()}
        Path(path).write_text(json.dumps(store))
    return q, kappa, P0t, b0

# ---------------------------------------------------------------------------
# Regimes (Section III.6)
# ---------------------------------------------------------------------------
def regime_features(nifty: pd.Series, win: int) -> pd.DataFrame:
    r = np.log(nifty).diff()
    vol = r.rolling(win).std() * math.sqrt(252)
    return pd.DataFrame({"r": r, "vol": vol}).dropna()


def fit_sorted_gmm(Z: np.ndarray, K: int, seed: int):
    gm = GaussianMixture(K, covariance_type="full", n_init=3, random_state=seed).fit(Z)
    order = np.argsort(gm.means_[:, 1])          # ascending volatility
    remap = np.empty(K, int)
    remap[order] = np.arange(K)
    return gm, remap


def build_regimes(cfg, nifty, dates):
    feats = regime_features(nifty, cfg["regime_vol_window"])
    tr = feats.loc[:cfg["train_end"]]
    bics = {}
    for K in cfg["regime_k_candidates"]:
        gm = GaussianMixture(K, covariance_type="full", n_init=3, random_state=cfg["seed"]).fit(tr.values)
        bics[K] = gm.bic(tr.values)
    K = min(bics, key=bics.get)
    log(f"Regimes: BIC by K = { {k: round(v, 1) for k, v in bics.items()} } -> K = {K}")

    # Expanding-window monthly refits; label at date t uses features up to and including t.
    lab_close = pd.Series(np.nan, index=feats.index)
    months = feats.index.to_period("M").unique()
    min_hist = cfg["regime_min_history_days"]
    for mth in months:
        in_m = feats.index.to_period("M") == mth
        start = feats.index[in_m][0]
        hist = feats.loc[feats.index < start]
        if len(hist) < min_hist:
            continue
        gm, remap = fit_sorted_gmm(hist.values, K, cfg["seed"])
        lab_close[in_m] = remap[gm.predict(feats.loc[in_m].values)]
    lab_close = lab_close.reindex(dates)
    lab_prior = lab_close.shift(1)               # regime for day t known at close of t-1

    hmm_table = None
    try:
        from hmmlearn.hmm import GaussianHMM
        hm = GaussianHMM(K, covariance_type="full", n_iter=300, random_state=cfg["seed"]).fit(tr.values)
        order = np.argsort(hm.means_[:, 1])
        A = hm.transmat_[np.ix_(order, order)]
        hmm_table = pd.DataFrame(A, index=[f"from_{i}" for i in range(K)], columns=[f"to_{i}" for i in range(K)])
        hmm_table["expected_duration_days"] = 1 / (1 - np.diag(A))
    except ImportError:
        log("hmmlearn not installed: HMM transition table skipped")
    return lab_close, lab_prior, K, bics, feats, hmm_table


# ---------------------------------------------------------------------------
# Adaptive Laguerre and modified Kalman trend filters (Section III.7)
# ---------------------------------------------------------------------------
def adaptive_laguerre(p: np.ndarray, n: int, m: int) -> np.ndarray:
    T = len(p)
    out = np.empty(T)
    L0 = L1 = L2 = L3 = p[0]
    alpha = 0.5
    a_hist, d_hist = [], []
    out[0] = p[0]
    for t in range(1, T):
        d = abs(p[t] - out[t - 1])
        d_hist.append(d)
        win = d_hist[-n:]
        hh, ll = max(win), min(win)
        if hh - ll > 0:
            a_hist.append((d - ll) / (hh - ll))
            alpha = float(np.median(a_hist[-m:]))
        g = 1 - alpha
        L0n = alpha * p[t] + g * L0
        L1n = -g * L0n + L0 + g * L1
        L2n = -g * L1n + L1 + g * L2
        L3n = -g * L2n + L2 + g * L3
        L0, L1, L2, L3 = L0n, L1n, L2n, L3n
        out[t] = (L0 + 2 * L1 + 2 * L2 + L3) / 6
    return out


def modified_kalman(p: np.ndarray, G: float) -> np.ndarray:
    T = len(p)
    out = np.empty(T)
    kf, velo = p[0], 0.0
    out[0] = kf
    a = math.sqrt(2 * G / 1e4)
    g = G / 1e4
    for t in range(1, T):
        d = p[t] - kf
        smooth = kf + d * a
        velo = velo + g * d
        kf = smooth + velo
        out[t] = kf
    return out


def timed_returns(f: pd.Series, pos: pd.Series, cost: float) -> pd.Series:
    """pos[t] is decided at close t and earns f[t+1]."""
    held = pos.shift(1).fillna(0.0)
    return held * f - cost * held.diff().abs().fillna(held.abs())


# ---------------------------------------------------------------------------
# Test portfolios for GRS
# ---------------------------------------------------------------------------
def portfolio_returns(R, W, groups_by_period, n_groups):
    res = np.full((len(R.index), n_groups), np.nan)
    Rv = R.values
    Wv = W.values
    for rows, g in groups_by_period:
        G1 = np.zeros((len(g), n_groups))
        ok = g >= 0
        G1[np.flatnonzero(ok), g[ok]] = 1.0
        r = Rv[rows]
        w = Wv[rows]
        valid = np.isfinite(r) & np.isfinite(w) & (w > 0)
        num = np.where(valid, w * r, 0.0) @ G1
        den = np.where(valid, w, 0.0) @ G1
        with np.errstate(invalid="ignore", divide="ignore"):
            res[rows] = np.where(den > 0, num / den, np.nan)
    return pd.DataFrame(res, index=R.index, columns=range(n_groups))


def quintile(x: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    q = np.full(len(x), -1)
    xe = x[eligible]
    if len(xe) < 25:
        return q
    bps = np.quantile(xe, [0.2, 0.4, 0.6, 0.8])
    q[eligible] = np.searchsorted(bps, xe, side="right")
    return q


def build_test_portfolios(cfg, R, M, B, mask):
    dates = R.index
    Wprev = M.shift(1)
    mvals, bvals, ev = M.values, B.values, mask.values
    # Size x B/M, formed annually at end of form_month
    fm = [i for i in range(len(dates) - 1)
          if dates[i].month == cfg["form_month"] and dates[i + 1].month != cfg["form_month"]]
    per = []
    for a, fd in enumerate(fm):
        end = fm[a + 1] if a + 1 < len(fm) else len(dates) - 1
        el = ev[fd] & (mvals[fd] > 0) & (bvals[fd] > 0)
        sq = quintile(np.log(np.where(el, mvals[fd], 1.0)), el)
        bq = quintile(np.where(el, bvals[fd] / np.where(el, mvals[fd], 1.0), 0.0), el)
        g = np.where((sq >= 0) & (bq >= 0), sq * 5 + bq, -1)
        per.append((np.arange(fd + 1, end + 1), g))
    size_bm = portfolio_returns(R, Wprev, per, 25)
    # Size x momentum (12-2), formed monthly
    lr = np.log1p(R.fillna(0.0).clip(lower=-0.99)).values
    cs = np.vstack([np.zeros((1, lr.shape[1])), np.cumsum(lr, 0)])
    vc = np.vstack([np.zeros((1, lr.shape[1])), np.cumsum(R.notna().values, 0)])
    me = [i for i in range(252, len(dates) - 1) if dates[i].month != dates[i + 1].month]
    per = []
    for a, fd in enumerate(me):
        end = me[a + 1] if a + 1 < len(me) else len(dates) - 1
        mom = cs[fd - 21 + 1] - cs[fd - 252 + 1]
        nval = vc[fd - 21 + 1] - vc[fd - 252 + 1]
        el = ev[fd] & (mvals[fd] > 0) & (nval >= 200)
        sq = quintile(np.log(np.where(el, mvals[fd], 1.0)), el)
        mq = quintile(mom, el)
        g = np.where((sq >= 0) & (mq >= 0), sq * 5 + mq, -1)
        per.append((np.arange(fd + 1, end + 1), g))
    size_mom = portfolio_returns(R, Wprev, per, 25)
    return size_bm, size_mom


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------
def md_table(df: pd.DataFrame, floatfmt="{:.2f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for v in row.values:
            if isinstance(v, (float, np.floating)):
                cells.append("—" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run(cfg, demo=False):
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(cfg["seed"])
    t0 = time.time()
    if demo:
        log("*** DEMO MODE: SYNTHETIC DATA. NOTHING HERE MAY BE REPORTED IN THE PAPER. ***")

    # ---------------- Load ----------------
    fac = load_factors(cfg)
    dates = fac.index
    R, M, V = load_prices(cfg, dates)
    B = load_book(cfg, dates, R.columns)
    nifty = load_nifty(cfg, dates)
    log(f"Loaded {len(dates)} days ({dates[0].date()} to {dates[-1].date()}), {R.shape[1]} stocks")

    sanity = []
    sanity.append(f"Median |stock daily return| = {np.nanmedian(np.abs(R.values)):.4f} (expect ~0.01-0.02)")
    sanity.append(f"Mean MKT factor = {fac['MKT'].mean() * 100:.4f}% per day; sd = {fac['MKT'].std() * 100:.3f}% "
                  "(expect sd ~1-2%; if ~100x larger, factor_unit is wrong)")

    mask = build_universe(cfg, R, M, V, B)
    Ydf = R.sub(fac["RF"], axis=0).where(mask)
    Y = Ydf.values.astype(float)
    # free memory: volume is only needed for the universe; keep R, M, B in float32 for the GRS portfolios
    del Ydf, V
    R = R.astype(np.float32); M = M.astype(np.float32); B = B.astype(np.float32)
    gc.collect()
    X = np.column_stack([np.ones(len(dates)), fac[FACTORS].values])
    ev = np.asarray(dates > pd.Timestamp(cfg["train_end"]))
    tr = ~ev

    # ---------------- Regimes ----------------
    lab_close, lab_prior, K, bics, feats, hmm_table = build_regimes(cfg, nifty, dates)
    high = K - 1
    high_prior = (lab_prior == high).astype(float).fillna(0.0).values

    # ---------------- Estimators ----------------
    store = EvalStore(Y, ev)
    base = None
    for N in cfg["windows"]:
        log(f"Rolling OLS, window {N}")
        kb = N == cfg["baseline_window"]
        res = run_rolling(X, Y, N, cfg["min_obs_frac"], store, f"Rolling OLS, {N} days", keep_baseline=kb)
        if kb:
            base = res
    # Table 1 is computed here, right after the baseline, so the large rolling arrays can be freed (memory).
    # ---------------- Table 1: corrected baseline ----------------
    bmask = (dates >= pd.Timestamp(cfg["table1_start"]))
    i0 = int(np.argmax(bmask))              # bmask is a contiguous block of rows, so slice (a view, no copy)
    r2 = base["r2"][i0:]
    tt = base["t"][i0:]
    bb = base["b"][i0:]
    r2v = r2[np.isfinite(r2)]
    daily = pd.Series(np.nanmean(r2, axis=1), index=dates[bmask]).dropna()
    annual = daily.groupby(daily.index.year).mean()
    sig = np.abs(tt) > 1.96
    valid_w = np.isfinite(tt[..., 0])
    sig_share = [np.sum(sig[..., j] & valid_w) / valid_w.sum() * 100 for j in range(K_REG)]
    sig_among = np.array(sig_share) / np.sum(sig_share) * 100
    e_base = store.err[f"Rolling OLS, {cfg['baseline_window']} days"]
    yhat_b = store.Yev - e_base
    m_ = np.isfinite(yhat_b) & np.isfinite(store.Yev)
    corr = np.corrcoef(yhat_b[m_], store.Yev[m_])[0, 1]
    mean_b = np.array([np.nanmean(bb[..., j]) for j in range(K_REG)])
    med_mkt = float(np.nanmedian(bb[..., 1]))
    labels = ["Intercept", "MKT", "SMB", "HML", "WML"]
    t1 = pd.DataFrame([
        ("Mean stock-level R² (in-window)", f"{r2v.mean():.3f}"),
        (f"Range of cross-sectional average R², {daily.index[0].year}–{daily.index[-1].year}",
         f"{daily.min():.3f} – {daily.max():.3f}"),
        ("Year of peak average R²", f"{int(annual.idxmax())} ({annual.max():.3f})"),
        ("Share of stock-windows with R² in 0.1–0.3 / above 0.6 (%)",
         f"{np.mean((r2v >= 0.1) & (r2v <= 0.3)) * 100:.1f} / {np.mean(r2v > 0.6) * 100:.1f}"),
        ("Correlation of predicted (β̂ₜ₋₁·fₜ) and actual excess returns", f"{corr:.3f}"),
        ("Share of stock-windows significant, abs(t) > 1.96 (%): " + " / ".join(labels),
         " / ".join(f"{s:.1f}" for s in sig_share)),
        ("Share among significant coefficients (%): " + " / ".join(labels),
         " / ".join(f"{s:.1f}" for s in sig_among)),
        ("Mean daily alpha (bps)", f"{mean_b[0] * 1e4:.2f}"),
        ("Mean loadings MKT / SMB / HML / WML", " / ".join(f"{v:.3f}" for v in mean_b[1:])),
    ], columns=["Statistic", "Value"])
    t1.insert(0, "Sr. No.", range(1, len(t1) + 1))
    sanity.append(f"Median rolling MKT beta = {med_mkt:.3f} (expect 0.6-1.2). "
                  + ("OK" if 0.3 < med_mkt < 2.0 else "PROBLEM: check return/factor units"))
    sanity.append(f"Mean daily alpha = {mean_b[0] * 1e4:.2f} bps (expect within ±5 bps). "
                  + ("OK" if abs(mean_b[0]) < 0.002 else "PROBLEM: dependent variable may be gross return"))
    del base, res, r2, tt, bb, r2v, sig, valid_w, yhat_b, m_
    gc.collect()

    log("EWMA OLS")
    run_ewma(X, Y, cfg["ewma_halflife"], store, "Exponentially weighted OLS")

    log("Kalman filter, random walk")
    q, _, P0t, b0 = cached_fit_kf(X, Y, tr, cfg, "const")
    _, pred, fit, bm = kf_pass(X, Y, q, None, P0t, b0, cfg["kf_burn"], store_out=True)
    store.add("Kalman filter, random walk", pred, fit, bm)
    del pred, fit, bm

    log("Kalman filter, regime-dependent Q")
    qr, kappa, P0t, b0 = cached_fit_kf(X, Y, tr, cfg, "regime", regime_flag=high_prior)
    qmult = np.exp(kappa * high_prior)
    _, pred, fit, bm = kf_pass(X, Y, qr, qmult, P0t, b0, cfg["kf_burn"], store_out=True)
    store.add("Kalman filter, regime-dependent Q", pred, fit, bm)
    del pred, fit, bm


    # ---------------- Table 2: estimators ----------------
    Yev = store.Yev
    names = list(store.err)
    common = np.isfinite(Yev)
    for nme in names:
        common &= np.isfinite(store.err[nme])
    age = np.cumsum(np.isfinite(Y), axis=0)[ev]
    common &= age >= cfg["eval_burn"]
    # expanding-mean benchmark (Campbell-Thompson style)
    Y0 = np.nan_to_num(Y)
    csum = np.cumsum(Y0, 0)
    ccnt = np.cumsum(np.isfinite(Y), 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mbar = np.vstack([np.full((1, Y.shape[1]), np.nan), csum[:-1] / ccnt[:-1]])[ev]
    sst_oos = np.sum(((Yev - mbar) ** 2)[common])
    bname = f"Rolling OLS, {cfg['baseline_window']} days"
    eb2 = np.where(common, store.err[bname].astype(float) ** 2, np.nan)
    rows = []
    for nme in names:
        e2 = np.where(common, store.err[nme].astype(float) ** 2, np.nan)
        oos = 1 - np.nansum(e2) / sst_oos
        if nme == bname:
            dm = np.nan
        else:
            d = np.nanmean(e2 - eb2, axis=1)
            d = d[np.isfinite(d)]
            dm = d.mean() / nw_se_mean(d, 5)
        rows.append((nme + (" (baseline)" if nme == bname else ""), store.fit_sse[nme], oos * 100, dm,
                     store.bmkt[nme]))
    t2 = pd.DataFrame(rows, columns=["Estimator", "Mean in-sample R²", "Out-of-sample R² (%)",
                                     "DM statistic vs. OLS-250", "Mean β (MKT)"])
    t2.insert(0, "Sr. No.", range(1, len(t2) + 1))
    log(f"Evaluation sample: {int(common.sum())} stock-days")

    # ---------------- Table 3: regimes ----------------
    reg = lab_prior.dropna()
    fac_r = fac.loc[reg.index]
    vol_r = feats["vol"].reindex(reg.index)
    runs = (reg != reg.shift()).cumsum()
    run_len = reg.groupby(runs).agg(["first", "size"])
    lp_ev = lab_prior.values[ev]
    ek = store.err["Kalman filter, random walk"].astype(float)
    eo = store.err[bname].astype(float)
    names_k = {2: ["Low volatility", "High volatility"],
               3: ["Low volatility", "Normal volatility", "High volatility"],
               4: ["Low volatility", "Normal volatility", "Elevated volatility", "High volatility"]}
    names_k = dict(enumerate(names_k.get(K, [f"Regime {i}" for i in range(K)])))
    rows = []
    for kk in range(K):
        sel = (reg == kk)
        rsel = (lp_ev == kk)[:, None] & common
        d = np.sum(((Yev - mbar) ** 2)[rsel])
        r2o = 1 - np.sum((eo ** 2)[rsel]) / d if d > 0 else np.nan
        r2k = 1 - np.sum((ek ** 2)[rsel]) / d if d > 0 else np.nan
        prem = fac_r.loc[sel, FACTORS].mean() * 252 * 100
        rows.append((names_k.get(kk, f"Regime {kk}"), sel.mean() * 100, vol_r[sel].mean() * 100,
                     run_len.loc[run_len["first"] == kk, "size"].mean(),
                     " / ".join(f"{v:.1f}" for v in prem.values),
                     r2o, r2k))
    t3 = pd.DataFrame(rows, columns=["Regime", "Share of days (%)", "Mean annualized volatility (%)",
                                     "Mean duration (days)", "Mean MKT / SMB / HML / WML premium (% p.a.)",
                                     "Pooled predictive R², OLS-250 (test period)",
                                     "Pooled predictive R², Kalman (test period)"])
    t3.insert(0, "Sr. No.", range(1, len(t3) + 1))
    store.err.clear()

    # ---------------- Table 4: factor timing ----------------
    trd = dates <= pd.Timestamp(cfg["train_end"])
    tsd = ~trd
    grid = cfg["alf_grid"]
    main_c = cfg["main_cost_bps"] / 1e4
    rows4 = []
    for fname in cfg["timing_factors"]:
        f = fac[fname]
        p = np.log1p(f).cumsum().values
        alfs = {(n, m): adaptive_laguerre(p, n, m) for n in grid["n"] for m in grid["m"]}
        kfs = {G: modified_kalman(p, G) for G in grid["G"]}
        trials = []
        for (n, m), a in alfs.items():
            for G, kv in kfs.items():
                pos = pd.Series((kv > a).astype(float), index=dates)
                rr = timed_returns(f, pos, main_c)[trd]
                trials.append(((n, m, G), rr.mean() / rr.std(ddof=1), pos))
        sr_tr = np.array([s for _, s, _ in trials])
        best = max(trials, key=lambda z: z[1])
        (bn, bm_, bG), _, bpos = best
        log(f"Timing {fname}: best train config n={bn}, m={bm_}, G={bG} of {len(trials)} trials")

        # volatility-managed benchmark (scale fixed on training data)
        var = f.rolling(cfg["vm_window"]).var()
        wraw = 1.0 / var
        ftr = f[trd]
        c_scale = ftr.std() / (wraw.shift(1)[trd] * ftr).std()
        w_vm = (c_scale * wraw).clip(0, cfg["vm_cap"]).fillna(0.0)
        pos_reg = pd.Series((lab_close != high).astype(float).values, index=dates).where(lab_close.notna(), 1.0)
        strategies = {
            f"{fname} untimed": (pd.Series(1.0, index=dates), False, 1),
            f"{fname} volatility-managed": (w_vm, True, 1),
            f"{fname} regime filter": (pos_reg, True, 1),
            f"{fname} ALF–KF timed (n={bn}, m={bm_}, G={bG})": (bpos, True, len(trials)),
        }
        for cbps in cfg["costs_bps"]:
            cst = cbps / 1e4
            for sname, (pos, costed, ntr) in strategies.items():
                if sname.endswith("untimed"):
                    rr = f.copy()
                    posx = None
                else:
                    rr = timed_returns(f, pos, cst if costed else 0.0)
                    posx = pos.shift(1).fillna(0.0)
                rt = rr[tsd]
                st = perf_stats(rt, posx[tsd] if posx is not None else None)
                dsr = np.nan
                if posx is not None:
                    dsr = 1 - deflated_sharpe(rt.values, sr_tr if ntr > 1 else np.array([0.0]), ntr)
                rows4.append({"Cost (bps one-way)": cbps, "Factor / Strategy": sname,
                              "Ann. return (%)": st["ann_return_pct"], "Sharpe": st["sharpe"],
                              "Sortino": st["sortino"], "Max drawdown (%)": st["max_dd_pct"],
                              "Turnover (x p.a.)": st.get("turnover_pa", np.nan),
                              "Deflated Sharpe p-value": dsr})
    t4 = pd.DataFrame(rows4)

    # ---------------- GRS tests ----------------
    log("Building 25 size-B/M and 25 size-momentum portfolios for GRS tests")
    size_bm, size_mom = build_test_portfolios(cfg, R, M, B, mask)
    grs_rows = []
    lp = lab_prior.values
    for pname, P in [("25 size–B/M", size_bm), ("25 size–momentum", size_mom)]:
        Pex = P.sub(fac["RF"], axis=0)[ev]
        Pex = Pex.loc[:, Pex.notna().mean() > 0.9]
        F = fac.loc[Pex.index, FACTORS]
        ok = Pex.notna().all(axis=1) & F.notna().all(axis=1) & pd.Series(np.isfinite(lp[ev]), index=Pex.index)
        Pv, Fv = Pex[ok].values, F[ok].values
        g = grs_test(Pv, Fv)
        g.update({"Test assets": pname, "Model": "Four-factor, static"})
        grs_rows.append(g)
        regs = lp[ev][ok.values].astype(int)
        Fint = np.column_stack([Fv * (regs == kk)[:, None] for kk in range(K)])
        Fint = Fint[:, Fint.std(0) > 0]
        g2 = grs_test(Pv, Fint)
        g2.update({"Test assets": pname, "Model": "Four-factor, regime-interacted"})
        grs_rows.append(g2)
    tg = pd.DataFrame(grs_rows)[["Test assets", "Model", "GRS", "p_value", "mean_abs_alpha_pct_pa", "T", "N", "L"]]

    # ---------------- Write ----------------
    t1.to_csv(out / "table1_baseline.csv", index=False)
    t2.to_csv(out / "table2_estimators.csv", index=False)
    t3.to_csv(out / "table3_regimes.csv", index=False)
    t4.to_csv(out / "table4_timing.csv", index=False)
    tg.to_csv(out / "grs_tests.csv", index=False)
    if hmm_table is not None:
        hmm_table.to_csv(out / "regimes_hmm.csv")
    banner = "> **SYNTHETIC DEMO DATA — DO NOT REPORT.**\n\n" if demo else ""
    md = [banner + f"# Results ({dates[0].date()} to {dates[-1].date()}; test period after {cfg['train_end']})",
          "## Table 1: Corrected baseline rolling-OLS results", md_table(t1),
          "## Table 2: Comparison of exposure estimators (test period)", md_table(t2, "{:.3f}"),
          f"Regime model: K = {K} (BIC {', '.join(f'K={k}: {v:.0f}' for k, v in bics.items())}).",
          "## Table 3: Volatility regimes", md_table(t3),
          f"## Table 4: Factor timing, test period (main cost = {cfg['main_cost_bps']} bps)",
          md_table(t4[t4["Cost (bps one-way)"] == cfg["main_cost_bps"]].drop(columns="Cost (bps one-way)")),
          "### Appendix: all cost levels", md_table(t4),
          "## GRS tests (test period)", md_table(tg, "{:.3f}")]
    if hmm_table is not None:
        md += ["## HMM transition matrix (training period)", md_table(hmm_table.reset_index(), "{:.3f}")]
    (out / "results.md").write_text("\n\n".join(md), encoding="utf-8")
    (out / "sanity.txt").write_text("\n".join(sanity + [""] + LOG), encoding="utf-8")
    log(f"Done in {(time.time() - t0) / 60:.1f} min. See {out / 'results.md'} and {out / 'sanity.txt'}")
    for s in sanity:
        print("SANITY:", s)


# ---------------------------------------------------------------------------
# Synthetic demo data (for testing the code only)
# ---------------------------------------------------------------------------
def make_demo(dirpath: Path, n_stocks=150, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1993-10-01", "2023-03-31")
    T = len(dates)
    # Markov volatility regimes
    P = np.array([[0.99, 0.01, 0.0], [0.008, 0.985, 0.007], [0.0, 0.03, 0.97]])
    s = np.zeros(T, int)
    for t in range(1, T):
        s[t] = rng.choice(3, p=P[s[t - 1]])
    vol = np.array([0.007, 0.012, 0.028])[s]
    mkt = 0.0003 + vol * rng.standard_normal(T)
    smb = -0.0001 + 0.5 * vol * rng.standard_normal(T)
    hml = 0.0004 + 0.4 * vol * rng.standard_normal(T)
    wml = 0.0007 + 0.5 * vol * rng.standard_normal(T) - 0.004 * (s == 2) * (rng.random(T) < 0.2)
    rf = np.full(T, 0.00025)
    fac = pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "MF-RF": mkt * 100, "SMB": smb * 100,
                        "HML": hml * 100, "WML": wml * 100, "RF": rf * 100})
    fac.to_csv(dirpath / "factors.csv", index=False)
    nifty = 1000 * np.cumprod(1 + mkt + rf)
    pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Close": nifty}).to_csv(dirpath / "nifty.csv", index=False)
    F = np.column_stack([mkt, smb, hml, wml])
    rows, fin = [], []
    for i in range(n_stocks):
        start = rng.integers(0, T // 2)
        end = T if rng.random() > 0.2 else rng.integers(start + 800, T)
        n = end - start
        beta = np.empty((n, 4))
        beta[0] = [rng.normal(1, 0.3), rng.normal(0.3, 0.5), rng.normal(0, 0.5), rng.normal(0, 0.3)]
        mean_b = beta[0].copy()
        for t in range(1, n):
            beta[t] = beta[t - 1] + 0.01 * (mean_b - beta[t - 1]) + [0.01, 0.01, 0.01, 0.02] * rng.standard_normal(4)
        eps = 0.018 * rng.standard_t(4, n) / np.sqrt(2)
        ret = rf[start:end] + np.einsum("tk,tk->t", beta, F[start:end]) + eps
        mcap = np.exp(rng.normal(8, 1.5)) * np.cumprod(1 + ret)
        volu = np.where(rng.random(n) < 0.05, 0, rng.integers(1000, 100000, n))
        d = dates[start:end]
        rows.append(pd.DataFrame({"co_code": i, "co_stkdate": d.strftime("%Y%m%d"),
                                  "nse_returns": ret * 100, "nse_market_cap": mcap,
                                  "nse_traded_qty": volu, "bse_traded_qty": 0}))
        for y in range(d[0].year, d[-1].year + 1):
            fe = pd.Timestamp(f"{y}-03-31")
            if d[0] <= fe <= d[-1]:
                be = mcap[d.searchsorted(fe) - 1] * np.exp(rng.normal(-0.5, 0.6))
                if rng.random() < 0.02:
                    be = -be
                fin.append((i, fe.strftime("%Y%m%d"), be))
    pd.concat(rows).to_csv(dirpath / "prices.csv", index=False)
    pd.DataFrame(fin, columns=["co_code", "co_finance_date", "net_worth"]).to_csv(dirpath / "fin.csv", index=False)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update({"prices_path": str(dirpath / "prices.csv"), "fin_path": str(dirpath / "fin.csv"),
                "factors_path": str(dirpath / "factors.csv"), "nifty_path": str(dirpath / "nifty.csv"),
                "out_dir": str(dirpath / "out"),
                "alf_grid": {"n": [10, 40], "m": [3, 9], "G": [200, 1000]},
                "kf_mle_max_stocks": 100})
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="JSON config overriding DEFAULT_CONFIG")
    ap.add_argument("--write-config", help="write a template config to this path and exit")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data (code test only)")
    args = ap.parse_args()
    if args.write_config:
        Path(args.write_config).write_text(json.dumps(DEFAULT_CONFIG, indent=2))
        print(f"Template written to {args.write_config}. Edit the paths and column names, then run --config.")
        return
    if args.demo:
        d = Path("demo_data")
        d.mkdir(exist_ok=True)
        run(make_demo(d), demo=True)
        return
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config:
        user = json.loads(Path(args.config).read_text())
        for k, v in user.items():
            cfg[k] = v
    run(cfg)


if __name__ == "__main__":
    main()
