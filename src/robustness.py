"""
robustness.py
=============
Extra analyses requested by referees for
  "Regime-Aware Adaptive Estimation of Fama-French-Carhart Factor Exposures in Indian Equities"

Part A (factor level; IIMA factors, optional NIFTY 50 closes; a few minutes):
  A1  Gaussian HMM regimes, refitted monthly on an expanding window, filtered with
      information up to the previous day.  Same table as the paper's GMM regime table.
  A2  The GMM regime table re-estimated on NIFTY 50 closes instead of the IIMA market index.
  A3  The regime-filter timing rule (WML, HML; 2009 to sample end; 25 bps) under each regime model.
      The GMM / IIMA row must reproduce the paper (WML Sharpe 0.96, max drawdown -39.0%).
Part B (stock level; Prowess; about an hour):
  B1  H2 test: which factor loading drives the Kalman filter's out-of-sample gain over
      the 250-day rolling OLS?  Each loading is swapped in (OLS model with the Kalman loading k)
      and swapped out (Kalman model with the OLS loading k); the change in pooled
      out-of-sample R² and a Diebold-Mariano statistic are reported for each loading.
      Also reports how fast each loading moves (mean absolute daily change).

Nothing here changes the pipeline that produced the paper's tables; it imports it.
"""
import math, time, gc
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
import factor_pipeline as fp

FACT = ["MKT", "SMB", "HML", "WML"]
LOADS = ["Intercept", "MKT", "SMB", "HML", "WML"]
log = fp.log


# --------------------------------------------------------------------------- Part A helpers
def regime_names(K):
    return {2: ["Low volatility", "High volatility"],
            3: ["Low volatility", "Normal volatility", "High volatility"],
            4: ["Low volatility", "Normal volatility", "Elevated volatility", "High volatility"]}.get(
        K, [f"Regime {i}" for i in range(K)])


def hmm_filter(model, Z):
    """Forward (filtered) state probabilities; row t uses Z[0..t] only."""
    K = model.n_components
    covs = model.covars_          # hmmlearn returns full matrices for every covariance_type
    logB = np.column_stack([multivariate_normal(model.means_[k], covs[k], allow_singular=True).logpdf(Z)
                            for k in range(K)])
    A = model.transmat_
    out = np.empty((len(Z), K))
    a = model.startprob_ * np.exp(logB[0] - logB[0].max())
    a /= a.sum(); out[0] = a
    for t in range(1, len(Z)):
        a = (a @ A) * np.exp(logB[t] - logB[t].max())
        s = a.sum()
        a = a / s if s > 0 else np.full(K, 1.0 / K)
        out[t] = a
    return out


def hmm_regimes(cfg, feats, K, dates):
    from hmmlearn.hmm import GaussianHMM
    lab = pd.Series(np.nan, index=feats.index)
    per = feats.index.to_period("M")
    Z = feats.values
    for mth in per.unique():
        in_m = np.asarray(per == mth)
        first = int(np.argmax(in_m))
        if first < cfg["regime_min_history_days"]:
            continue
        mu, sd = Z[:first].mean(0), Z[:first].std(0)      # standardize with past data only
        Zs = (Z - mu) / sd
        hm = None
        for cov in ("full", "diag"):
            try:
                hm = GaussianHMM(K, covariance_type=cov, n_iter=300, min_covar=1e-4,
                                 random_state=cfg["seed"]).fit(Zs[:first])
                hmm_filter(hm, Zs[:first][-5:])
                break
            except (ValueError, np.linalg.LinAlgError):
                hm = None
        if hm is None:
            continue
        order = np.argsort(hm.means_[:, 1])
        remap = np.empty(K, int); remap[order] = np.arange(K)
        last = int(np.flatnonzero(in_m)[-1])
        filt = hmm_filter(hm, Zs[:last + 1])
        lab.iloc[np.flatnonzero(in_m)] = remap[filt[in_m[:last + 1]].argmax(1)]
    lab = lab.reindex(dates)
    return lab, lab.shift(1)


def regime_table(lab_prior, fac, feats, K):
    reg = lab_prior.dropna()
    fr = fac.loc[reg.index, FACT]
    vol = feats["vol"].reindex(reg.index)
    runs = (reg != reg.shift()).cumsum()
    rl = reg.groupby(runs).agg(["first", "size"])
    rows = []
    for k, nm in enumerate(regime_names(K)):
        s = (reg == k).values
        row = {"Regime": nm, "Share of days (%)": s.mean() * 100,
               "Mean ann. volatility (%)": vol[s].mean() * 100,
               "Mean duration (days)": rl.loc[rl["first"] == k, "size"].mean()}
        for f in FACT:
            x = fr[f].values[s]
            row[f"{f} premium (% p.a.)"] = x.mean() * 250 * 100
            row[f"{f} NW t"] = x.mean() / fp.nw_se_mean(x, 5) if len(x) > 10 else np.nan
        rows.append(row)
    t = pd.DataFrame(rows)
    t.insert(0, "Sr. No.", range(1, len(t) + 1))
    return t


def regime_filter_perf(fac, lab_close, K, cfg, label):
    test = fac.index > pd.Timestamp(cfg["train_end"])
    rows = []
    for f in ["WML", "HML"]:
        pos = pd.Series((lab_close != K - 1).astype(float).values, index=fac.index).where(lab_close.notna(), 1.0)
        rr = fp.timed_returns(fac[f], pos, cfg["main_cost_bps"] / 1e4)[test]
        st = fp.perf_stats(rr, pos.shift(1).fillna(0.0)[test])
        rows.append({"Regime model": label, "Factor": f, "Ann. return (%)": st["ann_return_pct"],
                     "Sharpe": st["sharpe"], "Sortino": st["sortino"], "Max drawdown (%)": st["max_dd_pct"],
                     "Turnover (x p.a.)": st["turnover_pa"],
                     "Days out of the factor (%)": (1 - pos.shift(1).fillna(1)[test]).mean() * 100})
    return rows


def part_a(cfg, out, nifty_path=None, nifty_cols=None):
    fac = fp.load_factors(cfg)
    dates = fac.index
    idx = fp.load_nifty(cfg, dates)                       # cfg['nifty_path'] = IIMA market index (paper's choice)
    labc, labp, K, bics, feats, _ = fp.build_regimes(cfg, idx, dates)
    log(f"A: GMM on IIMA market index, K = {K}")
    res = {"bics_iima": bics}
    t_gmm = regime_table(labp, fac, feats, K)
    t_gmm.to_csv(out / "A0_regimes_gmm_iima_reproduction.csv", index=False)
    perf = regime_filter_perf(fac, labc, K, cfg, "GMM, IIMA market (paper)")

    log("A1: Gaussian HMM regimes (expanding window, monthly refit, filtered)")
    hc, hp = hmm_regimes(cfg, feats, K, dates)
    t_hmm = regime_table(hp, fac, feats, K)
    t_hmm.to_csv(out / "A1_regimes_hmm_iima.csv", index=False)
    both = labp.notna() & hp.notna()
    res["hmm_agreement_pct"] = float((labp[both] == hp[both]).mean() * 100)
    perf += regime_filter_perf(fac, hc, K, cfg, "HMM, IIMA market")

    if nifty_path:
        log("A2: GMM regimes on NIFTY 50 closes")
        c2 = dict(cfg); c2["nifty_path"] = nifty_path; c2["nifty_cols"] = nifty_cols or cfg["nifty_cols"]
        nf = fp.load_nifty(c2, dates)
        first_valid = nf.first_valid_index()
        log(f"   NIFTY 50 data from {first_valid.date() if first_valid is not None else 'n/a'}")
        nc, np_, Kn, bn, fn, _ = fp.build_regimes(c2, nf.dropna(), dates)
        res["bics_nifty"] = bn; res["K_nifty"] = Kn
        t_n = regime_table(np_, fac, fn, Kn)
        t_n.to_csv(out / "A2_regimes_gmm_nifty50.csv", index=False)
        both = labp.notna() & np_.notna()
        if Kn == K:
            res["nifty_agreement_pct"] = float((labp[both] == np_[both]).mean() * 100)
        res["nifty_high_overlap_pct"] = float(((labp[both] == K - 1) & (np_[both] == Kn - 1)).sum()
                                              / max((labp[both] == K - 1).sum(), 1) * 100)
        perf += regime_filter_perf(fac, nc, Kn, cfg, "GMM, NIFTY 50")
    pd.DataFrame(perf).to_csv(out / "A3_regime_filter_timing.csv", index=False)
    return res


# --------------------------------------------------------------------------- Part B: H2
def kf_prior_loadings(X, Y, q, P0t, b0):
    """Same recursion as factor_pipeline.kf_pass (constant Q), returning b_{t|t-1} for every t (T x S x k)."""
    T, S = Y.shape
    k = X.shape[1]
    b = np.tile(b0, (S, 1)).astype(float)
    P = np.tile(P0t, (S, 1, 1)).astype(float)
    started = np.zeros(S, bool)
    diag = np.arange(k)
    Bp = np.full((T, S, k), np.nan, np.float32)
    for t in range(T):
        x = X[t]; y = Y[t]; v = np.isfinite(y)
        new = v & ~started
        if new.any():
            b[new] = b0; P[new] = P0t; started |= new
        P[:, diag, diag] += q[None, :] * started[:, None]
        Bp[t, started] = b[started]
        if v.any():
            Pu = P[v]
            Px = np.einsum("sij,j->si", Pu, x)
            F = Px @ x + 1.0
            e = y[v] - b[v] @ x
            Kg = Px / F[:, None]
            b[v] += Kg * e[:, None]
            Pu -= Kg[:, :, None] * Px[:, None, :]
            P[v] = 0.5 * (Pu + np.transpose(Pu, (0, 2, 1)))
    return Bp


def part_b(cfg, out, chunk=400):
    fac = fp.load_factors(cfg)
    dates = fac.index
    R, M, V = fp.load_prices(cfg, dates)
    B = fp.load_book(cfg, dates, R.columns)
    mask = fp.build_universe(cfg, R, M, V, B)
    Y = R.sub(fac["RF"], axis=0).where(mask).values.astype(float)
    del R, M, V, B, mask; gc.collect()
    X = np.column_stack([np.ones(len(dates)), fac[FACT].values])
    ev = np.asarray(dates > pd.Timestamp(cfg["train_end"]))
    tr = ~ev
    q, _, P0t, b0 = fp.cached_fit_kf(X, Y, tr, cfg, "const")
    T, S = Y.shape
    k = X.shape[1]
    Xev = X[ev]
    Tev = int(ev.sum())
    # same evaluation sample as the paper's estimator table: every estimator must have a forecast
    fin = np.isfinite(Y)
    cnt = np.vstack([np.zeros((1, S)), np.cumsum(fin, 0)])
    def avail(N):          # rolling OLS with window N has >= 80% valid days in the window ending t-1
        lo = np.clip(np.arange(T) - N, 0, None)
        c = cnt[np.arange(T)] - cnt[lo]
        return c >= int(N * cfg["min_obs_frac"])
    age = np.cumsum(fin, 0)
    common = (avail(63) & avail(500) & (age >= cfg["eval_burn"]))[ev] & fin[ev]
    del cnt, age; gc.collect()
    Y0 = np.nan_to_num(Y)
    csum = np.cumsum(Y0, 0); ccnt = np.cumsum(fin, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mbar = np.vstack([np.full((1, S), np.nan), csum[:-1] / ccnt[:-1]])[ev]
    del Y0, csum, ccnt; gc.collect()
    Yev = Y[ev]
    sst_t = np.nansum(np.where(common, (Yev - mbar) ** 2, np.nan), 1)
    del mbar; gc.collect()
    # diagnostics: data scale, and the paper's own Kalman path (fp.kf_pass) on the same sample
    log(f"   diag: median |Y| = {np.nanmedian(np.abs(Y)):.5f}; sd of X columns = {np.round(X.std(0), 5).tolist()}")
    log(f"   diag: q = {np.round(q, 5).tolist()}; P0t diag = {np.round(np.diag(P0t), 4).tolist()}; b0 = {b0.tolist()}")
    _, pred_k, _, _ = fp.kf_pass(X, Y, q, None, P0t, b0, cfg["kf_burn"], store_out=True)
    ek = Yev - pred_k[ev].astype(float)
    r2_paper_path = 1 - np.sum(np.where(common, ek * ek, 0.0)) / np.sum(sst_t)
    log(f"   diag: Kalman OOS R² via fp.kf_pass on this sample = {r2_paper_path * 100:.2f}%")
    del pred_k, ek; gc.collect()

    L = {"ols": np.zeros(Tev), "kf": np.zeros(Tev)}
    for j in range(k):
        L[f"in{j}"] = np.zeros(Tev); L[f"out{j}"] = np.zeros(Tev)
    n_t = np.zeros(Tev)
    mv = {"kf": np.zeros(k), "ols": np.zeros(k)}; mv_n = np.zeros(k)
    t0 = time.time()
    for c0 in range(0, S, chunk):
        cols = np.arange(c0, min(S, c0 + chunk))
        Bk = kf_prior_loadings(X, Y[:, cols], q, P0t, b0)[ev]
        Bo = np.full_like(Bk, np.nan)
        for i, j in enumerate(cols):
            y = Y[:, j]
            if np.isfinite(y).sum() < 250 * cfg["min_obs_frac"]:
                continue
            b, _, _ = fp.rolling_ols_stock(X, y, 250, int(250 * cfg["min_obs_frac"]))
            Bo[:, i] = np.vstack([np.full((1, k), np.nan), b[:-1]])[ev]
        cm = common[:, cols] & np.isfinite(Bk).all(2) & np.isfinite(Bo).all(2)
        yy = Yev[:, cols]
        def sse(Bm):
            e = yy - np.einsum("tk,tsk->ts", Xev, Bm)
            return np.where(cm, e * e, 0.0).sum(1)
        L["ols"] += sse(Bo); L["kf"] += sse(Bk)
        for j in range(k):
            Bi = Bo.copy(); Bi[..., j] = Bk[..., j]; L[f"in{j}"] += sse(Bi)
            Bx = Bk.copy(); Bx[..., j] = Bo[..., j]; L[f"out{j}"] += sse(Bx)
        n_t += cm.sum(1)
        dk = np.abs(np.diff(Bk, axis=0)); do = np.abs(np.diff(Bo, axis=0)); cm2 = cm[1:] & cm[:-1]
        for j in range(k):
            mv["kf"][j] += np.where(cm2, dk[..., j], 0).sum(); mv["ols"][j] += np.where(cm2, do[..., j], 0).sum()
        mv_n += cm2.sum()
        log(f"   H2: stocks {cols[-1] + 1}/{S} done ({(time.time() - t0) / 60:.1f} min)")
        del Bk, Bo; gc.collect()
    keep = n_t > 0
    # SST restricted to the stock-days actually scored here
    sst = sst_t[keep].sum()
    r2 = {m: 1 - L[m][keep].sum() / sst for m in L}
    def dm(a, b):                       # mean per-stock squared-error difference by day, NW t-stat
        d = (L[a][keep] - L[b][keep]) / n_t[keep]
        return d.mean() / fp.nw_se_mean(d, 5)
    total_gain = (r2["kf"] - r2["ols"]) * 100
    rows = []
    for j, nm in enumerate(LOADS):
        gin = (r2[f"in{j}"] - r2["ols"]) * 100
        gout = (r2["kf"] - r2[f"out{j}"]) * 100
        rows.append({"Loading": nm,
                     "Gain from Kalman loading alone (pp of OOS R²)": gin,
                     "Share of total Kalman gain (%)": gin / total_gain * 100 if total_gain != 0 else np.nan,
                     "DM stat, swap-in vs OLS-250": dm(f"in{j}", "ols"),
                     "Loss from reverting to OLS loading (pp)": gout,
                     "DM stat, swap-out vs Kalman": dm(f"out{j}", "kf"),
                     "Mean abs. daily change, Kalman": mv["kf"][j] / mv_n[j],
                     "Mean abs. daily change, OLS-250": mv["ols"][j] / mv_n[j]})
    t = pd.DataFrame(rows)
    t.to_csv(out / "B1_h2_loading_decomposition.csv", index=False)
    summ = {"oos_r2_ols250_pct": r2["ols"] * 100, "oos_r2_kalman_pct": r2["kf"] * 100,
            "total_gain_pp": total_gain, "dm_kalman_vs_ols": dm("kf", "ols"),
            "kalman_r2_via_kf_pass_pct": r2_paper_path * 100,
            "stock_days": int(n_t.sum()), "q": q.tolist()}
    log(f"B: OOS R² OLS-250 {summ['oos_r2_ols250_pct']:.2f}%, Kalman {summ['oos_r2_kalman_pct']:.2f}% "
        f"(paper: 16.05 / 17.03) on {summ['stock_days']:,} stock-days")
    return summ


def run_all(cfg, out_dir, nifty_path=None, nifty_cols=None, do_b=True):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    res = {}
    cfg_a = dict(cfg); cfg_a["sample_end"] = cfg.get("factor_sample_end", cfg["sample_end"])
    res["A"] = part_a(cfg_a, out, nifty_path, nifty_cols)
    if do_b:
        res["B"] = part_b(cfg, out)
    md = ["# Robustness results", ""]
    for f in sorted(out.glob("*.csv")):
        md += [f"## {f.stem}", fp.md_table(pd.read_csv(f), "{:.3f}"), ""]
    md += ["## Summary", "```", str(res), "```"]
    (out / "robustness_results.md").write_text("\n".join(md))
    (out / "robustness_log.txt").write_text("\n".join(fp.LOG))
    return res
