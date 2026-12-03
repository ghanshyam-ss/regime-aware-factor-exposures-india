import glob, json, os
import numpy as np
import pandas as pd

CANDS = {
    "code":  ["co_code", "company_code", "code", "cocode"],
    "date":  ["co_stkdate", "stkdate", "trading_date", "date"],
    "ret":   ["nse_returns", "nse_return", "nse_ret", "returns", "ret", "bse_returns", "bse_return"],
    "close": ["nse_adj_closing_price", "adj_close", "nse_closing_price", "close", "bse_closing_price"],
    "mcap":  ["nse_market_cap", "market_cap", "mcap", "bse_market_cap"],
    "be":    ["net_worth", "networth", "book_equity"],
    "fy":    ["co_finance_date", "fy_end", "finance_date", "year_end"],
}
VOL_CANDS = ["nse_traded_qty", "bse_traded_qty", "volume", "nse_shares_traded", "bse_shares_traded", "traded_qty"]


def pick(cols, key):
    low = {c.lower(): c for c in cols}
    for c in CANDS[key]:
        if c in low:
            return low[c]
    return None


def detect(cols):
    m = {k: pick(cols, k) for k in CANDS}
    low = {c.lower(): c for c in cols}
    m["volume"] = [low[v] for v in VOL_CANDS if v in low]
    return m


def to_dt(s):
    if np.issubdtype(s.dtype, np.datetime64):
        return pd.to_datetime(s)
    if np.issubdtype(s.dtype, np.number):
        return pd.to_datetime(s.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    st = s.astype(str).str.strip()
    if st.str.fullmatch(r"\d{8}").mean() > 0.9:
        return pd.to_datetime(st, format="%Y%m%d", errors="coerce")
    return pd.to_datetime(st, errors="coerce", dayfirst=False)


def combine_chunks(files, reader_cols, reader, work):
    """reader_cols(path)->list of columns; reader(path, cols)->DataFrame"""
    cols = reader_cols(files[0])
    m = detect(cols)
    notes = [f"Columns in chunks ({len(cols)}): {cols}", f"Detected mapping: {m}"]
    if m["code"] is None or m["date"] is None or m["mcap"] is None or not m["volume"]:
        raise SystemExit("Could not find stock code / date / market cap / volume columns. "
                         "Send the 'Columns in chunks' line above to Claude.\n" + notes[0])
    use_ret = m["ret"] is not None
    if not use_ret and m["close"] is None:
        raise SystemExit("No return or closing-price column found.\n" + notes[0])
    if not use_ret:
        notes.append(f"WARNING: no return column; returns computed from {m['close']} (must be split/bonus adjusted).")
    has_fin = m["be"] is not None and m["fy"] is not None
    pcols = [m["code"], m["date"], m["mcap"]] + m["volume"] + [m["ret"] if use_ret else m["close"]]
    fcols = [m["code"], m["fy"], m["be"]] if has_fin else []
    parts, fins = [], []
    for i, f in enumerate(files):
        want = list(dict.fromkeys(pcols + fcols))
        d = reader(f, want)
        p = pd.DataFrame({
            "co_code": d[m["code"]].astype(str).str.strip(),
            "co_stkdate": to_dt(d[m["date"]]),
            "mcap": pd.to_numeric(d[m["mcap"]], errors="coerce").astype("float32"),
            "volume": sum(pd.to_numeric(d[v], errors="coerce").fillna(0) for v in m["volume"]).astype("float32"),
        })
        src = m["ret"] if use_ret else m["close"]
        p["x"] = pd.to_numeric(d[src], errors="coerce").astype("float64")
        parts.append(p.dropna(subset=["co_stkdate"]))
        if has_fin:
            fins.append(pd.DataFrame({"co_code": d[m["code"]].astype(str).str.strip(),
                                      "co_finance_date": to_dt(d[m["fy"]]),
                                      "net_worth": pd.to_numeric(d[m["be"]], errors="coerce")}).dropna().drop_duplicates())
        print(f"  chunk {i + 1}/{len(files)}: {len(p):,} rows", flush=True)
        del d
    px = pd.concat(parts, ignore_index=True).drop_duplicates(["co_code", "co_stkdate"])
    del parts
    cfg = {}
    if use_ret:
        px = px.rename(columns={"x": "ret"})
        if float(np.nanmedian(px["ret"])) > 0.5:
            # Prowess nse_returns in our extract are GROSS returns (P_t / P_t-1), rounded to about 1%.
            # Use the precise market-cap return where it agrees with the gross return to within rounding,
            # otherwise (corporate-action days) fall back to gross - 1; store in percent.
            px = px.sort_values(["co_code", "co_stkdate"]).reset_index(drop=True)
            r_g = px["ret"] - 1
            r_m = px.groupby("co_code")["mcap"].pct_change(fill_method=None)
            use_m = r_g.notna() & r_m.notna() & ((r_m - r_g).abs() <= 0.0075)
            px["ret"] = np.where(use_m, r_m, r_g) * 100
            notes.append(f"Returns column holds gross returns: converted (market-cap return used on "
                         f"{use_m[r_g.notna()].mean() * 100:.1f}% of days), stored in percent")
        r = px["ret"].abs()
        med = float(np.nanmedian(r[r > 0]))
        cfg["ret_unit"] = "percent" if med > 0.2 else "decimal"
        notes.append(f"Median |non-zero return| = {med:.4f} -> treated as {cfg['ret_unit']}")
        cfg["ret_source"] = "ret"
    else:
        px = px.rename(columns={"x": "close"})
        cfg["ret_source"] = "close"
    notes.append(f"Price file: {len(px):,} rows, {px['co_code'].nunique():,} stocks, "
                 f"{px['co_stkdate'].min().date()} to {px['co_stkdate'].max().date()}")
    px.to_parquet(os.path.join(work, "prowess_daily.parquet"), index=False)
    cfg["prices_path"] = os.path.join(work, "prowess_daily.parquet")
    cfg["price_last"] = str(px["co_stkdate"].max().date())
    cfg["codes"] = px["co_code"].unique()
    if has_fin:
        fin = pd.concat(fins, ignore_index=True).drop_duplicates(["co_code", "co_finance_date"], keep="last")
        fin.to_parquet(os.path.join(work, "prowess_annual.parquet"), index=False)
        cfg["fin_path"] = os.path.join(work, "prowess_annual.parquet")
        notes.append(f"Book equity found inside the chunks: {len(fin):,} company-years")
    return cfg, notes


def load_fin_file(path, work):
    d = pd.read_parquet(path) if path.lower().endswith((".parquet", ".pq")) else (
        pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path))
    m = detect(list(d.columns))
    if m["code"] is None or m["fy"] is None or m["be"] is None:
        raise SystemExit(f"Financials file {path}: need company code, financial-year end and net worth. Columns: {list(d.columns)}")
    fin = pd.DataFrame({"co_code": d[m["code"]].astype(str).str.strip(),
                        "co_finance_date": to_dt(d[m["fy"]]),
                        "net_worth": pd.to_numeric(d[m["be"]], errors="coerce")}).dropna()
    out = os.path.join(work, "prowess_annual.parquet")
    fin.to_parquet(out, index=False)
    return out, f"Book equity from {os.path.basename(path)}: {len(fin):,} company-years"


def placeholder_fin(codes, work):
    """No book equity supplied: every firm treated as positive book equity (filter switched off)."""
    rows = [(c, pd.Timestamp(f"{y}-03-31"), 1.0) for c in codes for y in range(1990, 2027)]
    fin = pd.DataFrame(rows, columns=["co_code", "co_finance_date", "net_worth"])
    out = os.path.join(work, "prowess_annual.parquet")
    fin.to_parquet(out, index=False)
    return out


def prepare_iima(path, work):
    d = pd.read_csv(path, na_values=["NA", ""])
    d.columns = [c.strip() for c in d.columns]
    dc = next(c for c in d.columns if c.lower() in ("date", "dates"))
    mk = next((c for c in d.columns if c.replace(" ", "").upper() in ("MF-RF", "MKT-RF", "MF", "MKT", "RMRF")), None)
    need = {"SMB", "HML", "WML", "RF"}
    up = {c.upper(): c for c in d.columns}
    if mk is None or not need <= set(up):
        raise SystemExit(f"IIMA factor file columns not recognised: {list(d.columns)}")
    fac = pd.DataFrame({"Date": pd.to_datetime(d[dc]).dt.strftime("%Y-%m-%d"),
                        "MF-RF": d[mk], "SMB": d[up["SMB"]], "HML": d[up["HML"]],
                        "WML": d[up["WML"]], "RF": d[up["RF"]]}).dropna()
    fp_ = os.path.join(work, "iima_daily_factors.csv")
    fac.to_csv(fp_, index=False)
    # Regime input: IIMA market total-return index, the same series used for Table 4 in the paper
    x = fac.set_index("Date")[["MF-RF", "RF"]] / 100.0
    idx = (1 + x["MF-RF"] + x["RF"]).cumprod()
    np_ = os.path.join(work, "regime_index.csv")
    pd.DataFrame({"Date": idx.index, "Close": idx.values}).to_csv(np_, index=False)
    return fp_, np_, fac["Date"].iloc[-1]
