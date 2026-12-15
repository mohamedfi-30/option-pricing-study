"""Données de marché : snapshot daté et reproductible, nettoyage, calibration.

download_snapshot  télécharge une fois (yfinance pour les prix et la chaîne d'options,
                   FRED pour le taux sans risque) et enregistre tout dans data/raw/<date>/
load_snapshot      relit le snapshot le plus récent (ou une date donnée), sans Internet
clean_chain        filtre la liquidité et calcule le prix de référence mid = (bid + ask) / 2
download_history   ajoute au snapshot un historique long (15 ans) pour GARCH et le backtesting de VaR
calibrate          sigma historique (+ IC), r, q, S0 -> data/processed/calibrated_params.json
market_vs_bs       prix de marché vs prix BS(sigma_hist) et volatilités implicites (smile)

Remarque méthodologique : les options sur SPY sont de style américain. On compare donc
surtout les options hors de la monnaie (puts K < S0, calls K >= S0), pour lesquelles la
prime d'exercice anticipé est négligeable devant l'écart bid-ask.
"""
from __future__ import annotations

import io
import json
import time
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .black_scholes import bs_price, implied_vol
from .estimation import TRADING_DAYS, drift_estimate, hist_vol

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


@dataclass
class Snapshot:
    folder: Path
    meta: dict
    prices: pd.Series  # clôtures ajustées, indexées par date
    options: pd.DataFrame  # chaîne brute (calls et puts, plusieurs échéances)
    rates: pd.Series  # série historique du taux (en décimal)
    prices_long: pd.Series | None = None  # historique long (prices_long.csv), si téléchargé

    @property
    def as_of(self) -> date:
        return date.fromisoformat(self.meta["as_of"])

    @property
    def S0(self) -> float:
        return float(self.meta["S0"])

    @property
    def r(self) -> float:
        return float(self.meta["r"])

    @property
    def q(self) -> float:
        return float(self.meta["q"])


# --------------------------------------------------------------------------- téléchargement

def _fetch_fred(series: str = "DGS3MO") -> pd.Series:
    """Série FRED via le CSV public (sans clé API). Valeurs en pourcentage -> décimal."""
    req = urllib.request.Request(FRED_URL.format(series=series), headers={"User-Agent": "option-pricing-study/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        df = pd.read_csv(io.StringIO(resp.read().decode("utf-8")))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    s = pd.to_numeric(df["value"], errors="coerce").dropna() / 100.0
    s.index = df.loc[s.index, "date"]
    return s.rename(series)


def _pick_expiries(expiries, as_of: date, targets=(30, 91, 182), min_days=7) -> list[str]:
    dates = [(e, (date.fromisoformat(e) - as_of).days) for e in expiries]
    dates = [(e, d) for e, d in dates if d >= min_days]
    chosen = []
    for t in targets:
        best = min(dates, key=lambda x: abs(x[1] - t), default=None)
        if best and best[0] not in chosen:
            chosen.append(best[0])
    return chosen


def download_snapshot(ticker: str = "SPY", history: str = "2y", targets=(30, 91, 182),
                      rate_series: str = "DGS3MO") -> Path:
    """Télécharge et fige un snapshot de marché dans data/raw/<date>_<ticker>/."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    hist = tk.history(period=history, auto_adjust=True)
    if hist.empty:
        raise RuntimeError(f"Aucun historique reçu pour {ticker}")
    prices = hist["Close"].copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
    as_of = prices.index[-1].date()
    S0 = float(prices.iloc[-1])

    expiries = _pick_expiries(tk.options, as_of, targets)
    frames = []
    for e in expiries:
        oc = tk.option_chain(e)
        for kind, df in (("call", oc.calls), ("put", oc.puts)):
            frames.append(df.assign(type=kind, expiry=e))
    options = pd.concat(frames, ignore_index=True)

    rate_source = f"FRED {rate_series}"
    try:
        rates = _fetch_fred(rate_series)
    except Exception as exc:  # repli : rendement du T-bill 13 semaines (^IRX) sur Yahoo
        irx = yf.Ticker("^IRX").history(period="1y")["Close"] / 100.0
        irx.index = pd.to_datetime(irx.index).tz_localize(None)
        rates, rate_source = irx.rename("IRX"), f"Yahoo ^IRX (FRED indisponible : {exc.__class__.__name__})"
    rates = rates[rates.index <= pd.Timestamp(as_of)]
    r = float(rates.iloc[-1])

    divs = tk.dividends
    divs.index = pd.to_datetime(divs.index).tz_localize(None)
    trailing = float(divs[divs.index > pd.Timestamp(as_of) - pd.Timedelta(days=365)].sum())
    q = float(np.log1p(trailing / S0))  # rendement continu équivalent

    folder = RAW_DIR / f"{as_of.isoformat()}_{ticker}"
    folder.mkdir(parents=True, exist_ok=True)
    prices.rename("close").to_csv(folder / "prices.csv", index_label="date")
    options.to_csv(folder / "options.csv", index=False)
    rates.rename("rate").to_csv(folder / "rates.csv", index_label="date")
    meta = {
        "ticker": ticker, "as_of": as_of.isoformat(), "downloaded_at": datetime.now().isoformat(timespec="seconds"),
        "S0": S0, "r": r, "rate_source": rate_source, "q": q, "trailing_dividends": trailing,
        "expiries": expiries, "n_options": int(len(options)),
        "price_source": "Yahoo Finance (yfinance), clôtures ajustées",
    }
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    download_history(folder)
    return folder


def download_history(folder: str | Path, years: int = 15) -> Path:
    """Ajoute au snapshot un historique long de clôtures ajustées, arrêté à la veille du snapshot.

    Le jour du snapshot est exclu : le snapshot fige un cours de séance, pas une clôture définitive.

    Deux ans de données suffisent pour estimer σ, mais pas pour un backtesting de VaR à 99 % :
    avec 1 000 jours d'estimation et environ 2 700 jours hors échantillon, on attend 27 violations.
    """
    import yfinance as yf

    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    end = pd.Timestamp(meta["as_of"]) + pd.Timedelta(days=1)  # borne de fin exclue par Yahoo
    start = end - pd.DateOffset(years=years)
    hist = pd.DataFrame()
    for attempt in range(3):  # l'API Yahoo renvoie parfois une réponse vide de façon transitoire
        hist = yf.Ticker(meta["ticker"]).history(start=start.date().isoformat(), end=end.date().isoformat(),
                                                 auto_adjust=True)
        if not hist.empty:
            break
        time.sleep(2 * (attempt + 1))
    if hist.empty:
        raise RuntimeError(f"Aucun historique long reçu pour {meta['ticker']}")
    prices = hist["Close"].copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
    prices = prices[prices.index < pd.Timestamp(meta["as_of"])]
    prices.rename("close").to_csv(folder / "prices_long.csv", index_label="date")
    meta["long_history"] = {"file": "prices_long.csv", "years": years, "start": prices.index[0].date().isoformat(),
                            "end": prices.index[-1].date().isoformat(), "n": int(len(prices)),
                            "downloaded_at": datetime.now().isoformat(timespec="seconds")}
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return folder / "prices_long.csv"


# --------------------------------------------------------------------------- lecture

def list_snapshots() -> list[Path]:
    if not RAW_DIR.exists():
        return []
    return sorted(p for p in RAW_DIR.iterdir() if (p / "metadata.json").exists())


def load_snapshot(folder: str | Path | None = None) -> Snapshot:
    """Charge un snapshot (le plus récent par défaut). Aucun accès réseau."""
    if folder is None:
        snaps = list_snapshots()
        if not snaps:
            raise FileNotFoundError("Aucun snapshot dans data/raw/. Lancez d'abord : py main.py --refresh")
        folder = snaps[-1]
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    prices = pd.read_csv(folder / "prices.csv", index_col="date", parse_dates=True)["close"]
    options = pd.read_csv(folder / "options.csv")
    rates = pd.read_csv(folder / "rates.csv", index_col="date", parse_dates=True)["rate"]
    long_file = folder / "prices_long.csv"
    prices_long = (pd.read_csv(long_file, index_col="date", parse_dates=True)["close"]
                   if long_file.exists() else None)
    return Snapshot(folder, meta, prices, options, rates, prices_long)


# --------------------------------------------------------------------------- traitement

def year_fraction(start: date, end: date | str) -> float:
    """Maturité en années : jours calendaires / 365."""
    end = date.fromisoformat(end) if isinstance(end, str) else end
    return (end - start).days / 365.0


def clean_chain(options: pd.DataFrame, as_of: date, max_rel_spread: float = 0.5) -> pd.DataFrame:
    """Filtre de liquidité et prix de référence.

    On élimine les contrats de volume nul ou d'open interest nul, les cotations incohérentes
    (bid <= 0 ou ask < bid) et les fourchettes trop larges (spread / mid > max_rel_spread).
    """
    df = options.copy()
    df["volume"] = pd.to_numeric(df.get("volume"), errors="coerce").fillna(0)
    df["openInterest"] = pd.to_numeric(df.get("openInterest"), errors="coerce").fillna(0)
    df = df[(df["volume"] > 0) & (df["openInterest"] > 0)]
    df = df[(df["bid"] > 0) & (df["ask"] >= df["bid"])]
    df = df.assign(mid=(df["bid"] + df["ask"]) / 2.0)
    df = df[(df["ask"] - df["bid"]) / df["mid"] <= max_rel_spread]
    df = df.assign(T=[year_fraction(as_of, e) for e in df["expiry"]])
    return df.reset_index(drop=True)


def calibrate(snap: Snapshot, window: int = TRADING_DAYS, save: bool = True) -> dict:
    """Paramètres d'entrée du modèle estimés sur le snapshot."""
    hv = hist_vol(snap.prices, window=window)
    drift = drift_estimate(snap.prices, sigma=hv["sigma"])
    params = {
        "ticker": snap.meta["ticker"], "as_of": snap.meta["as_of"], "S0": snap.S0, "r": snap.r,
        "rate_source": snap.meta["rate_source"], "q": snap.q, "sigma_hist": hv["sigma"],
        "sigma_ci_normal": hv["ci_normal"], "sigma_ci_robust": hv["ci_robust"],
        "sigma_ci_block": hv["ci_block"], "kurtosis": hv["kurtosis"],
        "n_returns": hv["n"], "mu_hat": drift["mu"], "mu_se": drift["se"], "mu_years": drift["years"],
        "expiries": snap.meta["expiries"],
    }
    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "calibrated_params.json").write_text(json.dumps(params, indent=2, ensure_ascii=False),
                                                              encoding="utf-8")
    return params


def market_vs_bs(snap: Snapshot, sigma: float, otm_only: bool = True, save: bool = True) -> pd.DataFrame:
    """Compare les prix mid observés aux prix BS(sigma) et calcule les volatilités implicites."""
    df = clean_chain(snap.options, snap.as_of)
    S0, r, q = snap.S0, snap.r, snap.q
    if otm_only:
        df = df[((df["type"] == "put") & (df["strike"] < S0)) | ((df["type"] == "call") & (df["strike"] >= S0))]
    out = []
    for kind, g in df.groupby("type"):
        bs = bs_price(S0, g["strike"].to_numpy(), g["T"].to_numpy(), r, sigma, q, kind)
        iv = implied_vol(g["mid"].to_numpy(), S0, g["strike"].to_numpy(), g["T"].to_numpy(), r, q, kind)
        out.append(g.assign(bs_price=bs, iv_brent=iv))
    res = pd.concat(out, ignore_index=True) if out else df.assign(bs_price=np.nan, iv_brent=np.nan)
    res = res.assign(error=res["bs_price"] - res["mid"], moneyness=res["strike"] / S0)
    res = res.rename(columns={"impliedVolatility": "iv_yahoo"})
    cols = ["expiry", "T", "type", "strike", "moneyness", "bid", "ask", "mid", "bs_price", "error",
            "iv_brent", "iv_yahoo", "volume", "openInterest"]
    res = res[[c for c in cols if c in res.columns]].sort_values(["expiry", "strike"]).reset_index(drop=True)
    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        res.to_csv(PROCESSED_DIR / "market_vs_bs.csv", index=False, encoding="utf-8-sig")
    return res
