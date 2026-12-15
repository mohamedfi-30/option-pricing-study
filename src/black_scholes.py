"""Modèle de Black-Scholes-Merton : prix fermés, Grecques et volatilité implicite.

Hypothèses : marché sans friction, taux r et volatilité sigma constants, sous-jacent
suivant un mouvement brownien géométrique avec un rendement continu du dividende q.

Toutes les fonctions acceptent des scalaires ou des tableaux numpy (broadcasting) :
on peut ainsi tracer directement un profil en fonction de S0 ou de K.

Conventions d'unités :
    T, theta  en années (theta = dV/dt = -dV/dT, par an)
    vega      pour une variation de sigma de 1,00 (diviser par 100 pour 1 point de vol)
    rho       pour une variation de r de 1,00
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

KINDS = ("call", "put")


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"kind doit valoir 'call' ou 'put', pas {kind!r}")


def _out(x):
    """Renvoie un float pour une entrée scalaire, un tableau sinon."""
    x = np.asarray(x, dtype=float)
    return float(x) if x.ndim == 0 else x


def d1_d2(S0, K, T, r, sigma, q=0.0):
    """Calcule d1 et d2 de la formule de Black-Scholes-Merton."""
    S0, K, T, r, sigma, q = (np.asarray(a, dtype=float) for a in (S0, K, T, r, sigma, q))
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def bs_price(S0, K, T, r, sigma, q=0.0, kind="call"):
    """Prix d'un call ou d'un put européen.

    C = S0 e^{-qT} N(d1) - K e^{-rT} N(d2)
    P = K e^{-rT} N(-d2) - S0 e^{-qT} N(-d1)
    """
    _check_kind(kind)
    d1, d2 = d1_d2(S0, K, T, r, sigma, q)
    S0, K, T, r, q = (np.asarray(a, dtype=float) for a in (S0, K, T, r, q))
    disc_q = S0 * np.exp(-q * T)
    disc_k = K * np.exp(-r * T)
    if kind == "call":
        price = disc_q * norm.cdf(d1) - disc_k * norm.cdf(d2)
    else:
        price = disc_k * norm.cdf(-d2) - disc_q * norm.cdf(-d1)
    return _out(price)


def bs_greeks(S0, K, T, r, sigma, q=0.0, kind="call") -> dict:
    """Grecques analytiques : delta, gamma, vega, theta (= -dV/dT) et rho."""
    _check_kind(kind)
    d1, d2 = d1_d2(S0, K, T, r, sigma, q)
    S0, K, T, r, sigma, q = (np.asarray(a, dtype=float) for a in (S0, K, T, r, sigma, q))
    eq, er = np.exp(-q * T), np.exp(-r * T)
    pdf_d1 = norm.pdf(d1)
    sqrt_t = np.sqrt(T)

    gamma = eq * pdf_d1 / (S0 * sigma * sqrt_t)
    vega = S0 * eq * pdf_d1 * sqrt_t
    time_decay = -S0 * eq * pdf_d1 * sigma / (2.0 * sqrt_t)
    if kind == "call":
        delta = eq * norm.cdf(d1)
        theta = time_decay - r * K * er * norm.cdf(d2) + q * S0 * eq * norm.cdf(d1)
        rho = K * T * er * norm.cdf(d2)
    else:
        delta = eq * (norm.cdf(d1) - 1.0)
        theta = time_decay + r * K * er * norm.cdf(-d2) - q * S0 * eq * norm.cdf(-d1)
        rho = -K * T * er * norm.cdf(-d2)
    return {
        "delta": _out(delta),
        "gamma": _out(gamma),
        "vega": _out(vega),
        "theta": _out(theta),
        "rho": _out(rho),
    }


def pde_residual(S0, K, T, r, sigma, q=0.0, kind="call"):
    """Résidu de l'EDP de Black-Scholes : Theta + 1/2 sigma^2 S0^2 Gamma + (r-q) S0 Delta - r V.

    Il doit être nul (aux erreurs d'arrondi près) : c'est une vérification croisée
    indépendante du prix et des Grecques.
    """
    g = bs_greeks(S0, K, T, r, sigma, q, kind)
    v = np.asarray(bs_price(S0, K, T, r, sigma, q, kind))
    S0 = np.asarray(S0, dtype=float)
    res = g["theta"] + 0.5 * sigma**2 * S0**2 * g["gamma"] + (r - q) * S0 * g["delta"] - r * v
    return _out(res)


def arbitrage_bounds(S0, K, T, r, q=0.0, kind="call"):
    """Bornes de non-arbitrage (indépendantes du modèle) : (borne basse, borne haute)."""
    _check_kind(kind)
    S0, K, T, r, q = (np.asarray(a, dtype=float) for a in (S0, K, T, r, q))
    fwd_s = S0 * np.exp(-q * T)
    pv_k = K * np.exp(-r * T)
    if kind == "call":
        return _out(np.maximum(fwd_s - pv_k, 0.0)), _out(fwd_s)
    return _out(np.maximum(pv_k - fwd_s, 0.0)), _out(pv_k)


def check_arbitrage_bounds(S0, K, T, r, sigma, q=0.0, kind="call", tol=1e-12):
    """Vrai si le prix BS respecte les bornes de non-arbitrage."""
    lo, hi = arbitrage_bounds(S0, K, T, r, q, kind)
    p = bs_price(S0, K, T, r, sigma, q, kind)
    return np.all((np.asarray(p) >= np.asarray(lo) - tol) & (np.asarray(p) <= np.asarray(hi) + tol))


def _implied_vol_scalar(price, S0, K, T, r, q, kind, lo, hi, xtol):
    lower, upper = arbitrage_bounds(S0, K, T, r, q, kind)
    if not np.isfinite(price) or price <= lower or price >= upper or T <= 0:
        return np.nan

    def f(sig):
        return bs_price(S0, K, T, r, sig, q, kind) - price

    f_lo, f_hi = f(lo), f(hi)
    if f_lo > 0 or f_hi < 0:  # racine hors de l'intervalle de recherche
        return np.nan
    return brentq(f, lo, hi, xtol=xtol, maxiter=200)


def implied_vol(price, S0, K, T, r, q=0.0, kind="call", lo=1e-6, hi=5.0, xtol=1e-12):
    """Volatilité implicite par la méthode de Brent.

    Le prix BS est strictement croissant en sigma (vega > 0) et tend vers les bornes
    d'arbitrage quand sigma -> 0 ou sigma -> infini : la racine existe et est unique dès
    que le prix est strictement entre ces bornes. Sinon on renvoie NaN.
    """
    _check_kind(kind)
    arrays = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (price, S0, K, T, r, q)))
    if arrays[0].ndim == 0:
        return float(_implied_vol_scalar(*(float(a) for a in arrays), kind, lo, hi, xtol))
    flat = [a.ravel() for a in arrays]
    out = np.array(
        [_implied_vol_scalar(*vals, kind, lo, hi, xtol) for vals in zip(*flat, strict=True)], dtype=float
    )
    return out.reshape(arrays[0].shape)
