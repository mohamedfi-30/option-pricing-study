"""Estimation Monte-Carlo des Grecques.

Trois familles d'estimateurs (Glasserman 2003, chap. 7 ; Broadie & Glasserman 1996) :

1. Différences finies centrées (« bump and revalue »).
   Avec Common Random Numbers (CRN, Glasserman & Yao 1992) on réutilise exactement les
   mêmes tirages Z pour V(theta + h), V(theta) et V(theta - h) : l'estimateur devient une
   moyenne de différences par trajectoire, dont la variance reste bornée quand h -> 0
   pour un payoff lipschitzien (delta). Sans CRN, les bruits indépendants s'additionnent
   et sont divisés par h (delta) ou h^2 (gamma) : la variance explose en O(1/(N h^2))
   et O(1/(N h^4)).

2. Méthode trajectorielle (pathwise) : on dérive le payoff le long de chaque trajectoire.
   Sans biais pour delta et vega (payoff continu), inutilisable pour gamma du call
   (dérivée du payoff discontinue en K).

3. Ratio de vraisemblance (likelihood ratio) : on dérive la densité de S_T, pas le payoff.
   Sans biais même pour gamma, au prix d'une variance plus élevée.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .black_scholes import bs_greeks
from .monte_carlo import draw_normals, payoff, terminal_prices

GREEKS = ("delta", "gamma", "vega", "theta", "rho")


def discounted_payoffs(S0, K, T, r, sigma, q, kind, Z):
    """Payoffs actualisés trajectoire par trajectoire (estimateur brut, non moyenné)."""
    return np.exp(-r * T) * payoff(terminal_prices(S0, T, r, sigma, q, Z), K, kind)


def default_bumps(S0, T, sigma, rel_eps=0.01) -> dict:
    """Pas de différences finies : relatifs pour S0, sigma et T, absolu pour r."""
    return {"S0": rel_eps * S0, "sigma": rel_eps * sigma, "T": rel_eps * T, "r": 1e-3}


def mc_greeks_fd(S0, K, T, r, sigma, q=0.0, kind="call", n_paths=200_000, seed=None, Z=None,
                 rel_eps=0.01, crn=True) -> pd.DataFrame:
    """Grecques par différences finies centrées, avec (crn=True) ou sans CRN.

    Renvoie un DataFrame indexé par la Grecque avec les colonnes value et se.
    """
    base = dict(S0=S0, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind)
    h = default_bumps(S0, T, sigma, rel_eps)
    rng = np.random.default_rng(seed)
    if crn:
        Z = rng.standard_normal(n_paths) if Z is None else np.asarray(Z, dtype=float)
        n = Z.size
    else:
        n = n_paths

    def samples(**overrides):
        p = {**base, **overrides}
        z = Z if crn else rng.standard_normal(n)
        return discounted_payoffs(p["S0"], p["K"], p["T"], p["r"], p["sigma"], p["q"], p["kind"], z)

    def combine(terms):
        """terms = [(coef, samples), ...] -> (estimation, erreur standard)."""
        if crn:  # même Z : moyenne d'une combinaison par trajectoire
            per_path = sum(c * s for c, s in terms)
            return per_path.mean(), per_path.std(ddof=1) / np.sqrt(n)
        value = sum(c * s.mean() for c, s in terms)  # tirages indépendants : variances additives
        se = np.sqrt(sum(c**2 * s.var(ddof=1) for c, s in terms) / n)
        return value, se

    hs, hv, ht, hr = h["S0"], h["sigma"], h["T"], h["r"]
    up_s, mid, down_s = samples(S0=S0 + hs), samples(), samples(S0=S0 - hs)
    out = {
        "delta": combine([(1 / (2 * hs), up_s), (-1 / (2 * hs), down_s)]),
        "gamma": combine([(1 / hs**2, up_s), (-2 / hs**2, mid), (1 / hs**2, down_s)]),
        "vega": combine([(1 / (2 * hv), samples(sigma=sigma + hv)), (-1 / (2 * hv), samples(sigma=sigma - hv))]),
        "theta": combine([(1 / (2 * ht), samples(T=T - ht)), (-1 / (2 * ht), samples(T=T + ht))]),
        "rho": combine([(1 / (2 * hr), samples(r=r + hr)), (-1 / (2 * hr), samples(r=r - hr))]),
    }
    return pd.DataFrame(out, index=["value", "se"]).T.astype(float)


def _mean_se(x: np.ndarray):
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))


def pathwise_greeks(S0, K, T, r, sigma, q=0.0, kind="call", Z=None, n_paths=200_000, seed=None) -> pd.DataFrame:
    """Delta et vega par la méthode trajectorielle (Broadie & Glasserman 1996).

    dS_T/dS0 = S_T/S0 ;  dS_T/dsigma = S_T (sqrt(T) Z - sigma T)
    call : delta = e^{-rT} E[1{S_T > K} S_T/S0]
    """
    Z = draw_normals(n_paths, seed=seed) if Z is None else np.asarray(Z, dtype=float)
    ST = terminal_prices(S0, T, r, sigma, q, Z)
    disc = np.exp(-r * T)
    sign, itm = (1.0, ST > K) if kind == "call" else (-1.0, ST < K)
    delta = sign * disc * itm * ST / S0
    vega = sign * disc * itm * ST * (np.sqrt(T) * Z - sigma * T)
    return pd.DataFrame({"delta": _mean_se(delta), "vega": _mean_se(vega)}, index=["value", "se"]).T


def likelihood_ratio_greeks(S0, K, T, r, sigma, q=0.0, kind="call", Z=None, n_paths=200_000,
                            seed=None) -> pd.DataFrame:
    """Delta et gamma par ratio de vraisemblance (score de la densité log-normale de S_T).

    delta = e^{-rT} E[payoff * Z / (S0 sigma sqrt(T))]
    gamma = e^{-rT} E[payoff * ((Z^2 - 1)/(S0^2 sigma^2 T) - Z/(S0^2 sigma sqrt(T)))]
    """
    Z = draw_normals(n_paths, seed=seed) if Z is None else np.asarray(Z, dtype=float)
    y = discounted_payoffs(S0, K, T, r, sigma, q, kind, Z)
    st = sigma * np.sqrt(T)
    delta = y * Z / (S0 * st)
    gamma = y * ((Z**2 - 1) / (S0**2 * st**2) - Z / (S0**2 * st))
    return pd.DataFrame({"delta": _mean_se(delta), "gamma": _mean_se(gamma)}, index=["value", "se"]).T


def greeks_comparison(S0, K, T, r, sigma, q=0.0, kind="call", n_paths=200_000, seed=0,
                      rel_eps=0.01) -> pd.DataFrame:
    """Tableau comparatif : BS fermé / DF avec CRN / DF sans CRN / pathwise / ratio de vraisemblance."""
    bs = bs_greeks(S0, K, T, r, sigma, q, kind)
    Z = draw_normals(n_paths, seed=seed)
    fd_crn = mc_greeks_fd(S0, K, T, r, sigma, q, kind, Z=Z, rel_eps=rel_eps, crn=True)
    fd_ind = mc_greeks_fd(S0, K, T, r, sigma, q, kind, n_paths=n_paths, seed=seed + 1,
                          rel_eps=rel_eps, crn=False)
    pw = pathwise_greeks(S0, K, T, r, sigma, q, kind, Z=Z)
    lr = likelihood_ratio_greeks(S0, K, T, r, sigma, q, kind, Z=Z)

    rows = []
    for g in GREEKS:
        row = {"grecque": g, "BS (fermé)": bs[g],
               "DF + CRN": fd_crn.loc[g, "value"], "SE DF + CRN": fd_crn.loc[g, "se"],
               "DF sans CRN": fd_ind.loc[g, "value"], "SE DF sans CRN": fd_ind.loc[g, "se"],
               "Pathwise": pw.loc[g, "value"] if g in pw.index else np.nan,
               "SE Pathwise": pw.loc[g, "se"] if g in pw.index else np.nan,
               "Ratio de vraisemblance": lr.loc[g, "value"] if g in lr.index else np.nan,
               "SE RV": lr.loc[g, "se"] if g in lr.index else np.nan}
        rows.append(row)
    return pd.DataFrame(rows).set_index("grecque")


def gamma_variance_study(S0, K, T, r, sigma, q=0.0, kind="call", rel_eps_list=(0.001, 0.003, 0.01, 0.03, 0.1),
                         n_paths=20_000, n_rep=40, seed=0) -> pd.DataFrame:
    """Écart-type empirique (sur n_rep réplications) des estimateurs de gamma selon le pas h.

    Met en évidence : sans CRN l'écart-type explose quand h diminue ; avec CRN il croît
    plus lentement (payoff à dérivée discontinue) ; le ratio de vraisemblance ne dépend pas de h.
    """
    gamma_bs = bs_greeks(S0, K, T, r, sigma, q, kind)["gamma"]
    rng = np.random.default_rng(seed)
    rows = []
    for eps in rel_eps_list:
        est = {"DF sans CRN": [], "DF + CRN": [], "Ratio de vraisemblance": []}
        for _ in range(n_rep):
            s = int(rng.integers(0, 2**31 - 1))
            est["DF + CRN"].append(mc_greeks_fd(S0, K, T, r, sigma, q, kind, n_paths=n_paths, seed=s,
                                                rel_eps=eps, crn=True).loc["gamma", "value"])
            est["DF sans CRN"].append(mc_greeks_fd(S0, K, T, r, sigma, q, kind, n_paths=n_paths, seed=s,
                                                   rel_eps=eps, crn=False).loc["gamma", "value"])
            est["Ratio de vraisemblance"].append(
                likelihood_ratio_greeks(S0, K, T, r, sigma, q, kind, n_paths=n_paths, seed=s).loc["gamma", "value"])
        for method, vals in est.items():
            vals = np.asarray(vals)
            rows.append({"rel_eps": eps, "h": eps * S0, "méthode": method, "moyenne": vals.mean(),
                         "écart-type": vals.std(ddof=1), "biais": vals.mean() - gamma_bs,
                         "rmse": np.sqrt(np.mean((vals - gamma_bs) ** 2))})
    return pd.DataFrame(rows)
