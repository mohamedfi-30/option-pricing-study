"""Couverture dynamique en delta : erreur de couverture discrète et risque de volatilité.

Un teneur de marché vend une option au prix BS(sigma_imp) et la couvre en delta, avec N
rebalancements, en finançant ses positions au taux r. Le sous-jacent suit, sous la mesure
historique P, un mouvement brownien géométrique de rendement total mu (dividendes compris)
et de volatilité réelle sigma_real.

Trois résultats sont démontrés numériquement :

1. Erreur de couverture discrète (Boyle & Emanuel 1980) : même avec le bon modèle
   (sigma_imp = sigma_real), le P&L final n'est pas nul ; son écart-type décroît en 1/sqrt(N).
2. Identité de martingale : si mu = r, l'espérance du P&L actualisé vaut exactement
   C(sigma_imp) - C(sigma_real), quelle que soit la stratégie de couverture (le gain actualisé
   d'une position autofinancée est une martingale). Vendre la volatilité plus cher qu'elle ne se
   réalise rapporte en moyenne ; la couverture ne change que la dispersion.
3. Le choix de la volatilité de couverture : avec le delta calculé à sigma_real, le P&L converge
   vers une constante quand N -> infini ; avec le delta à sigma_imp, il reste dépendant du chemin,
   égal à 1/2 int e^{-rt} Gamma_t S_t^2 (sigma_imp^2 - sigma_real^2) dt.

Les coûts de transaction proportionnels (Leland 1985) créent un arbitrage : rebalancer plus
souvent réduit l'erreur de couverture mais augmente le coût moyen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .benchmarks import loglog_slope
from .black_scholes import _check_kind, bs_greeks, bs_price, d1_d2


def _delta(S, K, tau, r, sigma, q, kind):
    d1, _ = d1_d2(S, K, tau, r, sigma, q)
    eq = np.exp(-q * tau)
    return eq * norm.cdf(d1) if kind == "call" else eq * (norm.cdf(d1) - 1.0)


def simulate_delta_hedge(S0, K, T, r, q, sigma_imp, sigma_real, mu, n_rebal=52, n_paths=20_000, kind="call",
                         hedge_vol="implied", cost=0.0, seed=None) -> dict:
    """P&L actualisé (en t = 0) d'une option vendue au prix BS(sigma_imp) et couverte en delta.

    hedge_vol : "implied" (delta calculé avec sigma_imp, la pratique de marché) ou "real" (avec sigma_real).
    cost : coût proportionnel payé sur chaque transaction, en fraction du montant échangé.
    Les dividendes (rendement q) versés sur les actions détenues sont placés au taux r.
    """
    _check_kind(kind)
    if hedge_vol not in ("implied", "real"):
        raise ValueError("hedge_vol doit valoir 'implied' ou 'real'")
    sig_h = sigma_imp if hedge_vol == "implied" else sigma_real
    rng = np.random.default_rng(seed)
    dt = T / n_rebal
    growth = np.exp(r * dt)

    S = np.full(n_paths, float(S0))
    premium = bs_price(S0, K, T, r, sigma_imp, q, kind)
    delta = np.full(n_paths, _delta(S0, K, T, r, sig_h, q, kind))
    costs = cost * np.abs(delta) * S
    cash = premium - delta * S - costs
    for i in range(1, n_rebal + 1):
        z = rng.standard_normal(n_paths)
        S = S * np.exp((mu - q - 0.5 * sigma_real**2) * dt + sigma_real * np.sqrt(dt) * z)
        cash = cash * growth + delta * S * (np.exp(q * dt) - 1.0)  # intérêts et dividendes de la période
        if i < n_rebal:
            new_delta = _delta(S, K, T - i * dt, r, sig_h, q, kind)
            trade = new_delta - delta
            c = cost * np.abs(trade) * S
            cash -= trade * S + c
            costs = costs * growth + c
            delta = new_delta
    payoff = np.maximum(S - K, 0.0) if kind == "call" else np.maximum(K - S, 0.0)
    disc = np.exp(-r * T)
    return {"pnl": disc * (cash + delta * S - payoff), "costs": disc * costs, "premium": premium, "ST": S}


def kamal_derman_sd(S0, K, T, r, q, sigma, n_rebal, kind="call") -> float:
    """Approximation de l'écart-type de l'erreur de couverture discrète : sqrt(pi / (4N)) * sigma * vega."""
    vega = bs_greeks(S0, K, T, r, sigma, q, kind)["vega"]
    return float(np.sqrt(np.pi / (4 * n_rebal)) * sigma * vega)


def hedge_error_study(S0, K, T, r, q, sigma, n_rebal_list=(4, 8, 16, 32, 64, 128, 256), n_paths=20_000,
                      kind="call", seed=0) -> pd.DataFrame:
    """Bon modèle (sigma_imp = sigma_real, mu = r) : écart-type du P&L en fonction de la fréquence N."""
    rows = []
    for j, n in enumerate(n_rebal_list):
        pnl = simulate_delta_hedge(S0, K, T, r, q, sigma, sigma, r, n, n_paths, kind, seed=seed + j)["pnl"]
        rows.append({"N": n, "P&L moyen": pnl.mean(), "SE moyenne": pnl.std(ddof=1) / np.sqrt(pnl.size),
                     "écart-type P&L": pnl.std(ddof=1), "approx. Kamal-Derman": kamal_derman_sd(S0, K, T, r, q, sigma,
                                                                                                n, kind)})
    df = pd.DataFrame(rows)
    if len(df) >= 2:
        df.attrs["slope"], df.attrs["intercept"] = loglog_slope(df["N"], df["écart-type P&L"])
    else:
        df.attrs["slope"] = df.attrs["intercept"] = float("nan")
    return df


def wrong_vol_study(S0, K, T, r, q, sigma_imp, sigma_real_list, n_rebal=252, n_paths=20_000, kind="call",
                    seed=0) -> pd.DataFrame:
    """Vente à sigma_imp, volatilité réalisée sigma_real, mu = r : P&L selon la volatilité de couverture."""
    rows = []
    c_imp = bs_price(S0, K, T, r, sigma_imp, q, kind)
    for j, s_real in enumerate(sigma_real_list):
        theo = c_imp - bs_price(S0, K, T, r, s_real, q, kind)
        for hv in ("implied", "real"):
            pnl = simulate_delta_hedge(S0, K, T, r, q, sigma_imp, s_real, r, n_rebal, n_paths, kind, hv,
                                       seed=seed + j)["pnl"]
            se = pnl.std(ddof=1) / np.sqrt(pnl.size)
            rows.append({"σ réalisée": s_real, "delta calculé avec": "σ implicite" if hv == "implied" else "σ réalisée",
                         "P&L moyen": pnl.mean(), "SE": se, "écart-type P&L": pnl.std(ddof=1),
                         "C(σ_imp) − C(σ_réel)": theo, "théorie dans IC": abs(pnl.mean() - theo) <= 1.96 * se})
    return pd.DataFrame(rows)


def transaction_cost_study(S0, K, T, r, q, sigma, cost=0.001, n_rebal_list=(4, 16, 64, 256), n_paths=20_000,
                           kind="call", seed=0) -> pd.DataFrame:
    """Coûts proportionnels : coût moyen croissant et écart-type décroissant avec la fréquence N."""
    rows = []
    for j, n in enumerate(n_rebal_list):
        out = simulate_delta_hedge(S0, K, T, r, q, sigma, sigma, r, n, n_paths, kind, cost=cost, seed=seed + j)
        rows.append({"N": n, "coût moyen": out["costs"].mean(), "P&L moyen": out["pnl"].mean(),
                     "écart-type P&L": out["pnl"].std(ddof=1)})
    return pd.DataFrame(rows)
