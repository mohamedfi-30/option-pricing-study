"""Application actuarielle : garantie plancher à l'échéance d'un contrat en unités de compte.

Contrat : une prime unique P est investie dans un fonds F qui suit le sous-jacent, diminué
de frais de gestion continus m. À l'échéance T, l'assuré reçoit max(F_T, G) : l'assureur
doit payer le complément (G - F_T)^+, qui est exactement le payoff d'un put de strike G
(Brennan & Schwartz 1976). Les frais jouent le rôle d'un rendement de dividende q = m.

Deux approches de valorisation et de provisionnement (Boyle & Hardy 1997 ; Hardy 2003) :

1. Market-consistent (mesure risque-neutre Q) : coût de couverture = prix BS du put.
   C'est la logique de la valeur temps des options et garanties (TVOG) en Solvabilité II.
2. Actuarielle (mesure historique P, dérive mu) : on simule le coût actualisé de la
   garantie et on provisionne un quantile (VaR) ou une espérance conditionnelle de queue
   (CTE, aussi appelée TVaR). C'est la logique des réserves prudentes et du SCR.

Garantie GMMB (Guaranteed Minimum Maturity Benefit) avec démographie (seconde partie) :
la garantie n'est due qu'aux assurés vivants et toujours en portefeuille à l'échéance.

* Mortalité : loi de Makeham mu_x = A + B c^x avec les paramètres de Dickson, Hardy & Waters (2013,
  exemple 3.13 : A = 0,00022, B = 2,7e-6, c = 1,124), d'où tpx = exp(-A t - B c^x (c^t - 1) / ln c).
  La loi est supposée connue : le risque de table et de tendance (longévité) n'est pas modélisé.
* Rachats : taux constant lambda, indépendant du marché (les rachats dynamiques, plus fréquents quand
  la garantie est hors de la monnaie, sont une extension).
* Mortalité et rachats étant indépendants des marchés financiers, la valeur sous Q se factorise :
      garantie = tpx e^{-lambda T} Put(F0, G, T, r, sigma, q = m)
      frais    = m F0 int_0^T e^{-m t} tpx e^{-lambda t} dt     (E^Q[e^{-rt} F_t] = F0 e^{-m t})
  et la marge de l'assureur (NAV) vaut frais - garantie.
* SCR action en formule standard Solvabilité II (Règlement délégué 2015/35, art. 169 et 172) :
  choc instantané de -(39 % + SA) sur le fonds (actions de type 1, ajustement symétrique SA borné
  à +/- 10 %), SCR = perte de NAV. Le choc augmente la garantie et réduit les frais futurs.
* Mutualisation : sur n contrats exposés au même fonds, le risque de mortalité se diversifie
  (loi des grands nombres) mais pas le risque financier, commun à tous les contrats.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import integrate

from .black_scholes import bs_price
from .monte_carlo import _summarize, draw_normals, mc_price, payoff

SUSM = {"A": 0.00022, "B": 2.7e-6, "c": 1.124}  # loi de Makeham de Dickson, Hardy & Waters (2013), ex. 3.13
EQUITY_SHOCK_TYPE1 = 0.39  # Règlement délégué (UE) 2015/35, art. 169 : actions de type 1, avant ajustement symétrique


def guarantee_value_q(P, G, T, r, sigma, fee=0.0, n_paths=200_000, seed=0) -> dict:
    """Valeur market-consistent de la garantie : formule fermée et contrôle Monte-Carlo."""
    closed = bs_price(P, G, T, r, sigma, q=fee, kind="put")
    mc = mc_price(P, G, T, r, sigma, q=fee, kind="put", n_paths=n_paths, method="antithetic", seed=seed)
    return {"BS": closed, "MC": mc.price, "MC SE": mc.se, "MC contient BS": mc.contains(closed)}


def simulate_guarantee_cost_p(P, G, T, r, mu, sigma, fee=0.0, n_paths=200_000, seed=0) -> np.ndarray:
    """Coût actualisé au taux sans risque de la garantie, simulé sous la mesure historique P."""
    Z = draw_normals(n_paths, seed=seed)
    FT = P * np.exp((mu - fee - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    return np.exp(-r * T) * payoff(FT, G, "put")


def risk_measures(losses: np.ndarray, level: float = 0.995) -> dict:
    """Espérance, VaR et CTE (TVaR) d'une distribution de pertes simulées."""
    losses = np.asarray(losses, dtype=float)
    var = float(np.quantile(losses, level))
    tail = losses[losses >= var]
    return {"espérance": float(losses.mean()), "proba de payer": float(np.mean(losses > 0)),
            f"VaR {level:.1%}": var, f"CTE {level:.1%}": float(tail.mean()) if tail.size else var}


def compare_approaches(P, T_list, G_ratios, r, mu, sigma, fee=0.0, level=0.995, n_paths=200_000,
                       seed=0) -> pd.DataFrame:
    """Tableau comparatif des deux approches pour plusieurs niveaux de garantie et maturités."""
    rows = []
    for T in T_list:
        for g in G_ratios:
            G = g * P
            val_q = bs_price(P, G, T, r, sigma, q=fee, kind="put")
            losses = simulate_guarantee_cost_p(P, G, T, r, mu, sigma, fee, n_paths, seed)
            rm = risk_measures(losses, level)
            rows.append({"T (ans)": T, "G / P": g, "valeur sous Q (BS)": val_q,
                         "espérance sous P": rm["espérance"], "proba de payer (P)": rm["proba de payer"],
                         f"VaR {level:.1%} (P)": rm[f"VaR {level:.1%}"],
                         f"CTE {level:.1%} (P)": rm[f"CTE {level:.1%}"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- démographie et GMMB

def survival(age, t, A=SUSM["A"], B=SUSM["B"], c=SUSM["c"]):
    """Probabilité de survie tpx sous la loi de Makeham mu_x = A + B c^x."""
    t = np.asarray(t, dtype=float)
    out = np.exp(-A * t - B * c**age * (c**t - 1.0) / np.log(c))
    return float(out) if out.ndim == 0 else out


def in_force(age, t, lapse=0.0):
    """Probabilité qu'un contrat soit encore en portefeuille en t : survie et absence de rachat."""
    return survival(age, t) * np.exp(-lapse * np.asarray(t, dtype=float))


def gmmb_value(F0, G, T, r, sigma, fee, age=50, lapse=0.0) -> dict:
    """Valeur market-consistent (sous Q) de la garantie, des frais futurs et de la marge (NAV)."""
    p_T = float(in_force(age, T, lapse))
    put = bs_price(F0, G, T, r, sigma, fee, "put")
    fees = fee * F0 * integrate.quad(lambda t: np.exp(-fee * t) * in_force(age, t, lapse), 0.0, T)[0]
    guarantee = p_T * put
    return {"proba en vigueur à T": p_T, "put (sans démographie)": put, "garantie": guarantee,
            "frais futurs": fees, "NAV": fees - guarantee}


def gmmb_mc(F0, G, T, r, sigma, fee, age=50, lapse=0.0, n_paths=200_000, seed=0, alpha=0.05):
    """Contrôle Monte-Carlo de la garantie : fonds et présence en portefeuille tirés pour chaque contrat."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_paths)
    FT = F0 * np.exp((r - fee - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    alive = rng.random(n_paths) < in_force(age, T, lapse)
    return _summarize(np.exp(-r * T) * alive * payoff(FT, G, "put"), "gmmb-mc", alpha)


def scr_equity(F0, G, T, r, sigma, fee, age=50, lapse=0.0, sym_adj=0.0) -> dict:
    """SCR action : perte de NAV après un choc instantané de -(39 % + SA) sur le fonds."""
    if not -0.10 <= sym_adj <= 0.10:
        raise ValueError("L'ajustement symétrique est borné à +/- 10 %")
    shock = EQUITY_SHOCK_TYPE1 + sym_adj
    base = gmmb_value(F0, G, T, r, sigma, fee, age, lapse)
    stressed = gmmb_value(F0 * (1 - shock), G, T, r, sigma, fee, age, lapse)
    return {"choc": shock, "NAV": base["NAV"], "NAV choquée": stressed["NAV"],
            "garantie": base["garantie"], "garantie choquée": stressed["garantie"],
            "frais futurs": base["frais futurs"], "frais futurs choqués": stressed["frais futurs"],
            "SCR action": max(base["NAV"] - stressed["NAV"], 0.0)}


def scr_table(F0, G_ratios, T, r, sigma, fee, age=50, lapse=0.0, sym_adjs=(-0.10, 0.0, 0.10)) -> pd.DataFrame:
    rows = []
    for g in G_ratios:
        for sa in sym_adjs:
            res = scr_equity(F0, g * F0, T, r, sigma, fee, age, lapse, sa)
            rows.append({"G / F0": g, "ajustement symétrique": sa, **res})
    return pd.DataFrame(rows)


def pooling_study(F0, G, T, r, mu, sigma, fee, age=50, lapse=0.0, n_policies=(1, 10, 100, 1_000, 10_000),
                  n_scen=50_000, level=0.995, seed=0) -> pd.DataFrame:
    """Perte par contrat d'un portefeuille de n contrats exposés au même fonds, simulée sous P.

    La proportion de contrats en vigueur suit une loi binomiale(n, p) indépendante du fonds : quand n
    grandit, elle tend vers p et seule subsiste la variabilité financière, qui ne se diversifie pas.
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_scen)
    FT = F0 * np.exp((mu - fee - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    X = np.exp(-r * T) * payoff(FT, G, "put")
    p = float(in_force(age, T, lapse))
    rows = []
    for n in n_policies:
        share = rng.binomial(n, p, size=n_scen) / n
        loss = share * X
        var = float(np.quantile(loss, level))
        rows.append({"contrats": n, "perte moyenne par contrat": loss.mean(), "écart-type par contrat": loss.std(),
                     "coefficient de variation": loss.std() / loss.mean(), f"VaR {level:.1%} par contrat": var})
    limit = p * X
    rows.append({"contrats": np.inf, "perte moyenne par contrat": limit.mean(), "écart-type par contrat": limit.std(),
                 "coefficient de variation": limit.std() / limit.mean(),
                 f"VaR {level:.1%} par contrat": float(np.quantile(limit, level))})
    return pd.DataFrame(rows)
