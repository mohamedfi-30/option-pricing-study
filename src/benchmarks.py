"""Études numériques qui confrontent Monte-Carlo à la théorie.

Chaque fonction vérifie un résultat précis du cadre théorique :
    variance_reduction_table  MC vs BS par régime de moneyness et par méthode
    convergence_study         trajectoire de l'estimateur et tunnel de confiance en fonction de N
    rmse_study / loglog_slope vitesse de convergence en N^{-1/2} (TCL)
    coverage_study            taux de couverture empirique des IC à 95 %
    euler_bias_study          biais faible du schéma d'Euler en O(dt)
    martingale_test           E^Q[e^{-(r-q)t} S_t] = S0 (test de type Solvabilité II)
    uncertainty_decomposition erreur MC vs risque de paramètre vs risque de modèle
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .black_scholes import bs_price
from .monte_carlo import METHODS, draw_normals, mc_price, payoff, simulate_paths, terminal_prices

DEFAULT_PARAMS = dict(S0=100.0, K=100.0, T=1.0, r=0.03, sigma=0.20, q=0.0)


def moneyness_grid(S0: float, kind: str = "call", ratios=(0.9, 1.0, 1.1)) -> list[tuple[str, float]]:
    """Strikes couvrant les trois régimes. Pour un call, K < S0 est dans la monnaie (ITM)."""
    out = []
    for k in ratios:
        if np.isclose(k, 1.0):
            label = "ATM"
        elif (k < 1.0) == (kind == "call"):
            label = "ITM"
        else:
            label = "OTM"
        out.append((f"{label} (K = {k:.0%} S0)", k * S0))
    return out


def variance_reduction_table(S0, T, r, sigma, q=0.0, kind="call", n_paths=100_000, seed=0,
                             ratios=(0.9, 1.0, 1.1)) -> pd.DataFrame:
    """Tableau de synthèse : pour chaque régime et chaque méthode, prix MC, SE, IC, écart à BS.

    Les méthodes sont comparées à budget égal (n_paths payoffs évalués). Le gain de variance
    est Var(plain) / Var(méthode) par payoff évalué, c'est-à-dire le facteur par lequel il
    faudrait multiplier N en MC standard pour obtenir la même précision.
    """
    rows = []
    for regime, K in moneyness_grid(S0, kind, ratios):
        bs = bs_price(S0, K, T, r, sigma, q, kind)
        results = {m: mc_price(S0, K, T, r, sigma, q, kind, n_paths, m, seed=seed) for m in METHODS}
        se_plain = results["plain"].se
        for m, res in results.items():
            rows.append({
                "régime": regime, "K": K, "méthode": m, "prix BS": bs, "prix MC": res.price,
                "SE": res.se, "IC bas": res.ci_low, "IC haut": res.ci_high,
                "|écart|": abs(res.price - bs), "BS dans IC": res.contains(bs),
                "gain de variance": (se_plain / res.se) ** 2 if res.se > 0 else np.inf,
            })
    return pd.DataFrame(rows)


def convergence_study(S0, K, T, r, sigma, q=0.0, kind="call", Ns=None, seed=0, method="plain") -> pd.DataFrame:
    """Estimateur et IC à 95 % pour des tailles N croissantes, sur des tirages emboîtés.

    On tire une fois N_max normales et on utilise les N premières : on suit ainsi une même
    trajectoire de l'estimateur (loi des grands nombres), comme en pratique.
    """
    if Ns is None:
        Ns = np.unique(np.logspace(3, 6, 25).astype(int))
    Ns = np.asarray(Ns, dtype=int)
    n_draws = Ns.max() // 2 if method == "antithetic" else Ns.max()
    Z = draw_normals(max(n_draws, 2), seed=seed)
    bs = bs_price(S0, K, T, r, sigma, q, kind)
    rows = []
    for n in Ns:
        m = max(n // 2, 2) if method == "antithetic" else n
        res = mc_price(S0, K, T, r, sigma, q, kind, method=method, Z=Z[:m])
        rows.append({"N": n, "prix MC": res.price, "SE": res.se, "IC bas": res.ci_low, "IC haut": res.ci_high,
                     "prix BS": bs, "|écart|": abs(res.price - bs), "BS dans IC": res.contains(bs)})
    return pd.DataFrame(rows)


def rmse_study(S0, K, T, r, sigma, q=0.0, kind="call", Ns=None, n_rep=50, seed=0, method="plain") -> pd.DataFrame:
    """Erreur quadratique moyenne sur n_rep réplications indépendantes pour chaque N.

    Moyenner sur des réplications lisse la courbe et permet d'estimer proprement la pente.
    """
    if Ns is None:
        Ns = np.unique(np.logspace(2, 5, 10).astype(int))
    bs = bs_price(S0, K, T, r, sigma, q, kind)
    rng = np.random.default_rng(seed)
    rows = []
    for n in Ns:
        errs = np.array([
            mc_price(S0, K, T, r, sigma, q, kind, int(n), method, seed=int(rng.integers(2**31 - 1))).price - bs
            for _ in range(n_rep)
        ])
        rows.append({"N": int(n), "RMSE": float(np.sqrt(np.mean(errs**2))), "biais moyen": float(errs.mean())})
    return pd.DataFrame(rows)


def loglog_slope(Ns, errors) -> tuple[float, float]:
    """Pente et ordonnée à l'origine de la régression log(erreur) = a + b log(N). Attendu : b = -1/2."""
    b, a = np.polyfit(np.log(np.asarray(Ns, float)), np.log(np.asarray(errors, float)), 1)
    return float(b), float(a)


def coverage_study(S0, K, T, r, sigma, q=0.0, kind="call", n_paths=10_000, n_rep=500, seed=0,
                   method="plain", alpha=0.05) -> dict:
    """Proportion d'IC à 95 % contenant le vrai prix BS, sur n_rep expériences indépendantes.

    La proportion suit une loi binomiale(n_rep, 0,95) / n_rep : on donne son IC de Wilson,
    qui doit contenir 0,95 si la couverture nominale est respectée.
    """
    bs = bs_price(S0, K, T, r, sigma, q, kind)
    rng = np.random.default_rng(seed)
    results = [mc_price(S0, K, T, r, sigma, q, kind, n_paths, method, seed=int(rng.integers(2**31 - 1)), alpha=alpha)
               for _ in range(n_rep)]
    hits = np.array([res.contains(bs) for res in results])
    p_hat = hits.mean()
    z = norm.ppf(0.975)
    denom = 1 + z**2 / n_rep
    centre = (p_hat + z**2 / (2 * n_rep)) / denom
    half = z * np.sqrt(p_hat * (1 - p_hat) / n_rep + z**2 / (4 * n_rep**2)) / denom
    intervals = pd.DataFrame({"expérience": np.arange(n_rep), "prix MC": [r_.price for r_ in results],
                              "IC bas": [r_.ci_low for r_ in results], "IC haut": [r_.ci_high for r_ in results],
                              "contient BS": hits})
    return {"coverage": float(p_hat), "wilson_ci": (centre - half, centre + half), "n_rep": n_rep,
            "nominal": 1 - alpha, "bs": bs, "intervals": intervals}


def euler_bias_study(S0, K, T, r, sigma, q=0.0, kind="call", steps=(1, 2, 4, 8, 16, 32), n_paths=100_000,
                     seed=0) -> pd.DataFrame:
    """Biais du schéma d'Euler en fonction du nombre de pas M.

    Pour chaque M on simule, avec les mêmes tirages, le schéma d'Euler et la solution exacte.
    La différence moyenne des payoffs actualisés estime le biais avec une variance très faible
    (variable de contrôle naturelle), alors qu'une comparaison directe à BS serait noyée dans
    le bruit Monte-Carlo.
    """
    bs = bs_price(S0, K, T, r, sigma, q, kind)
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    rows = []
    for m in steps:
        Z = rng.standard_normal((n_paths, m))
        _, euler = simulate_paths(S0, T, r, sigma, q, Z=Z, scheme="euler")
        st_exact = terminal_prices(S0, T, r, sigma, q, Z.sum(axis=1) / np.sqrt(m))
        y_e = disc * payoff(euler[:, -1], K, kind)
        y_x = disc * payoff(st_exact, K, kind)
        diff = y_e - y_x
        rows.append({"M": m, "dt": T / m, "prix Euler": y_e.mean(), "prix exact (MC)": y_x.mean(), "prix BS": bs,
                     "biais Euler": diff.mean(), "SE biais": diff.std(ddof=1) / np.sqrt(n_paths)})
    return pd.DataFrame(rows)


def martingale_test(S0, T, r, sigma, q=0.0, n_paths=50_000, n_steps=12, seed=0) -> pd.DataFrame:
    """Test de martingale : à chaque date t_k, E^Q[e^{-(r-q)t_k} S_{t_k}] doit valoir S0.

    C'est le test standard de validation des générateurs de scénarios économiques en
    Solvabilité II : la moyenne empirique doit tomber dans son intervalle de confiance.
    """
    times, paths = simulate_paths(S0, T, r, sigma, q, n_paths, n_steps, seed=seed)
    disc = np.exp(-(r - q) * times)
    x = paths * disc
    mean = x.mean(axis=0)
    se = x.std(axis=0, ddof=1) / np.sqrt(n_paths)
    df = pd.DataFrame({"t": times, "moyenne actualisée": mean, "SE": se,
                       "IC bas": mean - 1.96 * se, "IC haut": mean + 1.96 * se})
    df["S0 dans IC"] = (df["IC bas"] <= S0) & (S0 <= df["IC haut"]) | (df["SE"] == 0)
    return df


def uncertainty_decomposition(S0, K, T, r, sigma, sigma_ci, q=0.0, kind="call", n_paths=100_000, seed=0,
                              market_price: float | None = None,
                              model_prices: dict | None = None) -> pd.DataFrame:
    """Ordres de grandeur des sources d'incertitude sur le prix.

    Deux natures de grandeurs, à ne pas confondre :
    * demi-largeurs d'IC à 95 % : erreur Monte-Carlo, risque de paramètre ([V(sigma_lo), V(sigma_hi)]) ;
    * écarts ponctuels au prix de marché :
      - BS(sigma historique) : mélange l'écart de mesure P -> Q (prime de risque de volatilité) et
        l'erreur de modèle ; BS avec la volatilité implicite de l'option redonnerait le prix exact ;
      - modèles calibrés **sans** l'échéance de l'option (`model_prices`, libellé -> prix) : c'est
        l'erreur de modèle proprement dite, mesurée hors échantillon.
    """
    bs = bs_price(S0, K, T, r, sigma, q, kind)
    mc = mc_price(S0, K, T, r, sigma, q, kind, n_paths, "plain", seed=seed)
    p_lo, p_hi = (bs_price(S0, K, T, r, s, q, kind) for s in sigma_ci)
    half, gap = "demi-largeur d'IC à 95 %", "écart au prix de marché"
    rows = [
        {"source": f"Erreur Monte-Carlo (N = {n_paths:,})".replace(",", " "), "nature": half,
         "ampleur": mc.half_width},
        {"source": "Risque de paramètre (IC sur σ)", "nature": half, "ampleur": abs(p_hi - p_lo) / 2},
    ]
    if market_price is not None and np.isfinite(market_price):
        rows.append({"source": "BS(σ historique) : mesure P au lieu de Q", "nature": gap,
                     "ampleur": abs(market_price - bs)})
        for label, price in (model_prices or {}).items():
            if price is not None and np.isfinite(price):
                rows.append({"source": label, "nature": gap, "ampleur": abs(market_price - price)})
    df = pd.DataFrame(rows)
    df["en % du prix BS"] = 100 * df["ampleur"] / bs
    return df
