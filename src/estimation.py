"""Estimation statistique des paramètres et quantification de leur incertitude.

- Volatilité historique et trois intervalles de confiance : exact sous normalité (chi-deux),
  asymptotique corrigé de la kurtosis (queues épaisses, mais rendements supposés indépendants),
  et bootstrap par blocs mobiles (Künsch 1989), qui respecte aussi le regroupement des volatilités.
  C'est ce dernier qui sert de référence, car les rendements ne sont pas indépendants (§12 du mémoire).
- Dérive annualisée et son erreur standard (très large : la dérive est mal estimée).
- Propagation de l'incertitude sur sigma au prix de l'option (risque de paramètre).
- Tests de normalité des log-rendements.

Le module s'appelle estimation et non statistics pour ne pas masquer le module standard.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .black_scholes import bs_greeks, bs_price

TRADING_DAYS = 252


def log_returns(prices: pd.Series) -> pd.Series:
    """Log-rendements u_t = ln(S_t / S_{t-1})."""
    prices = pd.Series(prices, dtype=float).dropna()
    return np.log(prices / prices.shift(1)).dropna()


def block_bootstrap_vol_ci(u, block: int = 20, n_boot: int = 4000, alpha: float = 0.05,
                           periods_per_year: int = TRADING_DAYS, seed: int = 0) -> tuple[float, float]:
    """IC percentile de la volatilité annualisée par bootstrap par blocs mobiles (Künsch 1989).

    On recolle des blocs de `block` rendements consécutifs tirés au hasard : la dépendance à l'intérieur
    d'un bloc (grappes de volatilité) est conservée, ce que le bootstrap i.i.d. et l'IC asymptotique
    ignorent. Longueur par défaut : 20 jours, de l'ordre de la demi-vie des chocs de volatilité
    estimée par GARCH (16 jours).
    """
    u = np.asarray(u, dtype=float)
    n = u.size
    if not 1 <= block <= n:
        raise ValueError("longueur de bloc invalide")
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    s = u[idx].std(axis=1, ddof=1) * np.sqrt(periods_per_year)
    lo, hi = np.quantile(s, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def hist_vol(prices: pd.Series, window: int | None = TRADING_DAYS, alpha: float = 0.05,
             periods_per_year: int = TRADING_DAYS, block: int = 20, seed: int = 0) -> dict:
    """Volatilité historique annualisée sigma = s_u sqrt(252) et ses intervalles de confiance.

    IC « normal » : (n-1) s^2 / sigma^2 suit un chi-deux à n-1 degrés de liberté.
    IC « robuste » : Var(s^2) = sigma^4 (kappa - (n-3)/(n-1)) / n ~ sigma^4 (kappa - 1) / n,
    où kappa est la kurtosis (non excédentaire) ;
    par la méthode delta, se(s) ~ s sqrt(kappa - 1) / (2 sqrt(n)). Avec kappa = 3 (loi normale)
    on retrouve se(s) ~ s / sqrt(2n).
    IC « blocs » : bootstrap par blocs mobiles, valable aussi quand les rendements sont dépendants.
    """
    u = log_returns(prices)
    if window is not None:
        u = u.iloc[-window:]
    n = u.size
    ann = np.sqrt(periods_per_year)
    s = float(u.std(ddof=1))
    sigma = s * ann

    chi_lo = stats.chi2.ppf(1 - alpha / 2, n - 1)
    chi_hi = stats.chi2.ppf(alpha / 2, n - 1)
    ci_normal = (np.sqrt((n - 1) * s**2 / chi_lo) * ann, np.sqrt((n - 1) * s**2 / chi_hi) * ann)

    kurt = float(stats.kurtosis(u, fisher=False, bias=False))
    se_robust = sigma * np.sqrt(max(kurt - 1.0, 0.0)) / (2.0 * np.sqrt(n))
    z = stats.norm.ppf(1 - alpha / 2)
    return {
        "sigma": sigma,
        "n": n,
        "se_normal": sigma / np.sqrt(2.0 * (n - 1)),
        "ci_normal": tuple(map(float, ci_normal)),
        "kurtosis": kurt,
        "se_robust": float(se_robust),
        "ci_robust": (sigma - z * se_robust, sigma + z * se_robust),
        "ci_block": block_bootstrap_vol_ci(u.to_numpy(), block, alpha=alpha, periods_per_year=periods_per_year,
                                           seed=seed),
    }


def drift_estimate(prices: pd.Series, sigma: float | None = None, window: int | None = None,
                   periods_per_year: int = TRADING_DAYS) -> dict:
    """Dérive annualisée mu = E[u] * 252 + sigma^2 / 2 et son erreur standard sigma / sqrt(durée).

    L'erreur standard ne dépend que de la durée d'observation (en années), pas de la fréquence :
    c'est pourquoi la dérive est très mal estimée, même avec des données journalières.
    """
    u = log_returns(prices)
    if window is not None:
        u = u.iloc[-window:]
    years = u.size / periods_per_year
    sig = float(u.std(ddof=1) * np.sqrt(periods_per_year)) if sigma is None else sigma
    mu = float(u.mean() * periods_per_year + 0.5 * sig**2)
    se = sig / np.sqrt(years)
    return {"mu": mu, "se": se, "years": years, "ci": (mu - 1.96 * se, mu + 1.96 * se)}


def price_ci_from_sigma(S, K, T, r, sigma, sigma_ci, q=0.0, kind="call") -> dict:
    """Propage l'IC de sigma au prix de l'option (risque de paramètre).

    Le prix étant strictement croissant en sigma, l'image de l'IC [s_lo, s_hi] est exactement
    [V(s_lo), V(s_hi)]. On donne aussi l'approximation linéaire de la méthode delta :
    se(V) ~ vega * se(sigma).
    """
    lo, hi = sigma_ci
    vega = bs_greeks(S, K, T, r, sigma, q, kind)["vega"]
    return {
        "price": bs_price(S, K, T, r, sigma, q, kind),
        "ci_exact": (bs_price(S, K, T, r, lo, q, kind), bs_price(S, K, T, r, hi, q, kind)),
        "half_width_delta_method": vega * (hi - lo) / 2.0,
        "vega": vega,
    }


def normality_tests(returns: pd.Series) -> dict:
    """Asymétrie, kurtosis en excès, Jarque-Bera, Kolmogorov-Smirnov et Shapiro-Wilk.

    Remarque : le test KS sur des rendements standardisés avec des paramètres estimés est
    conservateur (la correction exacte est celle de Lilliefors) ; il reste indicatif.
    """
    u = pd.Series(returns, dtype=float).dropna().to_numpy()
    zs = (u - u.mean()) / u.std(ddof=1)
    jb = stats.jarque_bera(u)
    ks = stats.kstest(zs, "norm")
    sw = stats.shapiro(u[:5000])
    return {
        "n": u.size,
        "skewness": float(stats.skew(u, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(u, fisher=True, bias=False)),
        "jarque_bera": float(jb.statistic),
        "jb_pvalue": float(jb.pvalue),
        "ks": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "shapiro": float(sw.statistic),
        "shapiro_pvalue": float(sw.pvalue),
    }


def qq_points(returns: pd.Series) -> pd.DataFrame:
    """Points du QQ-plot normal : quantiles théoriques contre quantiles empiriques standardisés."""
    u = np.sort(pd.Series(returns, dtype=float).dropna().to_numpy())
    zs = (u - u.mean()) / u.std(ddof=1)
    probs = (np.arange(1, u.size + 1) - 0.5) / u.size
    return pd.DataFrame({"théorique": stats.norm.ppf(probs), "empirique": zs})
