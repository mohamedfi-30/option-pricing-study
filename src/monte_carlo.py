"""Simulation Monte-Carlo du mouvement brownien géométrique sous la mesure risque-neutre Q.

    dS_t = (r - q) S_t dt + sigma S_t dW_t^Q

Discrétisation exacte (aucun biais de discrétisation) :
    S_{t+dt} = S_t exp[(r - q - sigma^2/2) dt + sigma sqrt(dt) Z],   Z ~ N(0, 1)

Tout est vectorisé avec numpy : aucune boucle Python sur les trajectoires ni sur les pas.
Les tirages Z peuvent être fournis explicitement, ce qui permet de réutiliser exactement
les mêmes aléas d'un calcul à l'autre (Common Random Numbers, voir greeks_mc.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

METHODS = ("plain", "antithetic", "control")


@dataclass(frozen=True)
class MCResult:
    """Résultat d'une estimation Monte-Carlo avec son intervalle de confiance asymptotique."""

    price: float
    se: float
    ci_low: float
    ci_high: float
    n: int  # nombre d'observations indépendantes utilisées pour l'erreur standard
    method: str
    extra: dict = field(default_factory=dict)

    @property
    def half_width(self) -> float:
        return 0.5 * (self.ci_high - self.ci_low)

    def contains(self, value: float) -> bool:
        return self.ci_low <= value <= self.ci_high


def draw_normals(n_paths: int, n_steps: int | None = None, seed=None) -> np.ndarray:
    """Tirages gaussiens N(0,1) reproductibles (générateur PCG64 de numpy)."""
    rng = np.random.default_rng(seed)
    shape = (n_paths,) if n_steps is None else (n_paths, n_steps)
    return rng.standard_normal(shape)


def terminal_prices(S0, T, r, sigma, q, Z):
    """S_T en un seul pas exact (suffisant pour une option européenne)."""
    return S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)


def simulate_paths(S0, T, r, sigma, q=0.0, n_paths=1000, n_steps=252, seed=None, Z=None,
                   scheme="exact"):
    """Trajectoires complètes du sous-jacent.

    Renvoie (times, paths) avec paths de forme (n_paths, n_steps + 1), la colonne 0 valant S0.
    scheme="exact" : solution exacte de l'EDS (produit cumulé de facteurs log-normaux).
    scheme="euler" : schéma d'Euler-Maruyama S_{k+1} = S_k (1 + (r-q) dt + sigma sqrt(dt) Z),
                     qui introduit un biais faible en O(dt) ; sert d'étude comparative.
    """
    if Z is None:
        Z = draw_normals(n_paths, n_steps, seed)
    Z = np.asarray(Z, dtype=float)
    n_paths, n_steps = Z.shape
    dt = T / n_steps
    if scheme == "exact":
        factors = np.exp((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
    elif scheme == "euler":
        factors = 1.0 + (r - q) * dt + sigma * np.sqrt(dt) * Z
    else:
        raise ValueError("scheme doit valoir 'exact' ou 'euler'")
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.cumprod(factors, axis=1)
    times = np.linspace(0.0, T, n_steps + 1)
    return times, paths


def payoff(ST, K, kind="call"):
    """Payoff d'une option européenne vanille."""
    if kind == "call":
        return np.maximum(ST - K, 0.0)
    if kind == "put":
        return np.maximum(K - ST, 0.0)
    raise ValueError("kind doit valoir 'call' ou 'put'")


def _summarize(samples: np.ndarray, method: str, alpha: float, extra=None) -> MCResult:
    n = samples.size
    mean = float(samples.mean())
    se = float(samples.std(ddof=1) / np.sqrt(n))
    z = norm.ppf(1 - alpha / 2)
    return MCResult(mean, se, mean - z * se, mean + z * se, n, method, extra or {})


def mc_price(S0, K, T, r, sigma, q=0.0, kind="call", n_paths=100_000, method="plain",
             seed=None, Z=None, alpha=0.05) -> MCResult:
    """Prix Monte-Carlo d'une option européenne.

    Pour comparer les méthodes à budget égal, n_paths est le nombre de payoffs évalués :
      plain       n_paths tirages indépendants ;
      antithetic  n_paths/2 paires (Z, -Z), l'erreur standard est calculée sur les paires ;
      control     n_paths tirages, variable de contrôle Y = S_T e^{-(r-q)T}, d'espérance S0.
    Si Z est fourni, il est utilisé tel quel (sa longueur fixe alors le nombre de tirages).
    """
    if method not in METHODS:
        raise ValueError(f"method doit être dans {METHODS}")
    disc = np.exp(-r * T)

    if method == "antithetic":
        if Z is None:
            Z = draw_normals(max(n_paths // 2, 2), seed=seed)
        Z = np.asarray(Z, dtype=float)
        y_plus = payoff(terminal_prices(S0, T, r, sigma, q, Z), K, kind)
        y_minus = payoff(terminal_prices(S0, T, r, sigma, q, -Z), K, kind)
        pairs = disc * 0.5 * (y_plus + y_minus)
        corr = float(np.corrcoef(y_plus, y_minus)[0, 1]) if y_plus.std() > 0 and y_minus.std() > 0 else np.nan
        return _summarize(pairs, method, alpha, {"n_evals": 2 * Z.size, "corr_pairs": corr})

    if Z is None:
        Z = draw_normals(n_paths, seed=seed)
    Z = np.asarray(Z, dtype=float)
    ST = terminal_prices(S0, T, r, sigma, q, Z)
    y = disc * payoff(ST, K, kind)

    if method == "plain":
        return _summarize(y, method, alpha, {"n_evals": Z.size})

    # Variable de contrôle : X = S_T e^{-(r-q)T}, E^Q[X] = S0 (propriété de martingale).
    x = ST * np.exp(-(r - q) * T)
    cov = np.cov(y, x, ddof=1)
    b = cov[0, 1] / cov[1, 1]
    rho = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]) if cov[0, 0] > 0 else 0.0
    y_cv = y - b * (x - S0)
    return _summarize(y_cv, method, alpha, {"n_evals": Z.size, "b": float(b), "rho": float(rho)})
