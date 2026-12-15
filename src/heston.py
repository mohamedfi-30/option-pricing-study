"""Modèle de Heston (1993) : volatilité stochastique, prix semi-fermé, Monte-Carlo QE, calibration.

Dynamique sous Q :
    dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW_t
    dv_t = kappa (theta - v_t) dt + sigma sqrt(v_t) dB_t,    d<W, B>_t = rho dt

* Fonction caractéristique de ln S_T sous la forme « little Heston trap » d'Albrecher, Mayer,
  Schoutens & Tistaert (2007), qui évite les discontinuités du logarithme complexe de la forme
  originale de Heston pour les maturités longues.
* Prix d'un call par inversion de Gil-Pelaez, combinée en une seule intégrale :
      C = 1/2 (S0 e^{-qT} - K e^{-rT})
          + 1/pi int_0^inf Re[ e^{-iu ln K} (e^{-rT} phi(u - i) - K e^{-rT} phi(u)) / (iu) ] du
  Le put s'en déduit par la parité call-put, qui reste vraie dans tout modèle sans arbitrage.
* Monte-Carlo par le schéma Quadratic-Exponential d'Andersen (2008), avec correction de martingale :
  il sert de contrôle indépendant de la formule semi-fermée.
* Calibration par moindres carrés pondérés par le vega : chaque résidu (prix modèle - prix marché)
  / vega est une erreur exprimée en points de volatilité implicite.
* Validation hors échantillon : on calibre sans une échéance et on prédit cette échéance. Un modèle
  à cinq paramètres s'ajuste toujours mieux qu'un σ constant sur ses propres données ; seule l'erreur
  hors échantillon mesure un vrai gain de modèle.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import integrate, optimize
from scipy.special import ndtr

from .black_scholes import _check_kind, _out, bs_greeks, implied_vol
from .monte_carlo import MCResult, _summarize


@dataclass(frozen=True)
class HestonParams:
    v0: float      # variance instantanée initiale
    kappa: float   # vitesse de retour à la moyenne
    theta: float   # variance de long terme
    sigma: float   # volatilité de la variance (« vol of vol »)
    rho: float     # corrélation entre le prix et la variance

    @property
    def feller(self) -> float:
        """2 kappa theta - sigma^2 : la variance ne touche jamais 0 si cette quantité est positive."""
        return 2 * self.kappa * self.theta - self.sigma**2

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- prix semi-fermé

def heston_cf(u, T, S0, r, q, p: HestonParams):
    """Fonction caractéristique E^Q[exp(iu ln S_T)] (forme « little trap »). u peut être complexe."""
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    b = p.kappa - p.rho * p.sigma * iu
    d = np.sqrt(b**2 + p.sigma**2 * (iu + u**2))
    g = (b - d) / (b + d)
    edt = np.exp(-d * T)
    C = p.kappa * p.theta / p.sigma**2 * ((b - d) * T - 2.0 * np.log((1.0 - g * edt) / (1.0 - g)))
    D = (b - d) / p.sigma**2 * (1.0 - edt) / (1.0 - g * edt)
    return np.exp(iu * (np.log(S0) + (r - q) * T) + C + D * p.v0)


def _integrand(u, K, T, S0, r, q, p):
    disc = np.exp(-r * T)
    num = disc * heston_cf(u - 1j, T, S0, r, q, p) - K * disc * heston_cf(u, T, S0, r, q, p)
    return np.real(np.exp(-1j * u * np.log(K)) * num / (1j * u))


def _upper_bound(T_min: float, p: HestonParams) -> float:
    """Borne d'intégration U.

    Pour u grand, |phi(u)| décroît en exp(-c u) avec c = (v0 + kappa theta T) sqrt(1 - rho^2) / sigma
    (décroissance exponentielle, plus lente que la décroissance gaussienne exp(-v T u^2 / 2) du cas
    Black-Scholes). On prend la plus grande des deux bornes, pour la plus courte maturité.
    """
    vbar = max(min(p.v0, p.theta), 1e-4)
    gauss = 60.0 / np.sqrt(vbar * T_min)
    c = (p.v0 + p.kappa * p.theta * T_min) * np.sqrt(max(1.0 - p.rho**2, 1e-6)) / p.sigma
    return float(np.clip(max(gauss, 30.0 / max(c, 1e-12)), 200.0, 20000.0))


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(32)
_PANEL = 25.0  # largeur d'un panneau : l'intégrande oscille en e^{iu ln(F/K)}, il faut plusieurs nœuds par période


def _quadrature_grid(U: float):
    """Gauss-Legendre composite sur [0, U] : 32 nœuds par panneau.

    Panneaux géométriques près de 0 (pour les maturités longues, l'intégrande se concentre sur
    u ~ 1/sqrt(vT)), puis de largeur 25 (pour suivre l'oscillation en e^{iu ln(F/K)}).
    """
    fine = 0.05 * 2.0 ** np.arange(9)  # 0,05 ; 0,1 ; … ; 12,8
    edges = np.unique(np.concatenate([[0.0], fine[fine < U], np.arange(_PANEL, U, _PANEL), [U]]))
    half = 0.5 * np.diff(edges)[:, None]
    mid = 0.5 * (edges[:-1] + edges[1:])[:, None]
    return (mid + half * _GL_NODES[None, :]).ravel(), (half * _GL_WEIGHTS[None, :]).ravel()


def heston_price(S0, K, T, r, q, p: HestonParams, kind="call"):
    """Prix Heston vectorisé sur les strikes et les maturités (Gauss-Legendre composite sur [0, U])."""
    _check_kind(kind)
    K, T = np.broadcast_arrays(np.asarray(K, dtype=float), np.asarray(T, dtype=float))
    shape = K.shape
    Kf, Tf = K.ravel(), T.ravel()
    integral = np.empty(Kf.size)
    # La fonction caractéristique ne dépend que de T : une évaluation par maturité, pas par option.
    for t in np.unique(Tf):
        idx = np.flatnonzero(Tf == t)
        u, w = _quadrature_grid(_upper_bound(float(t), p))
        disc = np.exp(-r * t)
        phi_1 = disc * heston_cf(u - 1j, t, S0, r, q, p) / (1j * u)
        phi_0 = disc * heston_cf(u, t, S0, r, q, p) / (1j * u)
        lnK = np.log(Kf[idx])[:, None]
        rot = np.exp(-1j * u[None, :] * lnK)
        vals = np.real(rot * (phi_1[None, :] - Kf[idx][:, None] * phi_0[None, :]))
        integral[idx] = vals @ w
    call = 0.5 * (S0 * np.exp(-q * Tf) - Kf * np.exp(-r * Tf)) + integral / np.pi
    price = call if kind == "call" else call - S0 * np.exp(-q * Tf) + Kf * np.exp(-r * Tf)
    return _out(price.reshape(shape))


def heston_price_quad(S0, K, T, r, q, p: HestonParams, kind="call") -> float:
    """Version de référence (scalaire) par quadrature adaptative scipy : sert à valider heston_price."""
    _check_kind(kind)
    val, _ = integrate.quad(lambda u: _integrand(u, K, T, S0, r, q, p), 0.0, np.inf, limit=1000,
                            epsabs=1e-12, epsrel=1e-12)
    call = 0.5 * (S0 * np.exp(-q * T) - K * np.exp(-r * T)) + val / np.pi
    return float(call if kind == "call" else call - S0 * np.exp(-q * T) + K * np.exp(-r * T))


# --------------------------------------------------------------------------- Monte-Carlo QE

def heston_paths_qe(S0, T, r, q, p: HestonParams, n_paths=100_000, n_steps=100, seed=None, psi_c=1.5):
    """Simule (S_T, v_T) par le schéma QE d'Andersen (2008) avec correction de martingale.

    Variance : si psi = s^2 / m^2 <= psi_c, v' = a (b + Z)^2 (khi-deux approché par un gaussien au carré) ;
    sinon, mélange d'une masse en 0 et d'une exponentielle. Log-prix : discrétisation de type
    trapèze de l'intégrale de v (gamma1 = gamma2 = 1/2), K0 étant ajusté pour que E[S_{t+dt} | S_t]
    soit exactement S_t e^{(r-q)dt}.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    k, th, s, rho = p.kappa, p.theta, p.sigma, p.rho
    e = np.exp(-k * dt)
    g1 = g2 = 0.5
    K1 = g1 * dt * (k * rho / s - 0.5) - rho / s
    K2 = g2 * dt * (k * rho / s - 0.5) + rho / s
    K3 = g1 * dt * (1 - rho**2)
    K4 = g2 * dt * (1 - rho**2)
    A = K2 + 0.5 * K4
    K0_plain = -rho * k * th * dt / s

    v = np.full(n_paths, float(p.v0))
    x = np.full(n_paths, np.log(S0))
    for _ in range(n_steps):
        zv = rng.standard_normal(n_paths)
        zx = rng.standard_normal(n_paths)
        m = th + (v - th) * e
        s2 = v * s**2 * e * (1 - e) / k + th * s**2 * (1 - e) ** 2 / (2 * k)
        psi = s2 / m**2
        v_new = np.empty(n_paths)
        K0 = np.full(n_paths, K0_plain)

        quad = psi <= psi_c
        if quad.any():
            ip = 1.0 / psi[quad]
            b2 = 2 * ip - 1 + np.sqrt(2 * ip) * np.sqrt(2 * ip - 1)
            a = m[quad] / (1 + b2)
            v_new[quad] = a * (np.sqrt(b2) + zv[quad]) ** 2
            ok = A < 1 / (2 * a)
            k0 = -A * b2 * a / (1 - 2 * A * a) + 0.5 * np.log(np.where(ok, 1 - 2 * A * a, 1.0)) \
                - (K1 + 0.5 * K3) * v[quad]
            K0[quad] = np.where(ok, k0, K0_plain)
        expo = ~quad
        if expo.any():
            pp = (psi[expo] - 1) / (psi[expo] + 1)
            beta = (1 - pp) / m[expo]
            uv = ndtr(zv[expo])
            v_new[expo] = np.where(uv <= pp, 0.0, np.log((1 - pp) / np.maximum(1 - uv, 1e-300)) / beta)
            ok = A < beta
            k0 = -np.log(np.where(ok, pp + beta * (1 - pp) / np.where(ok, beta - A, 1.0), 1.0)) \
                - (K1 + 0.5 * K3) * v[expo]
            K0[expo] = np.where(ok, k0, K0_plain)

        x = x + (r - q) * dt + K0 + K1 * v + K2 * v_new + np.sqrt(np.maximum(K3 * v + K4 * v_new, 0)) * zx
        v = v_new
    return np.exp(x), v


def heston_mc(S0, K, T, r, q, p: HestonParams, kind="call", n_paths=100_000, n_steps=100, seed=None,
              control=True, alpha=0.05) -> MCResult:
    """Prix Monte-Carlo QE, avec en option la variable de contrôle X = e^{-(r-q)T} S_T, d'espérance S0."""
    _check_kind(kind)
    ST, _ = heston_paths_qe(S0, T, r, q, p, n_paths, n_steps, seed)
    Y = np.exp(-r * T) * (np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0))
    if not control:
        return _summarize(Y, "heston-qe", alpha)
    X = np.exp(-(r - q) * T) * ST
    b = np.cov(Y, X)[0, 1] / X.var(ddof=1)
    return _summarize(Y - b * (X - S0), "heston-qe-control", alpha, {"b": float(b)})


# --------------------------------------------------------------------------- calibration

BOUNDS = (np.array([1e-4, 0.05, 1e-4, 0.01, -0.999]), np.array([1.0, 15.0, 1.0, 3.0, 0.5]))


def calibration_set(mkt: pd.DataFrame, S0: float, r: float, q: float, m_range=(0.8, 1.2),
                    min_vega=0.05) -> pd.DataFrame:
    """Options OTM retenues pour la calibration : IV finie, moneyness raisonnable, vega non négligeable."""
    d = mkt.dropna(subset=["iv_brent"])
    d = d[(d["moneyness"] >= m_range[0]) & (d["moneyness"] <= m_range[1])].copy()
    vegas = np.empty(len(d))
    for kind in ("call", "put"):
        msk = (d["type"] == kind).to_numpy()
        if msk.any():
            g = d[msk]
            vegas[msk] = bs_greeks(S0, g["strike"].to_numpy(), g["T"].to_numpy(), r, g["iv_brent"].to_numpy(), q,
                                   kind)["vega"]
    d["vega"] = vegas
    return d[d["vega"] >= min_vega].reset_index(drop=True)


def _model_prices(x, d, S0, r, q):
    p = HestonParams(*x)
    out = np.empty(len(d))
    for kind in ("call", "put"):
        msk = (d["type"] == kind).to_numpy()
        if msk.any():
            out[msk] = heston_price(S0, d.loc[msk, "strike"].to_numpy(), d.loc[msk, "T"].to_numpy(), r, q, p, kind)
    return out


def calibrate_heston(mkt: pd.DataFrame, S0: float, r: float, q: float, starts=None) -> dict:
    """Moindres carrés pondérés par le vega, plusieurs points de départ, meilleur résultat retenu."""
    d = calibration_set(mkt, S0, r, q)
    if len(d) < 10:
        raise ValueError(f"Trop peu d'options pour calibrer Heston ({len(d)})")
    atm = d.iloc[(d["moneyness"] - 1).abs().argmin()]["iv_brent"] ** 2
    if starts is None:
        starts = [(atm, 2.0, atm, 0.5, -0.7), (atm, 5.0, 1.2 * atm, 1.0, -0.8), (atm, 1.0, atm, 0.3, -0.5)]

    def resid(x):
        return (_model_prices(x, d, S0, r, q) - d["mid"].to_numpy()) / d["vega"].to_numpy()

    best = None
    for x0 in starts:
        x0 = np.clip(np.asarray(x0, dtype=float), BOUNDS[0] + 1e-6, BOUNDS[1] - 1e-6)
        res = optimize.least_squares(resid, x0, bounds=BOUNDS, method="trf", x_scale="jac", max_nfev=400)
        if best is None or res.cost < best.cost:
            best = res
    if not np.all(np.isfinite(best.x)):
        raise RuntimeError("La calibration de Heston n'a pas convergé")
    p = HestonParams(*map(float, best.x))
    d = d.assign(heston_price=_model_prices(best.x, d, S0, r, q))
    d["iv_heston"] = np.nan
    for kind in ("call", "put"):
        msk = (d["type"] == kind).to_numpy()
        if msk.any():
            g = d[msk]
            d.loc[msk, "iv_heston"] = implied_vol(g["heston_price"].to_numpy(), S0, g["strike"].to_numpy(),
                                                  g["T"].to_numpy(), r, q, kind)
    return {"params": p, "data": d, "cost": float(best.cost), "nfev": int(best.nfev), "success": bool(best.success),
            "rmse_iv": float(np.sqrt(np.nanmean((d["iv_heston"] - d["iv_brent"]) ** 2)))}


def model_comparison(calib: dict, sigma_hist: float) -> pd.DataFrame:
    """Erreur de smile de trois modèles, mesurée sur les mêmes options (en points de volatilité implicite)."""
    d = calib["data"]
    iv = d["iv_brent"].to_numpy()
    flat = float(np.mean(iv))  # le σ constant qui minimise la RMSE en volatilité implicite
    rows = []
    for name, model_iv in (("BS, σ historique", np.full_like(iv, sigma_hist)),
                           ("BS, meilleur σ constant", np.full_like(iv, flat)),
                           ("Heston calibré", d["iv_heston"].to_numpy())):
        err = model_iv - iv
        rows.append({"modèle": name, "RMSE IV (points)": 100 * float(np.sqrt(np.nanmean(err**2))),
                     "erreur absolue moyenne IV (points)": 100 * float(np.nanmean(np.abs(err))),
                     "erreur max IV (points)": 100 * float(np.nanmax(np.abs(err)))})
    out = pd.DataFrame(rows)
    out.attrs["flat_sigma"] = flat
    out.attrs["n_options"] = int(len(d))
    return out


def _heston_iv(d: pd.DataFrame, S0, r, q, p: HestonParams) -> np.ndarray:
    iv = np.full(len(d), np.nan)
    for kind in ("call", "put"):
        msk = (d["type"] == kind).to_numpy()
        if msk.any():
            K, T = d.loc[msk, "strike"].to_numpy(), d.loc[msk, "T"].to_numpy()
            iv[msk] = implied_vol(heston_price(S0, K, T, r, q, p, kind), S0, K, T, r, q, kind)
    return iv


def out_of_sample_test(mkt: pd.DataFrame, S0: float, r: float, q: float, starts=None) -> dict:
    """Validation croisée par échéance : calibrer sans l'échéance e, puis prédire le smile de e.

    Les deux modèles comparés sont calibrés sur les mêmes données d'apprentissage : Heston (5 paramètres)
    et Black-Scholes avec le meilleur σ constant (1 paramètre). L'erreur est mesurée sur l'échéance
    tenue à l'écart, en points de volatilité implicite.
    """
    rows, params, flats = [], {}, {}
    for e in sorted(mkt["expiry"].unique()):
        train = mkt[mkt["expiry"] != e]
        test = calibration_set(mkt[mkt["expiry"] == e], S0, r, q)
        if train["expiry"].nunique() < 1 or len(test) == 0:
            continue
        hc = calibrate_heston(train, S0, r, q, starts)
        flat = float(np.mean(hc["data"]["iv_brent"]))
        iv = test["iv_brent"].to_numpy()
        err_h = _heston_iv(test, S0, r, q, hc["params"]) - iv
        rows.append({"échéance prédite": e, "options": int(len(test)),
                     "RMSE Heston, apprentissage (points)": 100 * hc["rmse_iv"],
                     "RMSE Heston, hors échantillon (points)": 100 * float(np.sqrt(np.nanmean(err_h**2))),
                     "RMSE BS σ constant, hors échantillon (points)": 100 * float(np.sqrt(np.mean((flat - iv) ** 2)))})
        params[e], flats[e] = hc["params"], flat
    return {"table": pd.DataFrame(rows), "params": params, "flat_sigma": flats}
