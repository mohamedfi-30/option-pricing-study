"""Volatilité conditionnelle GARCH(1,1) et backtesting de la Value-at-Risk.

Modèle (Bollerslev 1986), sur les log-rendements quotidiens en pourcentage, de moyenne nulle :
    r_t = sqrt(h_t) z_t,    z_t iid N(0, 1)
    h_t = omega + alpha r_{t-1}^2 + beta h_{t-1},    omega > 0, alpha, beta >= 0, alpha + beta < 1

* Estimation par quasi-maximum de vraisemblance gaussien : l'estimateur reste convergent si z_t
  n'est pas gaussien, mais les erreurs standards doivent alors être « robustes » (sandwich de
  Bollerslev & Wooldridge 1992 : H^-1 (G'G) H^-1, H hessienne, G matrice des scores).
* La moyenne quotidienne (environ 0,05 %) est négligeable devant l'écart-type (environ 1 %) :
  on la fixe à 0, comme dans les modèles de VaR à un jour.
* La récursion de h_t est un filtre linéaire (h_t - beta h_{t-1} = omega + alpha r_{t-1}^2) :
  scipy.signal.lfilter la calcule sans boucle Python, ce qui rend possibles les ré-estimations
  répétées du backtesting.

Backtesting : VaR à un jour hors échantillon (normale, simulation historique, EWMA, GARCH gaussien
et GARCH filtré par le quantile empirique des résidus standardisés, la « filtered historical
simulation » de Barone-Adesi, Giannopoulos & Vosper 1999), puis tests de Kupiec (1995, fréquence des
violations, khi-deux à 1 ddl) et de Christoffersen (1998, indépendance des violations et
couverture conditionnelle, khi-deux à 1 et 2 ddl).

Expected Shortfall à 97,5 % (mesure de Bâle pour le risque de marché) : prévisions des cinq méthodes
et tests de Du & Escanciano (2017) sur les violations cumulées.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.signal import lfilter
from scipy.special import xlogy
from scipy.stats import chi2, kurtosis, norm

TRADING_DAYS = 252
SCALE = 100.0  # rendements en pourcentage : meilleur conditionnement numérique


# --------------------------------------------------------------------------- filtre et vraisemblance

def garch_filter(r: np.ndarray, omega: float, alpha: float, beta: float, h0: float | None = None) -> np.ndarray:
    """Variances conditionnelles h_1..h_{n+1} (la dernière est la prévision pour le jour suivant)."""
    r = np.asarray(r, dtype=float)
    h0 = float(np.var(r)) if h0 is None else float(h0)
    x = omega + alpha * r**2  # contribution de r_t à h_{t+1}
    h_next = lfilter([1.0], [1.0, -beta], x, zi=[beta * h0])[0]
    return np.concatenate([[h0], h_next])


def _loglik_terms(theta, r, h0):
    omega, alpha, beta = theta
    h = garch_filter(r, omega, alpha, beta, h0)[:-1]
    return -0.5 * (np.log(2 * np.pi) + np.log(h) + r**2 / h)


def fit_garch11(returns, starts=None) -> dict:
    """QMLE gaussien de GARCH(1,1) sur des log-rendements quotidiens (en décimal)."""
    r = SCALE * np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 250:
        raise ValueError(f"Trop peu d'observations pour GARCH ({n})")
    v = float(np.var(r))
    h0 = v

    def nll(theta):
        if theta[0] <= 0 or theta[1] < 0 or theta[2] < 0 or theta[1] + theta[2] >= 1:
            return 1e12
        return -float(np.sum(_loglik_terms(theta, r, h0)))

    if starts is None:
        starts = [(0.05 * v, 0.05, 0.90), (0.02 * v, 0.10, 0.88), (0.2 * v, 0.15, 0.6)]
    cons = [{"type": "ineq", "fun": lambda t: 0.9999 - t[1] - t[2]}]
    bounds = [(1e-8 * v, 10 * v), (0.0, 0.9999), (0.0, 0.9999)]
    best = None
    for x0 in starts:
        res = optimize.minimize(nll, np.asarray(x0, dtype=float), method="SLSQP", bounds=bounds, constraints=cons,
                                options={"maxiter": 500, "ftol": 1e-10})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("L'estimation GARCH(1,1) n'a convergé depuis aucun point de départ")
    theta = best.x
    se_robust, se_mle = _standard_errors(theta, r, h0)
    omega, alpha, beta = map(float, theta)
    persistence = alpha + beta
    h = garch_filter(r, omega, alpha, beta, h0)
    z = r / np.sqrt(h[:-1])
    lr_var = omega / (1 - persistence)
    return {
        "omega": omega, "alpha": alpha, "beta": beta, "persistence": persistence,
        "se_robust": dict(zip(("omega", "alpha", "beta"), map(float, se_robust), strict=True)),
        "se_mle": dict(zip(("omega", "alpha", "beta"), map(float, se_mle), strict=True)),
        "half_life_days": float(np.log(0.5) / np.log(persistence)) if persistence < 1 else np.inf,
        "long_run_vol": float(np.sqrt(TRADING_DAYS * lr_var) / SCALE),
        "next_day_vol_annual": float(np.sqrt(TRADING_DAYS * h[-1]) / SCALE),
        "loglik": float(-best.fun), "n": int(n), "h0": h0,
        "cond_vol_annual": np.sqrt(TRADING_DAYS * h[:-1]) / SCALE,
        "std_resid_kurtosis": float(kurtosis(z, fisher=False)),
        "returns_kurtosis": float(kurtosis(r, fisher=False)),
    }


def _standard_errors(theta, r, h0):
    """Erreurs standards : sandwich robuste H^-1 G'G H^-1 et inverse de la hessienne (si z_t gaussien)."""
    k = len(theta)
    steps = 1e-4 * np.maximum(np.abs(theta), 1e-3)
    G = np.empty((r.size, k))
    for i in range(k):
        e = np.zeros(k)
        e[i] = steps[i]
        G[:, i] = (_loglik_terms(theta + e, r, h0) - _loglik_terms(theta - e, r, h0)) / (2 * steps[i])
    H = np.empty((k, k))

    def total(t):
        return float(np.sum(_loglik_terms(t, r, h0)))

    for i in range(k):
        for j in range(k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = steps[i], steps[j]
            H[i, j] = (total(theta + ei + ej) - total(theta + ei - ej) - total(theta - ei + ej)
                       + total(theta - ei - ej)) / (4 * steps[i] * steps[j])
    H_inv = np.linalg.inv(-H)
    robust = H_inv @ (G.T @ G) @ H_inv
    return np.sqrt(np.diag(robust)), np.sqrt(np.diag(H_inv))


def simulate_garch11(n, omega, alpha, beta, seed=None, burn=500) -> np.ndarray:
    """Trajectoire GARCH(1,1) gaussienne (rendements en décimal), pour tester l'estimateur."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n + burn)
    h = omega / (1 - alpha - beta)
    out = np.empty(n + burn)
    for t in range(n + burn):
        out[t] = np.sqrt(h) * z[t]
        h = omega + alpha * out[t] ** 2 + beta * h
    return out[burn:] / SCALE


def garch_term_vol(fit: dict, horizons_days) -> np.ndarray:
    """Volatilité annualisée moyenne prévue sur h jours : moyenne des variances prévues h_{t+1..t+h}."""
    p = fit["persistence"]
    lr = fit["omega"] / (1 - p)
    h1 = (fit["next_day_vol_annual"] * SCALE) ** 2 / TRADING_DAYS
    out = []
    for H in np.atleast_1d(horizons_days):
        k = np.arange(int(max(H, 1)))
        out.append(np.sqrt(TRADING_DAYS * np.mean(lr + p**k * (h1 - lr))) / SCALE)
    return np.array(out)


# --------------------------------------------------------------------------- tests de backtesting

def kupiec_pof(violations, level: float) -> dict:
    """Test de Kupiec (proportion of failures) : la fréquence des violations est-elle 1 - level ?"""
    v = np.asarray(violations, dtype=bool)
    T, x = v.size, int(v.sum())
    p = 1 - level
    phat = x / T
    lr = -2 * (xlogy(T - x, 1 - p) + xlogy(x, p) - xlogy(T - x, 1 - phat) - xlogy(x, phat))
    return {"n": T, "violations": x, "attendues": T * p, "taux": phat, "LR_pof": float(lr),
            "p_pof": float(chi2.sf(lr, 1))}


def christoffersen(violations, level: float) -> dict:
    """Tests de Christoffersen : indépendance (chaîne de Markov d'ordre 1) et couverture conditionnelle."""
    v = np.asarray(violations, dtype=int)
    prev, cur = v[:-1], v[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    l0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    l1 = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr_ind = float(-2 * (l0 - l1))
    lr_cc = kupiec_pof(v, level)["LR_pof"] + lr_ind
    return {"n00": n00, "n01": n01, "n10": n10, "n11": n11, "LR_ind": lr_ind, "p_ind": float(chi2.sf(lr_ind, 1)),
            "LR_cc": float(lr_cc), "p_cc": float(chi2.sf(lr_cc, 2))}


# --------------------------------------------------------------------------- VaR hors échantillon

def _rolling_std(r, window):
    s = pd.Series(r).rolling(window).std(ddof=1).shift(1)  # information jusqu'à t-1
    return s.to_numpy()


def normal_es(sigma, level: float = 0.975):
    """Expected Shortfall d'une perte N(0, sigma²) : sigma φ(Φ⁻¹(level)) / (1 - level)."""
    return np.asarray(sigma, dtype=float) * norm.pdf(norm.ppf(level)) / (1 - level)


def _tail_mean(x: np.ndarray, level: float) -> tuple[float, float]:
    """Quantile empirique à 1 - level et moyenne des valeurs qui lui sont inférieures ou égales."""
    q = float(np.quantile(x, 1 - level))
    return q, float(np.mean(x[x <= q]))


def var_forecasts(returns: pd.Series, window: int = 1000, short_window: int = 250, refit_every: int = 20,
                  ewma_lambda: float = 0.94, levels=(0.95, 0.99), es_level: float = 0.975) -> pd.DataFrame:
    """VaR à un jour (en perte positive, en décimal) de cinq méthodes, hors échantillon.

    Pour chaque jour t >= window, seules les données jusqu'à t-1 sont utilisées. La version FHS
    remplace le quantile gaussien par le quantile empirique des résidus standardisés z_t = r_t / sqrt(h_t)
    de la fenêtre d'estimation : GARCH capte le regroupement des volatilités, le quantile empirique les
    queues épaisses qui subsistent après filtrage.

    `out.attrs["es"]` contient, au niveau `es_level`, la VaR, l'Expected Shortfall et le PIT
    u_t = F_t(r_t) (probabilité prévue d'un rendement inférieur ou égal au rendement réalisé) de chaque
    méthode : c'est l'entrée du backtesting de l'ES (`es_backtest`).
    """
    r = returns.to_numpy(dtype=float)
    n = r.size
    if n <= window + refit_every:
        raise ValueError(f"Historique trop court pour le backtesting ({n} jours, fenêtre {window})")
    idx = np.arange(window, n)
    sig = {}
    sig["Normale, σ sur 250 j"] = _rolling_std(r, short_window)[idx]
    # EWMA RiskMetrics : s2_t = lambda s2_{t-1} + (1 - lambda) r_{t-1}^2, initialisée sur la première fenêtre
    s2_0 = float(np.var(r[:short_window]))
    x = (1 - ewma_lambda) * r**2
    s2_next = lfilter([1.0], [1.0, -ewma_lambda], x, zi=[ewma_lambda * s2_0])[0]
    s2 = np.concatenate([[s2_0], s2_next])[:-1]
    sig["EWMA (λ = 0,94)"] = np.sqrt(s2[idx])
    # GARCH(1,1) ré-estimé tous les refit_every jours sur une fenêtre glissante de window jours
    g = np.empty(idx.size)
    fhs_q = {lv: np.empty(idx.size) for lv in levels}
    fhs_es = {"q": np.empty(idx.size), "tail": np.empty(idx.size), "pit": np.empty(idx.size)}
    fits = []
    for start in range(window, n, refit_every):
        stop = min(start + refit_every, n)
        fit = fit_garch11(r[start - window:start])
        seg = SCALE * r[start - window:stop]
        h = garch_filter(seg, fit["omega"], fit["alpha"], fit["beta"], fit["h0"])
        block = slice(start - window, stop - window)
        g[block] = np.sqrt(h[window:stop - start + window]) / SCALE
        z_in = seg[:window] / np.sqrt(h[:window])
        for lv in levels:
            fhs_q[lv][block] = np.quantile(z_in, 1 - lv)
        fhs_es["q"][block], fhs_es["tail"][block] = _tail_mean(z_in, es_level)
        z_out = seg[window:] / np.sqrt(h[window:stop - start + window])
        fhs_es["pit"][block] = np.searchsorted(np.sort(z_in), z_out, side="right") / window
        fits.append({"date": returns.index[start], "alpha": fit["alpha"], "beta": fit["beta"],
                     "vol LT": fit["long_run_vol"]})
    sig["GARCH(1,1)"] = g

    out = pd.DataFrame({"date": returns.index[idx], "rendement": r[idx]})
    for lv in levels:
        z = norm.ppf(lv)
        for name, s in sig.items():
            out[f"{name} | {lv:.0%}"] = z * s
        hs = pd.Series(r).rolling(short_window).quantile(1 - lv).shift(1).to_numpy()[idx]
        out[f"Simulation historique 250 j | {lv:.0%}"] = -hs
        out[f"GARCH + FHS | {lv:.0%}"] = -fhs_q[lv] * g
    out.attrs["garch_refits"] = pd.DataFrame(fits)

    # Expected Shortfall au niveau es_level : VaR, ES (pertes positives) et PIT de chaque méthode
    es = pd.DataFrame({"date": returns.index[idx], "rendement": r[idx]})
    for name, s in sig.items():
        es[f"VaR | {name}"] = norm.ppf(es_level) * s
        es[f"ES | {name}"] = normal_es(s, es_level)
        es[f"PIT | {name}"] = norm.cdf(r[idx] / s)
    hs_var, hs_es, hs_pit = np.empty(idx.size), np.empty(idx.size), np.empty(idx.size)
    for i, t in enumerate(idx):
        w = r[t - short_window:t]
        q, tail = _tail_mean(w, es_level)
        hs_var[i], hs_es[i] = -q, -tail
        hs_pit[i] = np.count_nonzero(w <= r[t]) / short_window
    es["VaR | Simulation historique 250 j"], es["ES | Simulation historique 250 j"] = hs_var, hs_es
    es["PIT | Simulation historique 250 j"] = hs_pit
    es["VaR | GARCH + FHS"] = -fhs_es["q"] * g
    es["ES | GARCH + FHS"] = -fhs_es["tail"] * g
    es["PIT | GARCH + FHS"] = fhs_es["pit"]
    es.attrs["level"] = es_level
    out.attrs["es"] = es
    return out


def var_backtest(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Tableau de backtesting : violations, Kupiec, Christoffersen, verdict au seuil de 5 %."""
    rows = []
    for col in forecasts.columns:
        if " | " not in col:
            continue
        method, lv = col.split(" | ")
        level = float(lv.rstrip("%")) / 100
        viol = forecasts["rendement"].to_numpy() < -forecasts[col].to_numpy()
        k, c = kupiec_pof(viol, level), christoffersen(viol, level)
        ok = k["p_pof"] > 0.05 and c["p_cc"] > 0.05
        rows.append({"méthode": method, "niveau": lv, "jours": k["n"], "violations": k["violations"],
                     "attendues": k["attendues"], "taux": k["taux"], "p Kupiec": k["p_pof"],
                     "p indépendance": c["p_ind"], "p couverture cond.": c["p_cc"],
                     "verdict (5 %)": "validé" if ok else "rejeté"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- backtesting de l'Expected Shortfall

def _de_statistics(u: np.ndarray, alpha: float, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Statistiques U et C de Du-Escanciano pour chaque ligne d'une matrice de PIT (une ligne = une série)."""
    T = u.shape[-1]
    H = (alpha - u) / alpha * (u <= alpha)
    U = np.sqrt(T) * (H.mean(axis=-1) - alpha / 2) / np.sqrt(alpha * (1 / 3 - alpha / 4))
    d = H - alpha / 2
    g0 = np.mean(d**2, axis=-1)
    rho = np.stack([np.sum(d[..., j:] * d[..., :-j], axis=-1) / (T - j) / g0 for j in range(1, lags + 1)], axis=-1)
    return U, T * np.sum(rho**2, axis=-1)


def du_escanciano(pit, alpha: float = 0.025, lags: int = 5, n_sim: int = 2_000, seed: int = 0) -> dict:
    """Tests de Du & Escanciano (2017) sur les violations cumulées H_t = (alpha - u_t)/alpha 1{u_t <= alpha}.

    Si le modèle est juste, les PIT u_t sont iid U(0, 1), d'où E[H] = alpha/2 et
    Var[H] = alpha (1/3 - alpha/4).
    * Test non conditionnel (analogue ES de Kupiec) : U = sqrt(T) (moyenne(H) - alpha/2) / sqrt(Var[H]),
      asymptotiquement N(0, 1). U > 0 : pertes de queue plus fréquentes ou plus fortes que prévu.
    * Test conditionnel (analogue ES de Christoffersen) : C = T sum_{j <= lags} rho_j², asymptotiquement
      khi-deux à `lags` ddl, où rho_j est l'autocorrélation d'ordre j de H_t : il détecte les pertes en grappes.

    Avec alpha = 2,5 % et quelques milliers de jours, les couples de violations sont trop rares pour que
    l'approximation du khi-deux soit fiable (taille réelle proche de 8 % pour 5 % nominal). Comme la loi
    de (u_t) sous H0 est connue exactement (iid uniforme), les p-valeurs sont calculées par simulation
    de `n_sim` séries de même longueur : le test a alors la taille exacte, quel que soit T.
    """
    u = np.asarray(pit, dtype=float)
    U, C = (float(x) for x in _de_statistics(u, alpha, lags))
    rng = np.random.default_rng(seed)
    sims_u, sims_c = [], []
    for chunk in np.array_split(np.arange(n_sim), max(1, n_sim // 250)):
        su, sc = _de_statistics(rng.random((chunk.size, u.size)), alpha, lags)
        sims_u.append(su)
        sims_c.append(sc)
    su, sc = np.concatenate(sims_u), np.concatenate(sims_c)
    return {"H moyen": float(np.mean((alpha - u) / alpha * (u <= alpha))), "attendu": alpha / 2,
            "U_ES": U, "p U_ES": float((1 + np.sum(np.abs(su) >= abs(U))) / (n_sim + 1)),
            "C_ES": C, "p C_ES": float((1 + np.sum(sc >= C)) / (n_sim + 1)),
            "p U_ES asymptotique": float(2 * norm.sf(abs(U))), "p C_ES asymptotique": float(chi2.sf(C, lags))}


def es_backtest(es_table: pd.DataFrame, lags: int = 5) -> pd.DataFrame:
    """Backtesting de l'ES de chaque méthode (table `var_forecasts(...).attrs["es"]`).

    Le ratio « perte moyenne réalisée / ES moyenne prévue » est calculé sur les jours de violation de la
    VaR au même niveau : il vaut environ 1 si l'ES mesure correctement la sévérité des pertes de queue.
    """
    level = float(es_table.attrs.get("level", 0.975))
    alpha = 1 - level
    ret = es_table["rendement"].to_numpy()
    rows = []
    for col in es_table.columns:
        if not col.startswith("ES | "):
            continue
        method = col.removeprefix("ES | ")
        viol = ret < -es_table[f"VaR | {method}"].to_numpy()
        loss = float(-ret[viol].mean()) if viol.any() else np.nan
        pred = float(es_table[col].to_numpy()[viol].mean()) if viol.any() else np.nan
        de = du_escanciano(es_table[f"PIT | {method}"].to_numpy(), alpha, lags)
        ok = de["p U_ES"] > 0.05 and de["p C_ES"] > 0.05
        rows.append({"méthode": method, "jours": ret.size, "violations": int(viol.sum()),
                     "attendues": ret.size * alpha, "perte moyenne réalisée": loss, "ES moyenne prévue": pred,
                     "ratio": loss / pred, "U_ES": de["U_ES"], "p non conditionnel": de["p U_ES"],
                     "p conditionnel": de["p C_ES"], "verdict (5 %)": "validé" if ok else "rejeté"})
    return pd.DataFrame(rows)
