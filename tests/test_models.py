"""Un test par affirmation du cadre théorique (docs/cadre_theorique.md).

Les tests Monte-Carlo utilisent des graines fixées : ils sont déterministes. Les tolérances
sont exprimées en nombre d'erreurs standard, comme un test statistique.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.actuarial import compare_approaches, guarantee_value_q, risk_measures
from src.benchmarks import (
    convergence_study,
    coverage_study,
    euler_bias_study,
    loglog_slope,
    martingale_test,
    rmse_study,
    variance_reduction_table,
)
from src.black_scholes import arbitrage_bounds, bs_greeks, bs_price, check_arbitrage_bounds, implied_vol, pde_residual
from src.data_loader import clean_chain
from src.estimation import drift_estimate, hist_vol, normality_tests, price_ci_from_sigma
from src.greeks_mc import gamma_variance_study, likelihood_ratio_greeks, mc_greeks_fd, pathwise_greeks
from src.monte_carlo import draw_normals, mc_price, simulate_paths

P = dict(S0=100.0, K=100.0, T=1.0, r=0.03, sigma=0.2, q=0.01)
GRID_S = np.linspace(50, 150, 21)
GRID_K = np.linspace(60, 140, 17)


# ----------------------------------------------------------------- §3 Formule fermée

def test_call_put_parity_machine_precision():
    S, K = np.meshgrid(GRID_S, GRID_K)
    for T in (0.02, 0.5, 2.0):
        for sigma in (0.05, 0.2, 0.8):
            c = bs_price(S, K, T, 0.03, sigma, 0.01, "call")
            p = bs_price(S, K, T, 0.03, sigma, 0.01, "put")
            parity = S * np.exp(-0.01 * T) - K * np.exp(-0.03 * T)
            assert np.max(np.abs(c - p - parity)) < 1e-12


def test_known_value_hull():
    # Hull, exemple classique : S=42, K=40, r=10 %, sigma=20 %, T=0,5 -> C = 4,76 ; P = 0,81
    assert bs_price(42, 40, 0.5, 0.1, 0.2) == pytest.approx(4.7594, abs=1e-4)
    assert bs_price(42, 40, 0.5, 0.1, 0.2, kind="put") == pytest.approx(0.8086, abs=1e-4)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_arbitrage_bounds_and_convexity(kind):
    for sigma in (0.01, 0.2, 1.5):
        assert check_arbitrage_bounds(GRID_S[:, None], GRID_K[None, :], 0.7, 0.03, sigma, 0.01, kind)
    prices = bs_price(100, GRID_K, 1.0, 0.03, 0.2, 0.0, kind)
    assert np.all(np.diff(prices, 2) > 0)  # convexité stricte en K


def test_price_limits_in_sigma():
    lo, hi = arbitrage_bounds(100, 90, 1, 0.03, 0.0, "call")
    assert bs_price(100, 90, 1, 0.03, 1e-6) == pytest.approx(lo, abs=1e-8)
    assert bs_price(100, 90, 1, 0.03, 20.0) == pytest.approx(hi, rel=1e-3)


# ----------------------------------------------------------------- §4 Grecques

@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences_of_formula(kind):
    g = bs_greeks(**P, kind=kind)
    h = 1e-4
    f = lambda **kw: bs_price(**{**P, **kw}, kind=kind)  # noqa: E731
    fd = {
        "delta": (f(S0=P["S0"] + h) - f(S0=P["S0"] - h)) / (2 * h),
        "gamma": (f(S0=P["S0"] + 1e-2) - 2 * f() + f(S0=P["S0"] - 1e-2)) / 1e-4,
        "vega": (f(sigma=P["sigma"] + h) - f(sigma=P["sigma"] - h)) / (2 * h),
        "theta": -(f(T=P["T"] + h) - f(T=P["T"] - h)) / (2 * h),
        "rho": (f(r=P["r"] + h) - f(r=P["r"] - h)) / (2 * h),
    }
    for name, value in fd.items():
        assert g[name] == pytest.approx(value, rel=1e-5, abs=1e-7), name


@pytest.mark.parametrize("kind", ["call", "put"])
def test_black_scholes_pde_identity(kind):
    S, K = np.meshgrid(GRID_S, GRID_K)
    for T in (0.05, 1.0):
        res = pde_residual(S, K, T, 0.03, 0.25, 0.01, kind)
        assert np.max(np.abs(res)) < 1e-8


def test_gamma_explodes_near_expiry_atm():
    gammas = [bs_greeks(100, 100, T, 0.0, 0.2)["gamma"] for T in (1.0, 0.25, 1 / 52)]
    assert gammas[0] < gammas[1] < gammas[2]
    # Approximation ATM : gamma ~ phi(0) / (S sigma sqrt(T)), en 1/sqrt(T)
    assert gammas[2] == pytest.approx(0.3989 / (100 * 0.2 * np.sqrt(1 / 52)), rel=0.01)


# ----------------------------------------------------------------- §8 Volatilité implicite

@pytest.mark.parametrize("kind", ["call", "put"])
def test_implied_vol_round_trip(kind):
    K = np.array([70, 90, 100, 110, 130.0])
    for sigma in (0.08, 0.25, 0.9):
        price = bs_price(100, K, 0.5, 0.03, sigma, 0.01, kind)
        assert np.allclose(implied_vol(price, 100, K, 0.5, 0.03, 0.01, kind), sigma, atol=1e-8)


def test_implied_vol_outside_bounds_is_nan():
    lo, hi = arbitrage_bounds(100, 100, 1, 0.03)
    assert np.isnan(implied_vol(lo - 0.1, 100, 100, 1, 0.03))
    assert np.isnan(implied_vol(hi + 0.1, 100, 100, 1, 0.03))


# ----------------------------------------------------------------- §5 Monte-Carlo

@pytest.mark.parametrize("K", [90.0, 100.0, 110.0])
@pytest.mark.parametrize("method", ["plain", "antithetic", "control"])
def test_mc_price_contains_bs(K, method):
    p = {**P, "K": K}
    res = mc_price(**p, n_paths=200_000, method=method, seed=42)
    assert abs(res.price - bs_price(**p)) < 3 * res.se


def test_variance_reduction_effective():
    table = variance_reduction_table(100, 1, 0.03, 0.2, 0.0, n_paths=100_000, seed=1)
    for _, g in table.groupby("régime"):
        se = g.set_index("méthode")["SE"]
        assert se["antithetic"] < se["plain"]
        assert se["control"] < se["plain"]


def test_control_variate_gain_matches_theory():
    res_plain = mc_price(**P, n_paths=200_000, seed=3)
    res_cv = mc_price(**P, n_paths=200_000, method="control", seed=3)
    rho = res_cv.extra["rho"]
    # Var(contrôle) / Var(plain) = 1 - rho^2 (à l'erreur d'estimation près)
    assert (res_cv.se / res_plain.se) ** 2 == pytest.approx(1 - rho**2, rel=0.02)


def test_martingale_property():
    df = martingale_test(100, 2.0, 0.04, 0.3, 0.01, n_paths=100_000, n_steps=8, seed=5)
    z = (df["moyenne actualisée"] - 100).abs() / df["SE"].replace(0, np.inf)
    assert (z < 3.5).all()


def test_exact_and_euler_paths_shapes():
    times, paths = simulate_paths(100, 1, 0.03, 0.2, n_paths=10, n_steps=5, seed=0)
    assert paths.shape == (10, 6) and np.allclose(paths[:, 0], 100) and times[-1] == 1


def test_euler_bias_decreases_with_steps():
    df = euler_bias_study(100, 100, 1, 0.05, 0.4, steps=(1, 4, 16), n_paths=200_000, seed=2)
    bias = df["biais Euler"].abs().to_numpy()
    assert bias[0] > bias[1] > bias[2]
    # biais faible d'ordre 1 : diviser dt par 4 divise le biais par environ 4
    assert 2.0 < bias[1] / bias[2] < 8.0


def test_convergence_rate_half():
    df = rmse_study(**P, Ns=[250, 1000, 4000, 16000, 64000], n_rep=60, seed=7)
    slope, _ = loglog_slope(df["N"], df["RMSE"])
    assert slope == pytest.approx(-0.5, abs=0.1)


def test_coverage_close_to_nominal():
    res = coverage_study(**P, n_paths=5_000, n_rep=400, seed=11)
    lo, hi = res["wilson_ci"]
    assert lo <= 0.95 <= hi


def test_convergence_study_nested():
    df = convergence_study(**P, Ns=[1000, 10_000, 100_000], seed=0)
    assert df["SE"].is_monotonic_decreasing


# ----------------------------------------------------------------- §6 Grecques Monte-Carlo

@pytest.mark.parametrize("kind", ["call", "put"])
def test_fd_greeks_with_crn_close_to_bs(kind):
    bs = bs_greeks(**P, kind=kind)
    fd = mc_greeks_fd(**P, kind=kind, n_paths=400_000, seed=0, crn=True)
    for g in ("delta", "gamma", "vega", "theta", "rho"):
        assert abs(fd.loc[g, "value"] - bs[g]) < 4 * fd.loc[g, "se"] + 0.01 * abs(bs[g]), g


def test_pathwise_and_likelihood_ratio_unbiased():
    bs = bs_greeks(**P)
    Z = draw_normals(400_000, seed=9)
    pw = pathwise_greeks(**P, Z=Z)
    lr = likelihood_ratio_greeks(**P, Z=Z)
    for name, est in (("delta", pw), ("vega", pw), ("delta", lr), ("gamma", lr)):
        assert abs(est.loc[name, "value"] - bs[name]) < 4 * est.loc[name, "se"], name


def test_crn_reduces_gamma_variance():
    df = gamma_variance_study(**P, rel_eps_list=(0.01,), n_paths=20_000, n_rep=30, seed=0)
    sd = df.set_index("méthode")["écart-type"]
    assert sd["DF sans CRN"] > 10 * sd["DF + CRN"]


# ----------------------------------------------------------------- §7 Calibration statistique

def _gbm_prices(sigma, n=2000, seed=0):
    z = np.random.default_rng(seed).standard_normal(n)
    logret = (0.05 - 0.5 * sigma**2) / 252 + sigma / np.sqrt(252) * z
    return pd.Series(100 * np.exp(np.concatenate([[0], np.cumsum(logret)])))


def test_hist_vol_ci_contains_true_sigma():
    hv = hist_vol(_gbm_prices(0.25), window=None)
    assert hv["ci_normal"][0] <= 0.25 <= hv["ci_normal"][1]
    assert hv["ci_robust"][0] <= 0.25 <= hv["ci_robust"][1]
    assert hv["kurtosis"] == pytest.approx(3.0, abs=0.4)


def test_drift_standard_error_depends_on_horizon_only():
    d = drift_estimate(_gbm_prices(0.2, n=2520), sigma=0.2)
    assert d["se"] == pytest.approx(0.2 / np.sqrt(10), rel=1e-3)


def test_normality_tests_on_gaussian_and_heavy_tails():
    rng = np.random.default_rng(0)
    gauss = normality_tests(pd.Series(rng.standard_normal(2000)))
    heavy = normality_tests(pd.Series(rng.standard_t(3, 2000)))
    assert gauss["jb_pvalue"] > 0.01
    assert heavy["jb_pvalue"] < 1e-6 and heavy["excess_kurtosis"] > 1


def test_price_ci_from_sigma_monotone():
    res = price_ci_from_sigma(100, 100, 1, 0.03, 0.2, (0.18, 0.22))
    lo, hi = res["ci_exact"]
    assert lo < res["price"] < hi
    assert res["half_width_delta_method"] == pytest.approx((hi - lo) / 2, rel=0.01)


# ----------------------------------------------------------------- Données

def test_clean_chain_filters_and_mid():
    raw = pd.DataFrame({
        "strike": [90, 95, 100, 105, 110], "bid": [10.0, 0.0, 5.0, 3.0, 1.0], "ask": [10.4, 1.0, 5.2, 2.0, 1.1],
        "volume": [5, 5, 0, 5, 5], "openInterest": [10, 10, 10, 10, 10], "type": "call", "expiry": "2027-01-15",
    })
    out = clean_chain(raw, date(2026, 12, 14))
    assert out["strike"].tolist() == [90, 110]  # bid nul, volume nul, ask < bid éliminés
    assert out["mid"].tolist() == pytest.approx([10.2, 1.05])
    assert out["T"].iloc[0] == pytest.approx(32 / 365)


# ----------------------------------------------------------------- §9 Application actuarielle

def test_guarantee_value_equals_bs_put():
    v = guarantee_value_q(100, 100, 10, 0.03, 0.2, fee=0.01, n_paths=200_000)
    assert v["BS"] == pytest.approx(bs_price(100, 100, 10, 0.03, 0.2, 0.01, "put"))
    assert v["MC contient BS"]


def test_real_world_expectation_below_q_value_when_mu_above_r():
    df = compare_approaches(100, [10], [1.0], r=0.03, mu=0.07, sigma=0.2, fee=0.01, n_paths=200_000)
    row = df.iloc[0]
    assert row["espérance sous P"] < row["valeur sous Q (BS)"] < row["CTE 99.5% (P)"]


def test_risk_measures_ordering():
    losses = np.random.default_rng(0).exponential(1.0, 100_000)
    rm = risk_measures(losses, 0.99)
    assert rm["espérance"] < rm["VaR 99.0%"] < rm["CTE 99.0%"]
    assert rm["VaR 99.0%"] == pytest.approx(np.log(100), rel=0.03)
