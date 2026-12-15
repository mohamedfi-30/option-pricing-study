"""Un test par affirmation des extensions : Heston, couverture dynamique, GARCH et VaR, GMMB et SCR."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.actuarial import gmmb_mc, gmmb_value, guarantee_value_q, in_force, pooling_study, scr_equity, survival
from src.benchmarks import uncertainty_decomposition
from src.black_scholes import bs_price, implied_vol
from src.estimation import block_bootstrap_vol_ci, hist_vol
from src.garch import (
    christoffersen,
    du_escanciano,
    es_backtest,
    fit_garch11,
    garch_filter,
    garch_term_vol,
    kupiec_pof,
    normal_es,
    simulate_garch11,
    var_backtest,
    var_forecasts,
)
from src.hedging import hedge_error_study, simulate_delta_hedge, transaction_cost_study, wrong_vol_study
from src.heston import (
    HestonParams,
    calibrate_heston,
    heston_mc,
    heston_paths_qe,
    heston_price,
    heston_price_quad,
    out_of_sample_test,
)

P_REF = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7)
P_HARD = HestonParams(v0=0.01, kappa=0.5, theta=0.09, sigma=1.0, rho=-0.9)  # Feller fortement violée


# --------------------------------------------------------------------------- Heston

@pytest.mark.parametrize("p", [P_REF, P_HARD])
def test_heston_quadrature_matches_adaptive_reference(p):
    for T in (1 / 52, 0.25, 2.0, 10.0):
        for K in (60.0, 95.0, 100.0, 120.0):
            assert heston_price(100, K, T, 0.03, 0.01, p) == pytest.approx(
                heston_price_quad(100, K, T, 0.03, 0.01, p), abs=1e-8)


def test_heston_reduces_to_black_scholes_without_vol_of_vol():
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=1e-4, rho=0.0)
    for K in (70.0, 100.0, 130.0):
        assert heston_price(100, K, 1.0, 0.03, 0.01, p) == pytest.approx(bs_price(100, K, 1.0, 0.03, 0.2, 0.01),
                                                                         abs=1e-6)


def test_heston_put_call_parity():
    K, T, r, q = 105.0, 0.75, 0.03, 0.01
    c = heston_price(100, K, T, r, q, P_REF, "call")
    p = heston_price(100, K, T, r, q, P_REF, "put")
    assert c - p == pytest.approx(100 * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-10)


def test_negative_correlation_produces_a_downward_skew():
    K = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    iv = implied_vol(heston_price(100, K, 0.5, 0.03, 0.0, P_REF), 100, K, 0.5, 0.03, 0.0)
    assert np.all(np.diff(iv) < 0)


@pytest.mark.parametrize("kind,K", [("call", 100.0), ("put", 90.0)])
def test_qe_monte_carlo_contains_semi_closed_price(kind, K):
    res = heston_mc(100, K, 1.0, 0.03, 0.01, P_REF, kind, n_paths=200_000, n_steps=50, seed=11)
    assert res.contains(heston_price(100, K, 1.0, 0.03, 0.01, P_REF, kind))


def test_qe_scheme_is_a_martingale_even_when_feller_fails():
    ST, v = heston_paths_qe(100, 2.0, 0.03, 0.01, P_HARD, n_paths=200_000, n_steps=40, seed=3)
    x = np.exp(-(0.03 - 0.01) * 2.0) * ST
    assert abs(x.mean() - 100) < 3 * x.std() / np.sqrt(x.size)
    assert np.all(v >= 0)


def _synthetic_chain(S0=100.0, r=0.03, q=0.01, p=P_REF, maturities=(0.1, 0.3, 0.6)):
    rows = []
    for T in maturities:
        for K in np.linspace(85, 115, 13):
            kind = "put" if K < S0 else "call"
            mid = heston_price(S0, K, T, r, q, p, kind)
            rows.append({"expiry": f"T{T}", "T": T, "type": kind, "strike": K, "moneyness": K / S0, "mid": mid,
                         "iv_brent": implied_vol(mid, S0, K, T, r, q, kind)})
    return pd.DataFrame(rows)


def test_calibration_recovers_parameters_from_synthetic_prices():
    S0, r, q = 100.0, 0.03, 0.01
    res = calibrate_heston(_synthetic_chain(S0, r, q), S0, r, q)
    p = res["params"]
    assert res["rmse_iv"] < 1e-4
    assert p.v0 == pytest.approx(P_REF.v0, rel=0.02)
    assert p.rho == pytest.approx(P_REF.rho, abs=0.02)
    assert p.sigma == pytest.approx(P_REF.sigma, rel=0.05)



def test_out_of_sample_validation_predicts_an_unseen_expiry():
    """Calibré sans une échéance, le bon modèle la prédit ; un σ constant, non (même données d'apprentissage)."""
    S0, r, q = 100.0, 0.03, 0.01
    res = out_of_sample_test(_synthetic_chain(S0, r, q), S0, r, q)
    tab = res["table"]
    assert len(tab) == 3 and set(res["params"]) == {"T0.1", "T0.3", "T0.6"}
    oos_h = tab["RMSE Heston, hors échantillon (points)"]
    assert np.all(oos_h < 0.1)
    assert np.all(tab["RMSE BS σ constant, hors échantillon (points)"] > 10 * oos_h)


def test_uncertainty_table_separates_confidence_widths_from_market_gaps():
    df = uncertainty_decomposition(100, 100, 0.25, 0.03, 0.2, (0.18, 0.22), 0.0, n_paths=20_000, seed=1,
                                   market_price=5.0, model_prices={"modèle A": 4.8})
    assert list(df["nature"]) == ["demi-largeur d'IC à 95 %"] * 2 + ["écart au prix de marché"] * 2
    assert df["ampleur"].iloc[-1] == pytest.approx(0.2)


# --------------------------------------------------------------------------- bootstrap par blocs

def test_block_bootstrap_matches_chi2_interval_for_iid_gaussian_returns():
    u = np.random.default_rng(3).normal(0.0, 0.01, 2000)
    prices = pd.Series(100 * np.exp(np.concatenate([[0.0], np.cumsum(u)])))
    hv = hist_vol(prices, window=None)
    w_chi2 = hv["ci_normal"][1] - hv["ci_normal"][0]
    w_block = hv["ci_block"][1] - hv["ci_block"][0]
    assert 0.75 < w_block / w_chi2 < 1.35
    assert hv["ci_block"][0] < hv["sigma"] < hv["ci_block"][1]


def test_block_bootstrap_widens_the_interval_under_volatility_clustering():
    """Les IC qui supposent l'indépendance sont trop étroits quand la volatilité forme des grappes."""
    widths = {1: [], 20: []}
    for seed in range(5):
        r = simulate_garch11(2000, 2e-6, 0.12, 0.85, seed=seed)
        for b in widths:
            lo, hi = block_bootstrap_vol_ci(r, block=b, n_boot=2000, seed=seed)
            widths[b].append(hi - lo)
    assert np.mean(widths[20]) > 1.2 * np.mean(widths[1])


# --------------------------------------------------------------------------- couverture dynamique

def test_discrete_hedging_error_decreases_as_one_over_sqrt_n():
    df = hedge_error_study(100, 100, 0.25, 0.04, 0.01, 0.2, n_paths=10_000, seed=1)
    assert -0.56 < df.attrs["slope"] < -0.44
    assert np.all(np.abs(df["P&L moyen"]) < 4 * df["SE moyenne"])  # bon modèle : P&L d'espérance nulle


def test_kamal_derman_approximation_is_accurate_for_frequent_hedging():
    df = hedge_error_study(100, 100, 0.25, 0.04, 0.01, 0.2, n_rebal_list=(256,), n_paths=20_000, seed=2)
    assert df["écart-type P&L"].iloc[0] == pytest.approx(df["approx. Kamal-Derman"].iloc[0], rel=0.05)


def test_expected_pnl_equals_price_difference_whatever_the_hedge():
    df = wrong_vol_study(100, 100, 0.25, 0.04, 0.01, 0.2, [0.15, 0.25], n_rebal=52, n_paths=20_000, seed=4)
    assert df["théorie dans IC"].all()


def test_hedging_with_realised_vol_gives_less_dispersed_pnl():
    a = simulate_delta_hedge(100, 100, 0.25, 0.04, 0.01, 0.2, 0.15, 0.04, 252, 20_000, hedge_vol="implied", seed=5)
    b = simulate_delta_hedge(100, 100, 0.25, 0.04, 0.01, 0.2, 0.15, 0.04, 252, 20_000, hedge_vol="real", seed=5)
    assert b["pnl"].std() < 0.6 * a["pnl"].std()


def test_transaction_costs_increase_with_rebalancing_frequency():
    df = transaction_cost_study(100, 100, 0.25, 0.04, 0.01, 0.2, cost=0.001, n_paths=5_000, seed=6)
    assert np.all(np.diff(df["coût moyen"]) > 0)
    assert np.all(np.diff(df["écart-type P&L"]) < 0)


def test_hedge_rejects_unknown_volatility_choice():
    with pytest.raises(ValueError):
        simulate_delta_hedge(100, 100, 0.25, 0.04, 0.0, 0.2, 0.2, 0.04, hedge_vol="local")


# --------------------------------------------------------------------------- GARCH et backtesting

def test_garch_qmle_recovers_simulated_parameters():
    true = {"omega": 0.02, "alpha": 0.08, "beta": 0.90}
    fit = fit_garch11(simulate_garch11(5_000, **true, seed=1))
    for k, v in true.items():
        assert abs(fit[k] - v) < 3 * fit["se_robust"][k]
    assert fit["persistence"] < 1


def test_garch_filter_matches_explicit_recursion():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(300)
    h = garch_filter(r, 0.05, 0.1, 0.85, h0=1.0)
    ref = [1.0]
    for x in r:
        ref.append(0.05 + 0.1 * x**2 + 0.85 * ref[-1])
    assert np.allclose(h, ref)


def test_garch_term_structure_converges_to_long_run_vol():
    fit = fit_garch11(simulate_garch11(3_000, 0.02, 0.08, 0.90, seed=2))
    vols = garch_term_vol(fit, [1, 21, 252, 25_200])
    assert vols[0] == pytest.approx(fit["next_day_vol_annual"])
    assert vols[-1] == pytest.approx(fit["long_run_vol"], rel=0.02)


def test_kupiec_accepts_correct_rate_and_rejects_wrong_rate():
    rng = np.random.default_rng(3)
    correct = rng.random(5_000) < 0.01
    wrong = rng.random(5_000) < 0.03
    assert kupiec_pof(correct, 0.99)["p_pof"] > 0.05
    assert kupiec_pof(wrong, 0.99)["p_pof"] < 0.01


def test_christoffersen_statistic_matches_hand_computation():
    v = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    out = christoffersen(v, 0.9)
    assert (out["n00"], out["n01"], out["n10"], out["n11"]) == (4, 2, 2, 1)
    pi, pi01, pi11 = 3 / 9, 2 / 6, 1 / 3
    l0 = 6 * np.log(1 - pi) + 3 * np.log(pi)
    l1 = 4 * np.log(1 - pi01) + 2 * np.log(pi01) + 2 * np.log(1 - pi11) + 1 * np.log(pi11)
    assert out["LR_ind"] == pytest.approx(-2 * (l0 - l1), abs=1e-12)


def test_backtest_uses_only_past_information_and_validates_true_model():
    r = simulate_garch11(2_200, 0.02, 0.08, 0.90, seed=4)
    fc = var_forecasts(pd.Series(r, index=pd.bdate_range("2000-01-03", periods=r.size)), window=1_000)
    assert len(fc) == r.size - 1_000
    bt = var_backtest(fc).set_index(["méthode", "niveau"])
    assert bt.loc[("GARCH(1,1)", "95%"), "p Kupiec"] > 0.01  # le vrai modèle n'est pas rejeté


def test_normal_expected_shortfall_matches_tail_average():
    z = np.random.default_rng(5).standard_normal(2_000_000)
    losses = -2.0 * z  # perte N(0, 2²)
    var = np.quantile(losses, 0.975)
    assert normal_es(2.0, 0.975) == pytest.approx(losses[losses >= var].mean(), rel=5e-3)
    assert normal_es(2.0, 0.975) > 2.0 * 1.96  # l'ES dépasse la VaR au même niveau


def test_du_escanciano_has_correct_size_and_detects_heavy_tails():
    rng = np.random.default_rng(6)
    # taille : sur 200 séries de PIT uniformes (H0 vraie), environ 5 % de rejets à 5 %
    p = np.array([[d["p U_ES"], d["p C_ES"]] for d in
                  (du_escanciano(rng.random(2_500), n_sim=400, seed=k) for k in range(200))])
    assert np.all(np.abs((p < 0.05).mean(axis=0) - 0.05) < 0.04)
    # puissance : rendements de Student t(3) de variance 1, évalués avec une loi normale de même variance
    x = rng.standard_t(3, 50_000) / np.sqrt(3.0)
    bad = du_escanciano(norm.cdf(x), n_sim=300)
    assert bad["U_ES"] > 0 and bad["p U_ES"] < 0.01  # pertes de queue sous-estimées


def test_es_backtest_does_not_reject_the_true_model():
    r = simulate_garch11(2_200, 0.02, 0.08, 0.90, seed=4)
    es = var_forecasts(pd.Series(r, index=pd.bdate_range("2000-01-03", periods=r.size)), window=1_000).attrs["es"]
    assert len(es) == r.size - 1_000
    bt = es_backtest(es).set_index("méthode")
    assert bt.loc["GARCH(1,1)", "p non conditionnel"] > 0.05
    assert bt.loc["GARCH(1,1)", "ratio"] == pytest.approx(1.0, abs=0.15)


# --------------------------------------------------------------------------- GMMB, mortalité, SCR

def test_survival_is_decreasing_and_starts_at_one():
    t = np.linspace(0, 40, 41)
    s = survival(50, t)
    assert s[0] == 1.0 and np.all(np.diff(s) < 0)
    assert survival(70, 10) < survival(50, 10)


def test_gmmb_is_the_existing_put_weighted_by_the_in_force_probability():
    v = gmmb_value(100, 100, 10, 0.04, 0.2, 0.01, age=50, lapse=0.0)
    put = guarantee_value_q(100, 100, 10, 0.04, 0.2, fee=0.01, n_paths=1_000)["BS"]
    assert v["put (sans démographie)"] == pytest.approx(put, abs=1e-12)
    assert v["garantie"] == pytest.approx(survival(50, 10) * put, abs=1e-12)


def test_gmmb_monte_carlo_contains_closed_form():
    v = gmmb_value(100, 100, 10, 0.04, 0.2, 0.01, age=60, lapse=0.05)
    assert gmmb_mc(100, 100, 10, 0.04, 0.2, 0.01, age=60, lapse=0.05, seed=7).contains(v["garantie"])
    assert v["proba en vigueur à T"] == pytest.approx(survival(60, 10) * np.exp(-0.5))


def test_scr_is_positive_and_increases_with_symmetric_adjustment():
    scr = [scr_equity(100, 100, 10, 0.04, 0.2, 0.01, 50, 0.05, sa)["SCR action"] for sa in (-0.1, 0.0, 0.1)]
    assert scr[0] > 0 and np.all(np.diff(scr) > 0)
    with pytest.raises(ValueError):
        scr_equity(100, 100, 10, 0.04, 0.2, 0.01, sym_adj=0.2)


def test_pooling_diversifies_mortality_but_not_financial_risk():
    df = pooling_study(100, 100, 10, 0.04, 0.08, 0.2, 0.01, 50, 0.05, n_scen=20_000, seed=8)
    cv = df["coefficient de variation"].to_numpy()
    assert cv[0] > cv[-2]  # mutualiser réduit le risque
    assert cv[-2] == pytest.approx(cv[-1], rel=0.02)  # … jusqu'au plancher du risque financier
    assert cv[-1] > 1.0


def test_in_force_combines_survival_and_lapses():
    assert in_force(50, 5, 0.1) == pytest.approx(survival(50, 5) * np.exp(-0.5))
