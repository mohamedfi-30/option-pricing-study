"""Pipeline complet, de la donnée brute au rapport.

    py main.py --refresh     télécharge un nouveau snapshot (yfinance + FRED), puis analyse
    py main.py               réutilise le dernier snapshot (aucun accès réseau, résultats identiques)
    py main.py --synthetic   paramètres théoriques (S0 = K = 100), sans données de marché

Sorties :
    data/processed/*.csv            tableaux de résultats (dont Heston, couverture, GARCH, GMMB et SCR)
    data/processed/key_results.json chiffres clés repris dans le README et le mémoire
    reports/*.html                  figures interactives autonomes
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src import benchmarks as bm
from src.actuarial import compare_approaches, gmmb_mc, gmmb_value, pooling_study, scr_table
from src.black_scholes import bs_price
from src.data_loader import (
    PROCESSED_DIR,
    ROOT,
    calibrate,
    download_snapshot,
    load_snapshot,
    market_vs_bs,
    year_fraction,
)
from src.estimation import log_returns, normality_tests, price_ci_from_sigma, qq_points
from src.garch import es_backtest, fit_garch11, garch_term_vol, var_backtest, var_forecasts
from src.greeks_mc import gamma_variance_study, greeks_comparison
from src.hedging import hedge_error_study, simulate_delta_hedge, transaction_cost_study, wrong_vol_study
from src.heston import calibrate_heston, heston_mc, heston_price, model_comparison, out_of_sample_test
from src.monte_carlo import simulate_paths
from visualization import plots

REPORTS_DIR = ROOT / "reports"
SEED = 2026
EQUITY_RISK_PREMIUM = 0.04  # hypothèse de dérive sous P : mu = r + 4 % (mu_hat est trop imprécis)
GMMB = dict(age=50, lapse=0.05, fee=0.01, T=10)  # contrat type : assuré de 50 ans, rachats 5 %/an, frais 1 %/an


def reference_expiry(snap) -> str:
    """Échéance de référence : la plus proche de 3 mois parmi celles du snapshot."""
    return snap.meta["expiries"][min(1, len(snap.meta["expiries"]) - 1)]


def atm_market_quote(mkt: pd.DataFrame, expiry: str, S0: float):
    """Call coté le plus proche de la monnaie : (strike, prix mid), ou (None, None)."""
    d = mkt[(mkt["expiry"] == expiry) & (mkt["type"] == "call")]
    if d.empty:
        return None, None
    row = d.iloc[(d["strike"] - S0).abs().argmin()]
    return float(row["strike"]), float(row["mid"])


def base_params(snap=None, calib=None, mkt=None) -> dict:
    """Option de référence : call coté le plus proche de la monnaie, échéance d'environ 3 mois."""
    if snap is None:
        return dict(S0=100.0, K=100.0, T=0.25, r=0.04, sigma=0.20, q=0.01)
    expiry = reference_expiry(snap)
    k_mkt, _ = atm_market_quote(mkt, expiry, snap.S0) if mkt is not None else (None, None)
    return dict(S0=snap.S0, K=k_mkt if k_mkt is not None else float(round(snap.S0)),
                T=year_fraction(snap.as_of, expiry), r=snap.r, sigma=calib["sigma_hist"], q=snap.q)


def run(refresh: bool = False, synthetic: bool = False, ticker: str = "SPY", png: bool = False) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    figs, key = {}, {}

    snap = calib = mkt = None
    if not synthetic:
        if refresh:
            print(f"Téléchargement du snapshot {ticker}…")
            print("  ->", download_snapshot(ticker))
        snap = load_snapshot()
        calib = calibrate(snap)
        mkt = market_vs_bs(snap, calib["sigma_hist"])
        key["snapshot"] = {k: calib[k] for k in ("ticker", "as_of", "S0", "r", "rate_source", "q", "sigma_hist",
                                                "sigma_ci_normal", "sigma_ci_robust", "sigma_ci_block", "kurtosis",
                                                "mu_hat", "mu_se")}
    p = base_params(snap, calib, mkt)
    key["params"] = p
    S0, K, T, r, sigma, q = (p[k] for k in ("S0", "K", "T", "r", "sigma", "q"))
    print(f"\nOption de référence : call S0={S0:.2f} K={K:.2f} T={T:.4f} r={r:.4f} σ={sigma:.4f} q={q:.4f}")

    # 1. Synthèse BS vs MC
    table = bm.variance_reduction_table(S0, T, r, sigma, q, n_paths=200_000, seed=SEED)
    table.to_csv(PROCESSED_DIR / "results_summary.csv", index=False, encoding="utf-8-sig")
    key["bs_atm"] = bs_price(**p)
    print("\n=== Synthèse BS vs Monte-Carlo (N = 200 000) ===")
    print(table[["régime", "méthode", "prix BS", "prix MC", "SE", "BS dans IC", "gain de variance"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    figs["variance_reduction"] = plots.fig_variance_reduction(table)

    # 2. Trajectoires, loi de S_T, martingale
    times, paths = simulate_paths(S0, T, r, sigma, q, n_paths=5_000, n_steps=126, seed=SEED)
    figs["paths"] = plots.fig_paths(times, paths, K)
    figs["terminal"] = plots.fig_terminal_distribution(paths[:, -1], S0, T, r, sigma, q)
    mart = bm.martingale_test(S0, T, r, sigma, q, n_paths=100_000, n_steps=12, seed=SEED)
    key["martingale_all_in_ci"] = bool(mart["S0 dans IC"].all())
    figs["martingale"] = plots.fig_martingale(mart, S0)

    # 3. Convergence, vitesse, couverture, biais d'Euler
    conv = bm.convergence_study(**p, seed=SEED)
    conv.to_csv(PROCESSED_DIR / "convergence.csv", index=False, encoding="utf-8-sig")
    figs["convergence"] = plots.fig_convergence(conv)
    rmse = bm.rmse_study(**p, n_rep=100, seed=SEED)
    slope, intercept = bm.loglog_slope(rmse["N"], rmse["RMSE"])
    key["loglog_slope"] = slope
    figs["loglog"] = plots.fig_loglog(rmse, slope, intercept)
    cov = bm.coverage_study(**p, n_paths=10_000, n_rep=1000, seed=SEED)
    key["coverage"] = {"rate": cov["coverage"], "wilson_ci": cov["wilson_ci"], "n_rep": cov["n_rep"]}
    figs["coverage"] = plots.fig_coverage(cov)
    euler = bm.euler_bias_study(**p, n_paths=200_000, seed=SEED)
    euler.to_csv(PROCESSED_DIR / "euler_bias.csv", index=False, encoding="utf-8-sig")
    figs["euler"] = plots.fig_euler_bias(euler)
    print(f"\nPente log-log de la RMSE : {slope:.3f} (théorie : -0,5)")
    print(f"Couverture des IC à 95 % : {cov['coverage']:.1%} sur {cov['n_rep']} expériences "
          f"(Wilson [{cov['wilson_ci'][0]:.1%} ; {cov['wilson_ci'][1]:.1%}])")
    print(f"Test de martingale : S0 dans tous les IC = {key['martingale_all_in_ci']}")

    # 4. Grecques
    greeks = greeks_comparison(**p, n_paths=400_000, seed=SEED)
    greeks.to_csv(PROCESSED_DIR / "greeks_comparison.csv", encoding="utf-8-sig")
    gvar = gamma_variance_study(**p, n_paths=20_000, n_rep=40, seed=SEED)
    gvar.to_csv(PROCESSED_DIR / "gamma_variance.csv", index=False, encoding="utf-8-sig")
    figs["greeks_profiles"] = plots.fig_greek_profiles(K, r, sigma, q)
    figs["gamma_variance"] = plots.fig_gamma_variance(gvar)
    sd = gvar[gvar["rel_eps"] == 0.01].set_index("méthode")["écart-type"]
    key["gamma_sd_ratio_no_crn_vs_crn"] = float(sd["DF sans CRN"] / sd["DF + CRN"])
    print("\n=== Grecques (BS fermé vs Monte-Carlo) ===")
    print(greeks[["BS (fermé)", "DF + CRN", "DF sans CRN", "Pathwise", "Ratio de vraisemblance"]]
          .to_string(float_format=lambda x: f"{x:,.5f}"))

    # 5. Données, calibration, marché
    unc_market = None
    if snap is not None:
        rets = log_returns(snap.prices)
        normal = normality_tests(rets)
        key["normality"] = normal
        figs["returns"] = plots.fig_returns_hist(rets)
        figs["qq"] = plots.fig_qq(qq_points(rets))
        pci = price_ci_from_sigma(S0, K, T, r, sigma, calib["sigma_ci_block"], q)
        key["price_ci_param_risk"] = pci["ci_exact"]
        expiry = reference_expiry(snap)
        _, unc_market = atm_market_quote(mkt, expiry, S0)
        key["market_atm_mid"] = unc_market
        figs["market"] = plots.fig_market_prices(mkt, S0, expiry)
        figs["smile"] = plots.fig_smile(mkt, sigma)
        print(f"\nσ historique = {sigma:.2%}  IC robuste (i.i.d.) = [{calib['sigma_ci_robust'][0]:.2%} ; "
              f"{calib['sigma_ci_robust'][1]:.2%}]  IC bootstrap par blocs = [{calib['sigma_ci_block'][0]:.2%} ; "
              f"{calib['sigma_ci_block'][1]:.2%}]  kurtosis = {calib['kurtosis']:.2f}")
        print(f"Jarque-Bera = {normal['jarque_bera']:.1f} (p = {normal['jb_pvalue']:.2e}) -> normalité rejetée"
              if normal["jb_pvalue"] < 0.05 else "Normalité non rejetée")

    # 5 bis. Heston calibré sur le smile
    heston_ref = iv_ref = None
    model_prices = {}
    if snap is not None:
        hc = calibrate_heston(mkt, S0, r, q)
        hp = hc["params"]
        comp = model_comparison(hc, sigma)
        hc["data"].to_csv(PROCESSED_DIR / "heston_calibration.csv", index=False, encoding="utf-8-sig")
        comp.to_csv(PROCESSED_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")
        heston_ref = heston_price(S0, K, T, r, q, hp)
        qe = heston_mc(S0, K, T, r, q, hp, n_paths=200_000, n_steps=100, seed=SEED)
        ref_row = mkt[(mkt["expiry"] == reference_expiry(snap)) & (mkt["type"] == "call") & (mkt["strike"] == K)]
        iv_ref = float(ref_row["iv_brent"].iloc[0]) if not ref_row.empty else None
        key["heston"] = {**hp.as_dict(), "feller": hp.feller, "rmse_iv": hc["rmse_iv"], "n_options": len(hc["data"]),
                         "comparison": comp.to_dict(orient="records"), "flat_sigma": comp.attrs["flat_sigma"],
                         "ref_price": heston_ref, "qe_price": qe.price, "qe_se": qe.se,
                         "qe_contains": qe.contains(heston_ref), "iv_ref": iv_ref}
        oos = out_of_sample_test(mkt, S0, r, q)
        oos["table"].to_csv(PROCESSED_DIR / "heston_out_of_sample.csv", index=False, encoding="utf-8-sig")
        ref_e = reference_expiry(snap)
        if ref_e in oos["params"]:
            model_prices = {
                "Modèle hors échantillon : BS, σ constant": bs_price(S0, K, T, r, oos["flat_sigma"][ref_e], q),
                "Modèle hors échantillon : Heston": heston_price(S0, K, T, r, q, oos["params"][ref_e]),
            }
        key["heston"]["out_of_sample"] = oos["table"].to_dict(orient="records")
        key["heston"]["ref_out_of_sample"] = model_prices
        figs["heston_smile"] = plots.fig_heston_smile(hc["data"], comp.attrs["flat_sigma"])
        figs["model_errors"] = plots.fig_model_errors(comp)
        print(f"\n=== Heston calibré sur {len(hc['data'])} options ===")
        print(f"v0 = {hp.v0:.4f}  κ = {hp.kappa:.3f}  θ = {hp.theta:.4f}  σ_v = {hp.sigma:.3f}  ρ = {hp.rho:.3f}  "
              f"(Feller 2κθ − σ_v² = {hp.feller:+.3f})")
        print(comp.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
        print(f"Call de référence : marché {unc_market:.3f}, BS(σ_hist) {key['bs_atm']:.3f}, Heston {heston_ref:.3f} "
              f"(QE : {qe.price:.3f} ± {1.96 * qe.se:.3f})")
        print("Validation hors échantillon (calibration sans l'échéance prédite) :")
        print(oos["table"].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    sigma_ci = calib["sigma_ci_block"] if calib else (0.9 * sigma, 1.1 * sigma)
    unc = bm.uncertainty_decomposition(S0, K, T, r, sigma, sigma_ci, q, n_paths=100_000, seed=SEED,
                                       market_price=unc_market, model_prices=model_prices)
    unc.to_csv(PROCESSED_DIR / "uncertainty.csv", index=False, encoding="utf-8-sig")
    key["uncertainty"] = unc.to_dict(orient="records")
    figs["uncertainty"] = plots.fig_uncertainty(unc)
    print("\n=== Sources d'incertitude ===")
    print(unc.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    # 6. Application actuarielle
    mu = r + EQUITY_RISK_PREMIUM
    act = compare_approaches(100.0, [5, 10], [0.8, 0.9, 1.0, 1.1, 1.2], r=r, mu=mu, sigma=sigma, fee=0.01,
                             n_paths=200_000, seed=SEED)
    act.to_csv(PROCESSED_DIR / "actuarial.csv", index=False, encoding="utf-8-sig")
    key["actuarial"] = act.to_dict(orient="records")
    figs["actuarial"] = plots.fig_actuarial(act, 10)
    print(f"\n=== Garantie plancher (prime 100, frais 1 %, μ = {mu:.2%}) ===")
    print(act.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    # 7. GARCH(1,1) et backtesting de la VaR (historique long)
    garch_3m = None
    if snap is not None:
        long_prices = snap.prices_long if snap.prices_long is not None else snap.prices
        if snap.prices_long is None:
            print("Attention : pas d'historique long (py main.py --refresh) ; GARCH estimé sur 2 ans")
        rets_long = log_returns(long_prices)
        gfit = fit_garch11(rets_long)
        expiries = snap.meta["expiries"]
        days = [(pd.Timestamp(e) - pd.Timestamp(snap.as_of)).days for e in expiries]
        atm_iv = []
        for e in expiries:
            d = mkt[mkt["expiry"] == e].dropna(subset=["iv_brent"])
            atm_iv.append(float(d.iloc[(d["strike"] - S0).abs().argmin()]["iv_brent"]))
        term = pd.DataFrame({"échéance": expiries, "jours": days, "IV ATM (marché)": atm_iv,
                             "prévision GARCH": garch_term_vol(gfit, [round(dd * 252 / 365) for dd in days])})
        garch_3m = float(term["prévision GARCH"].iloc[min(1, len(term) - 1)])
        fc = var_forecasts(rets_long)
        bt = var_backtest(fc)
        bt.to_csv(PROCESSED_DIR / "garch_backtest.csv", index=False, encoding="utf-8-sig")
        es_bt = es_backtest(fc.attrs["es"])
        es_bt.to_csv(PROCESSED_DIR / "es_backtest.csv", index=False, encoding="utf-8-sig")
        term.to_csv(PROCESSED_DIR / "vol_term_structure.csv", index=False, encoding="utf-8-sig")
        key["garch"] = {k: v for k, v in gfit.items() if k != "cond_vol_annual"}
        key["garch"]["sample"] = [str(rets_long.index[0].date()), str(rets_long.index[-1].date())]
        key["vol_term_structure"] = term.to_dict(orient="records")
        key["var_backtest"] = bt.to_dict(orient="records")
        key["es_backtest"] = es_bt.to_dict(orient="records")
        figs["es_backtest"] = plots.fig_es_backtest(es_bt)
        figs["garch_vol"] = plots.fig_garch_vol(rets_long.index, rets_long.to_numpy(), gfit["cond_vol_annual"])
        figs["vol_term_structure"] = plots.fig_vol_term_structure(term, sigma)
        figs["var_backtest"] = plots.fig_var_backtest(fc, "GARCH + FHS | 99%")
        print(f"\n=== GARCH(1,1) sur {gfit['n']} rendements ({key['garch']['sample'][0]} → "
              f"{key['garch']['sample'][1]}) ===")
        print(f"α = {gfit['alpha']:.3f} ± {gfit['se_robust']['alpha']:.3f}   β = {gfit['beta']:.3f} ± "
              f"{gfit['se_robust']['beta']:.3f}   persistance {gfit['persistence']:.3f}, demi-vie "
              f"{gfit['half_life_days']:.1f} j, vol. long terme {gfit['long_run_vol']:.1%}")
        print(term.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
        print(bt[["méthode", "niveau", "violations", "attendues", "p Kupiec", "p couverture cond.", "verdict (5 %)"]]
              .to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
        print("\n=== Expected Shortfall à 97,5 % (Du & Escanciano 2017) ===")
        print(es_bt[["méthode", "violations", "attendues", "ratio", "U_ES", "p non conditionnel", "p conditionnel",
                     "verdict (5 %)"]].to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    # 8. Couverture dynamique en delta
    sigma_imp = iv_ref if iv_ref is not None else sigma
    herr = hedge_error_study(S0, K, T, r, q, sigma_imp, n_paths=20_000, seed=SEED)
    herr.to_csv(PROCESSED_DIR / "hedging_error.csv", index=False, encoding="utf-8-sig")
    real_vols = sorted({round(sigma, 4), round(sigma_imp, 4), round(sigma_imp + 0.05, 4)}
                       | ({round(garch_3m, 4)} if garch_3m else set()))
    wv = wrong_vol_study(S0, K, T, r, q, sigma_imp, real_vols, n_rebal=252, n_paths=20_000, seed=SEED)
    wv.to_csv(PROCESSED_DIR / "hedging_wrong_vol.csv", index=False, encoding="utf-8-sig")
    tc = transaction_cost_study(S0, K, T, r, q, sigma_imp, cost=0.0005, n_paths=20_000, seed=SEED)
    tc.to_csv(PROCESSED_DIR / "hedging_costs.csv", index=False, encoding="utf-8-sig")
    seller = {lab: simulate_delta_hedge(S0, K, T, r, q, sigma_imp, s_real, r + EQUITY_RISK_PREMIUM, 252, 50_000,
                                        seed=SEED)["pnl"]
              for lab, s_real in (("σ réalisée = σ historique", sigma),
                                  ("σ réalisée = σ implicite", sigma_imp))}
    key["hedging"] = {"sigma_imp": sigma_imp, "slope": herr.attrs["slope"], "error": herr.to_dict(orient="records"),
                      "wrong_vol": wv.to_dict(orient="records"), "costs": tc.to_dict(orient="records"),
                      "seller": {lab: {"mean": float(x.mean()), "sd": float(x.std()),
                                       "q01": float(np.quantile(x, 0.01)), "p_loss": float(np.mean(x < 0))}
                                 for lab, x in seller.items()},
                      "premium": bs_price(S0, K, T, r, sigma_imp, q)}
    figs["hedge_error"] = plots.fig_hedge_error_loglog(herr)
    figs["hedge_wrong_vol"] = plots.fig_wrong_vol(wv)
    figs["hedge_pnl"] = plots.fig_hedge_pnl_hist(seller)
    print(f"\n=== Couverture en delta (vente à σ_imp = {sigma_imp:.2%}) ===")
    print(f"Pente log-log de l'erreur de couverture : {herr.attrs['slope']:.3f} (théorie −0,5)")
    print(wv.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    for lab, st in key["hedging"]["seller"].items():
        print(f"Vendeur couvert, {lab} : P&L moyen {st['mean']:+.3f}, écart-type {st['sd']:.3f}, "
              f"quantile 1 % {st['q01']:+.3f}, proba de perte {st['p_loss']:.1%}")

    # 9. GMMB : mortalité, rachats, SCR action, mutualisation
    g = GMMB
    gv = gmmb_value(100.0, 100.0, g["T"], r, sigma, g["fee"], g["age"], g["lapse"])
    gm = gmmb_mc(100.0, 100.0, g["T"], r, sigma, g["fee"], g["age"], g["lapse"], seed=SEED)
    scr = scr_table(100.0, (0.8, 0.9, 1.0, 1.1, 1.2), g["T"], r, sigma, g["fee"], g["age"], g["lapse"])
    scr.to_csv(PROCESSED_DIR / "gmmb_scr.csv", index=False, encoding="utf-8-sig")
    pool = pooling_study(100.0, 100.0, g["T"], r, mu, sigma, g["fee"], g["age"], g["lapse"], seed=SEED)
    pool.to_csv(PROCESSED_DIR / "pooling.csv", index=False, encoding="utf-8-sig")
    key["gmmb"] = {"contract": g, "value": gv, "mc_price": gm.price, "mc_se": gm.se,
                   "mc_contains": gm.contains(gv["garantie"]), "scr": scr.to_dict(orient="records"),
                   "pooling": pool.replace([np.inf], -1).to_dict(orient="records")}
    figs["scr"] = plots.fig_scr(scr[scr["G / F0"].isin([0.8, 1.0, 1.2])])
    figs["pooling"] = plots.fig_pooling(pool)
    print(f"\n=== GMMB (assuré de {g['age']} ans, T = {g['T']} ans, rachats {g['lapse']:.0%}, "
          f"frais {g['fee']:.0%}) ===")
    print({k: round(v, 4) for k, v in gv.items()}, f"| MC {gm.price:.4f} ± {1.96 * gm.se:.4f}")
    print(scr[["G / F0", "ajustement symétrique", "choc", "NAV", "NAV choquée", "SCR action"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    for name, fig in figs.items():
        fig.write_html(REPORTS_DIR / f"{name}.html", include_plotlyjs="cdn")
        if png:  # images statiques reprises dans le README (nécessite kaleido)
            (REPORTS_DIR / "png").mkdir(exist_ok=True)
            fig.write_image(REPORTS_DIR / "png" / f"{name}.png", width=1100, height=fig.layout.height or 450, scale=2)
    (PROCESSED_DIR / "key_results.json").write_text(json.dumps(key, indent=2, ensure_ascii=False, default=float),
                                                    encoding="utf-8")
    print(f"\n{len(figs)} figures écrites dans {REPORTS_DIR}")
    return key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pricing d'options : Black-Scholes vs Monte-Carlo")
    parser.add_argument("--refresh", action="store_true", help="télécharger un nouveau snapshot de marché")
    parser.add_argument("--synthetic", action="store_true", help="paramètres théoriques, sans données de marché")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--png", action="store_true", help="exporter aussi les figures en PNG (kaleido)")
    args = parser.parse_args()
    run(args.refresh, args.synthetic, args.ticker, args.png)
