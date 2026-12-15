"""Tableau de bord Streamlit : Black-Scholes vs Monte-Carlo.

Lancement :  py -m streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import benchmarks as bm
from src.actuarial import compare_approaches, gmmb_mc, gmmb_value, pooling_study, scr_table
from src.black_scholes import bs_price
from src.data_loader import calibrate, download_snapshot, list_snapshots, load_snapshot, market_vs_bs, year_fraction
from src.estimation import log_returns, normality_tests, price_ci_from_sigma, qq_points
from src.garch import es_backtest, fit_garch11, garch_term_vol, var_backtest, var_forecasts
from src.greeks_mc import gamma_variance_study, greeks_comparison
from src.hedging import hedge_error_study, simulate_delta_hedge, wrong_vol_study
from src.heston import HestonParams, calibrate_heston, heston_mc, heston_price, model_comparison, out_of_sample_test
from src.monte_carlo import mc_price, simulate_paths
from visualization import plots

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Pricing d'options : BS vs Monte-Carlo", page_icon="📈", layout="wide")


_chart_count = 0


def show(fig):
    """Affiche une figure Plotly avec une clé unique (une même figure peut figurer dans deux onglets)."""
    global _chart_count
    _chart_count += 1
    st.plotly_chart(fig, width="stretch", theme=None, key=f"chart_{_chart_count}")


# ----------------------------------------------------------------- données (mises en cache)

@st.cache_data(show_spinner="Chargement du snapshot…")
def get_market(folder: str):
    snap = load_snapshot(folder)
    calib = calibrate(snap, save=False)
    mkt = market_vs_bs(snap, calib["sigma_hist"], save=False)
    return snap, calib, mkt


@st.cache_data(show_spinner=False)
def cached_table(S0, T, r, sigma, q, kind, n, seed):
    return bm.variance_reduction_table(S0, T, r, sigma, q, kind, n, seed)


@st.cache_data(show_spinner=False)
def cached_mc(S0, K, T, r, sigma, q, kind, n, method, seed):
    return mc_price(S0, K, T, r, sigma, q, kind, n, method, seed=seed)


@st.cache_data(show_spinner="Simulation des trajectoires…")
def cached_paths(S0, T, r, sigma, q, n_steps, seed):
    return simulate_paths(S0, T, r, sigma, q, n_paths=5_000, n_steps=n_steps, seed=seed)


@st.cache_data(show_spinner="Études de convergence…")
def cached_convergence(p, kind, seed, method):
    conv = bm.convergence_study(**p, kind=kind, seed=seed, method=method)
    rmse = bm.rmse_study(**p, kind=kind, n_rep=60, seed=seed, method=method)
    cov = bm.coverage_study(**p, kind=kind, n_paths=10_000, n_rep=500, seed=seed, method=method)
    euler = bm.euler_bias_study(**p, kind=kind, n_paths=100_000, seed=seed)
    return conv, rmse, cov, euler


@st.cache_data(show_spinner="Grecques Monte-Carlo…")
def cached_greeks(p, kind, seed):
    return (greeks_comparison(**p, kind=kind, n_paths=300_000, seed=seed),
            gamma_variance_study(**p, kind=kind, n_paths=20_000, n_rep=30, seed=seed))


@st.cache_data(show_spinner="Simulation actuarielle…")
def cached_actuarial(T_list, ratios, r, mu, sigma, fee, level):
    return compare_approaches(100.0, T_list, ratios, r, mu, sigma, fee, level, n_paths=200_000)


@st.cache_data(show_spinner="Calibration du modèle de Heston sur le smile…")
def cached_heston(folder: str):
    snap_, calib_, mkt_ = get_market(folder)
    hc = calibrate_heston(mkt_, snap_.S0, snap_.r, snap_.q)
    comp = model_comparison(hc, calib_["sigma_hist"])
    return hc, comp, comp.attrs["flat_sigma"]


@st.cache_data(show_spinner="Validation hors échantillon de Heston (une calibration par échéance)…")
def cached_heston_oos(folder: str):
    snap_, calib_, mkt_ = get_market(folder)
    return out_of_sample_test(mkt_, snap_.S0, snap_.r, snap_.q)


@st.cache_data(show_spinner="Monte-Carlo QE (Andersen 2008)…")
def cached_heston_mc(S0, K, T, r, q, params: tuple, kind, seed):
    return heston_mc(S0, K, T, r, q, HestonParams(*params), kind, n_paths=100_000, n_steps=50, seed=seed)


@st.cache_data(show_spinner="Estimation GARCH et backtesting de la VaR…")
def cached_garch(folder: str):
    snap_, calib_, mkt_ = get_market(folder)
    prices = snap_.prices_long if snap_.prices_long is not None else snap_.prices
    rets = log_returns(prices)
    fit = fit_garch11(rets)
    days = [(pd.Timestamp(e) - pd.Timestamp(snap_.as_of)).days for e in snap_.meta["expiries"]]
    atm = []
    for e in snap_.meta["expiries"]:
        d = mkt_[mkt_["expiry"] == e].dropna(subset=["iv_brent"])
        atm.append(float(d.iloc[(d["strike"] - snap_.S0).abs().argmin()]["iv_brent"]))
    term = pd.DataFrame({"échéance": snap_.meta["expiries"], "jours": days, "IV ATM (marché)": atm,
                         "prévision GARCH": garch_term_vol(fit, [round(x * 252 / 365) for x in days])})
    fc = var_forecasts(rets)
    return rets, fit, term, fc, var_backtest(fc), es_backtest(fc.attrs["es"]), snap_.prices_long is not None


@st.cache_data(show_spinner="Simulation de la couverture…")
def cached_hedge(S0, K, T, r, q, s_imp, s_real, n_rebal, hedge_vol, cost, kind, seed):
    return simulate_delta_hedge(S0, K, T, r, q, s_imp, s_real, r, n_rebal, 20_000, kind, hedge_vol, cost, seed)


@st.cache_data(show_spinner="Études de couverture…")
def cached_hedge_studies(S0, K, T, r, q, s_imp, kind, seed):
    err = hedge_error_study(S0, K, T, r, q, s_imp, n_paths=10_000, kind=kind, seed=seed)
    wv = wrong_vol_study(S0, K, T, r, q, s_imp, [round(s_imp * f, 4) for f in (0.75, 1.0, 1.25)], n_rebal=104,
                         n_paths=10_000, kind=kind, seed=seed)
    return err, err.attrs["slope"], wv


@st.cache_data(show_spinner="Garantie GMMB et SCR…")
def cached_gmmb(r, mu, sigma, fee, T, age, lapse):
    return (gmmb_value(100.0, 100.0, T, r, sigma, fee, age, lapse),
            gmmb_mc(100.0, 100.0, T, r, sigma, fee, age, lapse),
            scr_table(100.0, (0.8, 1.0, 1.2), T, r, sigma, fee, age, lapse),
            pooling_study(100.0, 100.0, T, r, mu, sigma, fee, age, lapse, n_scen=30_000))


# ----------------------------------------------------------------- barre latérale

st.sidebar.title("Paramètres")
snapshots = list_snapshots()
snap = calib = mkt = None
source = st.sidebar.radio("Source des paramètres", ["Snapshot de marché", "Paramètres manuels"],
                          index=0 if snapshots else 1, disabled=not snapshots)
if snapshots:
    folder = st.sidebar.selectbox("Snapshot", [s.name for s in snapshots][::-1])
    folder_path = str(next(s for s in snapshots if s.name == folder))
    snap, calib, mkt = get_market(folder_path)
if st.sidebar.button("Rafraîchir le snapshot (Internet)"):
    with st.spinner("Téléchargement yfinance + FRED…"):
        download_snapshot("SPY")
    st.cache_data.clear()
    st.rerun()

if source == "Snapshot de marché" and snap is not None:
    expiry = st.sidebar.selectbox("Échéance de référence", snap.meta["expiries"],
                                  index=min(1, len(snap.meta["expiries"]) - 1))
    d0 = dict(S0=snap.S0, T=year_fraction(snap.as_of, expiry), r=snap.r, sigma=calib["sigma_hist"], q=snap.q)
    calls = mkt[(mkt["expiry"] == expiry) & (mkt["type"] == "call")]
    d0["K"] = float(calls.iloc[(calls["strike"] - snap.S0).abs().argmin()]["strike"]) if not calls.empty else snap.S0
else:
    expiry = None
    d0 = dict(S0=100.0, K=100.0, T=0.25, r=0.04, sigma=0.20, q=0.01)

kind = st.sidebar.radio("Type d'option", ["call", "put"], horizontal=True)
S0 = st.sidebar.number_input("Spot S0", value=round(d0["S0"], 2), min_value=0.01)
K = st.sidebar.number_input("Strike K", value=round(d0["K"], 2), min_value=0.01)
T_days = st.sidebar.slider("Maturité (jours)", 1, 1095, int(round(d0["T"] * 365)))
T = T_days / 365
r = st.sidebar.slider("Taux sans risque r", -0.01, 0.10, float(round(d0["r"], 4)), 0.0005, format="%.4f")
sigma = st.sidebar.slider("Volatilité σ", 0.01, 1.0, float(round(d0["sigma"], 4)), 0.0025, format="%.4f")
q = st.sidebar.slider("Rendement du dividende q", 0.0, 0.10, float(round(d0["q"], 4)), 0.0005, format="%.4f")
N = st.sidebar.select_slider("Trajectoires N", [1_000, 10_000, 50_000, 100_000, 200_000, 500_000, 1_000_000],
                             value=100_000, format_func=lambda n: f"{n:,}".replace(",", " "))
seed = int(st.sidebar.number_input("Graine aléatoire", value=2026, step=1))
p = dict(S0=S0, K=K, T=T, r=r, sigma=sigma, q=q)

# ----------------------------------------------------------------- en-tête et KPI

st.title("Pricing d'options européennes : Black-Scholes vs Monte-Carlo")
if snap is not None:
    st.caption(f"Snapshot {snap.meta['ticker']} du {snap.meta['as_of']} · S0 = {snap.S0:.2f} · "
               f"r = {snap.r:.2%} ({snap.meta['rate_source']}) · q = {snap.q:.2%} · "
               f"σ historique = {calib['sigma_hist']:.2%} (IC bootstrap par blocs {calib['sigma_ci_block'][0]:.1%} – "
               f"{calib['sigma_ci_block'][1]:.1%}) · données figées pour la reproductibilité")

bs = bs_price(S0, K, T, r, sigma, q, kind)
other = bs_price(S0, K, T, r, sigma, q, "put" if kind == "call" else "call")
mc = cached_mc(S0, K, T, r, sigma, q, kind, N, "plain", seed)
call_, put_ = (bs, other) if kind == "call" else (other, bs)
parity_err = abs(call_ - put_ - (S0 * np.exp(-q * T) - K * np.exp(-r * T)))

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(f"Prix Black-Scholes ({kind})", f"{bs:.4f}")
c2.metric("Prix Monte-Carlo", f"{mc.price:.4f}", f"{mc.price - bs:+.4f} vs BS", delta_color="off")
c3.metric("IC à 95 % (Monte-Carlo)", f"[{mc.ci_low:.3f} ; {mc.ci_high:.3f}]",
          "contient BS ✓" if mc.contains(bs) else "ne contient pas BS ✗", delta_color="off")
c4.metric(f"Prix BS ({'put' if kind == 'call' else 'call'})", f"{other:.4f}")
c5.metric("Parité call-put", f"{parity_err:.1e}", "✓ précision machine" if parity_err < 1e-10 else "✗",
          delta_color="off")

tabs = st.tabs(["Synthèse", "Cadre théorique", "Trajectoires", "Convergence et IC", "Réduction de variance",
                "Grecques", "Données et calibration", "Marché et smile", "Heston", "Couverture dynamique",
                "GARCH et VaR", "Application actuarielle", "Incertitudes et limites"])

# ----------------------------------------------------------------- 1. Synthèse
with tabs[0]:
    st.subheader("Tableau de synthèse : Black-Scholes vs Monte-Carlo, à budget égal")
    st.markdown(f"Pour chaque régime de moneyness et chaque méthode, **N = {N:,}** payoffs évalués."
                .replace(",", " ") + " Le *gain de variance* est le facteur par lequel il faudrait multiplier N "
                "en Monte-Carlo standard pour obtenir la même précision.")
    table = cached_table(S0, T, r, sigma, q, kind, N, seed)
    st.dataframe(table.style.format({"K": "{:.2f}", "prix BS": "{:.4f}", "prix MC": "{:.4f}", "SE": "{:.4f}",
                                     "IC bas": "{:.4f}", "IC haut": "{:.4f}", "|écart|": "{:.4f}",
                                     "gain de variance": "{:.1f}"}), width="stretch", hide_index=True)
    st.download_button("Télécharger le tableau (CSV)", table.to_csv(index=False).encode("utf-8"),
                       "synthese_bs_vs_mc.csv", "text/csv")
    show(plots.fig_variance_reduction(table))

# ----------------------------------------------------------------- 2. Cadre théorique
with tabs[1]:
    doc = ROOT / "docs" / "cadre_theorique.md"
    st.markdown(doc.read_text(encoding="utf-8") if doc.exists() else "_docs/cadre_theorique.md introuvable._")

# ----------------------------------------------------------------- 3. Trajectoires
with tabs[2]:
    n_steps = st.slider("Nombre de pas de temps M", 4, 252, 126)
    times, paths = cached_paths(S0, T, r, sigma, q, n_steps, seed)
    show(plots.fig_paths(times, paths, K, n_show=80))
    a, b = st.columns(2)
    with a:
        show(plots.fig_terminal_distribution(paths[:, -1], S0, T, r, sigma, q))
    with b:
        mart = bm.martingale_test(S0, T, r, sigma, q, n_paths=50_000, n_steps=12, seed=seed)
        show(plots.fig_martingale(mart, S0))
    st.info("Le test de martingale est le test de validation des générateurs de scénarios économiques en "
            "Solvabilité II : sous Q, le prix actualisé est une martingale, donc sa moyenne simulée doit "
            f"rester dans son IC autour de S0. Résultat : {'validé ✓' if mart['S0 dans IC'].all() else 'à vérifier'}.")

# ----------------------------------------------------------------- 4. Convergence
with tabs[3]:
    method = st.radio("Méthode", ["plain", "antithetic", "control"], horizontal=True, key="conv_method")
    conv, rmse, cov, euler = cached_convergence(p, kind, seed, method)
    show(plots.fig_convergence(conv))
    slope, intercept = bm.loglog_slope(rmse["N"], rmse["RMSE"])
    a, b = st.columns(2)
    with a:
        show(plots.fig_loglog(rmse, slope, intercept))
    with b:
        show(plots.fig_euler_bias(euler))
    show(plots.fig_coverage(cov))
    st.markdown(f"**Lecture.** Pente estimée **{slope:.3f}** (théorie −0,5, théorème central limite). "
                f"Couverture empirique **{cov['coverage']:.1%}** sur {cov['n_rep']} expériences, IC de Wilson "
                f"[{cov['wilson_ci'][0]:.1%} ; {cov['wilson_ci'][1]:.1%}] : la couverture nominale de 95 % est "
                f"{'compatible' if cov['wilson_ci'][0] <= 0.95 <= cov['wilson_ci'][1] else 'rejetée'}.")

# ----------------------------------------------------------------- 5. Réduction de variance
with tabs[4]:
    rows = []
    for m in ("plain", "antithetic", "control"):
        res = cached_mc(S0, K, T, r, sigma, q, kind, N, m, seed)
        rows.append({"méthode": m, "prix": res.price, "SE": res.se, "demi-largeur IC": res.half_width,
                     "contient BS": res.contains(bs), **{k: v for k, v in res.extra.items() if k != "n_evals"}})
    vr = pd.DataFrame(rows)
    vr["gain de variance"] = (vr.loc[0, "SE"] / vr["SE"]) ** 2
    st.dataframe(vr, width="stretch", hide_index=True)
    rho = vr.loc[vr["méthode"] == "control", "rho"].iloc[0]
    st.markdown(
        f"**Variable de contrôle** : corrélation estimée ρ̂ = {rho:.3f}, d'où une réduction théorique de la variance "
        f"d'un facteur 1/(1 − ρ̂²) = **{1 / (1 - rho**2):.1f}**, à comparer au gain mesuré "
        f"**{vr.loc[vr['méthode'] == 'control', 'gain de variance'].iloc[0]:.1f}**.\n\n"
        "**Antithétiques** : le gain est fort quand le payoff est presque linéaire en Z (option très dans la "
        "monnaie) et quasi nul pour une option très hors de la monnaie, où le payoff est nul pour la plupart "
        "des paires.")
    show(plots.fig_variance_reduction(cached_table(S0, T, r, sigma, q, kind, N, seed)))

# ----------------------------------------------------------------- 6. Grecques
with tabs[5]:
    gtab, gvar = cached_greeks(p, kind, seed)
    st.subheader("Grecques : formules fermées vs estimateurs Monte-Carlo (N = 300 000)")
    st.dataframe(gtab.style.format("{:.5f}", na_rep="—"), width="stretch")
    st.caption("DF = différences finies centrées (pas relatif de 1 %). CRN = mêmes tirages pour toutes les "
               "évaluations. Pathwise et ratio de vraisemblance : Broadie & Glasserman (1996).")
    show(plots.fig_greek_profiles(K, r, sigma, q, kind))
    show(plots.fig_gamma_variance(gvar))
    st.markdown("**Lecture.** Sans CRN, la variance de l'estimateur du Gamma croît en O(1/h⁴) quand le pas h "
                "diminue. Avec CRN, elle n'est plus qu'en O(1/h), car le payoff a un coude en K. L'estimateur par "
                "ratio de vraisemblance ne dépend pas de h et il est sans biais.")

# ----------------------------------------------------------------- 7. Données et calibration
with tabs[6]:
    if snap is None:
        st.warning("Aucun snapshot : lancez `py main.py --refresh`.")
    else:
        rets = log_returns(snap.prices)
        nt = normality_tests(rets)
        a, b, c, d, e = st.columns(5)
        a.metric("σ historique (252 j)", f"{calib['sigma_hist']:.2%}")
        ci_n, ci_r, ci_b = calib["sigma_ci_normal"], calib["sigma_ci_robust"], calib["sigma_ci_block"]
        b.metric("IC 95 % sous normalité", f"[{ci_n[0]:.1%} ; {ci_n[1]:.1%}]")
        c.metric("IC 95 % kurtosis (i.i.d.)", f"[{ci_r[0]:.1%} ; {ci_r[1]:.1%}]")
        d.metric("IC 95 % bootstrap par blocs", f"[{ci_b[0]:.1%} ; {ci_b[1]:.1%}]")
        e.metric("Kurtosis (normale = 3)", f"{calib['kurtosis']:.2f}")
        st.caption("Les deux premiers IC supposent des rendements indépendants. Le bootstrap par blocs de 20 jours "
                   "(Künsch 1989) conserve le regroupement des volatilités : c'est l'IC de référence du projet.")
        a, b = st.columns(2)
        with a:
            show(plots.fig_returns_hist(rets))
        with b:
            show(plots.fig_qq(qq_points(rets)))
        st.dataframe(pd.DataFrame([nt]).T.rename(columns={0: "valeur"}), width="stretch")
        pci = price_ci_from_sigma(S0, K, T, r, sigma, calib["sigma_ci_block"], q, kind)
        st.markdown(
            f"**Risque de paramètre.** Avec l'IC par blocs sur σ, le prix BS de l'option sélectionnée est compris "
            f"entre "
            f"**{pci['ci_exact'][0]:.3f}** et **{pci['ci_exact'][1]:.3f}** (méthode delta : ± "
            f"{pci['half_width_delta_method']:.3f}). C'est bien plus que l'erreur Monte-Carlo "
            f"(± {mc.half_width:.3f}).\n\n"
            f"**Dérive.** μ̂ = {calib['mu_hat']:.2%} avec une erreur standard de {calib['mu_se']:.2%} sur "
            f"{calib['mu_years']:.1f} ans : la dérive est presque impossible à estimer. Le pricing risque-neutre "
            "n'en a heureusement pas besoin.")

# ----------------------------------------------------------------- 8. Marché et smile
with tabs[7]:
    if snap is None:
        st.warning("Aucun snapshot : lancez `py main.py --refresh`.")
    else:
        exp_sel = st.selectbox("Échéance", snap.meta["expiries"], index=snap.meta["expiries"].index(expiry)
                               if expiry in snap.meta["expiries"] else 0, key="mkt_exp")
        mkt_bs = market_vs_bs(snap, sigma, save=False)  # recalculé avec le σ du curseur
        show(plots.fig_market_prices(mkt_bs, snap.S0, exp_sel))
        show(plots.fig_smile(mkt_bs, sigma))
        d = mkt_bs.dropna(subset=["iv_brent", "iv_yahoo"])
        st.markdown(f"**{len(mkt_bs)}** options hors de la monnaie retenues après filtrage de la liquidité. "
                    f"Écart moyen absolu entre notre volatilité implicite (Brent) et celle de Yahoo : "
                    f"**{(d['iv_brent'] - d['iv_yahoo']).abs().mean():.2%}** (taux et dividendes supposés différents).")
        st.dataframe(mkt_bs[mkt_bs["expiry"] == exp_sel], width="stretch", hide_index=True)
        st.caption("Les options sur SPY sont américaines : on ne retient que les options hors de la monnaie, "
                   "pour lesquelles la prime d'exercice anticipé est négligeable.")

# ----------------------------------------------------------------- 9. Heston
with tabs[8]:
    if snap is None:
        st.warning("Aucun snapshot : lancez `py main.py --refresh`.")
    else:
        hc, comp, flat_sigma = cached_heston(folder_path)
        hp = hc["params"]
        a, b, c, d, e = st.columns(5)
        a.metric("v0 (vol. instantanée)", f"{np.sqrt(hp.v0):.1%}")
        b.metric("κ (retour à la moyenne)", f"{hp.kappa:.2f}")
        c.metric("θ (vol. de long terme)", f"{np.sqrt(hp.theta):.1%}")
        d.metric("σ_v (vol. de la variance)", f"{hp.sigma:.2f}")
        e.metric("ρ (corrélation)", f"{hp.rho:.2f}")
        feller_txt = ("respectée" if hp.feller > 0 else "violée, comme souvent sur les indices actions : la variance "
                      "peut toucher 0, ce que le schéma QE gère")
        st.caption(f"Calibration par moindres carrés pondérés par le vega sur {len(hc['data'])} options hors de la "
                   f"monnaie (3 échéances). Condition de Feller 2κθ − σ_v² = {hp.feller:+.3f} : {feller_txt}.")
        show(plots.fig_heston_smile(hc["data"], flat_sigma))
        a, b = st.columns([3, 2])
        with a:
            show(plots.fig_model_errors(comp))
        with b:
            st.dataframe(comp.style.format({c_: "{:.2f}" for c_ in comp.columns if c_ != "modèle"}),
                         width="stretch", hide_index=True)
        oos = cached_heston_oos(folder_path)
        st.markdown("**Validation hors échantillon.** On calibre sans une échéance, puis on prédit son smile. "
                    "Les deux modèles sont calibrés sur les mêmes données d'apprentissage.")
        st.dataframe(oos["table"].style.format({c_: "{:.2f}" for c_ in oos["table"].columns
                                                if "RMSE" in c_}), width="stretch", hide_index=True)
        h_sel = heston_price(S0, K, T, r, q, hp, kind)
        qe = cached_heston_mc(S0, K, T, r, q, tuple(hp.as_dict().values()), kind, seed)
        a, b, c = st.columns(3)
        a.metric(f"Prix Heston ({kind}, option sélectionnée)", f"{h_sel:.4f}")
        b.metric("Monte-Carlo QE (N = 100 000)", f"{qe.price:.4f}",
                 "contient Heston ✓" if qe.contains(h_sel) else "ne contient pas Heston ✗", delta_color="off")
        c.metric("Prix BS (σ du curseur)", f"{bs:.4f}")
        st.markdown(
            "**Lecture.** Un seul σ ne peut pas reproduire le smile : même le meilleur σ constant se trompe de "
            f"{comp.iloc[1]['RMSE IV (points)']:.1f} points de volatilité en moyenne quadratique. Avec cinq "
            f"paramètres, Heston descend à **{comp.iloc[2]['RMSE IV (points)']:.2f} point** sur ses données de "
            "calibration. Plus de paramètres ajustent toujours mieux : c'est la validation hors échantillon qui "
            "prouve le gain, puisque Heston prédit une échéance qu'il n'a pas vue bien mieux qu'un σ constant. "
            "La corrélation négative "
            "ρ fabrique le skew (quand l'indice baisse, la volatilité monte) ; la volatilité de la variance σ_v "
            "fabrique la courbure. Le prix semi-fermé (inversion de Fourier) est validé par une simulation "
            "indépendante (schéma QE).")

# ----------------------------------------------------------------- 10. Couverture dynamique
with tabs[9]:
    iv_default = sigma
    if snap is not None and expiry is not None:
        row = mkt[(mkt["expiry"] == expiry) & np.isclose(mkt["strike"], K)].dropna(subset=["iv_brent"])
        iv_default = float(row["iv_brent"].iloc[0]) if not row.empty else sigma
    a, b, c, d, e = st.columns(5)
    s_imp = a.slider("σ implicite (vente)", 0.05, 0.60, float(round(iv_default, 3)), 0.005, format="%.3f")
    s_real = b.slider("σ réalisée", 0.05, 0.60, float(round(sigma, 3)), 0.005, format="%.3f")
    n_reb = c.select_slider("Rebalancements N", [4, 13, 26, 52, 104, 252], value=52)
    hv = d.radio("Delta calculé avec", ["implied", "real"], format_func=lambda x: {"implied": "σ implicite",
                                                                                   "real": "σ réalisée"}[x])
    cost_bp = e.slider("Coût (points de base)", 0, 50, 0, 5)
    out = cached_hedge(S0, K, T, r, q, s_imp, s_real, n_reb, hv, cost_bp / 1e4, kind, seed)
    other = cached_hedge(S0, K, T, r, q, s_imp, s_real, n_reb, "real" if hv == "implied" else "implied",
                         cost_bp / 1e4, kind, seed)
    theo = bs_price(S0, K, T, r, s_imp, q, kind) - bs_price(S0, K, T, r, s_real, q, kind)
    pnl = out["pnl"]
    a, b, c, d = st.columns(4)
    a.metric("P&L moyen", f"{pnl.mean():+.3f}", f"théorie sans coûts {theo:+.3f}", delta_color="off")
    b.metric("Écart-type du P&L", f"{pnl.std():.3f}")
    c.metric("Probabilité de perte", f"{np.mean(pnl < 0):.1%}")
    d.metric("Coût moyen de transaction", f"{out['costs'].mean():.3f}")
    lab = {"implied": "delta avec σ implicite", "real": "delta avec σ réalisée"}
    show(plots.fig_hedge_pnl_hist({lab[hv]: pnl, lab["real" if hv == "implied" else "implied"]: other["pnl"]},
                                  expected=theo if cost_bp == 0 else None))
    err, slope_h, wv = cached_hedge_studies(S0, K, T, r, q, s_imp, kind, seed)
    err.attrs["slope"] = slope_h
    a, b = st.columns(2)
    with a:
        show(plots.fig_hedge_error_loglog(err))
    with b:
        show(plots.fig_wrong_vol(wv))
    st.markdown(
        "**Lecture.** Le vendeur encaisse BS(σ_imp) et se couvre en delta, avec une dérive μ = r. "
        "(1) Même avec le bon σ, couvrir N fois laisse une erreur d'écart-type ≈ √(π/4N)·σ·vega "
        "(Boyle & Emanuel 1980 ; Kamal & Derman) : diviser l'erreur par 2 coûte 4 fois plus de transactions. "
        "(2) L'espérance du P&L vaut exactement C(σ_imp) − C(σ_réel) quelle que soit la couverture : vendre la "
        "volatilité plus cher qu'elle ne se réalise rapporte en moyenne, c'est la *prime de risque de variance*. "
        "(3) Le choix du delta ne change que la dispersion. (4) Les coûts (Leland 1985) rendent la couverture "
        "parfaite impossible.")

# ----------------------------------------------------------------- 11. GARCH et VaR
with tabs[10]:
    if snap is None:
        st.warning("Aucun snapshot : lancez `py main.py --refresh`.")
    else:
        rets_l, gfit, term, fc, bt, es_bt, has_long = cached_garch(folder_path)
        if not has_long:
            st.warning("Historique long absent : GARCH est estimé sur 2 ans. Lancez `py main.py --refresh`.")
        a, b, c, d, e = st.columns(5)
        a.metric("α (réaction aux chocs)", f"{gfit['alpha']:.3f}", f"± {gfit['se_robust']['alpha']:.3f}",
                 delta_color="off")
        b.metric("β (mémoire)", f"{gfit['beta']:.3f}", f"± {gfit['se_robust']['beta']:.3f}", delta_color="off")
        c.metric("Persistance α + β", f"{gfit['persistence']:.3f}", f"demi-vie {gfit['half_life_days']:.0f} jours",
                 delta_color="off")
        d.metric("Volatilité de long terme", f"{gfit['long_run_vol']:.1%}")
        e.metric("Prévision pour demain", f"{gfit['next_day_vol_annual']:.1%}")
        st.caption(f"QMLE gaussien sur {gfit['n']} rendements quotidiens ({rets_l.index[0].date()} → "
                   f"{rets_l.index[-1].date()}), erreurs standards robustes de Bollerslev-Wooldridge. Kurtosis : "
                   f"{gfit['returns_kurtosis']:.1f} pour les rendements, {gfit['std_resid_kurtosis']:.1f} pour les "
                   "résidus standardisés (3 pour une loi normale).")
        show(plots.fig_garch_vol(rets_l.index, rets_l.to_numpy(), gfit["cond_vol_annual"]))
        show(plots.fig_vol_term_structure(term, calib["sigma_hist"]))
        st.subheader("Backtesting hors échantillon de la VaR à un jour")
        st.dataframe(bt.style.format({"attendues": "{:.1f}", "taux": "{:.2%}", "p Kupiec": "{:.3f}",
                                      "p indépendance": "{:.3f}", "p couverture cond.": "{:.3f}"}),
                     width="stretch", hide_index=True)
        cols_var = [c_ for c_ in fc.columns if " | " in c_]
        sel = st.selectbox("Série affichée", cols_var, index=cols_var.index("GARCH + FHS | 99%"))
        show(plots.fig_var_backtest(fc, sel))
        st.markdown(
            "**Lecture.** Kupiec (1995) teste la *fréquence* des violations, Christoffersen (1998) leur "
            "*indépendance* : une VaR à volatilité lente (normale sur 250 jours, simulation historique) a le bon "
            "nombre de violations à 95 % mais elles arrivent en grappes, d'où le rejet. GARCH et EWMA corrigent le "
            "regroupement des volatilités mais, à 99 %, la queue gaussienne est trop fine : toutes les méthodes "
            "gaussiennes sont rejetées. En remplaçant le quantile gaussien par celui des résidus standardisés "
            "(*filtered historical simulation*, Barone-Adesi et al. 1999), on passe les deux tests aux deux niveaux.")
        st.subheader("Expected Shortfall à 97,5 %")
        st.dataframe(es_bt.style.format({"attendues": "{:.1f}", "perte moyenne réalisée": "{:.2%}",
                                         "ES moyenne prévue": "{:.2%}", "ratio": "{:.3f}", "U_ES": "{:.2f}",
                                         "p non conditionnel": "{:.3f}", "p conditionnel": "{:.3f}"}),
                     width="stretch", hide_index=True)
        show(plots.fig_es_backtest(es_bt))
        st.markdown(
            "**Lecture.** La VaR dit *à partir de quand* on perd, l'Expected Shortfall *combien* on perd en "
            "moyenne au-delà : c'est la mesure retenue par Bâle (FRTB) pour le risque de marché. Le ratio compare "
            "la perte réalisée à l'ES prévue les jours de violation (1 = sévérité juste). Les tests de Du & "
            "Escanciano (2017) jugent la fréquence et la taille des pertes de queue (non conditionnel) et leur "
            "regroupement (conditionnel), avec des p-valeurs simulées sous H0.")

# ----------------------------------------------------------------- 12. Actuariat
with tabs[11]:
    st.markdown("Un contrat en unités de compte garantit à l'échéance **max(F_T, G)** pour une prime de 100. "
                "Le coût pour l'assureur, (G − F_T)⁺, est un **put** (Brennan & Schwartz 1976). On compare la "
                "valeur *market-consistent* sous Q à l'approche actuarielle par quantile sous P "
                "(Boyle & Hardy 1997).")
    a, b, c, d = st.columns(4)
    mu = a.slider("Dérive μ sous P", 0.0, 0.15, float(round(r + 0.04, 3)), 0.005, format="%.3f")
    fee = b.slider("Frais de gestion annuels", 0.0, 0.03, 0.01, 0.0025, format="%.4f")
    T_act = c.selectbox("Maturité du contrat (ans)", [5, 10, 15, 20], index=1)
    level = d.selectbox("Niveau de la mesure de risque", [0.95, 0.99, 0.995], index=2)
    act = cached_actuarial((T_act,), (0.8, 0.9, 1.0, 1.1, 1.2), r, mu, sigma, fee, level)
    show(plots.fig_actuarial(act, T_act, f"CTE {level:.1%} (P)"))
    st.dataframe(act, width="stretch", hide_index=True)
    st.markdown("**Lecture.** Quand μ > r, l'espérance sous P est inférieure à la valeur sous Q : provisionner "
                "l'espérance sous P revient à empocher par avance la prime de risque. La CTE, elle, est bien "
                "supérieure : la réserve prudente immobilise du capital que la couverture (le coût sous Q) "
                "permettrait d'éviter. C'est l'arbitrage *réserver ou couvrir* étudié par Boyle & Hardy.")

    st.subheader("Garantie GMMB : mortalité, rachats et SCR action (Solvabilité II)")
    a, b, c = st.columns(3)
    age = a.slider("Âge de l'assuré", 30, 80, 50)
    lapse = b.slider("Taux de rachat annuel", 0.0, 0.15, 0.05, 0.01, format="%.2f")
    T_g = c.selectbox("Maturité de la garantie (ans)", [5, 10, 15, 20], index=1, key="gmmb_T")
    gv, gm, scr, pool = cached_gmmb(r, mu, sigma, fee, T_g, age, lapse)
    a, b, c, d = st.columns(4)
    a.metric("Probabilité d'être en vigueur à T", f"{gv['proba en vigueur à T']:.1%}")
    b.metric("Valeur de la garantie (Q)", f"{gv['garantie']:.3f}", f"put nu {gv['put (sans démographie)']:.3f}",
             delta_color="off")
    c.metric("Frais futurs actualisés", f"{gv['frais futurs']:.3f}", f"NAV {gv['NAV']:+.3f}", delta_color="off")
    scr_atm = scr[(scr["G / F0"] == 1.0) & (scr["ajustement symétrique"] == 0.0)]["SCR action"].iloc[0]
    d.metric("SCR action (G = 100 %, SA = 0)", f"{scr_atm:.3f}")
    st.caption(f"Contrôle Monte-Carlo de la garantie : {gm.price:.3f} ± {gm.half_width:.3f} "
               f"({'contient la formule fermée ✓' if gm.contains(gv['garantie']) else 'écart ✗'}). Mortalité : "
               "loi de Makeham de Dickson, Hardy & Waters (2013), A = 0,00022, B = 2,7·10⁻⁶, c = 1,124.")
    a, b = st.columns(2)
    with a:
        show(plots.fig_scr(scr))
    with b:
        show(plots.fig_pooling(pool))
    st.markdown("**Lecture.** La démographie réduit la garantie (seuls les assurés vivants et restés en portefeuille "
                "en bénéficient), mais le choc action de la formule standard (−39 % ± ajustement symétrique, "
                "Règlement délégué 2015/35, art. 169 et 172) la fait exploser tout en réduisant les frais futurs : "
                "le SCR combine les deux effets. Sur un portefeuille, les **fluctuations aléatoires** des décès et des "
                "rachats se mutualisent, mais le coefficient de variation bute sur un plancher : le risque financier, "
                "commun à tous les contrats, ne se diversifie pas. Il faut le couvrir ou l'immobiliser en capital. "
                "Le modèle suppose la loi de mortalité connue : le risque de tendance (longévité), une erreur de table "
                "ou un rachat massif (choc de 40 % en formule standard) ne se mutualisent pas non plus.")

# ----------------------------------------------------------------- 13. Incertitudes et limites
with tabs[12]:
    market_price, model_prices = None, {}
    if snap is not None and expiry is not None:
        row = mkt[(mkt["expiry"] == expiry) & (mkt["type"] == kind) & np.isclose(mkt["strike"], K)]
        market_price = float(row["mid"].iloc[0]) if not row.empty else None
        oos_ = cached_heston_oos(folder_path)
        if market_price is not None and expiry in oos_["params"]:
            model_prices = {
                "Modèle hors échantillon : BS, σ constant": bs_price(S0, K, T, r, oos_["flat_sigma"][expiry], q, kind),
                "Modèle hors échantillon : Heston": heston_price(S0, K, T, r, q, oos_["params"][expiry], kind),
            }
    sigma_ci = calib["sigma_ci_block"] if calib else (0.9 * sigma, 1.1 * sigma)
    unc = bm.uncertainty_decomposition(S0, K, T, r, sigma, sigma_ci, q, kind, N, seed, market_price, model_prices)
    show(plots.fig_uncertainty(unc))
    if market_price is None:
        st.caption("Risque de modèle non affiché : aucune option cotée hors de la monnaie ne correspond au strike "
                   "et au type choisis.")
    st.markdown("""
**Deux natures de grandeurs.** En bleu, des demi-largeurs d'IC à 95 % (erreur Monte-Carlo, risque de
paramètre). En orange, des écarts au prix de marché. L'écart de BS(σ historique) mélange deux choses : la
**prime de risque de volatilité** (σ historique se mesure sous P, le prix se forme sous Q ; BS avec la volatilité
implicite de l'option redonnerait le prix exact) et l'erreur de modèle. L'erreur de modèle proprement dite se mesure
**hors échantillon** : chaque modèle est calibré sans l'échéance de l'option, puis la prédit.

**Hiérarchie.** L'erreur Monte-Carlo se réduit à volonté en augmentant N. Ce n'est pas le cas du risque de
paramètre, ni du risque de modèle : une simulation précise d'un modèle faux reste fausse.

**Limites du modèle de Black-Scholes mises en évidence par les données, et ce que le projet en fait :**
- *Volatilité constante* : le smile réfute cette hypothèse (Rubinstein 1994). **Traité** : Heston calibré
  (onglet Heston), calibré sans l'échéance du call de référence, le valorise à 2,4 % du prix BS près, contre
  15,8 % pour un σ constant calibré sur les mêmes données.
- *Rendements gaussiens et volatilité constante dans le temps* : kurtosis de 7,2 sur un an, regroupement des
  volatilités. **Traité** : GARCH(1,1) et VaR filtrée, validée par les tests de Kupiec et Christoffersen.
- *Couverture continue et sans frais* : **traité** dans l'onglet Couverture dynamique (erreur en 1/√N, coûts).
- *Contrat sans démographie* : **traité** (mortalité de Makeham, rachats, SCR action).

**Limites qui subsistent :** options américaines (SPY verse des dividendes ; Longstaff-Schwartz 2001 serait
l'extension naturelle), taux et dividendes constants (un seul taux à 3 mois), Heston calibré à une date et non
dans le temps (stabilité des paramètres), rachats dynamiques, sauts (Bates 1996), volatilité locale (Dupire 1994).
""")
