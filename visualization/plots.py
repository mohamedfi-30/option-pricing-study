"""Figures Plotly partagées par le tableau de bord, main.py et le notebook.

Charte : palette catégorielle validée (bleu, orange, aqua dans cet ordre fixe, au plus
3 séries par graphique), encre neutre pour les références théoriques (prix BS, S0, 95 %),
traits fins de 2 px, grille discrète, info-bulles au survol, un seul axe des ordonnées.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import lognorm, norm

from src.black_scholes import bs_greeks

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = [BLUE, ORANGE, AQUA]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _layout(fig: go.Figure, title: str, x: str, y: str, height: int = 420, hover="closest") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK)), height=height, template="plotly_white",
        font=dict(family=FONT, color=INK_2, size=12), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        margin=dict(l=60, r=20, t=60, b=50), hovermode=hover,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(color=INK_2)),
    )
    fig.update_xaxes(title_text=x, gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(title_text=y, gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def _log_axes(fig, x=True, y=True):
    """Axes logarithmiques gradués uniquement aux puissances de 10 (pas de graduations parasites)."""
    if x:
        fig.update_xaxes(type="log", dtick=1, exponentformat="power")
    if y:
        fig.update_yaxes(type="log", dtick=1, exponentformat="power")
    return fig


def _ref_line(fig, y, label, **kw):
    fig.add_hline(y=y, line=dict(color=INK, width=1.5, dash="dash"), annotation_text=label,
                  annotation_position="top right", annotation_font_color=INK, **kw)


# ----------------------------------------------------------------- trajectoires et loi de S_T

def fig_paths(times, paths, K, n_show=60) -> go.Figure:
    fig = go.Figure()
    for i in range(min(n_show, paths.shape[0])):
        fig.add_trace(go.Scatter(x=times, y=paths[i], mode="lines", line=dict(color=BLUE, width=1),
                                 opacity=0.25, showlegend=i == 0, name="trajectoires simulées", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=times, y=paths.mean(axis=0), mode="lines", line=dict(color=ORANGE, width=2.5),
                             name=f"moyenne empirique ({paths.shape[0]:,} traj.)".replace(",", " ")))
    _ref_line(fig, K, f"strike K = {K:.2f}")
    return _layout(fig, "Faisceau de trajectoires sous Q (discrétisation exacte)", "temps t (années)", "S_t",
                   hover="x unified")


def fig_terminal_distribution(ST, S0, T, r, sigma, q=0.0) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=ST, nbinsx=80, histnorm="probability density", name="S_T simulés",
                               marker=dict(color=BLUE, line=dict(color="#ffffff", width=1)), opacity=0.85))
    grid = np.linspace(np.quantile(ST, 0.001), np.quantile(ST, 0.999), 300)
    scale = S0 * np.exp((r - q - 0.5 * sigma**2) * T)
    fig.add_trace(go.Scatter(x=grid, y=lognorm.pdf(grid, s=sigma * np.sqrt(T), scale=scale), mode="lines",
                             line=dict(color=ORANGE, width=2), name="densité log-normale théorique"))
    return _layout(fig, "Loi de S_T : simulation vs théorie", "S_T", "densité")


def fig_martingale(df: pd.DataFrame, S0: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["t"], y=df["IC haut"], mode="lines", line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=df["t"], y=df["IC bas"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(37,125,224,0.18)", name="IC à 95 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=df["t"], y=df["moyenne actualisée"], mode="lines+markers",
                             line=dict(color=BLUE, width=2), marker=dict(size=8), name="moyenne de e^{-(r-q)t} S_t"))
    _ref_line(fig, S0, f"S0 = {S0:.2f}")
    return _layout(fig, "Test de martingale : E^Q[e^{-(r-q)t} S_t] = S0", "temps t (années)",
                   "moyenne actualisée", hover="x unified")


# ----------------------------------------------------------------- convergence et IC

def fig_convergence(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["N"], y=df["IC haut"], mode="lines", line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=df["N"], y=df["IC bas"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(37,125,224,0.18)", name="tunnel de confiance à 95 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=df["N"], y=df["prix MC"], mode="lines+markers", line=dict(color=BLUE, width=2),
                             marker=dict(size=8), name="estimateur Monte-Carlo"))
    _ref_line(fig, float(df["prix BS"].iloc[0]), f"prix Black-Scholes = {df['prix BS'].iloc[0]:.4f}")
    fig = _layout(fig, "Convergence de l'estimateur vers le prix Black-Scholes", "nombre de trajectoires N",
                  "prix", hover="x unified")
    return _log_axes(fig, y=False)


def fig_loglog(df: pd.DataFrame, slope: float, intercept: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["N"], y=df["RMSE"], mode="markers", marker=dict(color=BLUE, size=9),
                             name="RMSE mesurée (réplications)"))
    n = np.asarray(df["N"], float)
    fig.add_trace(go.Scatter(x=n, y=np.exp(intercept) * n**slope, mode="lines", line=dict(color=ORANGE, width=2),
                             name=f"régression : pente = {slope:.3f}"))
    fig.add_trace(go.Scatter(x=n, y=df["RMSE"].iloc[0] * (n / n[0]) ** -0.5, mode="lines",
                             line=dict(color=INK, width=1.5, dash="dash"), name="théorie : pente −1/2"))
    fig = _layout(fig, "Vitesse de convergence en N^(−1/2) (échelle log-log)", "N", "erreur quadratique moyenne")
    return _log_axes(fig)


def fig_coverage(cov: dict, n_show: int = 100) -> go.Figure:
    iv = cov["intervals"].head(n_show)
    fig = go.Figure()
    for hit, color, label in ((True, BLUE, "IC contenant le prix BS"), (False, CRITICAL, "IC manquant le prix BS")):
        d = iv[iv["contient BS"] == hit]
        fig.add_trace(go.Scatter(
            x=d["expérience"], y=d["prix MC"], mode="markers", marker=dict(color=color, size=7), name=label,
            error_y=dict(type="data", symmetric=False, array=d["IC haut"] - d["prix MC"],
                         arrayminus=d["prix MC"] - d["IC bas"], color=color, thickness=1.2, width=0)))
    _ref_line(fig, cov["bs"], "prix BS")
    lo, hi = cov["wilson_ci"]
    title = (f"Couverture empirique : {cov['coverage']:.1%} sur {cov['n_rep']} expériences "
             f"(IC de Wilson [{lo:.1%} ; {hi:.1%}], nominal 95 %)")
    return _layout(fig, title, f"expérience (les {n_show} premières)", "prix et IC à 95 %")


def fig_euler_bias(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["dt"], y=df["biais Euler"].abs(), mode="lines+markers",
                             line=dict(color=BLUE, width=2), marker=dict(size=8), name="|biais| du schéma d'Euler",
                             error_y=dict(type="data", array=1.96 * df["SE biais"], color=BLUE, thickness=1)))
    dt = np.asarray(df["dt"], float)
    fig.add_trace(go.Scatter(x=dt, y=abs(df["biais Euler"].iloc[-1]) * dt / dt[-1], mode="lines",
                             line=dict(color=INK, width=1.5, dash="dash"), name="théorie : ordre 1 en dt"))
    fig = _layout(fig, "Biais de discrétisation d'Euler (la discrétisation exacte n'en a pas)", "pas de temps dt",
                  "|biais| sur le prix")
    return _log_axes(fig)


# ----------------------------------------------------------------- réduction de variance

def fig_variance_reduction(table: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    labels = {"plain": "MC standard", "antithetic": "antithétique", "control": "variable de contrôle"}
    for i, (m, label) in enumerate(labels.items()):
        d = table[table["méthode"] == m]
        fig.add_trace(go.Bar(x=d["régime"], y=d["SE"], name=label, marker=dict(color=SERIES[i]),
                             text=[f"×{g:.1f}" if m != "plain" else "" for g in d["gain de variance"]],
                             textposition="outside", textfont=dict(color=INK_2)))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    return _layout(fig, "Erreur standard à budget égal (×k = gain de variance)", "régime de moneyness",
                   "erreur standard")


# ----------------------------------------------------------------- Grecques

def fig_greek_profiles(K, r, sigma, q=0.0, kind="call", maturities=((1.0, "T = 1 an"), (0.25, "T = 3 mois"),
                                                                    (1 / 52, "T = 1 semaine"))) -> go.Figure:
    S = np.linspace(0.6 * K, 1.4 * K, 400)
    names = [("delta", "Delta Δ"), ("gamma", "Gamma Γ"), ("vega", "Vega 𝒱"), ("theta", "Theta Θ (par an)")]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[n for _, n in names], horizontal_spacing=0.1,
                        vertical_spacing=0.14)
    for j, (T, label) in enumerate(maturities):
        g = bs_greeks(S, K, T, r, sigma, q, kind)
        for i, (key, _) in enumerate(names):
            fig.add_trace(go.Scatter(x=S, y=g[key], mode="lines", line=dict(color=SERIES[j], width=2), name=label,
                                     legendgroup=label, showlegend=i == 0), row=i // 2 + 1, col=i % 2 + 1)
    for i in range(4):
        fig.add_vline(x=K, line=dict(color=AXIS, width=1, dash="dot"), row=i // 2 + 1, col=i % 2 + 1)
    fig = _layout(fig, f"Profils des Grecques ({kind}) en fonction du spot : explosion du Gamma près de l'échéance",
                  "", "", height=680, hover="x unified")
    fig.update_layout(margin=dict(t=90, b=110), legend=dict(y=-0.1, yanchor="top"))
    fig.update_xaxes(title_text="spot S0", row=2)
    return fig


def fig_gamma_variance(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for i, m in enumerate(["DF sans CRN", "DF + CRN", "Ratio de vraisemblance"]):
        d = df[df["méthode"] == m]
        fig.add_trace(go.Scatter(x=d["h"], y=d["écart-type"], mode="lines+markers", name=m,
                                 line=dict(color=SERIES[i], width=2), marker=dict(size=8)))
    fig = _layout(fig, "Écart-type de l'estimateur du Gamma selon le pas h", "pas de différence finie h",
                  "écart-type (réplications)")
    return _log_axes(fig)


# ----------------------------------------------------------------- données et calibration

def fig_returns_hist(returns: pd.Series) -> go.Figure:
    u = returns.to_numpy()
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=u, nbinsx=80, histnorm="probability density", name="log-rendements observés",
                               marker=dict(color=BLUE, line=dict(color="#ffffff", width=1)), opacity=0.85))
    grid = np.linspace(u.min(), u.max(), 400)
    fig.add_trace(go.Scatter(x=grid, y=norm.pdf(grid, u.mean(), u.std(ddof=1)), mode="lines",
                             line=dict(color=ORANGE, width=2), name="loi normale de même moyenne et écart-type"))
    return _layout(fig, "Log-rendements journaliers : queues plus épaisses que la loi normale",
                   "log-rendement journalier", "densité")


def fig_qq(qq: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=qq["théorique"], y=qq["empirique"], mode="markers", marker=dict(color=BLUE, size=8,
                             line=dict(color="#ffffff", width=1)), name="quantiles"))
    lim = float(np.nanmax(np.abs(qq.to_numpy())))
    fig.add_trace(go.Scatter(x=[-lim, lim], y=[-lim, lim], mode="lines", line=dict(color=INK, width=1.5, dash="dash"),
                             name="droite y = x (normalité)"))
    return _layout(fig, "QQ-plot normal des rendements standardisés", "quantiles théoriques N(0,1)",
                   "quantiles empiriques")


# ----------------------------------------------------------------- marché et smile

def _expiry_colors(expiries):
    return {e: SERIES[i % 3] for i, e in enumerate(sorted(expiries))}


def fig_market_prices(mkt: pd.DataFrame, S0: float, expiry: str, m_range=(0.75, 1.25)) -> go.Figure:
    d = mkt[(mkt["expiry"] == expiry) & mkt["moneyness"].between(*m_range)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["strike"], y=d["mid"], mode="markers", name="prix de marché (mid)",
                             marker=dict(color=BLUE, size=8),
                             error_y=dict(type="data", symmetric=False, array=d["ask"] - d["mid"],
                                          arrayminus=d["mid"] - d["bid"], color=BLUE, thickness=1, width=0)))
    fig.add_trace(go.Scatter(x=d["strike"], y=d["bs_price"], mode="lines", line=dict(color=ORANGE, width=2),
                             name="Black-Scholes avec σ historique"))
    fig.add_vline(x=S0, line=dict(color=AXIS, width=1, dash="dot"), annotation_text="S0",
                  annotation_font_color=INK_2)
    return _layout(fig, f"Prix observés vs Black-Scholes, échéance {expiry} (puts K < S0, calls K ≥ S0)",
                   "strike K", "prix de l'option")


def fig_smile(mkt: pd.DataFrame, sigma_hist: float, m_range=(0.75, 1.2)) -> go.Figure:
    d = mkt[(mkt["moneyness"] >= m_range[0]) & (mkt["moneyness"] <= m_range[1])].dropna(subset=["iv_brent"])
    colors = _expiry_colors(d["expiry"].unique())
    fig = go.Figure()
    for e, g in d.groupby("expiry"):
        fig.add_trace(go.Scatter(x=g["moneyness"], y=g["iv_brent"], mode="lines+markers", name=f"échéance {e}",
                                 line=dict(color=colors[e], width=2), marker=dict(size=8)))
    _ref_line(fig, sigma_hist, f"σ historique = {sigma_hist:.1%} (hypothèse BS : constante)")
    fig.update_annotations(x=0, xanchor="left", yanchor="top", yshift=-4)
    fig.update_yaxes(tickformat=".0%")
    return _layout(fig, "Smile de volatilité implicite (inversion de Brent)", "moneyness K / S0",
                   "volatilité implicite", hover="closest")


# ----------------------------------------------------------------- actuariat et incertitudes

def fig_actuarial(df: pd.DataFrame, T0: float, level_label: str = "CTE 99.5% (P)") -> go.Figure:
    fig = go.Figure()
    cols = [("valeur sous Q (BS)", "valeur market-consistent (Q)"), ("espérance sous P", "espérance sous P"),
            (level_label, level_label.replace("(P)", "sous P"))]
    g = df[df["T (ans)"] == T0]
    for i, (col, label) in enumerate(cols):
        fig.add_trace(go.Scatter(x=g["G / P"], y=g[col], mode="lines+markers", name=label,
                                 line=dict(color=SERIES[i], width=2), marker=dict(size=8)))
    fig.update_xaxes(tickformat=".0%")
    return _layout(fig, f"Coût de la garantie plancher (T = {T0:g} ans) : Q vs P", "niveau de garantie G / prime",
                   "montant (pour une prime de 100)")


def fig_uncertainty(df: pd.DataFrame) -> go.Figure:
    """Barres horizontales ; la couleur distingue les demi-largeurs d'IC des écarts au prix de marché."""
    d = df.sort_values("ampleur")
    if "nature" not in d:
        d = d.assign(nature="demi-largeur d'IC à 95 %")
    fig = go.Figure()
    for nature, color in (("demi-largeur d'IC à 95 %", BLUE), ("écart au prix de marché", ORANGE)):
        g = d[d["nature"] == nature]
        if g.empty:
            continue
        labels = [f"{a:.3f} ({p:.1f} %)" for a, p in zip(g["ampleur"], g["en % du prix BS"], strict=True)]
        fig.add_trace(go.Bar(x=g["ampleur"], y=g["source"], orientation="h", marker=dict(color=color), text=labels,
                             textposition="outside", textfont=dict(color=INK_2), name=nature))
    fig.update_yaxes(categoryorder="array", categoryarray=list(d["source"]))
    fig.update_xaxes(range=[0, 1.3 * float(d["ampleur"].max())])
    fig = _layout(fig, "Sources d'incertitude sur le prix (en % du prix BS)", "ampleur", "", height=380)
    fig.update_layout(barmode="relative", legend=dict(orientation="h", yanchor="top", y=-0.16, x=0),
                      margin=dict(b=90))
    return fig


# ----------------------------------------------------------------- Heston

def fig_heston_smile(data: pd.DataFrame, flat_sigma: float, m_range=(0.8, 1.2)) -> go.Figure:
    """Smile observé (points) et smile Heston calibré (traits), une couleur par échéance."""
    d = data[data["moneyness"].between(*m_range)].sort_values("moneyness")
    colors = _expiry_colors(d["expiry"].unique())
    fig = go.Figure()
    for e, g in d.groupby("expiry"):
        fig.add_trace(go.Scatter(x=g["moneyness"], y=g["iv_brent"], mode="markers", name=f"marché {e}",
                                 legendgroup=e, marker=dict(color=colors[e], size=7, opacity=0.7)))
        fig.add_trace(go.Scatter(x=g["moneyness"], y=g["iv_heston"], mode="lines", name=f"Heston {e}",
                                 legendgroup=e, line=dict(color=colors[e], width=2)))
    _ref_line(fig, flat_sigma, f"meilleur σ constant (BS) = {flat_sigma:.1%}")
    fig.update_annotations(x=1, xanchor="right", yanchor="top", yshift=-4)
    fig.update_yaxes(tickformat=".0%")
    _layout(fig, "Smile observé (points) et smile du modèle de Heston calibré (traits)", "moneyness K / S0",
            "volatilité implicite", height=500)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0),
                      margin=dict(b=120))
    return fig


def fig_model_errors(comp: pd.DataFrame) -> go.Figure:
    d = comp.iloc[::-1]
    fig = go.Figure(go.Bar(x=d["RMSE IV (points)"], y=d["modèle"], orientation="h", marker=dict(color=BLUE),
                           text=[f"{v:.2f} pt" for v in d["RMSE IV (points)"]], textposition="outside",
                           textfont=dict(color=INK_2), name=""))
    fig.update_xaxes(range=[0, 1.2 * d["RMSE IV (points)"].max()])
    return _layout(fig, f"Erreur de smile sur {comp.attrs.get('n_options', '')} options : RMSE en volatilité "
                        "implicite", "points de volatilité", "", height=300)


# ----------------------------------------------------------------- couverture dynamique

def fig_hedge_pnl_hist(pnls: dict, expected: float | None = None, nbins: int = 80) -> go.Figure:
    """Distribution du P&L actualisé de couverture (au plus 3 séries)."""
    fig = go.Figure()
    series = list(pnls.items())[:3]
    lo = min(float(np.quantile(x, 0.001)) for _, x in series)
    hi = max(float(np.quantile(x, 0.999)) for _, x in series)
    bins = dict(start=lo, end=hi, size=(hi - lo) / nbins)  # mêmes classes pour toutes les séries
    for i, (label, x) in enumerate(series):
        fig.add_trace(go.Histogram(x=x, xbins=bins, histnorm="probability density", name=label, opacity=0.55,
                                   marker=dict(color=SERIES[i], line=dict(color="#ffffff", width=0.5))))
    if expected is not None:
        fig.add_vline(x=expected, line=dict(color=INK, width=1.5, dash="dash"),
                      annotation_text=f"espérance théorique {expected:+.3f}", annotation_font_color=INK)
    fig.update_layout(barmode="overlay")
    return _layout(fig, "P&L actualisé du vendeur couvert en delta", "P&L en t = 0", "densité")


def fig_hedge_error_loglog(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["N"], y=df["écart-type P&L"], mode="markers+lines", name="écart-type simulé",
                             line=dict(color=BLUE, width=2), marker=dict(size=9)))
    fig.add_trace(go.Scatter(x=df["N"], y=df["approx. Kamal-Derman"], mode="lines", name="√(π/4N) · σ · vega",
                             line=dict(color=ORANGE, width=2, dash="dash")))
    _log_axes(fig, x=True, y=False)
    fig.update_yaxes(type="log")  # l'écart-type couvre moins d'une décade : graduations intermédiaires utiles
    slope = df.attrs.get("slope", float("nan"))
    return _layout(fig, f"Erreur de couverture discrète : pente log-log {slope:.3f} (théorie −0,5)",
                   "nombre de rebalancements N", "écart-type du P&L")


def fig_wrong_vol(df: pd.DataFrame) -> go.Figure:
    """P&L moyen ± 1 écart-type selon la volatilité réalisée, pour les deux deltas de couverture."""
    fig = go.Figure()
    theo = df.drop_duplicates("σ réalisée")
    fig.add_trace(go.Scatter(x=theo["σ réalisée"], y=theo["C(σ_imp) − C(σ_réel)"], mode="lines",
                             name="théorie : C(σ_imp) − C(σ_réel)", line=dict(color=INK, width=1.5, dash="dash")))
    for i, (hv, g) in enumerate(df.groupby("delta calculé avec", sort=False)):
        shift = (i - 0.5) * 0.002
        fig.add_trace(go.Scatter(x=g["σ réalisée"] + shift, y=g["P&L moyen"], mode="markers",
                                 name=f"delta avec {hv} (± 1 écart-type)", marker=dict(color=SERIES[i], size=9),
                                 error_y=dict(type="data", array=g["écart-type P&L"], color=SERIES[i], thickness=1.5,
                                              width=4)))
    fig.update_xaxes(tickformat=".0%")
    return _layout(fig, "Vendre la volatilité : l'espérance ne dépend pas de la couverture, la dispersion si",
                   "volatilité réalisée", "P&L actualisé")


# ----------------------------------------------------------------- GARCH et VaR

def fig_garch_vol(dates, returns, cond_vol) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=np.abs(returns) * np.sqrt(252), mode="markers", name="|rendement| × √252",
                             marker=dict(color=AXIS, size=3)))
    fig.add_trace(go.Scatter(x=dates, y=cond_vol, mode="lines", name="volatilité conditionnelle GARCH(1,1)",
                             line=dict(color=BLUE, width=1.5)))
    fig.update_yaxes(tickformat=".0%", range=[0, float(np.nanmax(cond_vol)) * 1.08])
    return _layout(fig, "Regroupement des volatilités : volatilité conditionnelle GARCH (annualisée)", "date",
                   "volatilité annualisée", height=440)


def fig_vol_term_structure(df: pd.DataFrame, sigma_hist: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["jours"], y=df["IV ATM (marché)"], mode="markers+lines", name="IV ATM du marché",
                             line=dict(color=BLUE, width=2), marker=dict(size=10)))
    fig.add_trace(go.Scatter(x=df["jours"], y=df["prévision GARCH"], mode="markers+lines",
                             name="volatilité moyenne prévue par GARCH", line=dict(color=ORANGE, width=2),
                             marker=dict(size=10)))
    _ref_line(fig, sigma_hist, f"σ historique 1 an = {sigma_hist:.1%}")
    vals = np.concatenate([df["IV ATM (marché)"], df["prévision GARCH"], [sigma_hist]])
    fig.update_yaxes(tickformat=".0%", range=[vals.min() - 0.01, vals.max() + 0.01])
    return _layout(fig, "Structure par terme : volatilité implicite vs prévision GARCH", "maturité (jours calendaires)",
                   "volatilité annualisée")


def fig_var_backtest(fc: pd.DataFrame, column: str) -> go.Figure:
    viol = fc["rendement"] < -fc[column]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["rendement"], mode="lines", name="rendement quotidien",
                             line=dict(color=AXIS, width=1)))
    fig.add_trace(go.Scatter(x=fc["date"], y=-fc[column], mode="lines", name=f"− VaR ({column.replace(' | ', ', ')})",
                             line=dict(color=BLUE, width=1.5)))
    fig.add_trace(go.Scatter(x=fc.loc[viol, "date"], y=fc.loc[viol, "rendement"], mode="markers",
                             name=f"violations ({int(viol.sum())})", marker=dict(color=CRITICAL, size=7,
                                                                                symbol="x")))
    fig.update_yaxes(tickformat=".0%")
    return _layout(fig, "Backtesting hors échantillon de la VaR à un jour", "date", "log-rendement", height=440)


def fig_es_backtest(bt: pd.DataFrame) -> go.Figure:
    """Sévérité des pertes de queue : perte moyenne réalisée / ES prévue, les jours de violation de la VaR."""
    d = bt.iloc[::-1]
    ok = d["verdict (5 %)"] == "validé"
    fig = go.Figure(go.Bar(x=d["ratio"], y=d["méthode"], orientation="h", name="",
                           marker=dict(color=[GOOD if v else CRITICAL for v in ok],
                                       line=dict(color="#ffffff", width=2)),
                           text=[f"{v:.2f}  ({'✓ validé' if o else '✗ rejeté'}, {n} violations)"
                                 for v, o, n in zip(d["ratio"], ok, d["violations"], strict=True)],
                           textposition="outside", textfont=dict(color=INK_2),
                           hovertemplate="%{y}<br>ratio %{x:.3f}<extra></extra>"))
    fig.add_vline(x=1.0, line=dict(color=INK, width=1.5, dash="dash"), annotation_text="ES exacte",
                  annotation_position="top", annotation_font_color=INK)
    fig.update_xaxes(range=[0, 1.45 * max(1.0, float(d["ratio"].max()))])
    return _layout(fig, "Expected Shortfall à 97,5 % : perte moyenne réalisée / ES prévue (jours de violation)",
                   "ratio (1 = sévérité des pertes correctement prévue)", "", height=320)


# ----------------------------------------------------------------- GMMB et Solvabilité II

def fig_scr(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for i, (sa, g) in enumerate(df.groupby("ajustement symétrique")):
        fig.add_trace(go.Bar(x=[f"{v:.0%}" for v in g["G / F0"]], y=g["SCR action"], name=f"SA = {sa:+.0%}",
                             marker=dict(color=SERIES[i % 3], line=dict(color="#ffffff", width=2))))
    return _layout(fig, "SCR action (choc de −39 % ± ajustement symétrique) selon le niveau de garantie",
                   "niveau de garantie G / prime", "SCR (pour une prime de 100)")


def fig_pooling(df: pd.DataFrame) -> go.Figure:
    finite = df[np.isfinite(df["contrats"])]
    limit = float(df.loc[~np.isfinite(df["contrats"]), "coefficient de variation"].iloc[0])
    fig = go.Figure(go.Scatter(x=finite["contrats"], y=finite["coefficient de variation"], mode="markers+lines",
                               name="portefeuille de n contrats", line=dict(color=BLUE, width=2),
                               marker=dict(size=9)))
    _ref_line(fig, limit, f"plancher : risque financier seul ({limit:.2f})")
    _log_axes(fig, x=True, y=False)
    return _layout(fig, "Mutualisation : le risque de mortalité se diversifie, pas le risque financier",
                   "nombre de contrats n", "coefficient de variation de la perte par contrat")
