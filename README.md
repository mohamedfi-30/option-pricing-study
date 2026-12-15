# Pricing d'options : Black-Scholes, Monte-Carlo, Heston et application actuarielle

[![CI](https://github.com/mohamedfi-30/option-pricing-study/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamedfi-30/option-pricing-study/actions/workflows/ci.yml)

**Cadre théorique, validation statistique, données de marché réelles, risque de modèle et Solvabilité II.**

Le projet valorise des options européennes par la formule fermée de Black-Scholes-Merton et par simulation Monte-Carlo. La formule exacte sert de **référence pour valider statistiquement l'estimateur Monte-Carlo** : biais, intervalles de confiance, vitesse de convergence, réduction de variance et Grecques.

Le modèle est ensuite confronté à des **données réelles** (options SPY, taux FRED, 15 ans de cours), et chacune de ses limites est traitée :

| Limite de Black-Scholes | Traitement | Module |
|---|---|---|
| Volatilité constante, réfutée par le smile | modèle de Heston calibré, schéma QE d'Andersen | `src/heston.py` |
| Couverture continue et sans frais | simulation de couverture en delta discrète, mauvaise volatilité, coûts | `src/hedging.py` |
| Rendements gaussiens i.i.d. | GARCH(1,1) par QMLE, backtesting de VaR (Kupiec, Christoffersen) | `src/garch.py` |
| Pas de démographie ni de capital | garantie GMMB avec mortalité, rachats, SCR action, mutualisation | `src/actuarial.py` |

Chaque affirmation du mémoire théorique ([docs/cadre_theorique.md](docs/cadre_theorique.md)) est vérifiée par un test automatisé ou une figure du tableau de bord.

![Smile SPY : marché, Black-Scholes et Heston calibré](reports/png/heston_smile.png)

## Résultats clés

Snapshot SPY figé du 14/12/2026 ; call de référence K = 705, T = 95 jours ; prix de marché 29,06 et prix BS(σ_hist) 22,92.

### Validation de Monte-Carlo

| Vérification | Théorie | Mesure |
|---|---|---|
| Parité call-put | erreur nulle | < 10⁻¹² sur 3 213 cas |
| Prix BS dans l'IC Monte-Carlo (ITM / ATM / OTM × 3 méthodes) | oui | 9/9 |
| Vitesse de convergence (pente log-log de la RMSE) | −0,5 | −0,505 |
| Couverture des IC à 95 % (1 000 expériences) | 95 % | 94,6 % (IC de Wilson [93,0 % ; 95,8 %]) |
| Test de martingale E^Q[e^{−(r−q)t} S_t] = S₀ | vérifié | vérifié aux 12 dates |
| Gain de variance de la variable de contrôle (ITM / ATM / OTM) | 1/(1 − ρ²) | ×56 / ×4,7 / ×1,5 |
| Écart-type du Gamma : sans CRN / avec CRN (h = 1 % S₀) | ≫ 1 | ×68 |
| Biais d'Euler | O(dt) | de 0,157 à 0,005 entre M = 1 et M = 32 |

### Données réelles et risque de modèle

| Constat | Valeur |
|---|---|
| Volatilité historique (252 j) | 15,4 %, IC par bootstrap par blocs [11,8 % ; 18,7 %] (rendements dépendants) |
| Volatilité implicite à la monnaie | 19,7 % (prime de risque de volatilité : σ historique se mesure sous P, le prix se forme sous Q) |
| Erreur de smile sur les données de calibration (RMSE en points de volatilité, 162 options) : BS(σ_hist) / meilleur σ constant / Heston | 9,28 / 6,67 / 0,49 |
| **Hors échantillon** (calibration sans l'échéance prédite) : meilleur σ constant / **Heston**, échéances 1, 3 et 6 mois | 8,90 / 6,24 / 5,09 contre **1,61 / 0,35 / 0,64** |
| Heston calibré : v₀, κ, θ, σ_v, ρ | 0,053 ; 9,27 ; 0,056 ; 2,00 ; −0,76 (condition de Feller violée) |
| Call de référence : marché / Heston / Heston par Monte-Carlo QE | 29,06 / 28,70 / 28,66 ± 0,10 |
| Demi-largeurs d'IC sur le prix : Monte-Carlo / paramètre (σ) | 0,9 % / 21,3 % |
| Écarts au marché : BS(σ_hist) (écart P/Q) / σ constant hors échantillon / **Heston hors échantillon** | 26,8 % / 15,8 % / **2,4 %** |

### Couverture dynamique

| Constat | Valeur |
|---|---|
| Écart-type du P&L de couverture en fonction du nombre de rebalancements N (pente log-log) | −0,48 (théorie : −0,5) |
| Approximation de Kamal-Derman √(π/4N)·σ·vega à N = 256 | 1,55 contre 1,52 simulé |
| E[P&L] = C(σ_imp) − C(σ_réel), quel que soit le delta utilisé | vérifié dans l'IC sur les 8 cas |
| Vendeur du call à 19,7 % quand la volatilité réalisée vaut 15,4 % | P&L moyen +6,1, probabilité de perte ≈ 0 % |
| Même vente quand la volatilité réalisée vaut 19,7 % | P&L moyen ≈ 0, probabilité de perte 50 % |

### GARCH et backtesting de VaR (SPY, 2011-2026)

| Constat | Valeur |
|---|---|
| GARCH(1,1) : α / β / persistance | 0,160 / 0,799 / 0,958 (demi-vie de 16 jours) |
| Kurtosis : rendements / résidus standardisés | 17,5 / 5,2 |
| VaR 99 % sur 2 768 jours (28 violations attendues) : normale / EWMA / GARCH / historique / **GARCH + FHS** | 74 / 64 / 61 / 46 / **33** |
| Méthodes validées par Kupiec et Christoffersen à 99 % | **GARCH + FHS uniquement** |

### Application actuarielle (garantie plancher GMMB, 50 ans, 10 ans, rachats 5 %)

| Constat | Valeur |
|---|---|
| Garantie 100 % : put nu / avec mortalité et rachats / contrôle Monte-Carlo | 5,32 / 3,17 / 3,17 ± 0,04 |
| Valeur actuelle des frais (1 %) et marge de l'assureur | 7,47 et 4,30 |
| SCR action (choc de 39 % ± ajustement symétrique) | 6,5 / 9,8 / 13,8 pour SA = −10 % / 0 / +10 % |
| Coefficient de variation de la perte par contrat : 1 contrat / portefeuille infini | 4,95 / 3,77 (le risque financier ne se mutualise pas) |
| Valeur sous Q / CTE 99,5 % sous P (sans démographie) | 5,3 / 34,9 pour une prime de 100 |

## Lancer le projet

Python 3.11 ou plus récent (développé avec 3.14). Sous Windows, remplacer `python` par `py`.

```bash
pip install -r requirements.txt      # ou : pip install -e ".[dev]"
python -m pytest                     # 76 tests, environ 2 min
python -m pytest -m "not slow"       # sans les tests du tableau de bord
python -m ruff check .               # analyse statique (0 erreur attendue)
python main.py                       # pipeline complet sur le snapshot figé (aucun accès réseau)
python main.py --png                 # exporte aussi les figures en PNG (nécessite kaleido)
python main.py --refresh             # télécharge un nouveau snapshot (yfinance + FRED), puis analyse
python -m streamlit run app.py       # tableau de bord interactif
```

`main.py` est déterministe : deux exécutions produisent le même `data/processed/key_results.json`.

## Tableau de bord

La barre latérale règle S₀, K, T, r, σ, q, N et la graine ; elle est préremplie avec les paramètres calibrés sur le snapshot. Le tableau de bord compte 13 onglets :

1. Synthèse
2. Cadre théorique
3. Trajectoires et test de martingale
4. Convergence et IC
5. Réduction de variance
6. Grecques
7. Données et calibration
8. Marché et smile
9. Heston : calibration, smile ajusté, Monte-Carlo QE
10. Couverture dynamique : P&L, erreur en 1/√N, mauvaise volatilité, coûts
11. GARCH et VaR : volatilité conditionnelle, structure par terme, backtesting
12. Application actuarielle : garantie, mortalité, rachats, SCR, mutualisation
13. Incertitudes et limites

| | |
|---|---|
| ![Backtesting de VaR](reports/png/var_backtest.png) | ![Erreur de couverture](reports/png/hedge_error.png) |
| ![Volatilité GARCH](reports/png/garch_vol.png) | ![SCR action](reports/png/scr.png) |

## Organisation du code

```
src/
  black_scholes.py   formules fermées, Grecques, identité de l'EDP, volatilité implicite (Brent)
  monte_carlo.py     MBG exact / Euler vectorisé, estimateurs plain, antithétique, variable de contrôle
  greeks_mc.py       différences finies avec / sans CRN, pathwise, ratio de vraisemblance
  estimation.py      volatilité historique et IC (chi-deux, kurtosis, bootstrap par blocs), dérive, normalité
  benchmarks.py      convergence, RMSE, couverture, biais d'Euler, martingale, décomposition des incertitudes
  heston.py          fonction caractéristique, prix semi-fermé, schéma QE, calibration, validation hors échantillon
  hedging.py         couverture en delta discrète sous P, mauvaise volatilité, coûts de transaction
  garch.py           GARCH(1,1) par QMLE, erreurs robustes, prévisions, VaR et tests de Kupiec / Christoffersen
  actuarial.py       garantie plancher : valeur sous Q, VaR / CTE sous P, mortalité, rachats, SCR, mutualisation
  data_loader.py     snapshot daté yfinance + FRED, historique long, nettoyage de la chaîne d'options, calibration
visualization/plots.py   figures Plotly partagées
tests/test_models.py       42 tests du socle (une affirmation théorique par test)
tests/test_extensions.py   31 tests : Heston (dont validation hors échantillon), couverture, GARCH, GMMB, bootstrap
tests/test_app.py          3 tests de fumée du tableau de bord (Streamlit AppTest, marqués slow)
notebooks/analysis_report.ipynb   rapport exécuté
docs/cadre_theorique.md           mémoire théorique et bibliographie
data/raw/<date>_SPY/              snapshot de marché figé (reproductibilité)
data/processed/                   résultats (CSV, JSON)
reports/                          figures HTML interactives (et PNG)
```

## Données

Les cours et les options proviennent de Yahoo Finance via `yfinance`, les taux de FRED. Ces données sont utilisées à des fins pédagogiques uniquement. Le snapshot daté dans `data/raw/` est versionné pour que les résultats soient reproductibles sans accès réseau ; `--refresh` en télécharge un nouveau, et les chiffres changent alors.

## Limites assumées

- Les options SPY sont américaines : seules les options hors de la monnaie sont comparées. Longstaff-Schwartz serait l'extension naturelle.
- Le taux à 3 mois est appliqué à toutes les échéances, et le dividende est supposé continu.
- Heston est calibré à une seule date, avec des paramètres extrêmes (κ ≈ 9, σ_v ≈ 2, Feller violée) : les maturités courtes appelleraient des sauts (Bates).
- La simulation de couverture suppose une volatilité réalisée constante.
- Les rachats sont statiques, la mortalité suit une loi de Makeham supposée connue (pas de risque de table, de longévité ni de rachat massif), la marge de risque n'est pas calculée et le SCR utilise le choc de la formule standard.

## Références principales

Black & Scholes (1973) · Merton (1973) · Harrison & Pliska (1981) · Boyle (1977) · Glasserman (2003) · Delbaen & Schachermayer (1994) · Künsch (1989) · Heston (1993) · Albrecher et al. (2007) · Andersen (2008) · Boyle & Emanuel (1980) · Leland (1985) · Bollerslev (1986) · Kupiec (1995) · Christoffersen (1998) · Barone-Adesi et al. (1999) · Boyle & Hardy (1997) · Hardy (2003) · Règlement délégué (UE) 2015/35. La bibliographie complète figure dans [docs/cadre_theorique.md](docs/cadre_theorique.md).

## Licence

MIT, voir [LICENSE](LICENSE).
