# Pricing d'options : Black-Scholes, Monte-Carlo, Heston et application actuarielle

[![CI](https://github.com/mohamedfi-30/option-pricing-study/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamedfi-30/option-pricing-study/actions/workflows/ci.yml)

**Cadre théorique, validation statistique, données de marché réelles, risque de modèle et Solvabilité II.**

Le projet valorise des options européennes par la formule fermée de Black-Scholes-Merton et par simulation Monte-Carlo. La formule exacte sert de **référence pour valider statistiquement l'estimateur Monte-Carlo** : biais, intervalles de confiance, vitesse de convergence, réduction de variance et Grecques.

Le modèle est ensuite confronté à des **données réelles** (options SPY, taux FRED, 15 ans de cours), et chacune de ses limites est traitée :

| Limite de Black-Scholes | Traitement | Module |
|---|---|---|
| Volatilité constante, réfutée par le smile | modèle de Heston calibré, schéma QE d'Andersen | `src/heston.py` |
| Couverture continue et sans frais | simulation de couverture en delta discrète, mauvaise volatilité, coûts | `src/hedging.py` |
| Rendements gaussiens i.i.d. | GARCH(1,1) par QMLE, backtesting de la VaR (Kupiec, Christoffersen) et de l'Expected Shortfall (Du-Escanciano) | `src/garch.py` |
| Pas de démographie ni de capital | garantie GMMB avec mortalité, rachats, SCR action, mutualisation | `src/actuarial.py` |

**Principe directeur : chaque affirmation théorique est vérifiée numériquement.** Le mémoire ([docs/cadre_theorique.md](docs/cadre_theorique.md)) énonce les résultats ; un test automatisé (`tests/`) ou une figure (`reports/png/`) les confronte au calcul. Les 79 tests tournent à chaque modification (intégration continue, Python 3.11 à 3.13).

![Smile SPY : marché, Black-Scholes et Heston calibré](reports/png/heston_smile.png)

## Sommaire

1. [Lire ce dépôt en 10 minutes](#lire-ce-dépôt-en-10-minutes)
2. [Démarche](#démarche)
3. [Résultats clés](#résultats-clés)
4. [Compétences mobilisées](#compétences-mobilisées)
5. [Lancer le projet](#lancer-le-projet)
6. [Organisation du code](#organisation-du-code)
7. [Données](#données)
8. [Limites assumées](#limites-assumées)
9. [Références principales](#références-principales)
10. [Licence](#licence)

## Lire ce dépôt en 10 minutes

1. **Ce README** : la démarche, les résultats chiffrés et les compétences mobilisées.
2. **Le rapport exécuté** [notebooks/analysis_report.ipynb](notebooks/analysis_report.ipynb) : tous les résultats rejoués pas à pas, avec leurs figures, directement lisible sur GitHub.
3. **Le mémoire** [docs/cadre_theorique.md](docs/cadre_theorique.md) : le cadre théorique complet (énoncés, démonstrations, hypothèses), chaque section suivie de son encadré « Vérification numérique ».
4. **Les tests** [tests/](tests/) : un test par affirmation, nommé d'après ce qu'il démontre (par exemple `test_coverage_close_to_nominal`).

## Démarche

Le projet suit une progression du cas où la réponse exacte est connue vers des problèmes réels, où il faut la construire et la valider.

| Étape | Question posée | Méthode | Mémoire |
|---|---|---|---|
| 1. Cadre | Quel est le prix d'une option sans arbitrage ? | MBG, lemme d'Itô, Girsanov, mesure risque-neutre, EDP de Black-Scholes | [§1 à §4](docs/cadre_theorique.md#1-modèle-de-marché) |
| 2. Validation | L'estimateur Monte-Carlo est-il fiable ? | formule exacte comme référence : biais, TCL, couverture des IC, convergence en N^−1/2 | [§5](docs/cadre_theorique.md#5-lestimateur-monte-carlo) |
| 3. Efficacité | Comment réduire la variance et estimer les sensibilités ? | antithétiques, variable de contrôle, CRN, pathwise, ratio de vraisemblance | [§5.3 et §6](docs/cadre_theorique.md#6-estimer-les-grecques-par-simulation) |
| 4. Estimation | Que valent les paramètres estimés sur données réelles ? | volatilité historique, IC sous normalité, corrigé de la kurtosis, bootstrap par blocs | [§7](docs/cadre_theorique.md#7-calibration--estimer-les-paramètres-et-mesurer-leur-incertitude) |
| 5. Confrontation | Le modèle reproduit-il le marché ? | volatilité implicite (Brent), smile, distinction mesure P / mesure Q | [§8](docs/cadre_theorique.md#8-volatilité-implicite-et-smile) |
| 6. Modèle | Un meilleur modèle fait-il mieux, hors échantillon ? | Heston : transformée de Fourier, schéma QE, calibration par optimisation, validation croisée | [§10](docs/cadre_theorique.md#10-volatilité-stochastique--le-modèle-de-heston) |
| 7. Risque | Que coûte la couverture réelle ? Quelle VaR, quelle Expected Shortfall sont valides ? | simulation de P&L de couverture ; GARCH par QMLE ; backtesting de Kupiec, Christoffersen et Du-Escanciano | [§11](docs/cadre_theorique.md#11-couverture-dynamique--ce-que-coûte-la-réalité) et [§12](docs/cadre_theorique.md#12-volatilité-conditionnelle-et-backtesting-de-la-var) |
| 8. Actuariat | Combien vaut et combien coûte en capital une garantie d'assurance-vie ? | put sous Q, VaR et CTE sous P, mortalité de Makeham, rachats, SCR action de Solvabilité II, mutualisation | [§9](docs/cadre_theorique.md#9-application-actuarielle--la-garantie-plancher-dun-contrat-en-unités-de-compte) |
| 9. Synthèse | Quelle source d'erreur domine ? | décomposition : erreur numérique, risque de paramètre, écart P/Q, risque de modèle hors échantillon | [§13](docs/cadre_theorique.md#13-synthèse--hiérarchie-des-sources-dincertitude) |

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

### GARCH, VaR et Expected Shortfall (SPY, 2011-2026)

| Constat | Valeur |
|---|---|
| GARCH(1,1) : α / β / persistance | 0,160 / 0,799 / 0,958 (demi-vie de 16 jours) |
| Kurtosis : rendements / résidus standardisés | 17,5 / 5,2 |
| VaR 99 % sur 2 768 jours (28 violations attendues) : normale / EWMA / GARCH / historique / **GARCH + FHS** | 74 / 64 / 61 / 46 / **33** |
| Méthodes validées par Kupiec et Christoffersen à 99 % | **GARCH + FHS uniquement** |
| Expected Shortfall 97,5 % (mesure de Bâle) : perte réalisée / ES prévue, normale / EWMA / GARCH / historique / **GARCH + FHS** | 1,34 / 1,22 / 1,21 / 1,09 / **1,00** |
| Méthodes dont l'ES est validée par Du-Escanciano (fréquence, taille et grappes des pertes de queue) | **GARCH + FHS uniquement** (70 violations pour 69 attendues) |

### Application actuarielle (garantie plancher GMMB, 50 ans, 10 ans, rachats 5 %)

| Constat | Valeur |
|---|---|
| Garantie 100 % : put nu / avec mortalité et rachats / contrôle Monte-Carlo | 5,32 / 3,17 / 3,17 ± 0,04 |
| Valeur actuelle des frais (1 %) et marge de l'assureur | 7,47 et 4,30 |
| SCR action (choc de 39 % ± ajustement symétrique) | 6,5 / 9,8 / 13,8 pour SA = −10 % / 0 / +10 % |
| Coefficient de variation de la perte par contrat : 1 contrat / portefeuille infini | 4,95 / 3,77 (le risque financier ne se mutualise pas) |
| Valeur sous Q / CTE 99,5 % sous P (sans démographie) | 5,3 / 34,9 pour une prime de 100 |

## Compétences mobilisées

Chaque ligne renvoie à un résultat chiffré et à l'endroit où le vérifier.

| Domaine | Notions | Résultat | Où le vérifier |
|---|---|---|---|
| Calcul stochastique | Itô, Girsanov, martingales, EDP, Feynman-Kac | résidu de l'EDP < 10⁻⁸ ; test de martingale validé aux 12 dates | `test_black_scholes_pde_identity`, `test_martingale_property` |
| Statistique inférentielle | TCL, IC asymptotiques, IC de Wilson, tests de normalité | couverture des IC de 94,6 %, IC de Wilson [93,0 % ; 95,8 %] contenant 95 % | `test_coverage_close_to_nominal`, `test_normality_tests_on_gaussian_and_heavy_tails` |
| Simulation | Monte-Carlo, réduction de variance, schéma d'Euler, schéma QE | pente −0,505 ; variance divisée par 56 ; biais d'Euler en O(dt) | `test_convergence_rate_half`, `test_control_variate_gain_matches_theory` |
| Estimation de sensibilités | différences finies et CRN, pathwise, ratio de vraisemblance | écart-type du Gamma divisé par 68 grâce aux CRN | `test_crn_reduces_gamma_variance`, `test_pathwise_and_likelihood_ratio_unbiased` |
| Statistique des séries temporelles | dépendance, bootstrap par blocs, QMLE, erreurs sandwich | IC sur σ élargi de 45 % par le bootstrap par blocs ; GARCH : persistance 0,958 | `test_block_bootstrap_widens_the_interval_under_volatility_clustering`, `test_garch_qmle_recovers_simulated_parameters` |
| Optimisation et méthodes numériques | moindres carrés non linéaires sous contraintes, multi-départs, quadrature de Gauss-Legendre, méthode de Brent | Heston retrouve ses paramètres sur données synthétiques ; quadrature exacte à 10⁻⁸ | `test_calibration_recovers_parameters_from_synthetic_prices`, `test_heston_quadrature_matches_adaptive_reference` |
| Validation de modèles | validation hors échantillon, backtesting, tests du rapport de vraisemblance | Heston 5 à 18 fois plus précis hors échantillon ; seules la VaR et l'ES de GARCH + FHS validées | `test_out_of_sample_validation_predicts_an_unseen_expiry`, `test_christoffersen_statistic_matches_hand_computation`, `test_du_escanciano_has_correct_size_and_detects_heavy_tails` |
| Gestion des risques | Grecques, couverture discrète, prime de variance, VaR, Expected Shortfall | erreur de couverture en 1/√N (pente −0,48) ; E[P&L] = C(σ_imp) − C(σ_réel) vérifiée ; ES gaussienne sous-estimée de 21 à 34 % | `test_discrete_hedging_error_decreases_as_one_over_sqrt_n`, `test_expected_pnl_equals_price_difference_whatever_the_hedge` |
| Actuariat et Solvabilité II | valorisation market-consistent, VaR/CTE, mortalité, rachats, SCR, mutualisation | garantie 3,17 (contrôle MC 3,17 ± 0,04) ; SCR 9,8 pour 100 de prime ; CV plancher 3,77 | `test_gmmb_monte_carlo_contains_closed_form`, `test_scr_is_positive_and_increases_with_symmetric_adjustment`, `test_pooling_diversifies_mortality_but_not_financial_risk` |
| Génie logiciel | code modulaire, tests, intégration continue, reproductibilité | 79 tests ; CI sous Python 3.11 à 3.13 ; deux exécutions donnent le même résultat | [.github/workflows/ci.yml](.github/workflows/ci.yml) |

### Figures principales

| | |
|---|---|
| ![Backtesting de VaR](reports/png/var_backtest.png) | ![Erreur de couverture](reports/png/hedge_error.png) |
| ![Volatilité GARCH](reports/png/garch_vol.png) | ![SCR action](reports/png/scr.png) |
| ![Sources d'incertitude](reports/png/uncertainty.png) | ![Couverture des IC](reports/png/coverage.png) |

Les 26 figures sont dans [reports/png/](reports/png/).

## Lancer le projet

Python 3.11 ou plus récent (développé avec 3.14). Sous Windows, remplacer `python` par `py`.

```bash
pip install -r requirements.txt      # ou : pip install -e ".[dev]"
python -m pytest                     # 79 tests, environ 2 min
python -m pytest -m "not slow"       # sans les tests du tableau de bord
python -m ruff check .               # analyse statique (0 erreur attendue)
python main.py                       # pipeline complet sur le snapshot figé (aucun accès réseau)
python main.py --png                 # exporte aussi les figures en PNG (nécessite kaleido)
python main.py --refresh             # télécharge un nouveau snapshot (yfinance + FRED), puis analyse
python -m streamlit run app.py       # tableau de bord interactif local (facultatif)
```

`main.py` est déterministe : deux exécutions produisent le même `data/processed/key_results.json`, d'où proviennent tous les chiffres de ce README et du mémoire.

Le tableau de bord local (13 onglets) permet de faire varier les paramètres et de rejouer chaque expérience ; il n'est pas nécessaire pour lire les résultats.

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
  garch.py           GARCH(1,1) par QMLE, erreurs robustes, prévisions, VaR, Expected Shortfall, tests de Kupiec / Christoffersen / Du-Escanciano
  actuarial.py       garantie plancher : valeur sous Q, VaR / CTE sous P, mortalité, rachats, SCR, mutualisation
  data_loader.py     snapshot daté yfinance + FRED, historique long, nettoyage de la chaîne d'options, calibration
visualization/plots.py   figures Plotly partagées
tests/test_models.py       42 tests du socle (une affirmation théorique par test)
tests/test_extensions.py   34 tests : Heston (dont validation hors échantillon), couverture, GARCH, VaR et ES, GMMB, bootstrap
tests/test_app.py          3 tests de fumée du tableau de bord (Streamlit AppTest, marqués slow)
notebooks/analysis_report.ipynb   rapport exécuté
docs/cadre_theorique.md           mémoire théorique et bibliographie
data/raw/<date>_SPY/              snapshot de marché figé (reproductibilité)
data/processed/                   résultats (CSV, JSON)
reports/png/                      figures (les versions HTML interactives sont régénérées par main.py)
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

Black & Scholes (1973) · Merton (1973) · Harrison & Pliska (1981) · Boyle (1977) · Glasserman (2003) · Delbaen & Schachermayer (1994) · Künsch (1989) · Heston (1993) · Albrecher et al. (2007) · Andersen (2008) · Boyle & Emanuel (1980) · Leland (1985) · Bollerslev (1986) · Kupiec (1995) · Christoffersen (1998) · Barone-Adesi et al. (1999) · Artzner et al. (1999) · Acerbi & Tasche (2002) · Du & Escanciano (2017) · BCBS (2019) · Boyle & Hardy (1997) · Hardy (2003) · Règlement délégué (UE) 2015/35. La bibliographie complète figure dans [docs/cadre_theorique.md](docs/cadre_theorique.md).

## Licence

MIT, voir [LICENSE](LICENSE).
