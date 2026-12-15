# Valorisation d'options européennes : de Black-Scholes à Heston

### Cadre théorique, validation statistique, gestion des risques et application actuarielle

> **Principe du document.** Chaque résultat théorique est suivi d'un encadré **Vérification numérique** qui renvoie au test automatisé (`tests/test_models.py`, `tests/test_extensions.py`) ou à l'onglet du tableau de bord qui le confronte au calcul. Les chiffres cités proviennent du snapshot de marché figé **SPY du 14/12/2026** : S₀ = 701,08 ; r = 4,36 % (FRED, DGS3MO) ; q = 1,08 %. Ils se reproduisent à l'identique avec `py main.py`.

---

## Sommaire

- [0. Problématique](#0-problématique)
- [1. Modèle de marché](#1-modèle-de-marché)
- [2. Absence d'arbitrage et mesure risque-neutre](#2-absence-darbitrage-et-mesure-risque-neutre)
- [3. Formule fermée de Black-Scholes-Merton](#3-formule-fermée-de-black-scholes-merton)
- [4. Les Grecques : sensibilités et couverture](#4-les-grecques--sensibilités-et-couverture)
- [5. L'estimateur Monte-Carlo](#5-lestimateur-monte-carlo)
- [6. Estimer les Grecques par simulation](#6-estimer-les-grecques-par-simulation)
- [7. Calibration : estimer les paramètres et mesurer leur incertitude](#7-calibration--estimer-les-paramètres-et-mesurer-leur-incertitude)
- [8. Volatilité implicite et smile](#8-volatilité-implicite-et-smile)
- [9. Application actuarielle : la garantie plancher d'un contrat en unités de compte](#9-application-actuarielle--la-garantie-plancher-dun-contrat-en-unités-de-compte)
- [10. Volatilité stochastique : le modèle de Heston](#10-volatilité-stochastique--le-modèle-de-heston)
- [11. Couverture dynamique : ce que coûte la réalité](#11-couverture-dynamique--ce-que-coûte-la-réalité)
- [12. Volatilité conditionnelle et backtesting de la VaR](#12-volatilité-conditionnelle-et-backtesting-de-la-var), dont [12.4 Expected Shortfall](#124-expected-shortfall--mesurer-la-taille-des-pertes-pas-seulement-leur-fréquence)
- [13. Synthèse : hiérarchie des sources d'incertitude](#13-synthèse--hiérarchie-des-sources-dincertitude)
- [Bibliographie](#bibliographie)

---

## 0. Problématique

Une option européenne de payoff $h(S_T)$ donne à son détenteur un flux aléatoire à la date $T$. **Quel est son prix aujourd'hui ?** La théorie de l'absence d'arbitrage répond qu'il s'agit d'une **espérance actualisée sous une mesure de probabilité particulière**. Le modèle de Black-Scholes (1973) et Merton (1973) en fournit une formule fermée.

La plupart des produits réels (options exotiques, garanties de contrats d'assurance, scénarios Solvabilité II) n'ont pas de formule fermée : on estime alors l'espérance par **simulation Monte-Carlo** (Boyle 1977). Le projet utilise le cas européen, où la réponse exacte est connue, comme **banc d'essai** pour étudier rigoureusement l'estimateur Monte-Carlo. Il s'intéresse à son biais, à sa variance, à ses intervalles de confiance, à la réduction de variance et à l'estimation des sensibilités. Il confronte ensuite le modèle aux données de marché.

La confrontation aux données révèle quatre limites de Black-Scholes : le **smile** de volatilité implicite, la **volatilité qui varie dans le temps** (avec des queues épaisses), l'**impossibilité de couvrir en continu et sans frais**, et, pour l'assureur, l'**oubli de la démographie**. Les sections 9 à 12 traitent chacune d'elles avec l'outil adapté : garantie avec mortalité, rachats et SCR (§9), modèle de Heston (§10), couverture dynamique discrète (§11), GARCH et backtesting de la VaR (§12). La section 13 fait la synthèse des sources d'incertitude.

---

## 1. Modèle de marché

On se place sur un espace probabilisé filtré $(\Omega, \mathcal{F}, (\mathcal{F}_t)_{t \ge 0}, \mathbb{P})$ portant un mouvement brownien standard $W$. Le marché comprend :

- un actif sans risque $B_t = e^{rt}$, de taux $r$ constant ;
- un actif risqué qui verse un dividende continu au taux $q$ et suit un **mouvement brownien géométrique** (MBG) sous la probabilité historique $\mathbb{P}$. Dans tout le document, $\mu$ désigne le **rendement total espéré** (dividendes compris), si bien que le prix lui-même croît au taux $\mu - q$ :

$$dS_t = (\mu - q) S_t\,dt + \sigma S_t\,dW_t .$$

**Solution explicite.** Le lemme d'Itô appliqué à $f(S) = \ln S$ donne $d\ln S_t = (\mu - q - \tfrac{1}{2}\sigma^2)dt + \sigma\,dW_t$, d'où

$$S_t = S_0 \exp\!\Big[\big(\mu - q - \tfrac{1}{2}\sigma^2\big)t + \sigma W_t\Big], \qquad \ln S_T \sim \mathcal{N}\!\Big(\ln S_0 + \big(\mu - q - \tfrac{1}{2}\sigma^2\big)T,\; \sigma^2 T\Big).$$

$S_T$ suit donc une loi **log-normale**. Le terme $-\tfrac{1}{2}\sigma^2$, propre au calcul d'Itô, est la correction de convexité qui assure $\mathbb{E}[S_T] = S_0 e^{(\mu - q) T}$.

> **Vérification numérique.** Onglet *Trajectoires* : l'histogramme de 5 000 valeurs simulées de $S_T$ se superpose à la densité log-normale théorique.

---

## 2. Absence d'arbitrage et mesure risque-neutre

**Théorème fondamental de l'évaluation.** En temps discret avec un nombre fini d'états, l'absence d'arbitrage équivaut à l'existence d'une probabilité $\mathbb{Q}$ équivalente à $\mathbb{P}$ sous laquelle les prix actualisés des actifs (dividendes réinvestis) sont des martingales (Harrison & Kreps 1979 ; Harrison & Pliska 1981). En temps continu, l'équivalence exige une notion d'arbitrage plus forte : c'est l'absence de *free lunch with vanishing risk* (NFLVR) qui équivaut à l'existence d'une mesure **martingale locale** équivalente (Delbaen & Schachermayer 1994). Dans le modèle de Black-Scholes, cette mesure existe, est unique et rend les prix actualisés de vraies martingales. Le marché est alors **complet** : tout payoff est réplicable (Harrison & Pliska 1983).

**Changement de mesure (Girsanov).** On pose $\lambda = (\mu - r)/\sigma$, le *prix de marché du risque* (rendement total en excès du taux sans risque, par unité de volatilité). Le théorème de Girsanov assure que $W^{\mathbb{Q}}_t = W_t + \lambda t$ est un mouvement brownien sous $\mathbb{Q}$, et

$$dS_t = (r - q)\,S_t\,dt + \sigma S_t\,dW^{\mathbb{Q}}_t .$$

Le prix d'un payoff $h(S_T)$ est alors

$$V_0 = \mathbb{E}^{\mathbb{Q}}\!\left[e^{-rT} h(S_T)\right].$$

**Réplication et EDP.** On construit un portefeuille de $\Delta_t = \partial_S V$ actions et d'actif sans risque. L'élimination du terme en $dW$ montre que $V(t,S)$ vérifie l'**EDP de Black-Scholes** :

$$\partial_t V + \tfrac{1}{2}\sigma^2 S^2\,\partial_{SS} V + (r - q)\,S\,\partial_S V - rV = 0, \qquad V(T, S) = h(S).$$

La formule de Feynman-Kac relie cette EDP à l'espérance sous $\mathbb{Q}$ : les deux définitions du prix coïncident.

**Conséquence statistique majeure.** La dérive $\mu$ **disparaît** du prix. C'est heureux, car $\mu$ est quasiment impossible à estimer (§7). Le prix ne dépend que de $\sigma$, qu'on estime beaucoup mieux.

> **Vérification numérique — test de martingale.** Sous $\mathbb{Q}$, $e^{-(r-q)t}S_t$ est une martingale, donc $\mathbb{E}^{\mathbb{Q}}[e^{-(r-q)t}S_t] = S_0$ à toute date. C'est le **test de martingale** utilisé pour valider les générateurs de scénarios économiques en Solvabilité II. Sur 100 000 trajectoires et 12 dates, la moyenne simulée reste dans son IC à 95 % à chaque date. Voir `test_martingale_property` et l'onglet *Trajectoires*.

---

## 3. Formule fermée de Black-Scholes-Merton

On décompose le call : $\mathbb{E}^{\mathbb{Q}}[(S_T-K)^+] = \mathbb{E}^{\mathbb{Q}}[S_T \mathbf{1}_{S_T>K}] - K\,\mathbb{Q}(S_T>K)$. Le second terme vaut $K\,\mathcal{N}(d_2)$ par la log-normalité. Le premier se calcule en complétant le carré, ou par changement de numéraire (en prenant l'action comme numéraire). On obtient

$$C = S_0 e^{-qT}\mathcal{N}(d_1) - K e^{-rT}\mathcal{N}(d_2), \qquad P = K e^{-rT}\mathcal{N}(-d_2) - S_0 e^{-qT}\mathcal{N}(-d_1),$$

$$d_1 = \frac{\ln(S_0/K) + (r - q + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}.$$

**Propriétés indépendantes du modèle.**

- **Parité call-put** : $(S_T-K)^+ - (K-S_T)^+ = S_T - K$, donc par absence d'arbitrage $C - P = S_0e^{-qT} - Ke^{-rT}$, quel que soit le modèle.
- **Bornes** : $\max(S_0e^{-qT} - Ke^{-rT}, 0) \le C \le S_0 e^{-qT}$. Le prix BS tend vers la borne basse quand $\sigma \to 0$ et vers la borne haute quand $\sigma \to \infty$.
- **Convexité en K** : $\partial^2 C/\partial K^2 = e^{-rT} f^{\mathbb{Q}}_{S_T}(K) \ge 0$ (Breeden & Litzenberger 1978). La courbure des prix en fonction du strike révèle la densité risque-neutre.

> **Vérification numérique.** Les tests suivants passent :
> - `test_call_put_parity_machine_precision` : écart à la parité inférieur à $10^{-12}$ sur 3 213 combinaisons de paramètres ;
> - `test_arbitrage_bounds_and_convexity` et `test_price_limits_in_sigma` ;
> - `test_known_value_hull`, qui retrouve l'exemple de référence de Hull (C = 4,76 ; P = 0,81).

---

## 4. Les Grecques : sensibilités et couverture

| Grecque | Définition | Call (formule fermée) |
|---|---|---|
| Delta $\Delta$ | $\partial V/\partial S_0$ | $e^{-qT}\mathcal{N}(d_1)$ |
| Gamma $\Gamma$ | $\partial^2 V/\partial S_0^2$ | $e^{-qT}\varphi(d_1)/(S_0\sigma\sqrt{T})$ |
| Vega $\mathcal{V}$ | $\partial V/\partial\sigma$ | $S_0e^{-qT}\varphi(d_1)\sqrt{T}$ |
| Theta $\Theta$ | $-\partial V/\partial T$ | $-\dfrac{S_0e^{-qT}\varphi(d_1)\sigma}{2\sqrt{T}} - rKe^{-rT}\mathcal{N}(d_2) + qS_0e^{-qT}\mathcal{N}(d_1)$ |
| Rho $\rho$ | $\partial V/\partial r$ | $KTe^{-rT}\mathcal{N}(d_2)$ |

**Lecture en gestion des risques.**
- $\Delta$ est la quantité d'actions à détenir pour couvrir l'option.
- $\Gamma$ mesure la vitesse à laquelle cette couverture se dérègle.
- Pour l'**acheteur** d'une option couverte en delta, le P&L sur $dt$ vaut environ $\tfrac{1}{2}\Gamma S^2(\sigma^2_{\text{réalisée}} - \sigma^2)\,dt$, où $\sigma$ est la volatilité de pricing. Le **vendeur** a le P&L opposé : il encaisse le Theta, mais perd quand la volatilité réalisée dépasse la volatilité de pricing.

**Identité de l'EDP.** En remplaçant les dérivées par les Grecques dans l'EDP du §2 :

$$\Theta + \tfrac{1}{2}\sigma^2 S_0^2\,\Gamma + (r-q)\,S_0\,\Delta - rV = 0 .$$

C'est un contrôle croisé puissant : une erreur dans une seule Grecque casse l'identité.

**Explosion du Gamma.** À la monnaie, $\Gamma \approx \varphi(0)/(S_0\sigma\sqrt{T})$ croît en $T^{-1/2}$. Près de l'échéance, la couverture devient instable : c'est le *risque de pin* des teneurs de marché.

> **Vérification numérique.**
> - `test_greeks_match_finite_differences_of_formula` : chaque Grecque fermée est comparée à la dérivée numérique de la formule.
> - `test_black_scholes_pde_identity` : le résidu de l'EDP est inférieur à $10^{-8}$ sur deux grilles de 357 points (calls et puts).
> - `test_gamma_explodes_near_expiry_atm` vérifie la loi en $T^{-1/2}$.
> - Onglet *Grecques* : profils pour T = 1 an, 3 mois et 1 semaine.

---

## 5. L'estimateur Monte-Carlo

### 5.1 Estimateur, loi des grands nombres, TCL

On tire $Z_1,\dots,Z_N$ i.i.d. $\mathcal{N}(0,1)$, on pose $S_T^{(i)} = S_0\exp[(r-q-\tfrac12\sigma^2)T + \sigma\sqrt{T}Z_i]$ et $Y_i = e^{-rT}h(S_T^{(i)})$. L'estimateur est

$$\hat{V}_N = \frac{1}{N}\sum_{i=1}^N Y_i .$$

- **Sans biais** : $\mathbb{E}[\hat V_N] = V_0$.
- **Convergent** : $\hat V_N \to V_0$ p.s. (loi forte des grands nombres).
- **Asymptotiquement normal** : par le **théorème central limite**, $\sqrt{N}(\hat V_N - V_0) \Rightarrow \mathcal{N}(0, \sigma_Y^2)$.

On en déduit l'intervalle de confiance asymptotique à 95 %, où $\hat\sigma_Y$ est l'écart-type empirique (le lemme de Slutsky justifie de le substituer à $\sigma_Y$) :

$$\Big[\hat V_N - 1{,}96\,\tfrac{\hat\sigma_Y}{\sqrt N}\;;\;\hat V_N + 1{,}96\,\tfrac{\hat\sigma_Y}{\sqrt N}\Big].$$

**Vitesse $N^{-1/2}$, indépendante de la dimension.** Pour diviser l'erreur par 10, il faut 100 fois plus de trajectoires. Mais cette vitesse ne se dégrade pas avec le nombre de facteurs de risque, contrairement aux méthodes de quadrature. C'est pourquoi Monte-Carlo domine pour les produits multi-actifs ou dépendant de la trajectoire.

> **Vérification numérique.**
> - **Pente log-log** de la RMSE sur 100 réplications par valeur de N : **−0,505** (théorie −0,5). Voir `test_convergence_rate_half`.
> - **Couverture empirique** : sur 1 000 expériences indépendantes, **94,6 %** des IC à 95 % contiennent le prix BS. La proportion suit une loi binomiale ; son IC de Wilson **[93,0 % ; 95,8 %]** contient bien 95 %. Voir `test_coverage_close_to_nominal`.
> - Onglet *Convergence et IC*.

### 5.2 Discrétisation exacte et schéma d'Euler

Pour le MBG, la solution explicite permet une **simulation exacte** : aucun biais de discrétisation, quel que soit le pas. Le schéma d'Euler-Maruyama $S_{k+1} = S_k(1 + (r-q)\Delta t + \sigma\sqrt{\Delta t}\,Z_k)$, indispensable pour les EDS sans solution explicite, a lui un **biais faible d'ordre 1** : $|\mathbb{E}[h(S^{\Delta}_T)] - \mathbb{E}[h(S_T)]| = O(\Delta t)$ (Talay & Tubaro 1990).

> **Vérification numérique.** On simule, avec les mêmes tirages, le schéma d'Euler et la solution exacte, puis on moyenne la différence des payoffs. Cette astuce élimine presque tout le bruit Monte-Carlo. Le biais passe de **−0,157** (M = 1) à **−0,005** (M = 32), parallèlement à la droite théorique d'ordre 1. Voir `test_euler_bias_decreases_with_steps` et l'onglet *Convergence et IC*.

### 5.3 Réduction de variance

À précision fixée, le coût est proportionnel à $\sigma_Y^2$. Réduire la variance d'un facteur $k$ équivaut à multiplier $N$ par $k$ (Glasserman 2003, chap. 4). On compare les méthodes **à budget égal**, c'est-à-dire au même nombre de payoffs évalués.

**Variables antithétiques.** On évalue les paires $(Z, -Z)$ et on pose $\bar Y = \tfrac12[Y(Z) + Y(-Z)]$. Avec $\rho = \mathrm{Corr}(Y(Z), Y(-Z))$, on a $\mathrm{Var}(\bar Y) = \tfrac{1}{2}\sigma_Y^2(1+\rho)$. Le gain par payoff évalué vaut $1/(1+\rho)$. Il est réel dès que $\rho < 0$, ce qui est garanti si $h$ est monotone en $Z$. Il est fort quand le payoff est presque linéaire (call très dans la monnaie). Il devient négligeable quand le payoff est nul pour la plupart des tirages (option très hors de la monnaie).

**Variable de contrôle.** On choisit $X = S_T e^{-(r-q)T}$, dont l'espérance exacte $S_0$ est connue (propriété de martingale). L'estimateur $Y - b(X - S_0)$ est sans biais pour tout $b$. Sa variance est minimale pour $b^* = \mathrm{Cov}(Y,X)/\mathrm{Var}(X)$ et vaut alors

$$\mathrm{Var}(Y)\,(1 - \rho_{XY}^2).$$

Estimer $b^*$ sur le même échantillon introduit un biais en $O(1/N)$, négligeable devant l'erreur standard.

> **Vérification numérique.** Gains de variance mesurés à N = 200 000 (onglet *Synthèse*) :
>
> | Régime | Antithétique | Contrôle |
> |---|---|---|
> | ITM (K = 90 % S₀) | ×20,3 | ×56,4 |
> | ATM | ×2,0 | ×4,7 |
> | OTM (K = 110 % S₀) | ×1,1 | ×1,5 |
>
> Cette hiérarchie est celle que prédit la théorie. Le gain mesuré de la variable de contrôle coïncide avec $1/(1-\hat\rho^2)$ à 2 % près : voir `test_control_variate_gain_matches_theory`.

---

## 6. Estimer les Grecques par simulation

Sauf cas particulier, la dérivée d'une espérance n'est pas l'espérance d'une dérivée. Trois familles d'estimateurs existent (Glasserman 2003, chap. 7).

### 6.1 Différences finies et Common Random Numbers

On estime $\Delta \approx [\hat V(S_0+h) - \hat V(S_0-h)]/(2h)$ et $\Gamma \approx [\hat V(S_0+h) - 2\hat V(S_0) + \hat V(S_0-h)]/h^2$. Pour un prix régulier, le **biais** de ces différences centrées est en $O(h^2)$. Leur **variance** dépend crucialement du couplage des tirages :

- **Tirages indépendants** à chaque évaluation : les variances s'additionnent et sont divisées par $h^2$ ou $h^4$. On obtient $\mathrm{Var}(\hat\Delta) = O(1/(Nh^2))$ et $\mathrm{Var}(\hat\Gamma) = O(1/(Nh^4))$. Quand $h \to 0$, l'estimateur diverge.
- **Common Random Numbers (CRN)** : on réutilise exactement les mêmes $Z_i$ (Glasserman & Yao 1992). L'estimateur devient la moyenne d'une différence par trajectoire.
  - Le payoff du call est lipschitzien, de constante $e^{-rT}S_T/S_0$. Chaque différence est donc bornée et $\mathrm{Var}(\hat\Delta) = O(1/N)$, sans dépendance en $h$.
  - Pour $\Gamma$, la différence seconde n'est non nulle que si $S_T$ tombe à une distance $O(h)$ du strike, soit avec une probabilité $O(h)$, et elle vaut alors $O(1/h)$. On obtient $\mathrm{Var}(\hat\Gamma) = O(1/(Nh))$ : c'est bien meilleur, mais pas borné, à cause du coude du payoff en $K$.

**Compromis biais-variance.** Avec CRN, l'erreur quadratique de $\hat\Gamma$ vaut $O(h^4) + O(1/(Nh))$. Elle est minimale pour $h \propto N^{-1/5}$.

> **Vérification numérique** (40 réplications, N = 20 000 ; onglet *Grecques*, `test_crn_reduces_gamma_variance`).
> - Sans CRN, l'écart-type de $\hat\Gamma$ passe de $1{,}2 \times 10^{-4}$ à $1{,}19$ quand $h$ est divisé par 100. Il varie donc en $h^{-2}$, soit une variance en $h^{-4}$.
> - Avec CRN, il ne varie qu'en $h^{-1/2}$, soit une variance en $h^{-1}$, conformément à l'analyse ci-dessus.
> - À $h = 1\,\%\,S_0$, le rapport des écarts-types sans et avec CRN vaut **68**.
> - Pour $h = 10\,\%\,S_0$, le biais en $O(h^2)$ devient visible ($\hat\Gamma = 0{,}0064$ contre 0,0072) : l'optimum se situe vers $h \approx 3\,\%\,S_0$.

### 6.2 Méthode trajectorielle (pathwise)

Si le payoff est continu et dérivable presque partout, on peut dériver sous l'espérance (Broadie & Glasserman 1996). Comme $\partial S_T/\partial S_0 = S_T/S_0$ et $\partial S_T/\partial\sigma = S_T(\sqrt{T}Z - \sigma T)$ :

$$\Delta = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}\!\Big[\mathbf{1}_{S_T>K}\,\frac{S_T}{S_0}\Big], \qquad \mathcal{V} = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}\!\Big[\mathbf{1}_{S_T>K}\,S_T(\sqrt{T}Z - \sigma T)\Big].$$

Ces estimateurs sont **sans biais**, sans pas $h$ à choisir, et calculés sur les mêmes trajectoires que le prix. La méthode ne s'applique pas au Gamma du call : la dérivée du payoff est discontinue en $K$.

### 6.3 Ratio de vraisemblance

On dérive la **densité** de $S_T$ plutôt que le payoff (Broadie & Glasserman 1996) :

$$\Delta = e^{-rT}\,\mathbb{E}\!\Big[h(S_T)\,\frac{Z}{S_0\sigma\sqrt{T}}\Big], \qquad \Gamma = e^{-rT}\,\mathbb{E}\!\Big[h(S_T)\Big(\frac{Z^2-1}{S_0^2\sigma^2 T} - \frac{Z}{S_0^2\sigma\sqrt{T}}\Big)\Big].$$

Ces estimateurs sont sans biais même pour un payoff discontinu (option digitale), mais ils ont souvent une variance plus élevée.

> **Vérification numérique.** Pour le call de référence ($\Delta_{BS} = 0{,}5293$), on obtient 0,5295 par différences finies avec CRN, 0,5298 par la méthode trajectorielle et 0,5297 par ratio de vraisemblance. Sans CRN, $\hat\rho = 37{,}9$ pour une valeur exacte de 90,6. Voir `test_pathwise_and_likelihood_ratio_unbiased`, `test_fd_greeks_with_crn_close_to_bs` et l'onglet *Grecques*.

---

## 7. Calibration : estimer les paramètres et mesurer leur incertitude

### 7.1 Volatilité historique

À partir des log-rendements journaliers $u_t = \ln(S_t/S_{t-1})$, on estime $\hat\sigma = s_u\sqrt{252}$. Trois intervalles de confiance sont possibles, de moins en moins exigeants sur les hypothèses.

- **Sous normalité et indépendance**, $(n-1)s_u^2/\sigma_u^2 \sim \chi^2_{n-1}$, ce qui donne un IC exact.
- **Sans normalité, mais avec indépendance**, $\mathrm{Var}(s^2) \approx \sigma^4(\kappa - 1)/n$, où $\kappa$ est la kurtosis (égale à 3 pour la loi normale ; c'est la convention de tout le document). Par la méthode delta, $\mathrm{se}(\hat\sigma) \approx \hat\sigma\sqrt{\kappa - 1}/(2\sqrt n)$. Pour $\kappa = 3$, on retrouve $\hat\sigma/\sqrt{2n}$.
- **Sans normalité ni indépendance.** Les rendements ne sont pas indépendants : leurs carrés sont autocorrélés, car la volatilité forme des grappes (§12). Les deux IC précédents sont alors trop étroits. Le **bootstrap par blocs mobiles** (Künsch 1989) rééchantillonne des blocs de rendements consécutifs et conserve cette dépendance. On prend des blocs de 20 jours, de l'ordre de la demi-vie des chocs de volatilité estimée au §12 (16 jours). C'est l'IC de référence du projet.

> **Données SPY, 252 derniers jours.**
> - $\hat\sigma$ = **15,40 %**.
> - IC sous normalité : [14,2 % ; 16,9 %].
> - Kurtosis : $\hat\kappa = 7{,}2$. L'IC corrigé de la kurtosis est presque deux fois plus large : [13,0 % ; 17,8 %].
> - IC par bootstrap par blocs : **[11,8 % ; 18,7 %]**, encore 45 % plus large.
>
> Ignorer les queues épaisses, puis la dépendance, ferait **surestimer la précision** de la calibration. Voir `test_block_bootstrap_matches_chi2_interval_for_iid_gaussian_returns` et `test_block_bootstrap_widens_the_interval_under_volatility_clustering`.

### 7.2 La dérive est inestimable

La dérive du prix, $\mu - q$, s'estime par $252\,\bar u + \tfrac12\hat\sigma^2$, avec une erreur standard $\sigma/\sqrt{T_{\text{obs}}}$. Elle ne dépend que de la **durée** d'observation, pas de la fréquence d'échantillonnage. Sur deux ans de SPY, on obtient $9{,}6\,\% \pm 10{,}9\,\%$ (une erreur standard). C'est l'argument statistique qui rend précieuse l'indépendance du prix vis-à-vis de $\mu$ (§2). Voir `test_drift_standard_error_depends_on_horizon_only`.

### 7.3 Propagation au prix : le risque de paramètre

Le prix est strictement croissant en $\sigma$ (car $\mathcal{V} > 0$). L'image exacte de l'IC $[\sigma_-, \sigma_+]$ est donc $[V(\sigma_-), V(\sigma_+)]$. Au premier ordre, la méthode delta donne $\mathrm{se}(\hat V) \approx \mathcal{V}\cdot\mathrm{se}(\hat\sigma)$.

> **Call de référence** (K = 705, T = 95 jours, prix BS = 22,92) : avec l'IC par blocs, le prix est compris entre **17,80** et **27,57**, soit ± 21 %. C'est 23 fois l'erreur Monte-Carlo à N = 100 000.
>
> Ce risque porte sur un prix calculé avec la volatilité **historique**, c'est-à-dire sous $\mathbb{P}$. Le marché, lui, fixe le prix sous $\mathbb{Q}$ : c'est l'objet du §8.

### 7.4 Normalité des rendements

Le test de Jarque-Bera utilise la statistique $JB = \tfrac{n}{6}\big(\hat S^2 + \tfrac14(\hat\kappa - 3)^2\big)$, qui suit asymptotiquement une loi $\chi^2_2$ sous l'hypothèse de normalité.

> **Sur deux ans de SPY** (499 rendements) :
> - asymétrie 0,62 et kurtosis 19,3 (normale : 3) ;
> - Jarque-Bera = 5 454 (p ≈ 0) ;
> - Shapiro-Wilk : p ≈ $10^{-20}$.
>
> **La normalité des rendements est nettement rejetée.** Voir le QQ-plot de l'onglet *Données et calibration* et `test_normality_tests_on_gaussian_and_heavy_tails`.

---

## 8. Volatilité implicite et smile

**Existence et unicité.** Pour un prix observé $C^{\text{obs}}$ strictement compris entre les bornes d'arbitrage, l'équation $C_{BS}(\sigma) = C^{\text{obs}}$ a une **unique** solution $\sigma_{\text{imp}}$. En effet, $\sigma \mapsto C_{BS}(\sigma)$ est continue et strictement croissante ($\mathcal{V}>0$), et elle relie la borne basse ($\sigma\to 0$) à la borne haute ($\sigma\to\infty$) : le théorème des valeurs intermédiaires conclut.

**Résolution numérique.**
- La **méthode de Brent** combine bisection, sécante et interpolation quadratique inverse. Elle converge de façon garantie sur un encadrement $[10^{-6} ; 5]$.
- La méthode de Newton, plus rapide, peut diverger quand le vega est petit (options loin de la monnaie, ou proches de l'échéance).
- Jäckel (2015) propose un algorithme de référence à précision machine.

> **Vérification numérique.** L'aller-retour $\sigma \to C_{BS} \to \sigma_{\text{imp}}$ est exact à $10^{-8}$ près. Un prix hors des bornes renvoie NaN. Voir `test_implied_vol_round_trip` et `test_implied_vol_outside_bounds_is_nan`.

**Le smile : réfutation empirique de la volatilité constante.** Si le modèle était exact, $\sigma_{\text{imp}}$ serait la même pour tous les strikes et toutes les échéances.

> **Sur les options SPY hors de la monnaie** (onglet *Marché et smile*) :
> - La volatilité implicite à un mois passe de **47 %** (K = 0,75 S₀) à **14 %** (K ≈ 1,08 S₀).
> - C'est un **skew** marqué, caractéristique des indices actions depuis le krach de 1987 (Rubinstein 1994) : les puts protecteurs sont chers.
> - Le skew s'aplatit quand la maturité augmente.
> - La volatilité implicite à la monnaie (**19,7 %**) dépasse la volatilité historique (15,4 %). C'est la **prime de risque de volatilité** : le call de référence cote **29,06** contre 22,92 en Black-Scholes avec $\hat\sigma$. Cet écart de 26,8 % n'est **pas une erreur de modèle**. Il vient surtout de ce qu'on a mesuré σ sous $\mathbb{P}$, alors que le prix se forme sous $\mathbb{Q}$ : Black-Scholes avec la volatilité implicite de l'option redonne le prix exact. L'erreur de modèle se mesure sur l'ensemble du smile, et hors échantillon (§10.4).
> - **Contrôle de cohérence par la parité.** À la jonction entre puts (K < S₀) et calls (K ≥ S₀), notre inversion donne un smile continu (20,5 % pour le put K = 700, puis 19,7 % pour le call K = 705). Les volatilités implicites fournies par Yahoo, elles, sautent de 18,4 % à 21,6 %. Une discontinuité à cet endroit signale des hypothèses de taux ou de dividende incohérentes avec la parité call-put.

Ces écarts motivent la volatilité locale (Dupire 1994), qui reproduit exactement le smile, et la volatilité stochastique (Heston 1993), qui en explique la dynamique : c'est l'objet du §10.

---

## 9. Application actuarielle : la garantie plancher d'un contrat en unités de compte

### 9.1 La garantie est un put : valeur sous Q contre réserve sous P

**Contrat.** Une prime $P$ est investie dans un fonds $F$ qui suit l'indice, diminué de frais de gestion continus au taux $m$. À l'échéance $T$, l'assuré reçoit $\max(F_T, G)$. L'engagement de l'assureur au-delà du fonds est

$$(G - F_T)^+ ,$$

**le payoff d'un put** de strike $G$ sur le fonds (Brennan & Schwartz 1976). Les frais jouent exactement le rôle du dividende : $q = m$.

**Deux approches de valorisation et de provisionnement** (Boyle & Hardy 1997 ; Hardy 2003) :

1. **Market-consistent (sous $\mathbb{Q}$)** : la valeur de la garantie est le prix du put, c'est-à-dire le coût initial d'une stratégie de couverture. C'est la logique du *best estimate* et de la **valeur temps des options et garanties (TVOG)** en Solvabilité II, où les provisions sont évaluées de façon cohérente avec le marché à partir de scénarios risque-neutres validés par le test de martingale du §2. Les provisions techniques de Solvabilité II ajoutent au best estimate une **marge de risque** (coût du capital immobilisé pour les risques non couvrables), que le projet ne calcule pas.
2. **Actuarielle (sous $\mathbb{P}$)** : on simule le coût actualisé $L = e^{-rT}(G - F_T)^+$ avec une dérive réaliste $\mu$. On provisionne ensuite une mesure de risque : $\mathrm{VaR}_\alpha(L)$, ou $\mathrm{CTE}_\alpha(L) = \mathbb{E}[L \mid L \ge \mathrm{VaR}_\alpha]$, qui est cohérente au sens d'Artzner et al. (1999).

> **Résultats** pour une prime de 100, T = 10 ans, frais de 1 %, σ = 15,4 %, μ = r + 4 % (onglet *Application actuarielle*) :
>
> | G / P | Valeur sous Q | Espérance sous P | P(garantie activée) | VaR 99,5 % | CTE 99,5 % |
> |---|---|---|---|---|---|
> | 80 % | 2,04 | 0,36 | 4,2 % | 17,5 | 22,0 |
> | 100 % | 5,32 | 1,27 | 10,2 % | 30,4 | 34,9 |
> | 120 % | 10,50 | 3,10 | 18,5 % | 43,3 | 47,9 |
>
> **Lecture.**
> - Quand $\mu > r$, l'espérance sous $\mathbb{P}$ est 3 à 6 fois plus faible que la valeur sous $\mathbb{Q}$. Tarifer à l'espérance historique revient à encaisser par avance une prime de risque qui n'est pas garantie.
> - La CTE représente, elle, 5 à 11 fois le coût de couverture. Une réserve **non couverte** immobilise donc beaucoup plus de capital que le coût initial d'une couverture. Couvrir n'est pas gratuit pour autant : la couverture discrète laisse une erreur résiduelle (§11), qui demande elle aussi du capital. C'est la conclusion de Boyle & Hardy (1997) : les deux approches conduisent à des réserves très différentes.
> - Voir `test_guarantee_value_equals_bs_put` et `test_real_world_expectation_below_q_value_when_mu_above_r`.

### 9.2 Démographie : mortalité et rachats

La garantie GMMB (*guaranteed minimum maturity benefit*) n'est due qu'aux assurés **vivants et toujours en portefeuille** à l'échéance.

**Mortalité.** On utilise la loi de Makeham $\mu_x = A + Bc^x$ avec les paramètres de Dickson, Hardy & Waters (2013, exemple 3.13) : $A = 0{,}00022$ ; $B = 2{,}7\cdot10^{-6}$ ; $c = 1{,}124$. L'intégration de la force de mortalité donne une survie en forme fermée :

$${}_tp_x = \exp\!\Big(-At - \frac{Bc^x(c^t - 1)}{\ln c}\Big).$$

Une loi paramétrique publiée évite d'inventer une table. Pour un assuré de 50 ans, ${}_{10}p_{50} = 0{,}980$.

**Rachats.** On suppose un taux constant $\lambda$, indépendant du marché. La probabilité d'être en portefeuille en $t$ vaut ${}_tp_x\,e^{-\lambda t}$, soit **59,5 %** à 10 ans pour $\lambda = 5\,\%$.

**Factorisation.** Mortalité et rachats étant indépendants des marchés financiers, l'espérance sous $\mathbb{Q}$ se factorise :

$$\text{garantie} = {}_Tp_x\,e^{-\lambda T}\,\mathrm{Put}(F_0, G, T, r, \sigma, q = m), \qquad \text{frais} = mF_0\int_0^T e^{-mt}\,{}_tp_x\,e^{-\lambda t}\,dt,$$

car $\mathbb{E}^{\mathbb{Q}}[e^{-rt}F_t] = F_0e^{-mt}$. La marge de l'assureur, ou NAV, vaut frais − garantie.

> **Résultats** (assuré de 50 ans, T = 10 ans, G = 100, frais 1 %, rachats 5 %) :
> - le put nu vaut 5,32, mais la garantie ne vaut plus que **3,16** ;
> - les frais futurs actualisés valent 7,47, d'où une NAV de **+4,30** ;
> - un Monte-Carlo qui tire décès et rachats contrat par contrat donne 3,174 ± 0,035, ce qui contient la formule fermée.
>
> Voir `test_gmmb_monte_carlo_contains_closed_form` et `test_gmmb_is_the_existing_put_weighted_by_the_in_force_probability`.

### 9.3 SCR action en formule standard (Solvabilité II)

Le capital de solvabilité requis pour le risque action est la perte de fonds propres après un **choc instantané** sur les actions. Pour les actions de type 1, ce choc vaut $-(39\,\% + SA)$, où l'ajustement symétrique $SA$ est borné à $\pm 10\,\%$ et dépend de la position de l'indice par rapport à sa moyenne sur 36 mois (Règlement délégué (UE) 2015/35, art. 169 et 172). Ici, $\mathrm{SCR} = \mathrm{NAV} - \mathrm{NAV}_{\text{choquée}}$.

Le choc joue deux fois contre l'assureur :
- la garantie se rapproche de la monnaie ;
- les frais futurs, proportionnels au fonds, baissent.

> **SCR action pour une prime de 100** (onglet *Application actuarielle*) :
>
> | G / prime | SA = −10 % | SA = 0 | SA = +10 % |
> |---|---|---|---|
> | 80 % | 4,50 | 6,84 | 9,85 |
> | 100 % | 6,50 | **9,77** | 13,75 |
> | 120 % | 8,59 | 12,65 | 17,36 |
>
> **Lecture (G = 100 %, SA = 0).** La garantie passe de 3,16 à 10,02 et les frais de 7,47 à 4,55. La NAV tombe de +4,30 à −5,47. Le SCR représente **3 fois** la valeur de la garantie : le capital, pas la provision, est la contrainte qui pèse sur ce type de contrat. L'ajustement symétrique rend le choc plus sévère quand les marchés sont hauts, ce qui est un mécanisme contracyclique. Voir `test_scr_is_positive_and_increases_with_symmetric_adjustment`.

### 9.4 Mutualisation : ce qui se diversifie et ce qui ne se diversifie pas

Sur un portefeuille de $n$ contrats exposés au même fonds, la perte par contrat vaut $(N_n/n)\,X$. Ici, $N_n \sim \mathcal{B}(n, p)$ compte les contrats encore en vigueur et $X = e^{-rT}(G - F_T)^+$ est commun à tous. Par la loi des grands nombres, $N_n/n \to p$ : **les fluctuations aléatoires des décès et des rachats se diversifient**. En revanche, la variabilité de $X$, d'origine financière, subsiste intégralement.

Ce résultat suppose $p$ **connu**. En pratique, trois risques démographiques ne se diversifient pas, car ils touchent tous les contrats à la fois : une erreur sur la table de mortalité, la tendance de la longévité, et le rachat massif (choc de 40 % des contrats dans la formule standard de Solvabilité II). Ils ne sont pas modélisés ici.

> **Simulation sous $\mathbb{P}$** (μ = r + 4 %) :
> - le coefficient de variation de la perte par contrat passe de **4,95** (n = 1) à **3,77** (n = 10 000), puis bute sur le plancher du risque financier seul (3,77) ;
> - la VaR à 99,5 % par contrat passe de 26,8 à 17,8.
>
> L'assureur ne peut pas compter sur la taille de son portefeuille pour absorber le risque de marché : il doit le **couvrir** (§11) ou l'**immobiliser en capital** (§9.3). Voir `test_pooling_diversifies_mortality_but_not_financial_risk`.

*Simplifications qui subsistent.* Les rachats sont statiques, alors qu'en réalité ils sont plus fréquents quand la garantie est hors de la monnaie. Le contrat ne prévoit pas de garantie en cas de décès (GMDB). La volatilité et les taux sont constants sur 10 ans. La marge de risque n'est pas calculée. Enfin, la CTE du §9.1 est calculée à l'horizon du contrat, alors que le SCR est défini à un an.

---

## 10. Volatilité stochastique : le modèle de Heston

### 10.1 Modèle et interprétation des paramètres

Heston (1993) rend la variance aléatoire et corrélée au prix. Sous $\mathbb{Q}$ :

$$dS_t = (r-q)S_t\,dt + \sqrt{v_t}\,S_t\,dW_t, \qquad dv_t = \kappa(\theta - v_t)\,dt + \sigma_v\sqrt{v_t}\,dB_t, \qquad d\langle W, B\rangle_t = \rho\,dt.$$

| Paramètre | Rôle | Effet sur le smile |
|---|---|---|
| $v_0$ | variance instantanée | niveau à court terme |
| $\theta$ | variance de long terme | niveau à long terme |
| $\kappa$ | vitesse de retour vers $\theta$ | structure par terme |
| $\rho$ | corrélation prix-variance | **pente (skew)** : si $\rho < 0$, une baisse de l'indice fait monter la volatilité (effet de levier) |
| $\sigma_v$ | volatilité de la variance | **courbure** : elle épaissit les deux queues |

La variance reste strictement positive si la **condition de Feller** $2\kappa\theta > \sigma_v^2$ est satisfaite. Sinon, elle peut toucher 0.

### 10.2 Prix semi-fermé par transformée de Fourier

La fonction caractéristique $\varphi(u) = \mathbb{E}^{\mathbb{Q}}[e^{iu\ln S_T}]$ est connue en forme fermée (Heston 1993). On utilise la forme dite « little Heston trap » (Albrecher et al. 2007), qui évite les sauts de branche du logarithme complexe pour les maturités longues. Avec $b = \kappa - \rho\sigma_v iu$, $d = \sqrt{b^2 + \sigma_v^2(iu + u^2)}$ et $g = (b-d)/(b+d)$ :

$$\varphi(u) = \exp\!\Big(iu\big(\ln S_0 + (r-q)T\big) + \frac{\kappa\theta}{\sigma_v^2}\Big[(b-d)T - 2\ln\frac{1 - ge^{-dT}}{1-g}\Big] + \frac{v_0}{\sigma_v^2}\,\frac{(b-d)(1 - e^{-dT})}{1 - ge^{-dT}}\Big).$$

L'inversion de Gil-Pelaez, réunie en une seule intégrale, donne le call :

$$C = \tfrac12\big(S_0e^{-qT} - Ke^{-rT}\big) + \frac{1}{\pi}\int_0^\infty \mathrm{Re}\Big[e^{-iu\ln K}\,\frac{e^{-rT}\varphi(u - i) - Ke^{-rT}\varphi(u)}{iu}\Big]du .$$

Le put s'obtient par la parité, qui reste vraie dans tout modèle sans arbitrage (§3).

**Intégration numérique.** On utilise une quadrature de Gauss-Legendre composite, vectorisée sur les strikes. La fonction caractéristique n'est évaluée qu'une fois par maturité. Deux points demandent du soin :
- **Le pas.** L'intégrande oscille en $e^{iu\ln(F/K)}$, il faut donc plusieurs nœuds par période. On prend des panneaux de largeur 25, géométriques près de 0, où l'intégrande se concentre pour les maturités longues.
- **La borne.** $|\varphi(u)|$ décroît en $e^{-cu}$ avec $c = (v_0 + \kappa\theta T)\sqrt{1-\rho^2}/\sigma_v$. Cette décroissance exponentielle est bien plus lente que la décroissance gaussienne du cas Black-Scholes. Une borne d'intégration fixe sous-estime donc les prix quand $\sigma_v$ est grand et $T$ petit.

> **Vérification numérique.**
> - `test_heston_quadrature_matches_adaptive_reference` : la quadrature concorde à $10^{-8}$ près avec une intégration adaptative de référence (`scipy.integrate.quad`), y compris quand la condition de Feller est fortement violée et pour des maturités de 1 semaine à 10 ans.
> - `test_heston_reduces_to_black_scholes_without_vol_of_vol` : quand $\sigma_v \to 0$ et $v_0 = \theta$, on retrouve BS($\sqrt\theta$) à $10^{-6}$ près.
> - `test_negative_correlation_produces_a_downward_skew` : $\rho < 0$ produit bien une volatilité implicite décroissante en $K$.

### 10.3 Contrôle indépendant : Monte-Carlo par le schéma QE

Le schéma d'Euler appliqué à $v_t$ produit des variances négatives. Le schéma **Quadratic-Exponential** d'Andersen (2008) approche la loi de $v_{t+\Delta t}$ sachant $v_t$ de deux façons :
- par un gaussien au carré quand la variance est loin de 0 ;
- par un mélange d'une masse en 0 et d'une loi exponentielle sinon.

Il ne produit donc jamais de variance négative et reste fiable quand la condition de Feller est violée. Une **correction de martingale** ajuste la discrétisation du log-prix pour que $\mathbb{E}[S_{t+\Delta t}\mid S_t] = S_te^{(r-q)\Delta t}$ exactement.

> **Vérification numérique.**
> - `test_qe_monte_carlo_contains_semi_closed_price` : le prix QE contient le prix semi-fermé dans son IC à 95 %, pour un call et un put.
> - `test_qe_scheme_is_a_martingale_even_when_feller_fails` : test de martingale validé sans aucune variance négative.

### 10.4 Calibration sur le smile SPY

On calibre les cinq paramètres par **moindres carrés pondérés par le vega**, avec les résidus $(C^{\text{Heston}}_i - C^{\text{mid}}_i)/\mathcal{V}_i$. Au premier ordre, chaque résidu est une **erreur en volatilité implicite**, ce qui donne le même poids à une option peu chère hors de la monnaie et à une option chère à la monnaie. On retient 162 options hors de la monnaie (moneyness 0,8 à 1,2, trois échéances), on lance l'optimisation depuis trois points de départ et on garde le meilleur. La calibration prend environ 3 s. Le test `test_calibration_recovers_parameters_from_synthetic_prices` vérifie que la procédure retrouve les vrais paramètres sur des prix Heston synthétiques.

> **Paramètres calibrés** (14/12/2026, onglet *Heston*) :
> - $\sqrt{v_0}$ = 23,0 % ;
> - $\kappa$ = 9,27 ;
> - $\sqrt{\theta}$ = 23,6 % ;
> - $\sigma_v$ = 2,00 ;
> - $\rho$ = −0,76.
>
> La condition de Feller est **violée** ($2\kappa\theta - \sigma_v^2 = -2{,}95$), comme c'est courant sur les indices actions. Le schéma QE le gère.
>
> | Modèle | RMSE en vol. implicite | Erreur absolue moyenne | Erreur max |
> |---|---|---|---|
> | BS, σ historique (15,4 %) | 9,28 points | 6,89 | 25,4 |
> | BS, meilleur σ constant (21,9 %) | 6,67 points | 5,62 | 18,9 |
> | **Heston calibré** | **0,49 point** | **0,33** | 2,9 |
>
> **Le call de référence** (K = 705, 95 jours) cote **29,06** sur le marché. Heston calibré sur les 162 options le valorise à **28,70**, et le contrôle QE donne 28,66 ± 0,10.

**Validation hors échantillon.** Ce tableau compare un modèle à cinq paramètres à un modèle à un paramètre, **sur les données qui ont servi à les calibrer**. Plus de paramètres ajustent toujours mieux : la comparaison ne prouve rien à elle seule. On procède donc à une validation croisée par échéance. On calibre les deux modèles sans une échéance, sur les mêmes données d'apprentissage, puis on prédit le smile de l'échéance mise de côté.

> | Échéance prédite | Options | Heston, apprentissage | **Heston, hors échantillon** | BS σ constant, hors échantillon |
> |---|---|---|---|---|
> | 15/01/2027 (1 mois, extrapolation) | 50 | 0,15 | **1,61** | 8,90 |
> | 19/03/2027 (3 mois, interpolation) | 56 | 0,57 | **0,35** | 6,24 |
> | 17/06/2027 (6 mois, extrapolation) | 56 | 0,53 | **0,64** | 5,09 |
>
> RMSE en points de volatilité implicite. Hors échantillon, Heston se trompe **5 à 18 fois moins** qu'un σ constant. Sur le call de référence, Heston calibré sans l'échéance de mars le valorise à 28,52 (écart de 0,54), contre 32,69 pour le meilleur σ constant (écart de 3,63). Voir `test_out_of_sample_validation_predicts_an_unseen_expiry`.

**Lecture critique.** L'ajustement est remarquable sur les échéances de 3 et 6 mois. Il l'est moins sur l'échéance à 1 mois, surtout quand on la prédit sans l'avoir vue (1,6 point) : le skew très raide des maturités courtes est le point faible du modèle. Pour le fabriquer, la calibration pousse vers des valeurs extrêmes, avec une vitesse de retour $\kappa \approx 9$ et une volatilité de la variance $\sigma_v \approx 2$. C'est une limite connue de Heston (Gatheral 2006) : les sauts (Bates 1996) produisent ce skew de court terme plus naturellement.

Deux autres réserves s'imposent :
- une calibration à une seule date ne dit rien de la **stabilité des paramètres** dans le temps ;
- ajuster les prix d'aujourd'hui ne garantit pas que le modèle **couvre** bien demain.

---

## 11. Couverture dynamique : ce que coûte la réalité

Le prix de Black-Scholes est le coût d'une réplication **continue** et **sans frais**, avec la **bonne volatilité**. On relâche ces trois hypothèses par simulation. Un teneur de marché vend le call au prix BS($\sigma_{\text{imp}}$), le couvre en delta avec $N$ rebalancements et finance sa position au taux $r$. L'actif suit, sous $\mathbb{P}$, un MBG de volatilité réalisée $\sigma_{\text{réel}}$. On mesure le P&L final actualisé.

### 11.1 Une identité exacte : l'espérance ne dépend pas de la couverture

Si le rendement total espéré vaut $\mu = r$, le prix actualisé (dividendes réinvestis) est une martingale sous $\mathbb{P}$. Le gain actualisé de toute stratégie autofinancée est alors une transformée de martingale, donc d'espérance nulle. Il reste

$$\mathbb{E}[\text{P\&L}] = C(\sigma_{\text{imp}}) - \mathbb{E}\big[e^{-rT}(S_T - K)^+\big] = C(\sigma_{\text{imp}}) - C(\sigma_{\text{réel}}),$$

**quelle que soit la stratégie de couverture et quel que soit N**. Vendre de la volatilité plus cher qu'elle ne se réalise rapporte en moyenne. La couverture ne change que la **dispersion** du résultat.

### 11.2 Erreur de couverture discrète en $1/\sqrt N$

Même avec la bonne volatilité, rebalancer $N$ fois laisse une erreur. Sur chaque intervalle, le gain de la position couverte vaut environ $\tfrac12\Gamma S^2\big(\sigma^2\Delta t - (\Delta S/S)^2\big)$, un terme centré d'écart-type proportionnel à $\Delta t$. La somme de $N$ termes de ce type a un écart-type en $\sqrt{N}\,\Delta t \propto 1/\sqrt N$ (Boyle & Emanuel 1980). Kamal & Derman (1999) en donnent l'approximation

$$\mathrm{sd}(\text{P\&L}) \approx \sqrt{\frac{\pi}{4N}}\;\sigma\,\mathcal{V}.$$

Pour diviser l'erreur par deux, il faut quatre fois plus de transactions.

### 11.3 Quelle volatilité pour le delta ?

- **Delta calculé avec $\sigma_{\text{réel}}$** : quand $N \to \infty$, le P&L converge vers la constante $C(\sigma_{\text{imp}}) - C(\sigma_{\text{réel}})$.
- **Delta calculé avec $\sigma_{\text{imp}}$** (la pratique, puisque $\sigma_{\text{réel}}$ est inconnue) : le P&L dépend de la trajectoire,

$$\text{P\&L} = \tfrac12\int_0^T e^{-rt}\,\Gamma_t^{\text{imp}}S_t^2\big(\sigma_{\text{imp}}^2 - \sigma_{\text{réel}}^2\big)\,dt .$$

C'est le gamma « dollar » accumulé, et il dépend de la trajectoire : le vendeur gagne beaucoup si l'indice reste près du strike, là où le Gamma est grand.

### 11.4 Coûts de transaction

Avec un coût proportionnel $k$ par transaction, le coût total croît avec la fréquence, à peu près en $\sqrt N$ au-delà du coût fixe de mise en place (Leland 1985). L'erreur de couverture, elle, décroît en $1/\sqrt N$ : il existe une fréquence optimale.

> **Vérification numérique** (call de référence vendu à $\sigma_{\text{imp}}$ = 19,72 %, soit 29,06 ; onglet *Couverture dynamique*) :
> - **Pente log-log** de l'écart-type du P&L en fonction de N : **−0,483**. L'approximation de Kamal-Derman est exacte à 2 % près pour N = 256 (écart-type simulé 1,52, approximation 1,55). Voir `test_discrete_hedging_error_decreases_as_one_over_sqrt_n` et `test_kamal_derman_approximation_is_accurate_for_frequent_hedging`.
> - **Identité du §11.1** : vérifiée dans l'IC à 95 % pour les 8 combinaisons (4 volatilités réalisées × 2 deltas). Par exemple, pour $\sigma_{\text{réel}}$ = 15,4 %, le P&L moyen vaut 6,15 (delta implicite) ou 6,14 (delta réalisé), pour une théorie de 6,13. L'écart-type, lui, est **divisé par 2** avec le delta réalisé (1,22 contre 2,38). Voir `test_expected_pnl_equals_price_difference_whatever_the_hedge` et `test_hedging_with_realised_vol_gives_less_dispersed_pnl`.
> - **Coûts de 5 points de base** : le coût moyen passe de 0,36 (N = 4) à 1,96 (N = 256), pendant que l'écart-type passe de 11,4 à 1,7. Voir `test_transaction_costs_increase_with_rebalancing_frequency`.

> **Application : le vendeur de volatilité.** On vend le call SPY à 19,72 % et on le couvre chaque jour.
> - Si la volatilité réalisée égale la volatilité historique (15,4 %), le P&L moyen vaut **+6,12** (21 % de la prime), avec un écart-type de 2,35 et un quantile à 1 % de +1,70.
> - Si elle égale la volatilité implicite, le P&L est centré sur 0, avec une probabilité de perte de 50 %.
>
> L'écart entre volatilité implicite et volatilité réalisée est la **prime de risque de variance**. Dans un MBG à volatilité constante, cette stratégie ne perd presque jamais, ce qui est trompeur : la prime rémunère précisément les épisodes de hausse brutale de la volatilité (2020, 2025 sur la figure du §12), que ce modèle ne contient pas.

---

## 12. Volatilité conditionnelle et backtesting de la VaR

### 12.1 Faits stylisés

Sur 15 ans de SPY (3 768 rendements, de décembre 2011 à décembre 2026), deux faits stylisés réfutent l'hypothèse de rendements i.i.d. gaussiens :
- la **kurtosis vaut 17,5** (normale : 3) ;
- la volatilité **forme des grappes** : les fortes variations se suivent.

Un σ constant, même bien estimé (§7), ne peut décrire ni l'un ni l'autre.

### 12.2 Le modèle GARCH(1,1)

Bollerslev (1986), généralisant l'ARCH d'Engle (1982), modélise la variance conditionnelle :

$$r_t = \sqrt{h_t}\,z_t,\quad z_t \overset{\text{iid}}{\sim} (0,1), \qquad h_t = \omega + \alpha\,r_{t-1}^2 + \beta\,h_{t-1}.$$

- **Stationnarité** : $\alpha + \beta < 1$. La variance inconditionnelle vaut alors $\sigma_{LT}^2 = \omega/(1-\alpha-\beta)$.
- **Prévision** : $\mathbb{E}_t[h_{t+k}] = \sigma_{LT}^2 + (\alpha+\beta)^{k-1}(h_{t+1} - \sigma_{LT}^2)$. Les chocs s'amortissent avec une demi-vie de $\ln(1/2)/\ln(\alpha+\beta)$ jours.
- **Queues** : même avec $z_t$ gaussien, la loi inconditionnelle de $r_t$ a une kurtosis supérieure à 3. Le mélange de variances épaissit les queues.

**Estimation.** On maximise la vraisemblance gaussienne. Si $z_t$ n'est pas gaussien, l'estimateur reste convergent : c'est un **quasi-maximum de vraisemblance**. Mais la matrice de variance doit alors prendre la forme « sandwich » $H^{-1}(G^\top G)H^{-1}$ (Bollerslev & Wooldridge 1992), où $H$ est la hessienne de la log-vraisemblance et $G$ la matrice des scores individuels. La récursion de $h_t$ est un filtre linéaire, calculé sans boucle, ce qui permet les centaines de ré-estimations du backtesting.

> **Vérification numérique.**
> - `test_garch_qmle_recovers_simulated_parameters` : sur une trajectoire GARCH simulée de 5 000 jours, chaque vrai paramètre est à moins de 3 erreurs standards de son estimation.
> - `test_garch_filter_matches_explicit_recursion` : le filtre vectorisé reproduit la récursion explicite.
> - `test_garch_term_structure_converges_to_long_run_vol` : la prévision converge vers la volatilité de long terme.

> **Estimation sur SPY** (onglet *GARCH et VaR*) :
> - **$\hat\alpha$ = 0,160** (erreur standard robuste 0,021, contre 0,015 sous normalité) ;
> - **$\hat\beta$ = 0,799** (0,023 contre 0,016) ;
> - persistance 0,958, soit une demi-vie de **16 jours** ;
> - volatilité de long terme **15,9 %** ; volatilité prévue pour le 14/12/2026, jour du snapshot : 22,2 %.
>
> Les erreurs standards robustes sont 40 % plus larges que celles du maximum de vraisemblance : les résidus standardisés ne sont pas gaussiens. GARCH ramène la kurtosis de 17,5 à **5,2**, ce qui en explique une grande partie, mais pas toute.
>
> **Structure par terme.** GARCH prévoit 20,3 %, 18,3 % et 17,2 % sur 1, 3 et 6 mois. Le marché cote, à la monnaie, 21,2 %, 20,5 % et 20,8 %. La volatilité implicite dépasse la prévision statistique, d'autant plus que la maturité est longue. C'est **compatible avec** la prime de risque de variance du §11, vue cette fois du côté de l'économètre. Ce n'en est pas une mesure exacte : la volatilité implicite à la monnaie n'est pas l'espérance de la variance sous $\mathbb{Q}$, et la prévision GARCH dépend du modèle choisi.

### 12.3 Backtesting de la VaR

On calcule une VaR à un jour, **hors échantillon** : pour le jour $t$, on n'utilise que les données jusqu'à $t-1$, sur une fenêtre de 1 000 jours, et GARCH est ré-estimé tous les 20 jours. On compare cinq méthodes :
- loi normale avec la volatilité des 250 derniers jours ;
- simulation historique sur 250 jours ;
- EWMA RiskMetrics ($\lambda$ = 0,94) ;
- GARCH(1,1) avec un quantile gaussien ;
- GARCH filtré par le quantile empirique des résidus standardisés, ou *filtered historical simulation*, FHS (Barone-Adesi et al. 1999).

Deux tests de vraisemblance évaluent la suite des violations $I_t = \mathbf{1}\{r_t < -\mathrm{VaR}_t\}$ :

- **Kupiec (1995), fréquence.** Avec $x$ violations sur $T$ jours, pour un taux nominal $p$ et un taux observé $\hat p = x/T$ :

$$LR_{\text{pof}} = -2\ln\frac{(1-p)^{T-x}p^x}{(1-\hat p)^{T-x}\hat p^{\,x}} \sim \chi^2_1 .$$

- **Christoffersen (1998), indépendance.** On modélise $I_t$ par une chaîne de Markov d'ordre 1 de probabilités de transition $\pi_{01}$ et $\pi_{11}$. $LR_{\text{ind}}$ teste $\pi_{01} = \pi_{11}$ et suit une loi $\chi^2_1$. La **couverture conditionnelle** $LR_{cc} = LR_{\text{pof}} + LR_{\text{ind}}$ suit une loi $\chi^2_2$.

> **Résultats** sur 2 768 jours hors échantillon (décembre 2015 à décembre 2026). Verdict au seuil de 5 % sur les deux tests.
>
> | Méthode | VaR 95 % : violations (attendues 138) | Verdict | VaR 99 % : violations (attendues 28) | Verdict |
> |---|---|---|---|---|
> | Normale, σ sur 250 j | 145 | rejeté (grappes) | 74 | rejeté |
> | Simulation historique 250 j | 146 | rejeté (grappes) | 46 | rejeté |
> | EWMA (λ = 0,94) | 155 | validé | 64 | rejeté |
> | GARCH(1,1) gaussien | 147 | validé | 61 | rejeté |
> | **GARCH + FHS** | **137** | **validé** | **33** | **validé** |
>
> **Lecture.** Les méthodes à volatilité « lente » ont le bon nombre de violations à 95 %. Mais Christoffersen les rejette, car leurs violations arrivent **en grappes** : elles réagissent trop tard. GARCH et EWMA corrigent ce défaut. À 99 %, en revanche, toutes les méthodes à quantile gaussien sous-estiment la queue, avec 2 à 2,7 fois trop de violations. Seule la combinaison des deux corrections passe les deux tests aux deux niveaux : GARCH pour le regroupement des volatilités, quantile empirique pour les queues épaisses.
>
> Voir `test_kupiec_accepts_correct_rate_and_rejects_wrong_rate`, `test_christoffersen_statistic_matches_hand_computation` (statistique recalculée à la main) et `test_backtest_uses_only_past_information_and_validates_true_model`.

C'est exactement la logique réglementaire : Bâle utilise le comptage des violations (« feux tricolores »), et Solvabilité II exige de valider les modèles internes par des tests rétrospectifs.

### 12.4 Expected Shortfall : mesurer la taille des pertes, pas seulement leur fréquence

La VaR répond à la question « à partir de quelle perte ? », mais elle ne dit rien de **ce que l'on perd au-delà**. Deux positions de même VaR peuvent avoir des pertes de queue très différentes. La VaR n'est pas non plus **sous-additive** : la VaR d'un portefeuille peut dépasser la somme des VaR de ses composantes, ce qui pénalise la diversification. L'Expected Shortfall corrige ces deux défauts.

$$\mathrm{ES}_\alpha = \mathbb{E}\big[L \mid L \ge \mathrm{VaR}_\alpha\big] \quad\text{(loi de perte continue)}, \qquad \mathrm{ES}^{\text{gauss}}_\alpha = \sigma\,\frac{\varphi\big(\Phi^{-1}(\alpha)\big)}{1-\alpha}.$$

- C'est une **mesure de risque cohérente** au sens d'Artzner et al. (1999). Acerbi & Tasche (2002) montrent que ses différentes définitions coïncident pour une loi de perte continue.
- C'est la **mesure réglementaire** de Bâle pour le risque de marché, dans la révision de 2019 : « *In calculating ES, a bank must use a 97.5th percentile, one-tailed confidence level* » (BCBS 2019, MAR33.3). Pour une loi normale, l'ES à 97,5 % (2,34 σ) est proche de la VaR à 99 % (2,33 σ). L'ES mesure donc la même zone de la distribution, mais en tenant compte de la forme de la queue.

**Prévisions.** Pour chaque méthode, l'ES à un jour est calculée hors échantillon, comme la VaR :
- pour les méthodes gaussiennes, par la formule fermée ci-dessus ;
- pour la simulation historique, par la moyenne des pertes de la fenêtre au-delà du quantile à 2,5 % ;
- pour GARCH + FHS, par $\sigma_t$ multiplié par la moyenne des résidus standardisés au-delà de leur quantile.

**Tests de Du & Escanciano (2017).** On note $u_t = \hat F_t(r_t)$ la probabilité, prévue la veille, d'un rendement inférieur ou égal au rendement réalisé (PIT). La *violation cumulée* s'écrit

$$H_t = \frac{\alpha - u_t}{\alpha}\,\mathbf{1}\{u_t \le \alpha\}, \qquad \alpha = 2{,}5\,\%.$$

Elle est nulle hors de la queue. Dans la queue, elle croît avec la gravité de la perte. Si le modèle est juste, les $u_t$ sont i.i.d. uniformes, d'où $\mathbb{E}[H_t] = \alpha/2$ et $\mathrm{Var}[H_t] = \alpha(1/3 - \alpha/4)$.
- **Test non conditionnel** (l'analogue ES de Kupiec) : $U_{ES} = \sqrt{T}\,(\bar H - \alpha/2)/\sqrt{\alpha(1/3-\alpha/4)}$. Il juge à la fois la fréquence et la taille des pertes de queue. Une valeur $U_{ES} > 0$ signale une ES sous-estimée.
- **Test conditionnel** (l'analogue ES de Christoffersen) : $C_{ES} = T\sum_{j=1}^{5}\hat\rho_j^2$, où $\hat\rho_j$ est l'autocorrélation de $H_t$. Il détecte les pertes de queue **en grappes**.

Avec 2,5 % de queue et quelques milliers de jours, les couples de violations sont rares. L'approximation asymptotique du test conditionnel par un $\chi^2_5$ rejette alors à tort environ 8 % du temps au lieu de 5 %. Sous H0, la loi des $u_t$ est connue exactement (i.i.d. uniforme) : les p-valeurs sont donc calculées **par simulation** de 2 000 séries de même longueur, ce qui donne au test sa taille exacte.

> **Vérification numérique.**
> - `test_normal_expected_shortfall_matches_tail_average` : la formule fermée est égale à la moyenne Monte-Carlo de la queue, sur 2 millions de tirages.
> - `test_du_escanciano_has_correct_size_and_detects_heavy_tails` : sur 200 séries de PIT uniformes, le taux de rejet à 5 % est proche de 5 % pour les deux tests. Des rendements de Student t(3), évalués avec une loi normale de même variance, sont rejetés ($U_{ES} > 0$).
> - `test_es_backtest_does_not_reject_the_true_model` : sur un GARCH gaussien simulé, la méthode GARCH(1,1) n'est pas rejetée, et son ratio perte réalisée / ES prévue est proche de 1.

> **Résultats** sur les mêmes 2 768 jours hors échantillon, avec l'ES à 97,5 %. Le ratio est la perte moyenne réalisée divisée par l'ES moyenne prévue, calculé les jours de violation de la VaR à 97,5 % : il vaut 1 si la sévérité des pertes est bien prévue.
>
> | Méthode | Violations (attendues 69) | Ratio | $U_{ES}$ | p non cond. | p cond. | Verdict |
> |---|---|---|---|---|---|---|
> | Normale, σ sur 250 j | 107 | 1,34 | 8,9 | < 0,001 | < 0,001 | rejeté |
> | EWMA (λ = 0,94) | 103 | 1,22 | 7,3 | < 0,001 | 0,007 | rejeté |
> | GARCH(1,1) gaussien | 87 | 1,21 | 5,7 | < 0,001 | 0,14 | rejeté |
> | Simulation historique 250 j | 96 | 1,09 | 3,2 | 0,002 | < 0,001 | rejeté |
> | **GARCH + FHS** | **70** | **1,00** | **0,6** | **0,58** | **0,23** | **validé** |
>
> **Lecture.**
> - Les méthodes gaussiennes se trompent deux fois : trop de violations, puis des pertes plus lourdes que prévu les jours de violation. Elles sous-estiment la sévérité de **21 à 34 %**.
> - La simulation historique a une ES presque juste en moyenne (ratio 1,09). Mais ses pertes de queue arrivent en grappes, car sa fenêtre de 250 jours réagit trop lentement : le test conditionnel la rejette.
> - Seul GARCH + FHS passe les deux tests : 70 violations pour 69 attendues, et une perte moyenne de queue de 2,82 % pour une ES prévue de 2,82 %.
>
> La conclusion du §12.3 tient donc pour la mesure réglementaire actuelle : il faut à la fois une volatilité conditionnelle et une queue non gaussienne.

---

## 13. Synthèse : hiérarchie des sources d'incertitude

Pour le call de référence (prix BS 22,92, prix de marché 29,06), le tableau réunit deux natures de grandeurs, à ne pas confondre (onglet *Incertitudes et limites*) : des **demi-largeurs d'IC à 95 %** et des **écarts au prix de marché**.

| Source | Nature | Ampleur | En % du prix BS | Réductible ? |
|---|---|---|---|---|
| Erreur Monte-Carlo (N = 100 000) | demi-largeur d'IC | 0,21 | 0,9 % | oui, en augmentant N ($N^{-1/2}$) |
| Risque de paramètre (IC par blocs sur σ) | demi-largeur d'IC | 4,88 | 21,3 % | partiellement (plus de données, meilleur estimateur) |
| BS(σ historique) : mesure $\mathbb{P}$ au lieu de $\mathbb{Q}$ | écart au marché | 6,14 | 26,8 % | oui, en calibrant sur les prix d'options |
| Modèle hors échantillon : BS, σ constant | écart au marché | 3,63 | 15,8 % | oui, **en changeant de modèle** |
| Modèle hors échantillon : Heston | écart au marché | 0,54 | 2,4 % | ce qu'il reste après le §10 |

**Conclusion.** L'estimateur Monte-Carlo est maîtrisé :
- il est sans biais ;
- ses IC ont la couverture nominale ;
- il converge en $N^{-1/2}$ ;
- sa variance se réduit fortement ;
- ses Grecques sont exactes quand on utilise les CRN.

Mais cette maîtrise numérique n'est que la première marche. Les erreurs dominantes viennent de la **statistique** (estimer σ quand les rendements ont des queues épaisses et sont dépendants), de la **mesure** (σ historique sous $\mathbb{P}$ contre prix sous $\mathbb{Q}$) et du **modèle** (volatilité non constante). Le projet les traite une à une :
- hors échantillon, Heston prédit une échéance qu'il n'a pas vue avec une erreur 5 à 18 fois plus faible qu'un σ constant ;
- GARCH filtré produit une VaR validée par les tests de Kupiec et de Christoffersen, et une Expected Shortfall à 97,5 %, la mesure de Bâle, validée par ceux de Du et Escanciano ;
- la simulation de couverture chiffre ce que coûtent la discrétisation et la mauvaise volatilité ;
- la démographie et le SCR montrent que, pour un assureur, le risque financier non diversifiable dicte le capital.

**Limites qui subsistent :**
- les options SPY sont américaines (Longstaff & Schwartz 2001 serait l'extension naturelle) ;
- les taux et les dividendes sont supposés constants ;
- Heston n'est calibré qu'à une date, avec des paramètres extrêmes ;
- les risques démographiques systématiques (table, longévité, rachat massif) et la marge de risque ne sont pas modélisés ;
- les rachats sont statiques ;
- le modèle ne comporte pas de sauts.

---

## Bibliographie

Toutes les références ont été vérifiées en ligne (DOI via Crossref, page de l'éditeur ou catalogue de bibliothèque) : auteurs, année, revue, volume et pages.

- Acerbi, C. & Tasche, D. (2002). On the coherence of expected shortfall. *Journal of Banking & Finance*, 26(7), 1487–1503.
- Albrecher, H., Mayer, P., Schoutens, W. & Tistaert, J. (2007). The little Heston trap. *Wilmott Magazine*, janvier 2007, 83–92.
- Andersen, L. (2008). Simple and efficient simulation of the Heston stochastic volatility model. *Journal of Computational Finance*, 11(3), 1–42.
- Artzner, P., Delbaen, F., Eber, J.-M. & Heath, D. (1999). Coherent measures of risk. *Mathematical Finance*, 9(3), 203–228.
- Barone-Adesi, G., Giannopoulos, K. & Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*, 19(5), 583–602.
- Basel Committee on Banking Supervision (2019). *Minimum capital requirements for market risk*. Bank for International Settlements, janvier 2019 (MAR33.3 : ES à 97,5 %).
- Bates, D. S. (1996). Jumps and stochastic volatility: Exchange rate processes implicit in Deutsche Mark options. *Review of Financial Studies*, 9(1), 69–107.
- Black, F. & Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy*, 81(3), 637–654.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Bollerslev, T. & Wooldridge, J. M. (1992). Quasi-maximum likelihood estimation and inference in dynamic models with time-varying covariances. *Econometric Reviews*, 11(2), 143–172.
- Boyle, P. P. (1977). Options: A Monte Carlo approach. *Journal of Financial Economics*, 4(3), 323–338.
- Boyle, P. P. & Emanuel, D. (1980). Discretely adjusted option hedges. *Journal of Financial Economics*, 8(3), 259–282.
- Boyle, P. P. & Hardy, M. R. (1997). Reserving for maturity guarantees: Two approaches. *Insurance: Mathematics and Economics*, 21(2), 113–127.
- Breeden, D. T. & Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. *Journal of Business*, 51(4), 621–651.
- Brennan, M. J. & Schwartz, E. S. (1976). The pricing of equity-linked life insurance policies with an asset value guarantee. *Journal of Financial Economics*, 3(3), 195–213.
- Broadie, M. & Glasserman, P. (1996). Estimating security price derivatives using simulation. *Management Science*, 42(2), 269–285.
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862.
- Commission européenne (2015). Règlement délégué (UE) 2015/35 complétant la directive 2009/138/CE (Solvabilité II), art. 169 (risque sur actions) et 172 (ajustement symétrique).
- Dickson, D. C. M., Hardy, M. R. & Waters, H. R. (2013). *Actuarial Mathematics for Life Contingent Risks*, 2e éd. Cambridge University Press. Loi de Makeham de l'exemple 3.13 (A = 0,00022 ; B = 2,7·10⁻⁶ ; c = 1,124).
- Delbaen, F. & Schachermayer, W. (1994). A general version of the fundamental theorem of asset pricing. *Mathematische Annalen*, 300(1), 463–520.
- Du, Z. & Escanciano, J. C. (2017). Backtesting expected shortfall: Accounting for tail risk. *Management Science*, 63(4), 940–958.
- Dupire, B. (1994). Pricing with a smile. *Risk*, 7(1), 18–20.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987–1007.
- Gatheral, J. (2006). *The Volatility Surface: A Practitioner's Guide*. Wiley.
- Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.
- Glasserman, P. & Yao, D. D. (1992). Some guidelines and guarantees for common random numbers. *Management Science*, 38(6), 884–908.
- Hardy, M. R. (2003). *Investment Guarantees: Modeling and Risk Management for Equity-Linked Life Insurance*. Wiley.
- Harrison, J. M. & Kreps, D. M. (1979). Martingales and arbitrage in multiperiod securities markets. *Journal of Economic Theory*, 20(3), 381–408.
- Harrison, J. M. & Pliska, S. R. (1981). Martingales and stochastic integrals in the theory of continuous trading. *Stochastic Processes and their Applications*, 11(3), 215–260.
- Harrison, J. M. & Pliska, S. R. (1983). A stochastic calculus model of continuous trading: Complete markets. *Stochastic Processes and their Applications*, 15(3), 313–316.
- Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with applications to bond and currency options. *Review of Financial Studies*, 6(2), 327–343.
- Hull, J. C. (2021). *Options, Futures, and Other Derivatives*, 11e éd. Pearson.
- Jäckel, P. (2015). Let's be rational. *Wilmott*, 2015(75), 40–53.
- Kamal, M. & Derman, E. (1998). When you cannot hedge continuously: The corrections to Black-Scholes. *Goldman Sachs, Quantitative Strategies Research Notes* (éq. 1 : écart-type du P&L de couverture ≈ √(π/4)·σ·vega/√N). Version publiée : Correcting Black-Scholes, *Risk*, 12(1), 82–85, 1999.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3, 73–84.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*, 17(3), 1217–1241.
- Lamberton, D. & Lapeyre, B. (2012). *Introduction au calcul stochastique appliqué à la finance*, 3e éd. Ellipses.
- Leland, H. E. (1985). Option pricing and replication with transactions costs. *Journal of Finance*, 40(5), 1283–1301.
- Longstaff, F. A. & Schwartz, E. S. (2001). Valuing American options by simulation: A simple least-squares approach. *Review of Financial Studies*, 14(1), 113–147.
- Merton, R. C. (1973). Theory of rational option pricing. *Bell Journal of Economics and Management Science*, 4(1), 141–183.
- Rubinstein, M. (1994). Implied binomial trees. *Journal of Finance*, 49(3), 771–818.
- Shreve, S. E. (2004). *Stochastic Calculus for Finance II: Continuous-Time Models*. Springer.
- Talay, D. & Tubaro, L. (1990). Expansion of the global error for numerical schemes solving stochastic differential equations. *Stochastic Analysis and Applications*, 8(4), 483–509.
