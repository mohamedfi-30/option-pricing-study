"""Pricing d'options européennes : Black-Scholes-Merton vs Monte-Carlo.

Modules :
    black_scholes  formules fermées, Grecques, volatilité implicite
    monte_carlo    simulation du MBG sous Q, réduction de variance
    greeks_mc      Grecques par différences finies (CRN), pathwise, ratio de vraisemblance
    estimation     volatilité historique et intervalles de confiance, tests de normalité
    benchmarks     études de convergence, couverture, biais d'Euler, test de martingale
    data_loader    snapshot de marché (yfinance, FRED), nettoyage, calibration
    actuarial      garantie à l'échéance d'un contrat en unités de compte
"""
