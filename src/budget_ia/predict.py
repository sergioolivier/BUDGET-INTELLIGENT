"""Brique 3 : prédiction de fin de mois et détection de dérapage (Z-score)."""
import calendar
from datetime import date

import numpy as np


def jours_dans_mois(month):
    y, m = map(int, month.split("-"))
    return calendar.monthrange(y, m)[1]


def predict_month_end(daily, month, jour_courant, historique_mensuel=None):
    """Projette le total de fin de mois.

    - Peu de jours observés : projection linéaire (cumul / jours écoulés * jours du mois).
    - Historique disponible (>= 3 mois) : on mélange avec la moyenne historique,
      avec un poids croissant pour le mois en cours au fil des jours.
    """
    n = jours_dans_mois(month)
    cumul = float(sum(daily.values()))
    if jour_courant <= 0:
        return cumul
    projection = cumul / jour_courant * n
    if historique_mensuel and len(historique_mensuel) >= 3:
        moyenne_hist = float(np.mean(historique_mensuel))
        poids = jour_courant / n
        projection = poids * projection + (1 - poids) * moyenne_hist
    return projection


def zscore_alert(valeurs_historiques, valeur, seuil=2.0):
    """Alerte si valeur > mu + seuil * sigma. Retourne (alerte, z, mu, sigma)."""
    arr = np.asarray(valeurs_historiques, dtype=float)
    if len(arr) < 5:
        return False, None, None, None  # pas assez d'historique
    mu, sigma = arr.mean(), arr.std(ddof=1)
    if sigma == 0:
        return bool(valeur > mu), None, float(mu), float(sigma)
    z = (valeur - mu) / sigma
    return bool(z > seuil), float(z), float(mu), float(sigma)
