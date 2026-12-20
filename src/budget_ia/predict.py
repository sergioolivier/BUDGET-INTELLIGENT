# Prédiction de fin de mois et détection des dépenses anormales.
import calendar

import numpy as np


def jours_dans_mois(month):
    y, m = map(int, month.split("-"))
    return calendar.monthrange(y, m)[1]


def predict_month_end(daily, month, jour_courant, historique_mensuel=None):
    """Estime combien j'aurai dépensé à la fin du mois.

    Au début, je fais une règle de trois : dépenses cumulées / jours écoulés
    * nombre de jours du mois. Avec seulement 15 jours de données, une vraie
    régression ne serait pas fiable.
    Si j'ai au moins 3 mois d'historique, je mélange avec la moyenne des mois
    passés. Plus on avance dans le mois, plus la projection compte.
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
    """Dit si 'valeur' est anormalement haute par rapport à l'habitude.

    z = (valeur - moyenne) / écart-type. Si z dépasse 2, on lève une alerte.
    Retourne (alerte, z, moyenne, écart-type).
    """
    arr = np.asarray(valeurs_historiques, dtype=float)
    if len(arr) < 5:
        return False, None, None, None  # trop peu de données pour juger
    mu, sigma = arr.mean(), arr.std(ddof=1)
    if sigma == 0:
        # toutes les valeurs sont identiques, z n'existe pas
        return bool(valeur > mu), None, float(mu), float(sigma)
    z = (valeur - mu) / sigma
    return bool(z > seuil), float(z), float(mu), float(sigma)
