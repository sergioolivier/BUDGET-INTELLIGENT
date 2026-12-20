# Calcule combien je peux dépenser par jour pour atteindre mon épargne.
#
# C'est un problème de programmation linéaire. Sur les jours qui restent :
#   x1 = alimentation, x2 = transport, x3 = loisirs, E = épargne
#
#   on maximise    poids_a * x1 + poids_l * x3     (le confort)
#   avec           x1 + x2 + x3 + E = budget restant
#                  min_alimentation <= x1 <= max_alimentation
#                  x2 = transport fixe
#                  0 <= x3 <= plafond loisirs
#                  E >= épargne cible
from scipy.optimize import linprog


def optimize_budget(budget_restant, jours_restants, min_alimentation,
                    min_transport, plafond_loisirs, epargne_cible=0.0,
                    max_alimentation=None, poids_alimentation=1.0,
                    poids_loisirs=0.8):
    if jours_restants <= 0:
        raise ValueError("jours_restants doit être > 0")

    # linprog sait seulement minimiser, donc on met un signe moins devant le confort.
    # Le petit -0.01 sur E sert à ce que le surplus aille dans l'épargne.
    c = [-poids_alimentation, 0, -poids_loisirs, -0.01]
    A_eq = [[1, 1, 1, 1]]
    b_eq = [budget_restant]
    bounds = [
        (min_alimentation, max_alimentation),
        (min_transport, min_transport),  # le transport est un coût fixe
        (0, plafond_loisirs),
        (epargne_cible, None),
    ]
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return {
            "faisable": False,
            "message": "Impossible : les minimums + l'épargne cible dépassent le budget restant.",
        }
    x1, x2, x3, e = res.x
    return {
        "faisable": True,
        "epargne": float(e),
        "total_alimentation": float(x1),
        "total_transport": float(x2),
        "total_loisirs": float(x3),
        "alimentation_jour": float(x1 / jours_restants),
        "transport_jour": float(x2 / jours_restants),
        "loisirs_jour": float(x3 / jours_restants),
    }
