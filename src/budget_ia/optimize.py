"""Brique 4 : optimisation du budget restant (programmation linéaire, SciPy).

Variables sur la période restante : x1 (alimentation), x2 (transport),
x3 (loisirs), E (épargne).

Maximiser   confort = w_a * x1 + w_l * x3
Sous        x1 + x2 + x3 + E = budget_restant
            min_alimentation <= x1 <= max_alimentation
            x2 = min_transport (coût fixe)
            0 <= x3 <= plafond_loisirs
            E >= epargne_cible

L'objectif d'épargne est donc garanti, et le reste du budget est réparti pour
maximiser le confort (alimentation au-dessus du minimum + loisirs).
"""
from scipy.optimize import linprog


def optimize_budget(budget_restant, jours_restants, min_alimentation,
                    min_transport, plafond_loisirs, epargne_cible=0.0,
                    max_alimentation=None, poids_alimentation=1.0,
                    poids_loisirs=0.8):
    if jours_restants <= 0:
        raise ValueError("jours_restants doit être > 0")
    c = [-poids_alimentation, 0, -poids_loisirs, -0.01]  # surplus -> épargne  # on minimise -confort
    A_eq = [[1, 1, 1, 1]]
    b_eq = [budget_restant]
    bounds = [
        (min_alimentation, max_alimentation),
        (min_transport, min_transport),  # coût fixe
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
