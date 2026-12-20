# Interface en ligne de commande. Exemples :
#   python -m budget_ia add "Déjeuner université" 3500
#   python -m budget_ia dashboard --budget 350000 --epargne 30000
#   python -m budget_ia seed
import argparse
import random
from datetime import date, timedelta

from . import db
from .classifier import Classifier
from .optimize import optimize_budget
from .predict import jours_dans_mois, predict_month_end, zscore_alert

DB_PATH = "budget.db"


def fmt(x):
    return f"{x:,.0f}".replace(",", " ") + " Ar"


def cmd_add(args):
    conn = db.connect(args.db)
    categorie = args.categorie
    info = ""
    if categorie is None:
        clf = Classifier().fit(*db.labeled_transactions(conn))
        categorie, conf, methode = clf.predict(args.libelle)
        info = f" (auto: {methode}, confiance {conf:.0%})"
        if conf < 0.5:
            info += " -- confiance faible, vérifie avec --categorie"
    db.add_transaction(conn, args.libelle, args.montant, categorie, args.date)
    print(f"Ajouté : {args.libelle} {fmt(args.montant)} -> {categorie}{info}")


def cmd_dashboard(args):
    conn = db.connect(args.db)
    today = date.fromisoformat(args.date) if args.date else date.today()
    month = today.strftime("%Y-%m")
    n_jours = jours_dans_mois(month)
    par_cat = db.total_by_category(conn, month)
    daily = db.daily_totals(conn, month)
    cumul = sum(par_cat.values())

    # Total de chaque mois précédent, utile pour la prédiction
    rows = conn.execute(
        "SELECT substr(date,1,7) AS m, SUM(montant) AS t FROM transactions "
        "WHERE substr(date,1,7) < ? GROUP BY m", (month,)).fetchall()
    hist = [r["t"] for r in rows]

    prevu = predict_month_end(daily, month, today.day, hist)
    print(f"=== Tableau de bord {month} (jour {today.day}/{n_jours}) ===")
    print(f"Dépenses cumulées : {fmt(cumul)}")
    for cat, tot in par_cat.items():
        print(f"  - {cat}: {fmt(tot)}")
    print(f"Prédiction fin de mois : {fmt(prevu)}")
    if args.budget:
        ecart = prevu - args.budget
        if ecart > 0:
            print(f"  Risque de dépassement : {fmt(ecart)} au-dessus du budget de {fmt(args.budget)}")
        else:
            print(f"  Dans le budget de {fmt(args.budget)} (marge {fmt(-ecart)})")

    # Alerte si la moyenne des 7 derniers jours est anormale pour une catégorie
    semaine_debut = (today - timedelta(days=6)).isoformat()
    for cat in par_cat:
        hist_j = [v for d, v in db.daily_totals(conn, month, cat).items() if d < semaine_debut]
        recent = sum(v for d, v in db.daily_totals(conn, month, cat).items() if d >= semaine_debut)
        if hist_j:
            alerte, z, mu, sigma = zscore_alert(hist_j, recent / 7)
            if alerte:
                print(f"ALERTE {cat}: moyenne récente {fmt(recent / 7)}/jour vs normale {fmt(mu)} (z={z:.1f})")

    if args.budget and args.epargne is not None:
        restant = args.budget - cumul
        jours = n_jours - today.day
        if jours > 0:
            plan = optimize_budget(
                budget_restant=restant, jours_restants=jours,
                min_alimentation=args.min_alimentation * jours,
                max_alimentation=args.max_alimentation * jours,
                min_transport=args.min_transport * jours,
                plafond_loisirs=args.max_loisirs * jours,
                epargne_cible=args.epargne,
            )
            print("--- Plan d'action (optimisation linéaire) ---")
            if not plan["faisable"]:
                print(plan["message"])
            else:
                print(f"Budget restant : {fmt(restant)} sur {jours} jours")
                print(f"Alimentation max/jour : {fmt(plan['alimentation_jour'])}")
                print(f"Transport/jour : {fmt(plan['transport_jour'])}")
                print(f"Loisirs max/jour : {fmt(plan['loisirs_jour'])}")
                print(f"Épargne atteinte : {fmt(plan['epargne'])}")


def cmd_seed(args):
    """Crée 3 mois de fausses dépenses pour tester le programme."""
    rng = random.Random(42)
    conn = db.connect(args.db)
    modeles = {
        "Alimentation": (["Déjeuner université", "Riz marché", "Dîner", "Pain gouter"], 3500, 1200),
        "Transport": (["Taxi-be Analakely", "Bus Ankatso", "Taxi-be Antsakaviro"], 800, 200),
        "Communication": (["Recharge crédit tel", "Forfait internet"], 2000, 800),
        "Loisirs": (["Sortie cinéma", "Sortie bar"], 8000, 3000),
    }
    today = date.today()
    for delta in range(90, 0, -1):
        jour = today - timedelta(days=delta)
        for cat, (libs, moy, ecart) in modeles.items():
            if cat == "Loisirs" and jour.weekday() < 5 and rng.random() > 0.1:
                continue
            if cat == "Communication" and rng.random() > 0.2:
                continue
            montant = max(300, round(rng.gauss(moy, ecart), -2))
            db.add_transaction(conn, rng.choice(libs), montant, cat, jour.isoformat())
    print("Données de démonstration ajoutées (90 jours).")


def build_parser():
    p = argparse.ArgumentParser(prog="budget_ia", description="Gestionnaire de budget IA")
    p.add_argument("--db", default=DB_PATH)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="Ajouter une dépense")
    a.add_argument("libelle")
    a.add_argument("montant", type=float)
    a.add_argument("--categorie")
    a.add_argument("--date")
    a.set_defaults(func=cmd_add)

    d = sub.add_parser("dashboard", help="Tableau de bord")
    d.add_argument("--budget", type=float)
    d.add_argument("--epargne", type=float)
    d.add_argument("--date")
    d.add_argument("--min-alimentation", type=float, default=4000, help="minimum vital / jour")
    d.add_argument("--max-alimentation", type=float, default=7000, help="plafond alimentation / jour")
    d.add_argument("--min-transport", type=float, default=1500, help="transport fixe / jour")
    d.add_argument("--max-loisirs", type=float, default=3000, help="plafond loisirs / jour")
    d.set_defaults(func=cmd_dashboard)

    s = sub.add_parser("seed", help="Données de démonstration")
    s.set_defaults(func=cmd_seed)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)
