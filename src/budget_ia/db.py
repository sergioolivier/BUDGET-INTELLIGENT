# Tout ce qui touche à la base SQLite.
import sqlite3
from datetime import date

# Une seule table suffit : une ligne = une dépense.
# categorie peut être vide, on la remplit après avec le classifieur.
SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    libelle TEXT NOT NULL,
    montant REAL NOT NULL CHECK (montant > 0),
    categorie TEXT
);
"""


def connect(path="budget.db"):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row  # pour lire les colonnes par leur nom
    conn.execute(SCHEMA)
    return conn


def add_transaction(conn, libelle, montant, categorie=None, jour=None):
    jour = jour or date.today().isoformat()
    cur = conn.execute(
        "INSERT INTO transactions (date, libelle, montant, categorie) VALUES (?, ?, ?, ?)",
        (jour, libelle, montant, categorie),
    )
    conn.commit()
    return cur.lastrowid


def total_by_category(conn, month):
    """Total dépensé par catégorie pour un mois (format 'YYYY-MM')."""
    rows = conn.execute(
        "SELECT categorie, SUM(montant) AS total FROM transactions "
        "WHERE substr(date, 1, 7) = ? GROUP BY categorie ORDER BY total DESC",
        (month,),
    ).fetchall()
    return {r["categorie"]: r["total"] for r in rows}


def total_by_weekday(conn):
    """Total par jour de la semaine. Attention : en SQLite, 0 = dimanche."""
    rows = conn.execute(
        "SELECT strftime('%w', date) AS jour, SUM(montant) AS total "
        "FROM transactions GROUP BY jour ORDER BY jour"
    ).fetchall()
    return {int(r["jour"]): r["total"] for r in rows}


def daily_totals(conn, month, categorie=None):
    """Ce qui a été dépensé chaque jour du mois, éventuellement pour une seule catégorie."""
    sql = ("SELECT date, SUM(montant) AS total FROM transactions "
           "WHERE substr(date, 1, 7) = ?")
    params = [month]
    if categorie:
        sql += " AND categorie = ?"
        params.append(categorie)
    sql += " GROUP BY date ORDER BY date"
    return {r["date"]: r["total"] for r in conn.execute(sql, params).fetchall()}


def labeled_transactions(conn):
    """Les dépenses déjà classées : c'est avec elles que le modèle apprend."""
    rows = conn.execute(
        "SELECT libelle, categorie FROM transactions WHERE categorie IS NOT NULL"
    ).fetchall()
    return [r["libelle"] for r in rows], [r["categorie"] for r in rows]
