# Budget Intelligent

Un petit outil en ligne de commande pour suivre mes dépenses en Ariary et ne pas être surpris en fin de mois.

Je l'ai fait pour deux raisons. D'abord parce que j'en avais besoin : en tant qu'étudiant, je veux savoir où part mon argent. Ensuite pour mettre ensemble ce que j'apprends en L2 Physique et Applications : un peu de SQL, du machine learning, des statistiques et de l'optimisation linéaire.

## Ce que fait le programme

Tu ajoutes une dépense, par exemple `"Taxi-be Analakely" 800`, et le programme :

1. la range dans une base SQLite ;
2. devine sa catégorie tout seul (Transport, Alimentation, Communication, Loisirs...) ;
3. prévoit combien tu auras dépensé à la fin du mois, et te prévient si une catégorie dérape ;
4. calcule combien tu peux dépenser par jour dans chaque catégorie pour atteindre ton objectif d'épargne.

## Exemple

```
=== Tableau de bord 2026-12 (jour 20/31) ===
Dépenses cumulées : 139 200 Ar
  - Alimentation: 67 700 Ar
  - Loisirs: 53 600 Ar
  - Transport: 14 500 Ar
  - Communication: 3 400 Ar
Prédiction fin de mois : 201 592 Ar
  Dans le budget de 350 000 Ar (marge 148 408 Ar)
--- Plan d'action (optimisation linéaire) ---
Budget restant : 210 800 Ar sur 11 jours
Alimentation max/jour : 7 000 Ar
Transport/jour : 1 500 Ar
Loisirs max/jour : 3 000 Ar
Épargne atteinte : 84 300 Ar
```

(Les données de cet exemple sont générées par la commande `seed`.)

## Comment ça marche

| Étape | Fichier | Technique |
|---|---|---|
| Stockage | `db.py` | SQLite, requêtes `SUM` et `GROUP BY` |
| Tri automatique | `classifier.py` | TF-IDF + Naive Bayes (scikit-learn) |
| Prédiction et alertes | `predict.py` | projection linéaire, Z-score |
| Optimisation | `optimize.py` | programmation linéaire (`scipy.optimize.linprog`) |

### Le tri automatique

Le texte du libellé est transformé en vecteurs avec TF-IDF, puis un classifieur Naive Bayes choisit la catégorie. Le problème, c'est qu'un modèle ne peut rien faire sans exemples. Tant qu'il y a moins de 30 dépenses déjà classées, le programme utilise donc de simples règles par mots-clés (par exemple "taxi" donne Transport). Le modèle prend la main ensuite. Si sa confiance est sous 50 %, le programme te le dit.

### La prédiction de fin de mois

Au début, je fais une projection simple : dépenses cumulées / jours écoulés * jours du mois. Une vraie régression sur 15 jours de données ne serait pas fiable. Quand l'historique atteint 3 mois, la projection est mélangée avec la moyenne des mois passés.

### L'alerte Z-score

Pour chaque catégorie, on calcule la moyenne (mu) et l'écart-type (sigma) des dépenses journalières. Si la moyenne des 7 derniers jours dépasse mu + 2 sigma, le programme affiche une alerte. Il faut au moins 5 points d'historique, sinon l'alerte reste silencieuse.

### L'optimisation

On cherche à maximiser le confort (alimentation et loisirs) tout en garantissant l'épargne voulue. Sur les jours restants, avec x1 l'alimentation, x2 le transport, x3 les loisirs et E l'épargne :

```
maximiser   a*x1 + l*x3
sous        x1 + x2 + x3 + E = budget restant
            min_alim <= x1 <= max_alim
            x2 = transport fixe
            0 <= x3 <= plafond loisirs
            E >= épargne cible
```

Le surplus éventuel va automatiquement dans l'épargne. Si les minimums vitaux plus l'épargne cible dépassent le budget, le programme répond que c'est impossible au lieu d'inventer un plan.

## Installation

```bash
git clone https://github.com/sergioolivier/budget-intelligent.git
cd budget-intelligent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

## Utilisation

```bash
python -m budget_ia seed                                    # données de démonstration
python -m budget_ia add "Déjeuner université" 3500          # catégorie devinée
python -m budget_ia add "Cinéma" 8000 --categorie Loisirs   # catégorie manuelle
python -m budget_ia dashboard --budget 350000 --epargne 30000
```

Options utiles du tableau de bord : `--min-alimentation`, `--max-alimentation`, `--min-transport`, `--max-loisirs` (montants par jour).

## Tests

```bash
pytest
```

Les tests couvrent la base de données, le classifieur, la projection, le Z-score et l'optimisation (y compris le cas impossible).

## Structure du projet

```
budget-intelligent/
  src/budget_ia/
    db.py
    classifier.py
    predict.py
    optimize.py
    cli.py
  tests/
  requirements.txt
```

## Limites et suite

- Les données de démonstration sont fictives. Le modèle sera plus utile avec mes vraies dépenses.
- Le Naive Bayes est un choix simple. J'aimerais le comparer à une régression logistique avec de la validation croisée.
- Idées suivantes : import des relevés Mobile Money, export CSV, petite interface web.

## Auteur

Sergio Olivier, étudiant en L2 Physique et Applications, Université d'Antananarivo. Je vise des études d'ingénieur en électronique et systèmes embarqués.
