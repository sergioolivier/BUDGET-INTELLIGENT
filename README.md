# Budget IA

Gestionnaire de budget personnel en ligne de commande (montants en Ariary) qui combine **SQL, machine learning, statistiques et optimisation linéaire**.

```
Dépenses ➔ 1. SQLite ➔ 2. Classification (TF-IDF + Naive Bayes) ➔ 3. Prédiction + Z-score ➔ 4. Optimisation (SciPy linprog)
```

## Les 4 briques

| Brique | Fichier | Technique |
|---|---|---|
| Stockage | `db.py` | SQLite, requêtes `SUM` / `GROUP BY` |
| Tri automatique | `classifier.py` | TF-IDF + Naive Bayes, règles par mots-clés au démarrage |
| Prédiction et alertes | `predict.py` | projection linéaire de fin de mois, Z-score (alerte si x > μ + 2σ) |
| Optimisation | `optimize.py` | programmation linéaire (`scipy.optimize.linprog`) |

### Modèle mathématique de l'optimisation

Variables sur la période restante : x₁ alimentation, x₂ transport, x₃ loisirs, E épargne.

- Maximiser : w_a·x₁ + w_l·x₃ (confort)
- Sous : x₁ + x₂ + x₃ + E = budget restant
- x₁ ∈ [min, max], x₂ = transport fixe, 0 ≤ x₃ ≤ plafond loisirs, E ≥ épargne cible

L'objectif d'épargne est garanti ; le reste du budget maximise le confort.

## Choix de conception

- **Démarrage à froid** : sous 30 dépenses étiquetées, le classifieur utilise des règles par mots-clés ; le modèle ML prend le relais ensuite.
- **Prédiction** : projection linéaire (cumul / jours écoulés × jours du mois), mélangée à la moyenne historique dès 3 mois de données.
- **Z-score** : désactivé tant que l'historique est trop court (moins de 5 points).

## Installation

```bash
git clone https://github.com/sergioolivier/budget-ia.git
cd budget-ia
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

## Utilisation

```bash
python -m budget_ia seed                                   # données de démonstration
python -m budget_ia add "Déjeuner université" 3500         # catégorie détectée automatiquement
python -m budget_ia add "Cinéma" 8000 --categorie Loisirs  # catégorie manuelle
python -m budget_ia dashboard --budget 350000 --epargne 30000
```

## Tests

```bash
pytest
```

## Pistes d'amélioration

- Export CSV et import des relevés Mobile Money
- Interface web (Flask ou Streamlit)
- Comparaison de modèles (régression logistique, Random Forest) par validation croisée
