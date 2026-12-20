"""Brique 2 : classification automatique des libellés (TF-IDF + Naive Bayes).

Démarrage à froid : tant qu'il y a trop peu d'exemples, on utilise des règles
par mots-clés. Le modèle ML prend le relais ensuite.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

MIN_EXEMPLES = 30
MIN_CLASSES = 2

REGLES = {
    "Transport": ["taxi", "bus", "moto", "carburant", "essence", "pousse"],
    "Communication": ["recharge", "credit", "crédit", "tel", "internet", "forfait", "yas", "orange", "airtel"],
    "Alimentation": ["dejeuner", "déjeuner", "diner", "dîner", "repas", "riz", "marche", "marché", "pain", "gouter", "goûter", "restaurant"],
    "Loisirs": ["cinema", "cinéma", "sortie", "jeu", "bar", "concert", "netflix"],
    "Etudes": ["photocopie", "livre", "cours", "papeterie", "stylo"],
}


def classify_by_rules(libelle):
    texte = libelle.lower()
    for categorie, mots in REGLES.items():
        if any(m in texte for m in mots):
            return categorie
    return None


class Classifier:
    def __init__(self):
        self.model = None

    def fit(self, libelles, categories):
        if len(libelles) < MIN_EXEMPLES or len(set(categories)) < MIN_CLASSES:
            self.model = None
            return self
        self.model = make_pipeline(
            TfidfVectorizer(lowercase=True, ngram_range=(1, 2)),
            MultinomialNB(alpha=0.5),
        )
        self.model.fit(libelles, categories)
        return self

    def predict(self, libelle):
        """Retourne (catégorie, confiance entre 0 et 1, méthode)."""
        if self.model is not None:
            probas = self.model.predict_proba([libelle])[0]
            i = probas.argmax()
            return self.model.classes_[i], float(probas[i]), "ml"
        regle = classify_by_rules(libelle)
        if regle:
            return regle, 1.0, "regles"
        return "Autre", 0.0, "defaut"
