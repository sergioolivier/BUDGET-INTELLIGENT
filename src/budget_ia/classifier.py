# Devine la catégorie d'une dépense à partir de son libellé.
#
# Un modèle de ML ne marche pas sans exemples. Donc au début (moins de 30
# dépenses classées), je me contente de mots-clés. Quand il y a assez de
# données, le modèle prend le relais.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

MIN_EXEMPLES = 30
MIN_CLASSES = 2

# Liste à compléter au fur et à mesure selon mes habitudes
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
        # Pas assez de données : on laisse le modèle vide, predict() utilisera les règles
        if len(libelles) < MIN_EXEMPLES or len(set(categories)) < MIN_CLASSES:
            self.model = None
            return self
        # TF-IDF transforme le texte en nombres, Naive Bayes choisit la catégorie
        self.model = make_pipeline(
            TfidfVectorizer(lowercase=True, ngram_range=(1, 2)),
            MultinomialNB(alpha=0.5),
        )
        self.model.fit(libelles, categories)
        return self

    def predict(self, libelle):
        """Renvoie (catégorie, confiance entre 0 et 1, méthode utilisée)."""
        if self.model is not None:
            probas = self.model.predict_proba([libelle])[0]
            i = probas.argmax()
            return self.model.classes_[i], float(probas[i]), "ml"
        regle = classify_by_rules(libelle)
        if regle:
            return regle, 1.0, "regles"
        return "Autre", 0.0, "defaut"
