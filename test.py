
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# Chargement
train_data = pd.read_csv("./data/data_train.csv")

X = train_data["X"].fillna("").astype(str)

Y = train_data["Y"].replace({
    1: "negative",
    2: "negative",
    3: "positive",
    4: "positive",
    5: "positive"
})

# Séparation des données
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.9,
    random_state=42,
    stratify=Y
)

# Pipeline
modele = Pipeline([
    ("tfidf", TfidfVectorizer(
        sublinear_tf=True
    )),
    ("knn", KNeighborsClassifier(
        algorithm="brute"
    ))
])

# Paramètres à tester
parametres = {
    "tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)],
    "tfidf__min_df": [1, 2, 3],
    "knn__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["cosine", "euclidean"]
}

# Recherche des meilleurs paramètres
grid = GridSearchCV(
    modele,
    parametres,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, Y_train)

# Meilleur modèle
meilleur_modele = grid.best_estimator_

# Évaluation sur les données de test
predictions = meilleur_modele.predict(X_test)

print("\nMeilleurs paramètres :")
print(grid.best_params_)

print("\nMeilleur score en validation :")
print(grid.best_score_)

print("\nAccuracy sur test :")
print(accuracy_score(Y_test, predictions))

print("\nRapport de classification :")
print(classification_report(Y_test, predictions))
