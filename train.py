# DEL REPOSITORIO DEL MAESTRO, ESTO LO VAMOS A MODIFICAR DESPUÉS.



# PARA EL USUARIO

from src.io import Dataset
from src.evaluation import ModelEvaluation
from src.preprocessor import build_preprocessor

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


def get_models(seed=43):

    models = {
        "Baseline": (
            DummyClassifier(strategy="most_frequent"),
            {}
        ),

        "Regresion logistica": (
            LogisticRegression(max_iter=1000, random_state=seed),
            {
                "model__C": [0.1, 1, 10]
            }
        ),

        "Bosque aleatorio": (
            RandomForestClassifier(random_state=seed, n_jobs=-1),
            {
                "model__n_estimators": [50, 100],
                "model__max_depth": [10, 20]
            }
        ),

        "SVM": (
            SVC(kernel="rbf"),
            {
                "model__C": [0.1, 1]
            }
        ),

        "KNN": (
            KNeighborsClassifier(n_jobs=-1),
            {
                "model__n_neighbors": [3, 5, 9]
            }
        )
    }

    return models


def train():

    data = Dataset(seed=43, num_samples=None)
    X, y = data.load_xy()

    pipeline_lr = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000))
        ]
    )

    ev = ModelEvaluation(X=X, y=y)
    ev.evaluate_model(model=pipeline_lr)


if __name__ == "__main__":
    train()