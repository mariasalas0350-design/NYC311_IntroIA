# DEL REPOSITORIO DEL MAESTRO, ESTO LO VAMOS A MODIFICAR DESPUÉS.



# PARA EL USUARIO

from src.io import Dataset
from src.evaluation import ModelEvaluation
from src.preprocessor import build_preprocessor
from sklearn.base import clone

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from pathlib import Path
import pandas as pd

from sklearn.model_selection import ParameterGrid
from src.config import SEED, PRIMARY_METRIC
from src.train_test_split import make_temporal_splits


def get_models(seed=SEED):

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

    data = Dataset(seed=SEED, num_samples=None)
    df, X, y = data.load_all()

    cv_splits, final_split = make_temporal_splits(df)

    ev = ModelEvaluation(X=X, y=y, cv_splits=cv_splits)

    all_results = []
    best_score = -1
    best_model = None
    best_name = None
    best_params = None

    for name, (model, param_grid) in get_models().items():

        for params in ParameterGrid(param_grid):

            print(f"\nModelo: {name}")
            print(f"Parametros: {params}")

            pipeline = Pipeline([
                ("preprocessor", build_preprocessor()),
                ("model", model)
            ])

            pipeline.set_params(**params)

            results = ev.evaluate_model(pipeline)

            results["model"] = name
            results["params"] = str(params)

            all_results.append(results)

            score = results[PRIMARY_METRIC].mean()

            print(f"F1 macro promedio: {score:.4f}")

            if score > best_score:
                best_score = score
                best_model = clone(pipeline)
                best_name = name
                best_params = params

    # Guardar resultados de validacion
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    cv_results = pd.concat(all_results, ignore_index=True)

    cv_results.to_csv(
        results_dir / "validation_results.csv",
        index=False
    )

    # Resumen de cada configuracion
    summary = cv_results.groupby(
        ["model", "params"], as_index=False
    )[
        ["accuracy", "precision", "recall", "f1", "f1_macro"]
    ].mean()

    summary = summary.sort_values(
        PRIMARY_METRIC, ascending=False
    )

    summary.to_csv(
        results_dir / "model_comparison.csv",
        index=False
    )

    print("\nMejor modelo:", best_name)
    print("Mejores parametros:", best_params)
    print("F1 macro promedio:", best_score)

    # Evaluacion final del modelo ganador
    metrics, matrix = ev.evaluate_final(
        best_model, final_split
    )

    final_results = pd.DataFrame([{
        "model": best_name,
        "params": str(best_params),
        **metrics
    }])

    final_results.to_csv(
        results_dir / "final_results.csv",
        index=False
    )

    pd.DataFrame(
        matrix,
        index=["Real_0", "Real_1"],
        columns=["Predicho_0", "Predicho_1"]
    ).to_csv(results_dir / "confusion_matrix.csv")

    print("\nResultados finales:")
    print(final_results.to_string(index=False))

    print("\nMatriz de confusion:")
    print(matrix)
if __name__ == "__main__":
    train()