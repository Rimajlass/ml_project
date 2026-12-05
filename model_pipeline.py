"""Fonctions modularisées du pipeline de prédiction du churn bancaire."""

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent
MLFLOW_TRACKING_URI = f"sqlite:///{PROJECT_DIR / 'mlflow.db'}"
MLFLOW_EXPERIMENT = "churn-bancaire"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

TARGET = "Exited"
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
CATEGORICAL_COLUMNS = ["Geography", "Gender"]
CATEGORIES = {
    "Geography": ["France", "Germany", "Spain"],
    "Gender": ["Female", "Male"],
}


def prepare_data(csv_path, test_size=0.2, random_state=42):
    """Charge le CSV, nettoie les colonnes et découpe les données en train/test.

    Args:
        csv_path: chemin vers le fichier CSV.
        test_size: proportion des données réservée au test.
        random_state: graine pour un découpage reproductible.

    Returns:
        Tuple (X_train, X_test, y_train, y_test).

    Raises:
        ValueError: si le jeu de données contient des valeurs manquantes.
    """
    df = pd.read_csv(csv_path)
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    if df.isnull().sum().sum() > 0:
        raise ValueError("Valeurs manquantes détectées dans les données")

    df = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, drop_first=True, dtype=int)
    features = df.drop(columns=[TARGET])
    target = df[TARGET]

    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un modèle et enregistre le run dans MLflow.

    Args:
        X_train: caractéristiques d'entraînement.
        y_train: cibles d'entraînement.
        n_estimators: nombre d'arbres de la forêt.
        random_state: graine pour la reproductibilité.

    Returns:
        Le modèle entraîné.
    """
    with mlflow.start_run(run_name="random-forest") as run:
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state
        )
        model.fit(X_train, y_train)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.log_metric("train_rows", len(X_train))
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        print(f"Run MLflow enregistré : {run.info.run_id}")
    return model


def evaluate_model(model, X_test, y_test):
    """Calcule les métriques du modèle sur le jeu de test.

    Les métriques sont aussi enregistrées dans le run actif, s'il existe.

    Args:
        model: modèle entraîné.
        X_test: caractéristiques de test.
        y_test: cibles de test.

    Returns:
        Dictionnaire des métriques (accuracy, precision, recall, f1).
    """
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
    }
    if mlflow.active_run() is not None:
        mlflow.log_metrics(metrics)
    return metrics


def save_model(model, path):
    """Sauvegarde le modèle avec joblib, en créant le dossier si besoin.

    Args:
        model: modèle à sauvegarder.
        path: chemin du fichier de sortie.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    """Charge un modèle sauvegardé avec joblib.

    Args:
        path: chemin du fichier du modèle.

    Returns:
        Le modèle chargé.
    """
    return joblib.load(path)


def predict_churn(model, customer_data):
    """Prédit le churn d'un client à partir de ses données brutes.

    Args:
        model: modèle entraîné.
        customer_data: dictionnaire des caractéristiques brutes du client.

    Returns:
        Tuple (prediction, probabilite) : 1 si le client va partir, sinon 0.
    """
    df = pd.DataFrame([customer_data])
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    for column, categories in CATEGORIES.items():
        df[column] = pd.Categorical(df[column], categories=categories)
    df = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, drop_first=True, dtype=int)
    df = df.reindex(columns=model.feature_names_in_, fill_value=0)

    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])
    return prediction, probability


def train_and_evaluate(
    X_train, y_train, X_test, y_test, n_estimators=100, random_state=42
):
    """Entraîne, évalue et enregistre le tout dans un seul run MLflow.

    Args:
        X_train: caractéristiques d'entraînement.
        y_train: cibles d'entraînement.
        X_test: caractéristiques de test.
        y_test: cibles de test.
        n_estimators: nombre d'arbres de la forêt.
        random_state: graine pour la reproductibilité.

    Returns:
        Tuple (modele, metriques).
    """
    with mlflow.start_run(run_name="random-forest") as run:
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state
        )
        model.fit(X_train, y_train)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.log_metric("train_rows", len(X_train))
        metrics = evaluate_model(model, X_test, y_test)

        rapport = PROJECT_DIR / "models" / "metriques.json"
        rapport.parent.mkdir(parents=True, exist_ok=True)
        rapport.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(rapport), artifact_path="rapports")
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        print(f"Run MLflow enregistré : {run.info.run_id}")
    return model, metrics
