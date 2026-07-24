"""
Train and register a champion logistic regression model for
PIX fraud detection.
"""
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.sklearn import log_model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(
    file_path: str,
    target_column: str,
    drop_columns: list[str]
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    """
    Loads raw CSV dataset, removes identifier/metadata columns, performs a
        file_path (str): Relative or absolute file path to the raw dataset CSV.
        target_column (str): Name of the column representing the target
         binary label.
        drop_columns (List[str]): List of column names to exclude from
         model input.

    Returns:
        Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
            Scaled training features, scaled testing features,
            training target labels, and testing target labels.
    """
    print(f"Loading data from {file_path}...")
    df: pd.DataFrame = pd.read_csv(file_path, sep=None, engine='python')

    if target_column not in df.columns:
        raise KeyError(
            f"CRITICAL: '{target_column}' not found. "
            f"Found columns: {df.columns.tolist()}"
        )

    # Filter out columns that are not present in the dataframe to prevent
    #  KeyErrors
    existing_drop_cols: list[str] = [col for col in drop_columns
                                     if col in df.columns]
    df_clean: pd.DataFrame = df.drop(columns=existing_drop_cols)

    x: pd.DataFrame = df_clean.drop(columns=[target_column]).\
        select_dtypes(include=['number'])
    y: pd.Series = df_clean[target_column]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler: StandardScaler = StandardScaler()
    x_train_scaled: np.ndarray = scaler.fit_transform(x_train)
    x_test_scaled: np.ndarray = scaler.transform(x_test)

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_and_register_champion(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    tracking_uri: str,
    experiment_name: str,
    model_name: str
) -> dict[str, float]:
    """
    Trains a baseline Logistic Regression model, logs hyperparameters
    and metrics to MLflow, registers the model artifact, and assigns
    the '@champion' alias.

    Args:
        x_train (np.ndarray): Scaled training features.
        x_test (np.ndarray): Scaled testing features.
        y_train (pd.Series): Training target labels.
        y_test (pd.Series): Testing target labels.
        tracking_uri (str): Local or remote MLflow tracking server URI.
        experiment_name (str): MLflow experiment namespace.
        model_name (str): Registered model name in the MLflow Model Registry.

    Returns:
        Dict[str, float]: Dictionary containing computed evaluation metrics
         (accuracy, f1).
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    hyperparams: dict[str, Any] = {
        "max_iter": 1000,
        "solver": "lbfgs",
        "random_state": 42
    }

    with mlflow.start_run():
        print("Training Champion Model (Logistic Regression)...")
        model: LogisticRegression = LogisticRegression(**hyperparams)
        model.fit(x_train, y_train)

        predictions: np.ndarray = model.predict(x_test)
        acc: float = float(accuracy_score(y_test, predictions))
        f1: float = float(f1_score(y_test, predictions))

        # 1. Log Hyperparameters & Metrics
        mlflow.log_params(hyperparams)
        mlflow.log_param("model_architecture", "LogisticRegression")
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # 2. Log and Register Model Artifact
        print("Logging artifact and registering model...")
        model_info = log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=model_name
        )

        # 3. Apply Champion Alias
        client: MlflowClient = MlflowClient()
        client.set_registered_model_alias(
            name=model_name,
            alias="champion",
            version=str(model_info.registered_model_version)
        )

        print(f"Successfully registered Model Version \
              {model_info.registered_model_version} with '@champion' alias.")
        print(f"Metrics -> Accuracy: {acc:.4f} | F1-Score: {f1:.4f}")

        return {"accuracy": acc, "f1_score": f1}


def main() -> None:
    """Main execution pipeline."""
    dataset_path: str = "data/pix_fraud.csv"
    target_col: str = "Anomalia"
    ignore_cols: list[str] = [
        'EndToEndId', 'DataHora', 'Moeda',
        'Pagador_Nome', 'Pagador_CPF_CNPJ',
        'Recebedor_Nome', 'Recebedor_CPF_CNPJ'
    ]

    server_uri: str = "http://localhost:5000"
    exp_name: str = "PIX_Fraud_Detection"
    registered_model_name: str = "PIX_Fraud_Detection_Model"

    # All variables here are now scoped strictly inside main()
    x_train_scaled, x_test_scaled, y_train, y_test = load_and_preprocess_data(
        file_path=dataset_path,
        target_column=target_col,
        drop_columns=ignore_cols
    )

    train_and_register_champion(
        x_train=x_train_scaled,
        x_test=x_test_scaled,
        y_train=y_train,
        y_test=y_test,
        tracking_uri=server_uri,
        experiment_name=exp_name,
        model_name=registered_model_name
    )


if __name__ == "__main__":
    main()
