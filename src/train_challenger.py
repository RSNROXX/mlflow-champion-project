"""
Automated MLflow Challenger Pipeline.

Trains a Random Forest model, evaluates its F1-Score against the currently
deployed Champion model, and automatically promotes itself to the '@champion'
alias if it achieves a higher score.
"""
import mlflow
import mlflow.sklearn as mlflow_sklearn
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(
    file_path: str,
    target_column: str,
    drop_columns: list[str],
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    """Loads dataset, handles delimiters, and scales numeric features."""
    df: pd.DataFrame = pd.read_csv(file_path, sep=None, engine='python')

    if target_column not in df.columns:
        raise KeyError(f"CRITICAL: '{target_column}' not found.")

    existing_drop_cols: list[str] = [col for col in drop_columns
                                     if col in df.columns]
    df_clean: pd.DataFrame = df.drop(columns=existing_drop_cols)

    x: pd.DataFrame = df_clean.drop(
        columns=[target_column]).select_dtypes(include=['number'])
    y: pd.Series = df_clean[target_column]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler: StandardScaler = StandardScaler()
    x_train_scaled: np.ndarray = scaler.fit_transform(x_train)
    x_test_scaled: np.ndarray = scaler.transform(x_test)

    return x_train_scaled, x_test_scaled, y_train, y_test


def main() -> None:
    """
    Orchestrates the Challenger model training and promotion workflow.

    Loads data, trains a Random Forest model, compares its F1-score against
    the current Champion, and promotes it if performance is superior.
    """
    # 1. Configuration
    dataset_path: str = "data/pix_fraud.csv"
    target_col: str = "Anomalia"
    ignore_cols: list[str] = [
        'EndToEndId', 'DataHora', 'Moeda', 'Pagador_Nome',
        'Pagador_CPF_CNPJ', 'Recebedor_Nome', 'Recebedor_CPF_CNPJ'
    ]
    experiment_name: str = "PIX_Fraud_Detection"
    model_name: str = "PIX_Fraud_Detection_Model"

    # 2. Setup MLflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment(experiment_name)
    client: MlflowClient = MlflowClient()

    print("Loading data for Challenger model...")
    x_train_scaled, x_test_scaled, y_train, y_test = load_and_preprocess_data(
        file_path=dataset_path,
        target_column=target_col,
        drop_columns=ignore_cols
    )

    with mlflow.start_run(run_name="RandomForest_Challenger"):
        print("Training Challenger Model (Random Forest)...")
        # 'balanced' forces the model to penalize missed fraud cases heavily
        rf_model = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42)
        rf_model.fit(x_train_scaled, y_train)

        predictions = rf_model.predict(x_test_scaled)

        challenger_acc = accuracy_score(y_test, predictions)
        challenger_f1 = f1_score(y_test, predictions)

        print(f"Challenger Metrics -> Accuracy: {challenger_acc:.4f} |\
               F1-Score: {challenger_f1:.4f}")
        mlflow.log_metric("accuracy", float(challenger_acc))
        mlflow.log_metric("f1_score", float(challenger_f1))
        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("class_weight", "balanced")

        print("Logging and registering Challenger model...")
        model_info = mlflow_sklearn.log_model(
            sk_model=rf_model,
            artifact_path="model",
            registered_model_name=model_name
        )

        new_version = str(model_info.registered_model_version)

        # 3. The Automation Logic: Compare against current Champion
        try:
            print("Fetching current Champion metrics...")
            champion_meta = client.get_model_version_by_alias(
                model_name,
                "champion"
                )
            if not champion_meta.run_id:
                raise ValueError("Champion model version \
                                 does not have a run_id.")
            champion_run = client.get_run(champion_meta.run_id)
            champion_f1 = champion_run.data.metrics.get("f1_score", 0.0)
            print(f"Current Champion F1-Score: {champion_f1:.4f}")

            if challenger_f1 > champion_f1:
                print(f"SUCCESS: Challenger ({challenger_f1:.4f})\
                       beat Champion ({champion_f1:.4f}).")
                print(f"Promoting Version {new_version} to @champion alias...")
                client.set_registered_model_alias(
                    name=model_name,
                    alias="champion",
                    version=new_version
                )
            else:
                print(f"FAILED: Challenger ({challenger_f1:.4f})\
                       did not beat Champion ({champion_f1:.4f}).")
                print("Model registered, but alias remains unchanged.")

        except (MlflowException, ValueError) as e:
            print(
                f"Warning: Could not fetch champion model. "
                f"Defaulting to champion promotion. Error: {e}"
            )
            client.set_registered_model_alias(
                name=model_name,
                alias="champion",
                version=new_version
            )


if __name__ == "__main__":
    main()
