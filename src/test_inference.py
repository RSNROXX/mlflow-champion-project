"""
MLflow Inference API Tester.

This module simulates a client application sending production data to the
deployed MLflow Champion model via a REST API endpoint. It loads raw data,
applies the exact preprocessing schema expected by the model, formats the
payload into MLflow's required 'dataframe_split' JSON structure, and
evaluates the HTTP response.

Usage:
    Ensure the MLflow tracking server (port 5000) and the model serving
    endpoint (port 5002) are both running before executing this script.
"""
import json
from typing import Any

import pandas as pd
import requests


def test_model_api(data_path: str, api_url: str) -> None:
    """
    Loads a sample of test data, preprocesses it to match the model's
    expected input schema, and sends a REST API request to the MLflow serving
     endpoint.

    Args:
        data_path (str): Relative path to the raw CSV dataset.
        api_url (str): The local MLflow serving endpoint URL
         (e.g., http://127.0.0.1:5002/invocations).
    """
    print(f"Loading test data from {data_path}...")

    # Load the raw data (auto-detecting delimiter)
    df: pd.DataFrame = pd.read_csv(data_path, sep=None, engine='python')

    # Drop the same string/metadata columns we dropped during training
    drop_columns: list[str] = [
        'EndToEndId', 'DataHora', 'Moeda', 'Pagador_Nome',
        'Pagador_CPF_CNPJ', 'Recebedor_Nome', 'Recebedor_CPF_CNPJ', 'Anomalia'
    ]

    existing_drop_cols: list[str] = [col for col in drop_columns
                                     if col in df.columns]
    df_clean: pd.DataFrame = df.drop(columns=existing_drop_cols)

    # Keep only numeric columns to match the trained model's feature set
    x: pd.DataFrame = df_clean.select_dtypes(include=['number'])

    # Grab the first 3 rows to send as our test payload
    test_data: pd.DataFrame = x.head(3)

    # Format the payload exactly as MLflow expects ("dataframe_split" format)
    payload: dict[str, dict[str, Any]] = {
        "dataframe_split": {
            "columns": test_data.columns.tolist(),
            "data": test_data.values.tolist()
        }
    }

    print(f"Sending request to MLflow REST API at {api_url}...")
    headers: dict[str, str] = {'Content-Type': 'application/json'}

    try:
        response: requests.Response = requests.post(
            url=api_url,
            data=json.dumps(payload),
            headers=headers,
            timeout=10
        )

        if response.status_code == 200:
            print("SUCCESS! API returned predictions:")
            print(response.json())
        else:
            print(f"FAILED! Status code: {response.status_code}")
            print(response.text)

    except requests.exceptions.ConnectionError:
        print("CRITICAL FAILURE: Could not connect to the API.")
        print("Are you sure the 'mlflow models serve' \
              command is running in your other terminal?")


if __name__ == "__main__":
    # Configuration variables
    DATASET_PATH: str = "data/pix_fraud.csv"
    INFERENCE_URL: str = "http://127.0.0.1:5002/invocations"

    # Execute the test
    test_model_api(data_path=DATASET_PATH, api_url=INFERENCE_URL)
