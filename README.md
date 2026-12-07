# Automated MLOps Champion-Challenger Pipeline

## Project Summary
This project is an end-to-end, local Machine Learning Operations (MLOps) pipeline for *Fraud Detection*, built with *MLflow* for learning purposes. Rather than simply training a static model in a Jupyter Notebook, it covers the key steps of the model lifecycle: training, registering, serving and replacing models.

It establishes a baseline model, deploys it as a local REST API, and implements an automated "Challenger" script that trains a new model, evaluates its performance against the deployed "Champion," and programmatically updates the champion alias if the new model performs better.

This repository is designed as an educational blueprint for bridging the gap between raw data science and deployable AI engineering.

---

## Repository Structure
```text
├── data/ 
│ └── pix_fraud.csv # Imbalanced transaction dataset
├── screenshots/ # Proof of execution for baseline, API, and automation
├── src/ 
│ ├── train_champion.py # Baseline Logistic Regression script 
│ ├── train_challenger.py # Automated Challenger evaluation script 
│ └── test_inference.py # Simulated client for REST API testing
├── README.md 
└── requirements.txt # Project dependencies
```

---

## Dataset Context
* **Source:** [PIX Fraud Detection Dataset on Kaggle](https://www.kaggle.com/datasets/juniorbueno/pix-banking-transaction)
* **Target Variable:** `Anomalia` (0 = Legitimate, 1 = Fraud)

Fraud datasets are notoriously imbalanced; fraudulent transactions represent a microscopic fraction of total data. This imbalance dictates the entire engineering and evaluation strategy of this pipeline.

## The "Why": Architecture & Methodology

### 1. Why F1-Score over Accuracy?
In highly imbalanced datasets, Accuracy is a deceptive metric. A naive model that predicts "0" (No Fraud) for every transaction will achieve 99% accuracy but catch exactly zero fraud. Therefore, the pipeline's automation logic relies strictly on the **F1-Score**, which mathematically balances Precision and Recall, heavily penalizing models that fail to identify the minority fraud class.

### 2. Why these specific Models?
* **The Baseline (Champion v1):** A standard `LogisticRegression` model. It serves as a fast, naive baseline to prove that high accuracy masks terrible real-world performance (F1 = 0.00).
* **The Challenger (Version 2):** A `RandomForestClassifier` utilizing `class_weight='balanced'`. This algorithmic adjustment forces the model to heavily penalize errors made on the rare fraud cases, ensuring it actually learns the anomaly patterns rather than guessing the majority class.

### 3. Why MLflow?
MLflow decouples the model from the code. By utilizing MLflow's Model Registry and REST API serving capabilities, the pipeline ensures models are version-controlled, traceable, and instantly deployable without rewriting backend server logic.

---

## Step-by-Step Guide & Milestones

This section breaks down the pipeline execution, visualizes the proof of work, and explains the concepts for users learning MLOps.

### Step 1: Establishing the Naive Baseline (Milestone 1)
First, we train a basic Logistic Regression model to act as our baseline "Champion".

As expected with highly imbalanced data, the model achieves a visually impressive 99% Accuracy, but a complete failure on the F1-Score (0.00). This proves the model is just blindly predicting the majority class.

![Milestone 1 Metrics](screenshots/Milestone_1_Experiment_metrics_2.png)
*Milestone 1 Met: Baseline Logistic Regression model established. Demonstrates high accuracy (0.99) masking a completely naive F1-Score (0.00) on imbalanced fraud data.*

We then log and register this model into the MLflow database as **Version 1**.

![Milestone 1 Registry](screenshots/Milestone_1_Model_Registry_2.png)
*Requirement 2 Met: Baseline model logged and successfully registered to MLflow Model Registry as Version 1.*

### Step 2: Productionizing via REST API (Milestone 2)
A model is useless if external applications cannot communicate with it. We deploy the Champion model locally using MLflow's Uvicorn-backed serving engine on Port 5002.

We then simulate a banking application sending a JSON payload of transaction data to the `/invocations` endpoint. The API successfully processes the data through the model and returns a live inference prediction `[0, 0, 0]`.

![Milestone 2 API Inference](screenshots/Milestone_2.png)
*Requirement 3 Met: Champion model exposed automatically via local REST API (Port 5002) and successfully returning JSON inferences.*

### Step 3: Automated Lifecycle Management (Milestone 3)
The core of the MLOps pipeline. The `train_challenger.py` script acts as an automated agent. It:
1. Trains a new Random Forest model (`class_weight='balanced'`).
2. Queries the MLflow database via the `MlflowClient` to fetch the current Champion's F1-Score.
3. Compares the metrics.
4. Programmatically strips the `@champion` alias from Version 1 and assigns it to Version 2 if the Challenger wins.

Because the new model achieved an F1-Score of 0.20 (beating the naive 0.00), the system automatically promoted it to production without human intervention.

![Milestone 3 Automated Promotion](screenshots/Milestone_3.png)
*Milestone 3 Met: Automated MLflow client script successfully trained a Challenger model (F1: 0.20), compared it to the Champion baseline (F1: 0.0), and programmatically transferred the '@champion' alias to Version 2.*

---

## Technical Challenges & Troubleshooting

During the development of this pipeline, several strict engineering constraints had to be enforced:

1. **REST API Endpoint Confusion (404 Errors):** 
   When deploying the MLflow model server, attempting to access the server via a standard web browser yields `404 Not Found` errors. This is intended behavior. The MLflow model server is a headless REST API, not a web interface. It requires strict `POST` requests formatted as JSON sent directly to the `/invocations` endpoint.
2. **Environment Tangling & Isolation:**
   Running MLOps pipelines requires strict dependency management. If global environments (like a base Conda environment) bleed into the local project virtual environment, dependency clashes (specifically with packages like PyArrow or Scikit-learn) will crash the server. Strict environment isolation (deactivating global managers before running local scripts) is a mandatory operating procedure.

---

## Future Scope

To scale this pipeline from a localized architecture to a fully enterprise-ready system, the following implementations are planned:

* **Containerization (Docker):** Packaging the MLflow server, tracking database, and inference API into isolated Docker containers to guarantee environment parity across all machines.
* **Continuous Integration (GitHub Actions):** Automating the `train_challenger.py` execution. Pushing new data to the repository will automatically trigger the GitHub Action runner to evaluate and potentially promote a new model without local execution.
* **Cloud Backend Migration:** Transitioning the local MLflow SQLite database to a managed PostgreSQL instance, and shifting local artifact storage to an AWS S3 Bucket or GCP Cloud Storage for remote, multi-developer access.

---

## How to Run This Pipeline Locally
### Prerequisites
* Python 3.12
* A dedicated virtual environment, for example with conda:

```
conda create -n mlflow python=3.12
conda activate mlflow
```

**Installation:**
* Clone the repository and install the required dependencies:
```
git clone https://github.com/RSNROXX/mlflow-champion-project.git
cd mlflow-champion-project
pip install -r requirements.txt
```

1. **Start the Tracking Server:**
   Ensure your virtual environment is active, then launch the MLflow UI on port 5000:
   ```powershell
   mlflow ui --port 5000
   ```

2. **Train the Baseline:**
   ```powershell
   python src/train_champion.py
   ```

3. **Deploy the API:**
   In a separate terminal, serve the model on port 5002:
   ```powershell
   mlflow models serve -m "models:/PIX_Fraud_Detection_Model@champion" -p 5002 --env-manager local
   ```

4. **Test the Inference:**
   ``` powershell
   python src/test_inference.py
   ```

5. **Run the Automated Challenger:**
   ``` powershell
   python src/train_challenger.py
   ```
---
---
Author: [Rishikesh Naware](https://www.linkedin.com/in/rishikesh-naware/)
