# FORTRESS — Fraud Detection & Risk Intelligence Platform

> **Disclaimer:** FORTRESS is an educational and research demonstration platform built on the IEEE-CIS Fraud Detection dataset. It provides decision-support risk signals only and is **not** a production banking fraud-prevention system.

## Overview

FORTRESS is an end-to-end Machine Learning and Deep Learning platform for financial transaction fraud detection and risk intelligence. It combines traditional supervised classifiers (Logistic Regression, Random Forest, XGBoost), a PyTorch Autoencoder for unsupervised anomaly detection, calibrated hybrid risk scoring, SHAP explainability, a FastAPI inference service, SQLite prediction history, and a multi-page Streamlit dashboard.

## System Architecture

```mermaid
flowchart LR
    Raw["data/raw/ (IEEE-CIS CSVs)"] --> Ingest["Ingestion & Validation"]
    Ingest --> FE["Feature Engineering"]
    FE --> Prep["Time-Split & Preprocessing"]
    Prep --> Sup["LR / Random Forest / XGBoost"]
    Prep --> AE["PyTorch Autoencoder (CPU)"]
    Sup --> Risk["Calibrated Hybrid Risk Engine"]
    AE --> Risk
    Sup --> SHAP["SHAP Explainability"]
    Risk --> Service["Shared PredictionService"]
    Service --> API["FastAPI (/predict, /metrics)"]
    Service --> UI["Streamlit Dashboard (6 Pages)"]
    API --> DB["SQLite Prediction History"]
    UI --> DB
```

## Dataset Setup

FORTRESS uses the **IEEE-CIS Fraud Detection** dataset from Kaggle:
- Source: https://www.kaggle.com/competitions/ieee-fraud-detection/data
- Required files in `data/raw/`:
  - `train_transaction.csv`
  - `train_identity.csv`
- Optional files: `test_transaction.csv`, `test_identity.csv` (note: competition test files have no public ground-truth labels; all evaluation is performed on a chronological validation split of the labelled training data).

See [`data/README.md`](data/README.md) for manual download and Kaggle CLI instructions.

## Windows PowerShell Setup & Commands

### 1. Create Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 2. Prepare Data
```powershell
python scripts/prepare_data.py
```

### 3. Train Models
```powershell
python scripts/train.py
```

### 4. Evaluate Models
```powershell
python scripts/evaluate.py
```

### 5. Run Streamlit Dashboard
```powershell
streamlit run app.py
```

### 6. Run FastAPI Service
```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
Interactive Swagger UI is available at `http://localhost:8000/docs`.

### 7. Run Automated Tests
```powershell
pytest -v
```

## Evaluation Methodology

- **Chronological Four-Way Split:** Data is sorted by `TransactionDT` and split chronologically into **Training (70%)**, **Calibration (10%)**, **Validation (10%)**, and **Test (10%)** to prevent future-information leakage and optimistic evaluation:
  - *Training*: Fit supervised classifiers and PyTorch Autoencoder.
  - *Calibration*: Fit autoencoder percentile normalization, autoencoder threshold, and `RiskEngine` scalers.
  - *Validation*: Select best supervised model by PR-AUC and optimize decision thresholds.
  - *Test*: Final unbiased evaluation with frozen models, scalers, and thresholds.
- **Imbalance-Aware Metrics:** Accuracy is never used as the primary metric. Evaluation focuses on **PR-AUC (Average Precision)**, **ROC-AUC**, **Precision**, **Recall**, **F1-score**, **False Positive Rate**, **False Negative Rate**, and threshold optimization.
- **Hybrid Risk Score:** Combines calibrated supervised fraud probability (`0.7`) with calibrated autoencoder anomaly score (`0.3`) into a `[0, 1]` decision-support risk score (distinct from raw probability or raw reconstruction error).
- **Resource-Conscious Configuration:** Tuned for a 16 GB RAM CPU laptop (`dev_sample_size: 50000`, sequential training with memory release, `n_jobs: 4`, XGBoost `tree_method: "hist"`).

## FastAPI Endpoints

- `GET /health` — Service health, loaded models, and DB status
- `GET /models` — Available models and feature schema metadata
- `GET /metrics` — Saved validation evaluation metrics
- `POST /predict` — Score a single transaction
- `POST /predict/batch` — Score a batch of transactions

## Project Structure

- `app.py` & `pages/` — 6-page Streamlit dashboard (Overview, Monitoring, Prediction, Model Performance, Explainable AI, Data Insights)
- `src/data/` — Ingestion, schema validation, and leakage-safe preprocessing
- `src/features/` — Domain feature engineering
- `src/models/` — Logistic Regression, Random Forest, XGBoost, PyTorch Autoencoder, Training & Prediction services
- `src/evaluation/` — Imbalanced metrics, threshold optimization, model comparison
- `src/explainability/` — SHAP global and per-transaction explanations
- `src/risk/` — Calibrated hybrid risk scoring engine
- `src/database/` — SQLAlchemy/SQLite prediction history
- `api/` — FastAPI application and Pydantic schemas
- `scripts/` — CLI pipeline (`prepare_data.py`, `train.py`, `evaluate.py`)
- `tests/` — Pytest unit and integration test suite
- `configs/config.yaml` — Central configuration

## Limitations & Future Improvements

- Competition test labels are unavailable publicly; evaluation relies on chronological validation splits.
- Anonymized `V1`–`V339` features cannot be given invented business semantics.
- Future work: PostgreSQL backend for multi-user deployments, automated drift monitoring, and full-hyperparameter Bayesian search.

