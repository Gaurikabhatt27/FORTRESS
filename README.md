# FORTRESS — Fraud Detection & Risk Intelligence Platform

An end-to-end Machine Learning platform for financial transaction fraud detection, risk assessment, model explainability, and prediction monitoring.

> **Disclaimer:** FORTRESS is an educational and research demonstration built using the IEEE-CIS Fraud Detection dataset. It provides decision-support risk signals and is not a production banking fraud-prevention system.

## Overview

FORTRESS combines supervised machine learning, unsupervised anomaly detection, probability calibration, explainable AI, and interactive monitoring into a unified fraud detection platform.

The system includes:

- Logistic Regression, Random Forest, and XGBoost classifiers.
- PyTorch Autoencoder for supplementary anomaly detection.
- Probability calibration using Platt scaling.
- Validation-based decision threshold selection.
- SHAP-based model explainability.
- FastAPI prediction and evaluation endpoints.
- SQLite prediction history.
- Six-page Streamlit analytics dashboard.
- Batch transaction scoring and CSV export.

## Key Results

Evaluated on the held-out chronological test partition of the IEEE-CIS dataset.

| Dataset / Model | Result |
|---|---:|
| Transactions processed | 590,540 |
| Engineered features | 448 |
| Test transactions | 59,054 |
| Test fraud cases | 2,213 |
| Primary model | XGBoost |
| XGBoost PR-AUC | **0.5090** |
| XGBoost ROC-AUC | **0.8936** |
| XGBoost Precision | **0.5320** |
| XGBoost Recall | **0.4614** |
| XGBoost F1-score | **0.4942** |

### Held-Out Test Model Comparison

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.1633 | 0.8290 | 0.2564 | 0.3601 | 0.2996 |
| Random Forest | 0.4769 | 0.8744 | **0.5888** | 0.3895 | 0.4689 |
| XGBoost | **0.5090** | **0.8936** | 0.5320 | **0.4614** | **0.4942** |

**Key observations:**
- XGBoost achieved the strongest PR-AUC, ROC-AUC, recall, and F1-score.
- Random Forest achieved higher precision and a lower false positive rate.
- XGBoost was selected as the primary supervised classification model.
- Model probabilities were calibrated using Platt scaling.

## Dataset

FORTRESS uses the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/competitions/ieee-fraud-detection/data) from Kaggle.

Required files in `data/raw/`:

- `train_transaction.csv`
- `train_identity.csv`

The labelled training data contains 590,540 transactions.

The pipeline creates a chronological four-way split:

| Partition | Percentage | Records |
|---|---:|---:|
| Training | 70% | 413,378 |
| Calibration | 10% | 59,054 |
| Validation | 10% | 59,054 |
| Test | 10% | 59,054 |

The competition's test files do not contain publicly available ground-truth labels. Model evaluation therefore uses the labelled training data with a chronological held-out test partition.

See [`data/README.md`](data/README.md) for dataset download instructions.

## Evaluation Methodology

FORTRESS uses a leakage-conscious chronological evaluation strategy based on `TransactionDT`.

1. **Training:** Fit supervised classifiers and the Autoencoder.
2. **Calibration:** Fit probability calibrators using the separate calibration partition.
3. **Validation:** Select calibration methods, evaluate model performance, and choose operating thresholds.
4. **Testing:** Evaluate the frozen models, calibrators, and validation-selected thresholds on unseen test data.

### Probability Calibration

Class-imbalance weighting can distort predicted probabilities. To improve probability reliability, Platt scaling and isotonic calibration were evaluated.

Platt scaling was selected for Logistic Regression, Random Forest, and XGBoost using validation performance.

Calibration quality was assessed using:

- Brier Score
- Log Loss
- Expected Calibration Error (ECE)

### Evaluation Metrics

Because fraud detection involves substantial class imbalance, accuracy is not treated as the primary evaluation metric.

The project emphasizes:

- Precision-Recall AUC (Average Precision)
- ROC-AUC
- Precision and Recall
- F1-score
- False Positive Rate
- Confusion Matrix
- Probability calibration metrics

### Risk Assessment

The calibrated XGBoost probability drives the primary supervised fraud classification decision using a validation-selected threshold of `0.26`.

The Autoencoder provides a supplementary anomaly signal. The existing RiskEngine retains its configured 70:30 supervised/anomaly weighting for risk scoring, but the primary classification decision is driven by calibrated XGBoost.

## Explainable AI

FORTRESS integrates SHAP to provide:

- Global feature importance analysis.
- Individual transaction feature attribution.
- Model prediction explanations.

The IEEE-CIS dataset contains anonymized features. No unsupported business meanings are assigned to anonymized feature names.

## System Architecture

```mermaid
flowchart TD
    A[IEEE-CIS Dataset] --> B[Data Ingestion and Validation]
    B --> C[Feature Engineering]
    C --> D[Chronological Split and Preprocessing]
    D --> E[Supervised ML Models]
    D --> F[PyTorch Autoencoder]
    E --> G[Probability Calibration]
    G --> H[Prediction Service]
    F --> H
    E --> I[SHAP Explainability]
    H --> J[FastAPI]
    H --> K[Streamlit Dashboard]
    J --> L[SQLite Prediction History]
    K --> L
```

## Application Features

The Streamlit dashboard contains six pages:

1. **Overview:** Executive summary and platform insights.
2. **Transaction Monitoring:** Transaction investigation and monitoring queue.
3. **Fraud Prediction:** Individual and batch transaction risk assessment.
4. **Model Performance:** Model comparison, evaluation metrics, confusion matrices, and calibration analysis.
5. **Explainable AI:** SHAP-based prediction explanations.
6. **Data Insights:** Dataset exploration and research insights.

## FastAPI Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service and database health |
| GET | `/models` | Available models and feature schema |
| GET | `/metrics` | Calibrated held-out test evaluation metrics |
| POST | `/predict` | Single transaction prediction |
| POST | `/predict/batch` | Batch transaction prediction |

Interactive API documentation is available at `/docs` when the API is running.

## Project Structure

```text
FORTRESS/
├── api/                  # FastAPI application
├── configs/              # Central configuration
├── data/                 # Dataset instructions
├── docs/                 # Project documentation
├── notebooks/            # Exploratory notebooks
├── pages/                # Streamlit dashboard pages
├── scripts/              # Data, training and evaluation scripts
├── src/
│   ├── data/              # Ingestion and preprocessing
│   ├── features/          # Feature engineering
│   ├── models/            # ML and DL models
│   ├── evaluation/        # Evaluation and thresholds
│   ├── explainability/    # SHAP explanations
│   ├── risk/              # Risk scoring
│   └── database/          # SQLite persistence
├── tests/                 # Automated tests
├── app.py                 # Streamlit entry point
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```powershell
git clone https://github.com/Gaurikabhatt27/FORTRESS.git
cd FORTRESS
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 4. Download the dataset

Download the required IEEE-CIS competition files from Kaggle and place them in `data/raw/`.

### 5. Prepare the data

```powershell
python scripts/prepare_data.py
```

### 6. Train the models

```powershell
python scripts/train.py
```

### 7. Evaluate the models

```powershell
python scripts/evaluate.py
```

### 8. Run calibrated test evaluation

```powershell
python scripts/evaluate_calibrated.py
```

### 9. Launch the Streamlit dashboard

```powershell
streamlit run app.py
```

### 10. Launch the FastAPI service

```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

API documentation: `http://localhost:8000/docs`

### 11. Run automated tests

```powershell
pytest -v
```

**Verified project test status:** 25 passed, 0 failed.

## Technology Stack

- **Languages:** Python, SQL
- **Machine Learning:** Scikit-learn, XGBoost
- **Deep Learning:** PyTorch
- **Data Processing:** Pandas, NumPy
- **Explainable AI:** SHAP
- **Dashboard:** Streamlit, Plotly
- **API:** FastAPI, Pydantic
- **Database:** SQLite, SQLAlchemy
- **Testing:** Pytest
- **Containerization:** Docker

## Limitations and Future Improvements

- Evaluation is based on a chronological hold-out from labelled competition training data.
- Competition test labels are not publicly available.
- Anonymized dataset features cannot be assigned invented business semantics.
- Future improvements include automated data drift monitoring, PostgreSQL-backed multi-user persistence, and broader hyperparameter optimization.

---

**Built as an end-to-end Machine Learning and Risk Intelligence portfolio project.**