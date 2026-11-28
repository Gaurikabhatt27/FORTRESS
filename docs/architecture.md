# FORTRESS Architecture

## System Overview

FORTRESS is structured as a modular ML/DL fraud-detection and risk-intelligence platform:

```mermaid
flowchart LR
    Raw["data/raw/ (IEEE-CIS CSVs)"] --> Ingest["src/data/ingestion.py & validation.py"]
    Ingest --> FE["src/features/engineering.py"]
    FE --> Prep["src/data/preprocessing.py"]
    Prep --> Train["src/models/training.py"]
    Train --> ML["LR / Random Forest / XGBoost"]
    Train --> AE["PyTorch Autoencoder"]
    ML --> Risk["src/risk/risk_engine.py"]
    AE --> Risk
    Risk --> Eval["src/evaluation/"]
    ML --> SHAP["src/explainability/shap_explainer.py"]
    Risk --> Service["src/models/prediction.py"]
    Service --> API["api/main.py (FastAPI)"]
    Service --> UI["app.py & pages/ (Streamlit)"]
    API --> DB["src/database/ (SQLite)"]
    UI --> DB
```

## Key Design Decisions

1. **Chronological Four-Way Split & Leakage Prevention**: Data is sorted chronologically by `TransactionDT` and partitioned into **Training (70%)**, **Calibration (10%)**, **Validation (10%)**, and **Test (10%)**. `FeatureEngineer` and `TransactionPreprocessor` are fitted strictly on Training data.
   - **Training (70%)**: Fit supervised models and the PyTorch Autoencoder.
   - **Calibration (10%)**: Fit autoencoder percentile normalization bounds, autoencoder decision threshold, and `RiskEngine` score scalers.
   - **Validation (10%)**: Compare models by PR-AUC, select the best supervised model, and optimize decision thresholds.
   - **Test (10%)**: Final unbiased evaluation using already-selected models, scalers, and thresholds.
2. **Why PR-AUC (Average Precision)**: Fraud transactions are a small minority (~3.5% in IEEE-CIS). Accuracy is misleading; PR-AUC directly measures precision/recall trade-offs on the positive fraud class.
3. **CPU-First Deep Learning & Resource Constraints**: Designed for a 16 GB RAM CPU-only Windows machine. Models train sequentially and release memory via `gc.collect()` after saving; Random Forest and XGBoost (`tree_method="hist"`) default to `n_jobs=4` rather than `-1`.
4. **Anomaly Score vs. Fraud Probability vs. Hybrid Risk Score**:
   - *Fraud Probability*: Supervised classifier probability estimate.
   - *Anomaly Score*: Unsupervised autoencoder reconstruction error normalized to `[0, 1]` using fixed calibration percentiles.
   - *Hybrid Risk Score*: Weighted combination (`0.7 * calibrated_supervised + 0.3 * calibrated_anomaly`) clipped to `[0, 1]` via `RiskEngine`.
5. **Shared Inference Layer**: Both FastAPI (`api/main.py`) and Streamlit (`app.py`, `pages/`) call `src.models.prediction.PredictionService` so preprocessing and scoring logic are never duplicated.

