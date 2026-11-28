# Dataset Setup

## IEEE-CIS Fraud Detection Dataset

**Source:** https://www.kaggle.com/competitions/ieee-fraud-detection/data

### Required Files

Place the following files in `data/raw/`:

- `train_transaction.csv` (required)
- `train_identity.csv` (required)
- `test_transaction.csv` (optional)
- `test_identity.csv` (optional)

### Download Options

#### Option 1: Manual Download
1. Visit https://www.kaggle.com/competitions/ieee-fraud-detection/data
2. Accept competition rules
3. Download and extract CSV files into `data/raw/`

#### Option 2: Kaggle CLI
```powershell
pip install kaggle
kaggle competitions download -c ieee-fraud-detection -p data/raw/
Expand-Archive data/raw/ieee-fraud-detection.zip -DestinationPath data/raw/
```

### Notes
- Dataset is ~1.5 GB uncompressed
- Competition test set has NO public ground-truth labels
- All evaluation uses a train/validation split from the training data
- Do NOT commit data files to Git

