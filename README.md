# Predicting Service-Level Breaches in a Digital Payment Gateway

A starter MLOps project that generates synthetic V1/V2 datasets, engineers reusable features, compares classifiers, tracks experiments with MLflow, automates generation/training with Prefect, tests inputs with GitHub Actions, and serves predictions using FastAPI.

## Requirements
- Python 3.10 or newer
- Git (for GitHub upload)
- VS Code (recommended)

## Setup (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:
```bat
venv\Scripts\activate.bat
```

## Run in order
```bash
python generate_data.py
python train.py
python -m pytest tests -v
```

Generated artifacts:
- `data/V1.csv` — 800 normal-operation rows
- `data/V2.csv` — 400 changed-condition rows
- `feature_store/features.csv` — reusable engineered feature file
- `models/final_model.pkl` — selected fitted preprocessing/model pipeline
- `models/logistic_baseline.pkl` — Logistic Regression baseline
- `reports/validation_comparison.csv` — validation model comparison
- `reports/test_metrics.json` — V1, V2, and pooled locked-test metrics

## Run Prefect workflow
```bash
python flow.py
```

## Run API
First run training, then:
```bash
uvicorn api:app --reload
```
Health endpoint: `http://127.0.0.1:8000/health`

Use Postman or the included Python client example to POST JSON to:
`http://127.0.0.1:8000/predict`

## CSV batch prediction
```bash
python predict.py --input data/V1.csv --output reports/predictions.csv
```
Output columns: `record_id`, `prediction` (0 or 1).

## MLflow UI
After training:
```bash
mlflow ui
```
Open `http://127.0.0.1:5000`.

## GitHub upload
Create an empty GitHub repository, then run:
```bash
git init
git add .
git commit -m "Initial SLA breach prediction project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/SLA-Breach-Prediction.git
git push -u origin main
```

## Important academic notes
- `record_id` is excluded from model inputs.
- The split is performed separately within V1 and V2 using 60/20/20 and seed 21.
- The fitted feature/preprocessing/model pipeline is reused for inference.
- Model selection uses validation Macro F1. Locked test data is evaluated after selection.
- The CI workflow checks valid and invalid input conditions.
- Do not claim performance figures until you run the code and inspect generated reports.
