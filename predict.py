import argparse
import joblib
import pandas as pd
from src.features import RAW_FEATURES

def main():
    parser = argparse.ArgumentParser(description="Predict SLA breaches from CSV")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    if "record_id" not in data.columns:
        raise ValueError("Input CSV must contain record_id")
    missing = [c for c in RAW_FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")

    model = joblib.load("models/final_model.pkl")
    predictions = model.predict(data[RAW_FEATURES])
    pd.DataFrame({
        "record_id": data["record_id"],
        "prediction": predictions.astype(int)
    }).to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")

if __name__ == "__main__":
    main()
