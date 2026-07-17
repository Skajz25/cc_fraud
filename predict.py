"""
predict.py
CLI do klasyfikacji transakcji kart kredytowych (fraud / non-fraud).

uzycie:
    python predict.py --input transaction.json
"""

import argparse
import json
import joblib
import numpy as np


def load_artifacts(models_dir: str):
    model = joblib.load(f"{models_dir}/rf_model.joblib")
    scaler = joblib.load(f"{models_dir}/scaler.joblib")
    with open(f"{models_dir}/metadata.json") as f:
        metadata = json.load(f)
    return model, scaler, metadata


def predict(transaction: dict, model, scaler, metadata: dict) -> dict:
    feature_names = metadata["feature_names"]
    threshold = metadata["threshold"]

    missing = [f for f in feature_names if f not in transaction]
    if missing:
        raise ValueError(f"Brakujące cechy w danych wejściowych: {missing}")

    x = np.array([[transaction[f] for f in feature_names]])
    x_scaled = scaler.transform(x)

    proba = float(model.predict_proba(x_scaled)[0, 1])
    prediction = "FRAUD" if proba >= threshold else "NON-FRAUD"

    return {
        "fraud_probability": proba,
        "prediction": prediction,
        "threshold_used": threshold,
    }


def main():
    parser = argparse.ArgumentParser(description="Klasyfikacja transakcji kart kredytowych")
    parser.add_argument("--input", required=True, help="Ścieżka do pliku JSON z jedną transakcją")
    parser.add_argument("--models-dir", default="models")
    args = parser.parse_args()

    with open(args.input) as f:
        transaction = json.load(f)

    model, scaler, metadata = load_artifacts(args.models_dir)
    result = predict(transaction, model, scaler, metadata)

    print(f"Prawdopodobieństwo fraudu: {result['fraud_probability']:.4f}")
    print(f"Predykcja: {result['prediction']} (próg: {result['threshold_used']:.4f})")


if __name__ == "__main__":
    main()