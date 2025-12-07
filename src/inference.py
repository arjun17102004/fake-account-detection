# src/inference.py
import joblib
import pandas as pd
import os

MODEL_PATH = "models/rf_model.joblib"

def load_model(model_path=MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model not found. Train first: python src/train_rf.py")
    data = joblib.load(model_path)
    return data['model'], data['scaler'], data['features']

def predict(sample: dict, model_path=MODEL_PATH):
    model, scaler, features = load_model(model_path)
    # ensure order
    X = pd.DataFrame([{f: sample.get(f, 0) for f in features}])
    Xs = scaler.transform(X)
    pred = model.predict(Xs)[0]
    prob = float(model.predict_proba(Xs)[0][1])
    return int(pred), prob
