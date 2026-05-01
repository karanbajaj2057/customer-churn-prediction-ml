# ==============================
# PREDICTION
# ==============================

import joblib

def load_model(path="models/model.pkl"):
    return joblib.load(path)

def predict(model, data):
    return model.predict(data)