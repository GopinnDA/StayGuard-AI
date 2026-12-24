import json
import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_feature_config():
    with open(os.path.join(MODELS_DIR, "feature_config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_artifacts():
    preprocessor = joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))
    models = {
        "Feedforward Neural Network (FNN)": tf.keras.models.load_model(
            os.path.join(MODELS_DIR, "fnn_model.keras")
        ),
        "XGBoost": joblib.load(os.path.join(MODELS_DIR, "xgboost_model.joblib")),
        "Random Forest": joblib.load(os.path.join(MODELS_DIR, "rf_model.joblib")),
    }
    return preprocessor, models


def predict_cancellation(input_dict, model_name, preprocessor, models, feature_order):
    df_input = pd.DataFrame([input_dict])[feature_order]
    X_proc = preprocessor.transform(df_input).astype(np.float32)

    model = models[model_name]
    if model_name == "Feedforward Neural Network (FNN)":
        prob = float(model.predict(X_proc, verbose=0).ravel()[0])
    else:
        prob = float(model.predict_proba(X_proc)[:, 1][0])

    pred_label = 1 if prob >= 0.5 else 0
    return pred_label, prob


def get_risk_profile(prob):
    if prob >= 0.65:
        return (
            "Risiko Tinggi",
            "error",
            [
                "Minta pembayaran uang muka (deposit) atau jaminan kartu kredit.",
                "Kirim pesan konfirmasi otomatis H-14 dan H-3 sebelum check-in.",
                "Siapkan strategi overbooking terukur atau daftar tunggu (waitlist).",
            ],
        )
    elif prob >= 0.35:
        return (
            "Risiko Sedang",
            "warning",
            [
                "Kirim pengingat jadwal dan penawaran fleksibel H-7 sebelum kedatangan.",
                "Tawarkan insentif ringan (misal gratis sarapan/early check-in) untuk mengunci komitmen tamu.",
            ],
        )
    else:
        return (
            "Risiko Rendah",
            "success",
            [
                "Reservasi cenderung aman—lanjutkan alur konfirmasi standar.",
                "Fokuskan layanan pada permintaan khusus tamu untuk meningkatkan kepuasan.",
            ],
        )