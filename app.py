from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


MODEL_PATH = Path("model/co2_model.joblib")

app = Flask(__name__)


def load_model_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No se encontro el modelo. Ejecuta: python train_model.py"
        )
    return joblib.load(MODEL_PATH)


bundle = load_model_bundle()
model = bundle["model"]
FEATURES = bundle["features"]
METRICS = bundle.get("metrics", {})


FIELD_LABELS = {
    "ENGINESIZE": "Tamano del motor",
    "CYLINDERS": "Numero de cilindros",
    "FUELCONSUMPTION_COMB": "Consumo combinado",
}

FIELD_UNITS = {
    "ENGINESIZE": "Litros",
    "CYLINDERS": "Cilindros",
    "FUELCONSUMPTION_COMB": "L/100 km",
}

FIELD_HELP = {
    "ENGINESIZE": "Ejemplo: 3.4 para un motor de 3.4 litros.",
    "CYLINDERS": "Ejemplo: 4, 6 u 8 segun el vehiculo.",
    "FUELCONSUMPTION_COMB": "Consumo promedio de ciudad y carretera.",
}

CONSUMPTION_MIN = 4.0
CONSUMPTION_MAX = 18.0


def parse_features(source):
    values = {}
    errors = {}

    for feature in FEATURES:
        raw_value = source.get(feature)
        label = FIELD_LABELS.get(feature, feature)

        if raw_value in (None, ""):
            errors[feature] = f"{label} es requerido."
            continue

        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            errors[feature] = f"{label} debe ser numerico."
            continue

        if value < 0:
            errors[feature] = f"{label} no puede ser negativo."
            continue

        values[feature] = value

    return values, errors


def make_prediction(values):
    input_frame = pd.DataFrame([values], columns=FEATURES)
    prediction = model.predict(input_frame)[0]
    return round(float(prediction), 2)


def build_consumption_gauge(values):
    consumption = float(values.get("FUELCONSUMPTION_COMB", 0) or 0)
    ratio = (consumption - CONSUMPTION_MIN) / (CONSUMPTION_MAX - CONSUMPTION_MIN)
    ratio = min(max(ratio, 0), 1)
    angle = -105 + (ratio * 210)

    if consumption <= 8:
        level = "Bajo"
    elif consumption <= 12:
        level = "Moderado"
    else:
        level = "Alto"

    return {
        "angle": round(angle, 2),
        "level": level,
        "consumption": round(consumption, 1),
        "min": CONSUMPTION_MIN,
        "max": CONSUMPTION_MAX,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    errors = {}
    values = {
        "ENGINESIZE": "3.4",
        "CYLINDERS": "6",
        "FUELCONSUMPTION_COMB": "10.9",
    }
    gauge = build_consumption_gauge(values)

    if request.method == "POST":
        values, errors = parse_features(request.form)
        if not errors:
            prediction = make_prediction(values)
            gauge = build_consumption_gauge(values)

    return render_template(
        "index.html",
        fields=FEATURES,
        labels=FIELD_LABELS,
        units=FIELD_UNITS,
        help_text=FIELD_HELP,
        values=values,
        errors=errors,
        prediction=prediction,
        metrics=METRICS,
        gauge=gauge,
    )


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    values, errors = parse_features(payload)

    if errors:
        return jsonify({"errors": errors}), 400

    return jsonify(
        {
            "prediction": make_prediction(values),
            "unit": "g/km",
            "inputs": values,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
