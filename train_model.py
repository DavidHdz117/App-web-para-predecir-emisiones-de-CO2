from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split


DATA_PATH = Path("FuelConsumption.csv")
MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "co2_model.joblib"

FEATURES = ["ENGINESIZE", "CYLINDERS", "FUELCONSUMPTION_COMB"]
TARGET = "CO2EMISSIONS"


def train_and_export():
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    model = LinearRegression()

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_r2 = cross_val_score(model, X, y, cv=kfold, scoring="r2")
    cv_mae = -cross_val_score(
        model,
        X,
        y,
        cv=kfold,
        scoring="neg_mean_absolute_error",
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "cv_r2_mean": float(cv_r2.mean()),
        "cv_mae_mean": float(cv_mae.mean()),
        "test_r2": float(r2_score(y_test, y_pred)),
        "test_mae": float(mean_absolute_error(y_test, y_pred)),
    }

    bundle = {
        "model": model,
        "features": FEATURES,
        "target": TARGET,
        "metrics": metrics,
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return metrics


if __name__ == "__main__":
    result = train_and_export()
    print(f"Modelo exportado en: {MODEL_PATH}")
    print(f"R2 promedio KFold: {result['cv_r2_mean']:.4f}")
    print(f"MAE promedio KFold: {result['cv_mae_mean']:.4f}")
    print(f"R2 prueba: {result['test_r2']:.4f}")
    print(f"MAE prueba: {result['test_mae']:.4f}")
