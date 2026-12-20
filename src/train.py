"""Train and save the student performance regression pipeline."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "student_model.joblib"
FEATURES = ["study_hours", "attendance", "previous_score",
            "assignments_completed", "sleep_hours"]

def train():
    data = pd.read_csv(DATA_PATH)
    X, y = data[FEATURES], data["final_score"]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    prep = ColumnTransformer([("numeric", numeric, FEATURES)])
    model = Pipeline([
        ("preprocessor", prep),
        ("regressor", RandomForestRegressor(
            n_estimators=250, max_depth=10, min_samples_leaf=2,
            random_state=42, n_jobs=-1))
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {"mae": round(float(mean_absolute_error(y_test, predictions)), 3),
               "r2": round(float(r2_score(y_test, predictions)), 3),
               "test_rows": int(len(y_test))}
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Model saved to {MODEL_PATH}")
    print(f"Evaluation: {metrics}")
    return metrics

if __name__ == "__main__":
    train()
