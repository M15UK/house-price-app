"""Train the house price model and save it to model/model.joblib."""
import json
from pathlib import Path

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

MODEL_DIR = Path(__file__).parent / "model"
TARGET_UNIT = 100_000  # the dataset gives prices in $100,000s


def main():
    data = fetch_california_housing()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.1, max_depth=5, random_state=42
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "model": type(model).__name__,
        "features": list(data.feature_names),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "r2": round(r2_score(y_test, predictions), 4),
        "mae_dollars": round(mean_absolute_error(y_test, predictions) * TARGET_UNIT),
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib", compress=3)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
