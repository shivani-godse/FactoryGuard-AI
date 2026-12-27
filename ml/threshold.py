from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import cross_val_predict, train_test_split

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "raw" / "ai4i2020.csv")
model = joblib.load(ROOT / "models" / "failure_model.joblib")

X = df[["Air temperature", "Process temperature", "Rotational speed",
        "Torque", "Tool wear", "Type"]]
y = df["Machine failure"]
# Same split as train.py, so the test data stays untouched
X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

probs = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]

for t in [0.5, 0.4, 0.3, 0.2, 0.1]:
    pred = probs >= t
    print(f"cut-off {t}: precision {precision_score(y_train, pred):.3f}, "
          f"recall {recall_score(y_train, pred):.3f}")