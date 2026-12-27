from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "raw" / "ai4i2020.csv")
features = ["Air temperature", "Process temperature", "Rotational speed",
            "Torque", "Tool wear"]

train, test = train_test_split(
    df, test_size=0.2, stratify=df["Machine failure"], random_state=42)

model = IsolationForest(contamination=0.03, random_state=42)
model.fit(train[features])
flags = model.predict(test[features]) == -1

print("Readings flagged:", int(flags.sum()))
print("Precision:", round(precision_score(test["Machine failure"], flags), 3))
print("Recall:", round(recall_score(test["Machine failure"], flags), 3))

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "models" / "anomaly_model.joblib")