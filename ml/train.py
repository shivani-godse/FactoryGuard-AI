from pathlib import Path
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "raw" / "ai4i2020.csv")

numeric = ["Air temperature", "Process temperature", "Rotational speed", "Torque", "Tool wear"]
X = df[numeric + ["Type"]]
y = df["Machine failure"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

prep = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("type", OneHotEncoder(), ["Type"]),
])
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42),
}

cv = StratifiedKFold(5, shuffle=True, random_state=42)
scores = {}
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    scores[name] = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision").mean()
    print(f"{name}: PR-AUC = {scores[name]:.3f}")

best = max(scores, key=scores.get)
final = CalibratedClassifierCV(Pipeline([("prep", prep), ("model", models[best])]), cv=5)
final.fit(X_train, y_train)

print("\nBest model:", best)
print("Test PR-AUC:", round(average_precision_score(y_test, final.predict_proba(X_test)[:, 1]), 3))
print(classification_report(y_test, final.predict(X_test), digits=3))

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(final, ROOT / "models" / "failure_model.joblib")
print("Model saved.")
