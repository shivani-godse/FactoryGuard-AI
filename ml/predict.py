from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "failure_model.joblib"
model = joblib.load(MODEL_PATH)


def predict_failure(machine_id, reading):
    probability = float(model.predict_proba(pd.DataFrame([reading]))[0, 1])
    # Example cut-offs for the demo, not engineering standards
    if probability >= 0.5:
        risk = "HIGH"
    elif probability >= 0.2:
        risk = "MEDIUM"
    else:
        risk = "LOW"
    return {"machine_id": machine_id,
            "failure_probability": round(probability, 3),
            "risk_level": risk}


if __name__ == "__main__":
    sample = {"Type": "L", "Air temperature": 302.0, "Process temperature": 310.5,
              "Rotational speed": 1350, "Torque": 62.0, "Tool wear": 210}
    print(predict_failure("M104", sample))