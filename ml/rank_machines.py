import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from predict import predict_failure

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
engine = create_engine(URL.create(
    "postgresql+psycopg", username="postgres", password=os.environ["DB_PASSWORD"],
    host=os.getenv("DB_HOST", "localhost"), port=5432, database="factoryguard"))

# Latest reading for each machine
QUERY = """
SELECT DISTINCT ON (r.machine_id) r.*, m.type
FROM sensor_readings r
JOIN machines m ON m.machine_id = r.machine_id
ORDER BY r.machine_id, r.recorded_at DESC
"""


def rank_machines():
    results = []
    for row in pd.read_sql(QUERY, engine).to_dict("records"):
        reading = {
            "Type": row["type"],
            "Air temperature": row["air_temperature"],
            "Process temperature": row["process_temperature"],
            "Rotational speed": row["rotational_speed"],
            "Torque": row["torque"],
            "Tool wear": row["tool_wear"],
        }
        results.append(predict_failure(row["machine_id"], reading))
    return sorted(results, key=lambda r: r["failure_probability"], reverse=True)


if __name__ == "__main__":
    print(pd.DataFrame(rank_machines()).to_string(index=False))