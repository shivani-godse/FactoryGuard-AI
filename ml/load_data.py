from pathlib import Path
from ucimlrepo import fetch_ucirepo

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

df = fetch_ucirepo(id=601).data.original
df.to_csv(RAW_DIR / "ai4i2020.csv", index=False)

print("Saved to:", RAW_DIR / "ai4i2020.csv")
print("Rows, columns:", df.shape)
print("Columns:", list(df.columns))
print("Missing values:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
print(df["Machine failure"].value_counts(normalize=True))
