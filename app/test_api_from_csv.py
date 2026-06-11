import pandas as pd
import requests
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
RAW_PATH = PROJECT_ROOT / "data" / "raw"

url = "http://127.0.0.1:8000/predict_batch"

df = pd.read_csv(RAW_PATH/"fraudTest.csv")

sample = df.head(100).copy()

transactions = sample.to_dict(orient="records")

payload = {
    "transactions": transactions
}

response = requests.post(url, json=payload)

print(response.status_code)

data = response.json()

print("Total transactions:", data["total_transactions"])
print("Threshold:", data["threshold"])

predictions = pd.DataFrame(data["predictions"])

print(predictions.head())
print(predictions[["fraud_probability", "prediction", "risk_level", "action"]].head())