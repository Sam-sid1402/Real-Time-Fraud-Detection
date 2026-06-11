# Real-Time Fraud Detection API

An end-to-end automated machine learning project for detecting potentially fraudulent credit card transactions. The project includes data preprocessing, feature engineering, automated model selection, model evaluation, SHAP explainability, a business decision engine, and a FastAPI application for batch fraud prediction.

During training, multiple machine learning models are automatically trained, evaluated, and compared using cross-validation metrics and Optuna. The best-performing model is then selected and deployed as the production fraud detection pipeline.

The API accepts raw transaction records, applies the same feature engineering logic used during training, generates fraud probabilities using the selected model, and returns a business decision for each transaction.

---

## Project Overview

Fraud detection is a highly imbalanced classification problem where fraudulent transactions represent only a small fraction of all payment activity. This project demonstrates a complete automated machine learning workflow that can serve as the backend of a real-time fraud detection system.

Key capabilities include:

- Automated model comparison and selection
- Feature engineering from raw transaction data
- Fraud probability prediction
- SHAP-based model explainability
- Business decision engine
- FastAPI deployment
- Docker containerization

The final API returns:

- fraud probability
- binary fraud prediction
- risk score
- risk level
- recommended action

The decision engine uses a custom threshold of `0.65` to make the system more conservative when flagging high-risk transactions, helping reduce false positives while maintaining strong fraud detection performance.

---

## Project Structure

```text
FRAUD_DETECTION_PROJECT/
│
├── app/
│   ├── main.py                  # FastAPI application
│   └── test_api_from_csv.py      # Local API test script using CSV data
│
├── data/
│   ├── raw/
│   │   ├── fraudTrain.csv        # Raw training data
│   │   └── fraudTest.csv         # Raw test data
│   │
│   └── processed/
│       ├── X_test.csv            # Processed test features
│       └── y_test.csv            # Test labels
│
├── model/
│   └── best_fraud_pipeline.pkl   # Trained ML pipeline
│
├── notebooks/
│   ├── data.ipynb               # Data cleaning, EDA, feature engineering, training
│   ├── live_inference_sim.ipynb  # Inference simulation
│   └── SHAP_EVAL.ipynb          # SHAP model interpretation
│
├── src/
│   ├── cleaning_data.py          # Cleaning helper functions
│   ├── decision_engine.py        # Risk scoring and business action logic
│   └── feature_engineering.py    # Feature engineering pipeline
│
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── README.md
```

---

## Main Features

### Machine Learning Pipeline

The project uses a trained ML pipeline saved as:

```text
model/best_fraud_pipeline.pkl
```

The model is loaded by the FastAPI application at startup.

### Feature Engineering

The feature engineering module creates transaction-level and customer-level features, including:

- transaction amount
- customer average previous transaction amount
- amount compared with customer history
- transaction hour
- night transaction flag
- first transaction flag
- customer age
- merchant frequency
- job frequency
- gender encoding
- time since previous transaction
- category
- customer-to-merchant distance using latitude and longitude

### Decision Engine

The decision engine converts raw model probabilities into practical fraud decisions.

| Fraud Probability | Risk Level | Action |
|---:|---|---|
| `< 0.30` | Low | `approve` |
| `0.30 - 0.65` | Medium | `manual_review` |
| `>= 0.65` | High | `block_or_review` |

The current threshold is:

```python
THRESHOLD = 0.65
```

---

## API Endpoints

### Root Endpoint

```http
GET /
```

Returns basic API status.

Example response:

```json
{
  "message": "Fraud Detection API is running.",
  "model_loaded": true,
  "threshold": 0.65
}
```

### Health Check

```http
GET /health
```

Returns model loading status and model path.

Example response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "/app/model/best_fraud_pipeline.pkl"
}
```

### Batch Prediction

```http
POST /predict_batch
```

Accepts a list of raw transactions and returns predictions with risk decisions.

Required input columns:

```text
trans_date_trans_time
cc_num
merchant
category
amt
gender
lat
long
job
dob
merch_lat
merch_long
```

Optional columns such as `first`, `last`, `city`, `street`, `city_pop`, and `Unnamed: 0` are dropped automatically if present.

Example request:

```json
{
  "transactions": [
    {
      "trans_num": "example_transaction_001",
      "trans_date_trans_time": "2020-06-21 12:14:25",
      "cc_num": 2291163933867244,
      "merchant": "fraud_Kirlin and Sons",
      "category": "personal_care",
      "amt": 2.86,
      "gender": "M",
      "lat": 33.9659,
      "long": -80.9355,
      "job": "Mechanical engineer",
      "dob": "1968-03-19",
      "merch_lat": 33.986391,
      "merch_long": -81.200714
    }
  ]
}
```

Example response:

```json
{
  "total_transactions": 1,
  "threshold": 0.65,
  "predictions": [
    {
      "trans_num": "example_transaction_001",
      "trans_date_trans_time": "2020-06-21 12:14:25",
      "cc_num": 2291163933867244,
      "merchant": "fraud_Kirlin and Sons",
      "category": "personal_care",
      "amt": 2.86,
      "fraud_probability": 0.00003,
      "prediction": 0,
      "risk_score": 0,
      "risk_level": "low",
      "action": "approve"
    }
  ]
}
```

---

## Run Locally

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd FRAUD_DETECTION_PROJECT
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the API

```bash
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Test the API from CSV

After starting the API locally, run:

```bash
python app/test_api_from_csv.py
```

This script reads sample transactions from:

```text
data/raw/fraudTest.csv
```

Then it sends the first 100 rows to:

```text
http://127.0.0.1:8000/predict_batch
```

---

## Docker Usage

### 1. Build the Docker Image

```bash
docker build -t fraud-detection-api .
```

### 2. Run the Container

```bash
docker run -p 8000:8000 fraud-detection-api
```

### 3. Open the API Docs

```text
http://localhost:8000/docs
```

### 4. Check API Health

```bash
curl http://localhost:8000/health
```

---

## Important Docker Note

The Docker image expects the trained model file to exist at:

```text
model/best_fraud_pipeline.pkl
```

If this file is missing, the API will still start, but prediction requests will return an error because the model cannot be loaded.

Large raw datasets are excluded from Docker by default through `.dockerignore`. This keeps the image smaller. The Docker image is intended for serving the trained model, not for retraining it.

---

## Model Interpretation

### SHAP Summary Plot

![SHAP Summary](images/shap_summary.png)

The model relies primarily on:

- transaction amount
- amount_vs_customer_avg
- customer_avg_previous_amount
- merchant frequency
- transaction timing features

### SHAP Feature Importance

![SHAP Importance](images/shap_bar.png)

Transaction amount and customer spending behavior are the strongest fraud indicators.


More SHAP analysis is included in:

```text
notebooks/SHAP_EVAL.ipynb
```

This notebook is used to understand which engineered features have the strongest influence on fraud predictions.

SHAP is not included in the production `requirements.txt` because it is used for model analysis, not for serving predictions through the API.

---

## Technologies Used

- Python
- pandas
- NumPy
- scikit-learn
- XGBoost
- FastAPI
- Pydantic
- Uvicorn
- Joblib
- Docker

---

## Author

Semyon Sidorov