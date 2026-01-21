# 📊 MLOps Week 10 – Customer Churn ML Pipeline with Drift Detection

This project implements a **production-style MLOps pipeline** for **customer churn prediction** using **scikit-learn Pipelines**, **data drift detection**, **PostgreSQL integration**, and **Docker Compose deployment**.

It is designed to demonstrate **end-to-end MLOps concepts** including training, inference, monitoring, and database persistence.

---

## 🎯 Objective

Build a complete ML system that:
- Trains a churn prediction model using scikit-learn Pipelines
- Serves predictions via FastAPI
- Stores **all predictions** in PostgreSQL
- Detects **numerical and categorical data drift**
- Exposes drift status via API
- Runs fully containerized using Docker Compose

---

## 📁 Project Structure

```text
project/
├── app/
│   ├── main.py              # FastAPI application & endpoints
│   ├── ml_pipeline.py       # ML pipeline definition
│   ├── drift_detection.py   # Drift detection logic (KS & Chi-Square)
│   ├── database.py          # SQLModel + PostgreSQL connection
│   └── models.py            # Pydantic & SQLModel schemas
├── data/
│   ├── train_model.py       # Model training script
│   └── reference_stats.json # Training reference statistics
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🧠 Model & ML Pipeline

### Dataset
- **Bank Customer Churn Dataset**
- Target: `Exited` (0 = stays, 1 = churns)

### Features
- Numerical: CreditScore, Age, Tenure, Balance, NumOfProducts, EstimatedSalary
- Categorical: Geography, Gender
- Binary: HasCrCard, IsActiveMember

### Pipeline Design

The model is built using a **scikit-learn Pipeline**:

- Numerical features → `StandardScaler`
- Categorical features → `OneHotEncoder(handle_unknown="ignore")`
- Classifier → `LogisticRegression`

This ensures:
- Identical preprocessing during training and inference
- No feature mismatch bugs
- Production-safe inference

The trained pipeline is saved using `joblib`:

```text
data/churn_pipeline.joblib
```

---

## 🚀 FastAPI Endpoints

### 🔹 POST /predict

**Purpose:**
- Perform churn prediction
- Run drift detection
- Persist prediction to PostgreSQL

**Input (JSON):**
```json
{
  "CreditScore": 619,
  "Geography": "France",
  "Gender": "Female",
  "Age": 42,
  "Tenure": 2,
  "Balance": 0,
  "NumOfProducts": 1,
  "HasCrCard": 1,
  "IsActiveMember": 1,
  "EstimatedSalary": 101348.88
}
```

**Output:**
```json
{
  "prediction": 0,
  "probability": 0.36,
  "prediction_id": 1,
  "timestamp": "2026-01-21T17:16:57",
  "drift_detection": {
    "numerical_drift": false,
    "categorical_drift": false,
    "drift_score": 0.0
  }
}
```

---

### 🔹 GET /drift/churn?n_days_before=7

**Purpose:**
- Compare recent predictions vs training data
- Detect distribution shifts

**Returns:**
- Numerical drift (Kolmogorov–Smirnov test)
- Categorical drift (Chi-Square test)
- Per-feature drift details

---

### 🔹 GET /health

**Purpose:**
- Health check endpoint
- Verifies:
  - API is running
  - Database connectivity
  - Model loaded

---

## 📉 Drift Detection Strategy

### 1️⃣ Numerical Drift

- **Method:** Kolmogorov–Smirnov Test
- **Compared Features:**
  - CreditScore
  - Age
  - Tenure
  - Balance
  - NumOfProducts
  - EstimatedSalary

**Decision Rule:**
- `p_value < 0.05` → drift detected

---

### 2️⃣ Categorical Drift

- **Method:** Chi-Square Test
- **Compared Features:**
  - Geography
  - Gender

**Decision Rule:**
- Distribution change with `p_value < 0.05`

---

### 3️⃣ Minimum Sample Guard (Important)

To avoid false positives:

- Drift detection runs **only if recent predictions ≥ 50**
- If not enough data:
  ```json
  "reason": "insufficient_data"
  ```

This is a **production-grade safety mechanism**.

---

## 🗄️ PostgreSQL Database Design

### Tables

#### training_data
Stores original training dataset for drift reference.

#### predictions
Stores **every inference** with full context.

### Stored Fields
- Input features (all 10 features)
- Prediction result
- Prediction probability
- Numerical drift flag
- Categorical drift flag
- Timestamp

---

## 🔍 SQL-Level Verification (Database Inside)

### Example: View recent predictions
```sql
SELECT id, "CreditScore", "Geography", prediction, probability, numerical_drift, timestamp
FROM predictions
ORDER BY timestamp DESC
LIMIT 5;
```

### Example: Count drifted predictions
```sql
SELECT COUNT(*) FROM predictions WHERE numerical_drift = true;
```

This confirms:
- Predictions are persisted
- Drift flags are written correctly

---

## 🐳 Docker Compose Deployment

### Services

- **FastAPI** (port `8502`)
- **PostgreSQL 16** (persistent volume)

```bash
docker compose up --build
```

Swagger UI:
```text
http://localhost:8502/docs
```

---

## ✅ Final Outcome

✔ End-to-end ML pipeline
✔ Production-safe inference
✔ Drift detection with statistical tests
✔ Database persistence
✔ Dockerized deployment
✔ SQL-verifiable monitoring

---

## 🏁 Conclusion

This project demonstrates a **complete MLOps lifecycle**:

> **Training → Serving → Monitoring → Drift Detection → Persistence**

It reflects real-world best practices and is suitable for **production-grade ML systems**.

---

👩‍💻 *Prepared for MLOps Week-10 Homework*
