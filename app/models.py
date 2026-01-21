from typing import Optional
from datetime import datetime, timezone
from sqlmodel import SQLModel, Field


# ---------- DB TABLES ----------

class TrainingData(SQLModel, table=True):
    __tablename__ = "training_data"

    id: Optional[int] = Field(default=None, primary_key=True)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), index=True)

    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float

    Exited: int  # target


class Prediction(SQLModel, table=True):
    __tablename__ = "predictions"

    id: Optional[int] = Field(default=None, primary_key=True)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), index=True)

    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float

    prediction: int
    probability: float

    numerical_drift: bool = Field(default=False, index=True)
    categorical_drift: bool = Field(default=False, index=True)
    drift_score: float = Field(default=0.0)


# ---------- API SCHEMAS ----------

class PredictRequest(SQLModel):
    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


class DriftResult(SQLModel):
    numerical_drift: bool
    categorical_drift: bool
    drift_score: float
    details: dict


class PredictResponse(SQLModel):
    prediction: int
    probability: float
    prediction_id: int
    timestamp: datetime
    drift_detection: DriftResult
