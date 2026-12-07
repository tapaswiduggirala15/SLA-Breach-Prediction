import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.features import RAW_FEATURES

app = FastAPI(title="SLA Breach Prediction API", version="1.0")
MODEL_PATH = "models/final_model.pkl"

class PaymentRequest(BaseModel):
    requests_per_second: int = Field(ge=50, le=2000)
    cpu_utilization: float = Field(ge=10, le=100)
    pending_requests: int = Field(ge=0, le=1500)
    upstream_latency: float = Field(ge=50, le=900)
    retry_rate: float = Field(ge=0, le=35)
    active_instances: int = Field(ge=2, le=20)
    cache_hit_rate: float = Field(ge=10, le=95)
    promotion_active: int = Field(ge=0, le=1)

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(request: PaymentRequest):
    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame([request.model_dump()])[RAW_FEATURES]
    prediction = int(model.predict(row)[0])
    return {
        "prediction": prediction,
        "result": "SLA Breach Risk" if prediction == 1 else "Service Stable"
    }
