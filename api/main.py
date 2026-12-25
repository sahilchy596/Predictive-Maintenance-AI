"""REST API: uvicorn api.main:app --reload"""
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from pm.predict import predict

app = FastAPI(title="Predictive Maintenance API", version="1.0.0")


class Reading(BaseModel):
    type: Literal["L", "M", "H"]
    air_temp_k: float = Field(gt=250, lt=350)
    process_temp_k: float = Field(gt=250, lt=400)
    speed_rpm: float = Field(gt=0, lt=5000)
    torque_nm: float = Field(ge=0, lt=150)
    tool_wear_min: float = Field(ge=0, lt=500)


class Prediction(BaseModel):
    failure_probability: float
    alert: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict_one(reading: Reading):
    return predict(pd.DataFrame([reading.model_dump()])).iloc[0].to_dict()
