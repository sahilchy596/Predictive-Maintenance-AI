import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from pm.features import add_features, load_data
from pm.predict import predict

READING = {"type": "L", "air_temp_k": 300.0, "process_temp_k": 310.0,
           "speed_rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 100}


def test_no_leakage_columns():
    X, _ = load_data()
    assert not {"TWF", "HDF", "PWF", "OSF", "RNF"} & set(X.columns)


def test_engineered_features():
    out = add_features(pd.DataFrame([READING]))
    assert out.temp_diff_k.iloc[0] == 10
    assert out.strain.iloc[0] == 4000


def test_overloaded_machine_is_riskier():
    stressed = {**READING, "speed_rpm": 1300, "torque_nm": 70.0, "tool_wear_min": 220}
    p = predict(pd.DataFrame([READING, stressed])).failure_probability
    assert p[1] > p[0]


def test_bad_type_rejected():
    with pytest.raises(ValueError):
        predict(pd.DataFrame([{**READING, "type": "X"}]))


def test_api():
    client = TestClient(app)
    assert client.post("/predict", json=READING).status_code == 200
    assert client.post("/predict", json={**READING, "torque_nm": -1}).status_code == 422
