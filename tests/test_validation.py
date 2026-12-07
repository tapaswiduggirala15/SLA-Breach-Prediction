import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from api import app, PaymentRequest

client = TestClient(app)

VALID = {
    "requests_per_second": 500,
    "cpu_utilization": 65,
    "pending_requests": 200,
    "upstream_latency": 250,
    "retry_rate": 5,
    "active_instances": 10,
    "cache_hit_rate": 80,
    "promotion_active": 0
}

def test_valid_input_accepted():
    request = PaymentRequest(**VALID)
    assert request.cpu_utilization == 65

def test_negative_request_rate_rejected():
    bad = {**VALID, "requests_per_second": -1}
    with pytest.raises(ValidationError):
        PaymentRequest(**bad)

def test_cpu_above_100_rejected():
    bad = {**VALID, "cpu_utilization": 120}
    with pytest.raises(ValidationError):
        PaymentRequest(**bad)

def test_cpu_below_10_rejected():
    bad = {**VALID, "cpu_utilization": 9}
    with pytest.raises(ValidationError):
        PaymentRequest(**bad)

def test_api_rejects_invalid_request():
    bad = {**VALID, "cpu_utilization": 120}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
