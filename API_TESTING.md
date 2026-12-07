# API testing with Python requests (no Swagger UI)

Start the API in terminal 1:
```bash
uvicorn api:app --reload
```

In terminal 2, create `api_client.py` with the code below and run `python api_client.py`.

```python
import requests

url = "http://127.0.0.1:8000/predict"
valid = {
    "requests_per_second": 1500,
    "cpu_utilization": 90,
    "pending_requests": 1200,
    "upstream_latency": 800,
    "retry_rate": 30,
    "active_instances": 5,
    "cache_hit_rate": 30,
    "promotion_active": 1
}

# Valid prediction 1
r1 = requests.post(url, json=valid)
print("Valid 1:", r1.status_code, r1.json())

# Valid prediction 2
valid2 = {**valid, "requests_per_second": 250, "cpu_utilization": 30}
r2 = requests.post(url, json=valid2)
print("Valid 2:", r2.status_code, r2.json())

# Invalid CPU value: should return HTTP 422
invalid = {**valid, "cpu_utilization": 120}
r3 = requests.post(url, json=invalid)
print("Invalid:", r3.status_code, r3.json())
```
