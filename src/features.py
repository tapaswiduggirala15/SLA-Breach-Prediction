import pandas as pd

RAW_FEATURES = [
    "requests_per_second", "cpu_utilization", "pending_requests",
    "upstream_latency", "retry_rate", "active_instances",
    "cache_hit_rate", "promotion_active"
]
MODEL_FEATURES = RAW_FEATURES + ["request_load", "retry_pressure"]

def add_features(data):
    """Apply the same deterministic feature transformation at train and inference."""
    frame = pd.DataFrame(data).copy()
    frame["request_load"] = (
        frame["requests_per_second"] / frame["active_instances"]
    )
    frame["retry_pressure"] = (
        frame["retry_rate"] * frame["pending_requests"]
    )
    return frame
