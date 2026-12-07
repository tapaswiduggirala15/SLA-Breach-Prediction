import os
import numpy as np
import pandas as pd

COLUMNS = [
    "record_id", "requests_per_second", "cpu_utilization",
    "pending_requests", "upstream_latency", "retry_rate",
    "active_instances", "cache_hit_rate", "promotion_active",
    "sla_breach"
]

def generate_dataset(n, seed, version):
    rng = np.random.default_rng(seed)

    # Independent normalized draws.
    a = rng.uniform(0, 1, n)
    b = rng.uniform(0, 1, n)
    c = rng.uniform(0, 1, n)
    d = rng.uniform(0, 1, n)
    e = rng.uniform(0, 1, n)
    f = rng.uniform(0, 1, n)
    g = rng.uniform(0, 1, n)
    h = rng.binomial(1, 0.5, n)

    # Changed-condition distribution: flash-sale pressure.
    if version == "V2":
        a = rng.uniform(0.25, 1, n)
        c = rng.uniform(0.25, 1, n)
        d = rng.uniform(0.25, 1, n)
        e = rng.uniform(0.25, 1, n)

    # Map to physical ranges; integer values are rounded.
    a_phys = np.rint(50 + a * (2000 - 50)).astype(int)
    b_phys = 10 + b * 90
    c_phys = np.rint(c * 1500).astype(int)
    d_phys = 50 + d * (900 - 50)
    e_phys = e * 35
    f_phys = np.rint(2 + f * (20 - 2)).astype(int)
    g_phys = 10 + g * 85

    # Recompute normalized values from the mapped physical values.
    an = (a_phys - 50) / 1950
    bn = (b_phys - 10) / 90
    cn = c_phys / 1500
    dn = (d_phys - 50) / 850
    en = e_phys / 35
    fn = (f_phys - 2) / 18
    gn = (g_phys - 10) / 85

    risk = (
        0.16 * an + 0.14 * bn + 0.13 * cn + 0.14 * dn
        + 0.10 * en + 0.11 * (1 - fn) + 0.09 * (1 - gn)
        + 0.05 * h + 0.17 * an * en
    )
    noise = rng.normal(0, 0.09, n)
    target = ((risk + noise) >= 0.55).astype(int)

    return pd.DataFrame({
        "record_id": [f"{version}_{i:04d}" for i in range(n)],
        "requests_per_second": a_phys,
        "cpu_utilization": b_phys,
        "pending_requests": c_phys,
        "upstream_latency": d_phys,
        "retry_rate": e_phys,
        "active_instances": f_phys,
        "cache_hit_rate": g_phys,
        "promotion_active": h,
        "sla_breach": target
    })[COLUMNS]

def main():
    os.makedirs("data", exist_ok=True)
    v1 = generate_dataset(800, 42, "V1")
    v2 = generate_dataset(400, 43, "V2")
    v1.to_csv("data/V1.csv", index=False)
    v2.to_csv("data/V2.csv", index=False)
    print("Created data/V1.csv:", v1.shape)
    print("Created data/V2.csv:", v2.shape)
    print("V1 class counts:", v1["sla_breach"].value_counts().to_dict())
    print("V2 class counts:", v2["sla_breach"].value_counts().to_dict())

if __name__ == "__main__":
    main()
