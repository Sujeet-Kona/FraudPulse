"""Synthetic RiskForge-v1 transaction events for local streaming demos.

This generator creates schema-valid events only. It does not label transactions
as fraud and does not claim that synthetic anomalies are model-ground-truth.
"""
from __future__ import annotations

import random
import uuid
from typing import Any

SCHEMA_VERSION = "riskforge-transaction-v1"
CARD_IDS = tuple(range(100_001, 100_051))
PRODUCT_CODES = ("W", "C", "R", "H", "S")
CARD_TYPES = ("debit", "credit")
EMAIL_DOMAINS = ("gmail.com", "yahoo.com", "outlook.com", "hotmail.com")


def build_event(
    *,
    sequence: int,
    base_timestamp: int,
    rng: random.Random,
    baselines: dict[int, float],
    anomaly_probability: float = 0.05,
) -> dict[str, Any]:
    """Build one event matching the strict FraudPulse/RiskForge v1 contract."""
    if sequence < 0:
        raise ValueError("sequence must be non-negative")
    if not 0.0 <= anomaly_probability <= 1.0:
        raise ValueError("anomaly_probability must be between 0 and 1")

    card_id = rng.choice(CARD_IDS)
    baseline = baselines.setdefault(card_id, rng.uniform(18.0, 180.0))
    is_synthetic_anomaly = rng.random() < anomaly_probability
    amount = max(1.0, rng.gauss(baseline, max(2.0, baseline * 0.18)))
    if is_synthetic_anomaly:
        amount *= rng.uniform(5.0, 12.0)

    addr1 = 1000 + (card_id % 700)
    addr2 = 10 + (card_id % 80)
    if is_synthetic_anomaly and rng.random() < 0.35:
        addr1 = rng.randint(1000, 2500)
        addr2 = rng.randint(10, 120)

    transaction = {
        "TransactionID": uuid.uuid4().hex,
        # One simulated second per event guarantees strict prior ordering even
        # when the generator publishes faster than one event per wall-clock second.
        "TransactionDT": base_timestamp + sequence,
        "TransactionAmt": round(amount, 2),
        "card1": card_id,
        "addr1": addr1,
        "addr2": addr2,
        "ProductCD": rng.choice(PRODUCT_CODES),
        "card6": rng.choice(CARD_TYPES),
        "P_emaildomain": rng.choice(EMAIL_DOMAINS),
        "R_emaildomain": rng.choice(EMAIL_DOMAINS),
        "C1": float(rng.randint(1, 12)),
        "C2": float(rng.randint(1, 12)),
        "C11": float(rng.randint(1, 10)),
        "C13": float(rng.randint(1, 20)),
        "D2": round(rng.uniform(0.0, 30.0), 2),
        "D3": round(rng.uniform(0.0, 30.0), 2),
        "D4": round(rng.uniform(0.0, 30.0), 2),
        "D8": round(rng.uniform(0.0, 30.0), 2),
        "D10": round(rng.uniform(0.0, 30.0), 2),
        "D11": round(rng.uniform(0.0, 30.0), 2),
        "D15": round(rng.uniform(0.0, 30.0), 2),
    }
    return {"schema_version": SCHEMA_VERSION, "transaction": transaction}
