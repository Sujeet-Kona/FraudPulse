from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream-tools"))
sys.path.insert(0, str(ROOT))

from transaction_events import build_event  # noqa: E402
from services.riskforge_contract import validate_transaction_envelope  # noqa: E402


class TransactionGeneratorTests(unittest.TestCase):
    def test_generated_event_matches_versioned_contract(self) -> None:
        event = build_event(
            sequence=0,
            base_timestamp=1_800_000_000,
            rng=random.Random(42),
            baselines={},
        )
        validated = validate_transaction_envelope(event)
        self.assertEqual(validated["schema_version"], "riskforge-transaction-v1")
        self.assertEqual(validated["transaction"]["TransactionDT"], 1_800_000_000)

    def test_events_have_strictly_increasing_timestamps(self) -> None:
        rng = random.Random(7)
        baselines: dict[int, float] = {}
        events = [
            build_event(
                sequence=i,
                base_timestamp=1_800_000_000,
                rng=rng,
                baselines=baselines,
            )
            for i in range(4)
        ]
        timestamps = [event["transaction"]["TransactionDT"] for event in events]
        self.assertEqual(timestamps, sorted(set(timestamps)))

    def test_synthetic_anomaly_is_not_leaked_as_a_contract_field(self) -> None:
        event = build_event(
            sequence=0,
            base_timestamp=1_800_000_000,
            rng=random.Random(1),
            baselines={},
            anomaly_probability=1.0,
        )
        transaction = event["transaction"]
        self.assertNotIn("is_fraud", transaction)
        self.assertNotIn("fraud_pattern", transaction)
        validate_transaction_envelope(event)

    def test_invalid_anomaly_probability_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_event(
                sequence=0,
                base_timestamp=1_800_000_000,
                rng=random.Random(1),
                baselines={},
                anomaly_probability=1.5,
            )


if __name__ == "__main__":
    unittest.main()
