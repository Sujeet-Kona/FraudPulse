"""Publish synthetic, schema-valid events to FraudPulse raw-transactions."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

from confluent_kafka import KafkaException, Producer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transaction_events import build_event


def main() -> int:
    broker = os.getenv("KAFKA_BROKER", "localhost:19092")
    topic = os.getenv("KAFKA_TOPIC", "raw-transactions")
    rate = float(os.getenv("TRANSACTIONS_PER_SECOND", "2"))
    anomaly_rate = float(os.getenv("SYNTHETIC_ANOMALY_RATE", "0.05"))
    count = int(os.getenv("TRANSACTION_COUNT", "0"))
    seed = int(os.getenv("GENERATOR_SEED", "2026"))
    if rate <= 0 or count < 0:
        raise ValueError("TRANSACTIONS_PER_SECOND must be positive and TRANSACTION_COUNT non-negative")

    producer = Producer({"bootstrap.servers": broker, "client.id": "fraudpulse-demo-generator"})
    deadline = time.monotonic() + 60
    while True:
        try:
            producer.list_topics(timeout=3)
            break
        except KafkaException:
            if time.monotonic() >= deadline:
                raise
            time.sleep(2)

    rng = random.Random(seed)
    baselines: dict[int, float] = {}
    base_timestamp = int(os.getenv("GENERATOR_START_DT", "1000000"))
    if base_timestamp < 0:
        raise ValueError("GENERATOR_START_DT must be a non-negative elapsed-second value")
    sequence = 0
    delivery_errors: list[str] = []

    def delivery_report(error, _message) -> None:
        if error is not None and len(delivery_errors) < 10:
            delivery_errors.append(str(error))

    print(f"Publishing to {topic} at {rate:g} events/s; synthetic anomaly rate={anomaly_rate:g}")
    try:
        while count == 0 or sequence < count:
            event = build_event(
                sequence=sequence,
                base_timestamp=base_timestamp,
                rng=rng,
                baselines=baselines,
                anomaly_probability=anomaly_rate,
            )
            while True:
                try:
                    producer.produce(
                        topic,
                        key=b"riskforge-history-v1",
                        value=json.dumps(event, separators=(",", ":")).encode(),
                        callback=delivery_report,
                    )
                    break
                except BufferError:
                    producer.poll(1)
            producer.poll(0)
            sequence += 1
            if sequence % 100 == 0:
                print(f"Published {sequence} events")
            time.sleep(1.0 / rate)
    except KeyboardInterrupt:
        print("Stopping generator...")
    finally:
        remaining = producer.flush(15)
        if remaining or delivery_errors:
            print(
                f"Warning: {remaining} messages pending; delivery errors: "
                + "; ".join(delivery_errors[:5])
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
