"""Publish a bounded CSV file to raw-transactions in file order."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from confluent_kafka import KafkaException, Producer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csv_events import MAX_CSV_BYTES, parse_csv_events  # noqa: E402


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python stream-tools/publish_csv.py transactions.csv", file=sys.stderr)
        return 2

    source = Path(sys.argv[1]).expanduser()
    if not source.is_file():
        print(f"CSV file not found: {source}", file=sys.stderr)
        return 2
    with source.open("rb") as stream:
        contents = stream.read(MAX_CSV_BYTES + 1)
    events = parse_csv_events(contents)
    broker = os.getenv("KAFKA_BROKER", "localhost:19092")
    topic = os.getenv("KAFKA_TOPIC", "raw-transactions")
    producer = Producer({"bootstrap.servers": broker, "client.id": "fraudpulse-csv-publisher"})

    deadline = time.monotonic() + 60
    while True:
        try:
            producer.list_topics(timeout=3)
            break
        except KafkaException:
            if time.monotonic() >= deadline:
                raise
            time.sleep(2)

    delivery_errors: list[str] = []

    def delivery_report(error, _message) -> None:
        if error is not None and len(delivery_errors) < 10:
            delivery_errors.append(str(error))

    for event in events:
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
    remaining = producer.flush(30)
    if remaining or delivery_errors:
        details = "; ".join(delivery_errors[:5])
        raise RuntimeError(
            f"CSV delivery incomplete: {remaining} messages pending; errors: {details}"
        )
    print(f"Published {len(events)} validated transactions from {source.name} to {topic}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
