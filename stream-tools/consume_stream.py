"""Read processed and dead-letter topics for local debugging."""
from __future__ import annotations

import json
import os

from confluent_kafka import Consumer


def main() -> int:
    broker = os.getenv("KAFKA_BROKER", "localhost:19092")
    topics = [
        item.strip()
        for item in os.getenv(
            "CONSUMER_TOPICS", "processed-transactions,fraudpulse-dead-letter"
        ).split(",")
        if item.strip()
    ]
    consumer = Consumer(
        {
            "bootstrap.servers": broker,
            "group.id": os.getenv("CONSUMER_GROUP_ID", "fraudpulse-stream-observer"),
            "auto.offset.reset": "latest",
            "enable.auto.commit": True,
        }
    )
    consumer.subscribe(topics)
    print(f"Observing {', '.join(topics)} on {broker}; Ctrl+C to stop")
    try:
        while True:
            message = consumer.poll(1.0)
            if message is None:
                continue
            if message.error():
                print(f"Kafka consumer error: {message.error()}")
                continue
            raw = message.value() or b""
            try:
                payload = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError):
                print(f"[{message.topic()}] non-JSON payload ({len(raw)} bytes)")
                continue

            if message.topic() == "processed-transactions":
                assessment = payload.get("risk_assessment", {})
                print(
                    f"[SCORED] id={assessment.get('transaction_id', 'unknown')} "
                    f"decision={assessment.get('decision', 'unknown')} "
                    f"risk={assessment.get('risk_probability', 'n/a')}"
                )
            else:
                print(f"[DLQ] {json.dumps(payload, ensure_ascii=False)}")
    except KeyboardInterrupt:
        print("Stopping observer...")
    finally:
        consumer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
