"""Exercise Rust detector, Kafka, Redis history and permanent API-error DLQ."""
from __future__ import annotations

import json
import time
import urllib.request
import uuid
from urllib.error import URLError

from confluent_kafka import Consumer, Producer

BROKER = "localhost:29092"
ADMIN = "http://localhost:28000"
PROCESSED = "processed-transactions"
DLQ = "fraudpulse-dead-letter"
RAW = "raw-transactions"


def http_json(path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        f"{ADMIN}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())


def wait_until(predicate, timeout: float, description: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except (OSError, URLError, TimeoutError):
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for {description}")


def event(transaction_id: str, timestamp: int) -> dict:
    return {
        "schema_version": "riskforge-transaction-v1",
        "transaction": {
            "TransactionID": transaction_id,
            "TransactionDT": timestamp,
            "TransactionAmt": 75.0,
            "card1": 123456,
            "addr1": 315.0,
            "addr2": 87.0,
            "ProductCD": "W",
            "card6": "debit",
        },
    }


def publish(producer: Producer, payload: dict) -> None:
    producer.produce(
        RAW,
        key=b"riskforge-history-v1",
        value=json.dumps(payload).encode(),
    )
    if producer.flush(10):
        raise RuntimeError("input event was not delivered")


def receive_topic(consumer: Consumer, expected_topic: str, timeout: float = 30) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        message = consumer.poll(1)
        if message is None or message.error():
            continue
        if message.topic() == expected_topic:
            return json.loads(message.value())
    raise TimeoutError(f"no message received from {expected_topic}")


def main() -> int:
    wait_until(lambda: http_json("/health").get("status") == "ok", 45, "mock RiskForge health")
    wait_until(
        lambda: urllib.request.urlopen("http://localhost:28001/metrics", timeout=2).status == 200,
        60,
        "Rust detector metrics endpoint",
    )

    consumer = Consumer(
        {
            "bootstrap.servers": BROKER,
            "group.id": f"fraudpulse-integration-{uuid.uuid4().hex}",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    consumer.subscribe([PROCESSED, DLQ])
    producer = Producer({"bootstrap.servers": BROKER, "client.id": "fraudpulse-integration-smoke"})

    try:
        deadline = time.monotonic() + 20
        while not consumer.assignment() and time.monotonic() < deadline:
            consumer.poll(0.25)
        if not consumer.assignment():
            raise TimeoutError("Kafka observer did not receive a partition assignment")

        first = event("integration-txn-1", 1_000_000)
        publish(producer, first)
        first_output = receive_topic(consumer, PROCESSED)
        if first_output.get("risk_assessment", {}).get("decision") != "ALLOW":
            raise AssertionError(f"unexpected mock assessment: {first_output}")

        # Exact replay: same transaction and same point-in-time history.
        publish(producer, first)
        replay_output = receive_topic(consumer, PROCESSED)
        if replay_output.get("risk_assessment", {}).get("decision") != "ALLOW":
            raise AssertionError(f"unexpected replay assessment: {replay_output}")

        replay_state = http_json("/__admin/state")
        if len(replay_state["attempts"]) != 2:
            raise AssertionError("exact replay did not produce a second HTTP attempt")
        if len(replay_state["scored_requests"]) != 1:
            raise AssertionError("exact replay was scored more than once")
        if replay_state["idempotency_records"] != 1:
            raise AssertionError("exact replay created an extra idempotency record")

        attempts = replay_state["attempts"]
        if attempts[0]["idempotency_key"] != attempts[1]["idempotency_key"]:
            raise AssertionError("exact replay changed its idempotency key")
        if attempts[0]["request_hash"] != attempts[1]["request_hash"]:
            raise AssertionError("exact replay changed its canonical request hash")

        # Reusing the same transaction ID with a changed payload must conflict.
        changed = json.loads(json.dumps(first))
        changed["transaction"]["TransactionAmt"] += 1.0
        publish(producer, changed)
        conflict_dead_letter = receive_topic(consumer, DLQ)
        conflict_error = conflict_dead_letter.get("error", "")
        if not conflict_error.startswith("RiskForge permanent HTTP 409"):
            raise AssertionError(
                f"changed payload did not produce HTTP 409 DLQ: {conflict_dead_letter}"
            )

        conflict_state = http_json("/__admin/state")
        if len(conflict_state["scored_requests"]) != 1:
            raise AssertionError("conflicting payload was incorrectly scored")
        if conflict_state["idempotency_records"] != 1:
            raise AssertionError("conflicting payload changed idempotency records")

        conflict_attempts = conflict_state["attempts"]
        if conflict_attempts[0]["idempotency_key"] != conflict_attempts[2]["idempotency_key"]:
            raise AssertionError("changed payload did not reuse the original idempotency key")
        if conflict_attempts[0]["request_hash"] == conflict_attempts[2]["request_hash"]:
            raise AssertionError("changed payload unexpectedly retained the original request hash")

        second = event("integration-txn-2", 1_000_001)
        publish(producer, second)
        second_output = receive_topic(consumer, PROCESSED)
        if second_output.get("risk_assessment", {}).get("decision") != "ALLOW":
            raise AssertionError(f"unexpected mock assessment: {second_output}")

        # A transaction sharing the second event's timestamp must not see it.
        same_timestamp = event("integration-txn-3", 1_000_001)
        publish(producer, same_timestamp)
        same_timestamp_output = receive_topic(consumer, PROCESSED)
        if same_timestamp_output.get("risk_assessment", {}).get("decision") != "ALLOW":
            raise AssertionError(f"unexpected mock assessment: {same_timestamp_output}")

        http_json("/__admin/status", {"status": 422})
        fourth = event("integration-txn-4", 1_000_002)
        publish(producer, fourth)
        dead_letter = receive_topic(consumer, DLQ)
        if "422" not in json.dumps(dead_letter):
            raise AssertionError(f"dead-letter record omitted HTTP 422 reason: {dead_letter}")

        # The last successfully scored timestamp is 1_000_001: the 422 event
        # does not advance the watermark. A newly arriving older event must
        # be dead-lettered before RiskForge is called.
        late = event("integration-txn-late", 1_000_000)
        publish(producer, late)
        late_dead_letter = receive_topic(consumer, DLQ)
        if "older than the last successfully scored event" not in json.dumps(late_dead_letter):
            raise AssertionError(f"out-of-order event was not rejected by the timestamp watermark: {late_dead_letter}")

        requests = http_json("/__admin/requests")["requests"]
        if len(requests) != 6:
            raise AssertionError(f"expected six RiskForge calls, received {len(requests)}")

        state = http_json("/__admin/state")
        if len(state["scored_requests"]) != 3:
            raise AssertionError(
                f"expected three new scoring operations, got {len(state['scored_requests'])}"
            )
        if state["idempotency_records"] != 3:
            raise AssertionError(
                f"expected three idempotency records, got {state['idempotency_records']}"
            )

        # RiskForge history rows intentionally contain model input fields, not TransactionID.
        # Use TransactionDT to verify the strict point-in-time window at the API boundary.
        def history_timestamps(request: dict) -> set[int]:
            timestamps = set()
            for row in request["history"]:
                transaction = row.get("transaction", row)
                timestamp = transaction.get("TransactionDT")
                if timestamp is None:
                    raise AssertionError(f"history row omitted TransactionDT: {row}")
                timestamps.add(timestamp)
            return timestamps

        second_history = history_timestamps(requests[3])
        if 1_000_000 not in second_history:
            raise AssertionError("second request did not include the first transaction")

        same_timestamp_history = history_timestamps(requests[4])
        if 1_000_000 not in same_timestamp_history:
            raise AssertionError("same-timestamp request lost the earlier timestamp history")
        if 1_000_001 in same_timestamp_history:
            raise AssertionError("same-timestamp transactions influenced one another")

        fourth_history = history_timestamps(requests[5])
        if not {1_000_000, 1_000_001} <= fourth_history:
            raise AssertionError(f"later request did not include the completed timestamp group: {fourth_history}")

        print("PASS: Kafka -> Rust -> Redis history -> RiskForge stub -> processed topic")
        print("PASS: exact replay returns cached response without a second scoring operation")
        print("PASS: changed payload with reused idempotency key -> HTTP 409 DLQ")
        print("PASS: same-timestamp transactions do not influence one another")
        print("PASS: permanent RiskForge 422 -> dead-letter topic")
        print("PASS: out-of-order TransactionDT -> dead-letter before inference")
        return 0
    finally:
        consumer.close()


if __name__ == "__main__":
    raise SystemExit(main())
