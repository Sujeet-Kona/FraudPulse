use anyhow::{anyhow, Context, Result};
use lazy_static::lazy_static;
use prometheus::{
    register_counter, register_histogram, register_histogram_vec, register_int_counter_vec,
    Counter, Encoder, Histogram, HistogramVec, IntCounterVec, TextEncoder,
};
use rdkafka::{
    config::ClientConfig,
    consumer::{CommitMode, Consumer, StreamConsumer},
    message::{BorrowedMessage, Message},
    producer::{FutureProducer, FutureRecord},
};
use redis::AsyncCommands;
use reqwest::{Client, StatusCode};
use serde_json::{json, Map, Value};
use std::{
    collections::BTreeMap,
    env,
    time::{Duration, Instant},
};
use warp::Filter;

lazy_static! {
    static ref TX_RECEIVED: Counter = register_counter!("transactions_received_total", "Transactions consumed from Kafka").unwrap();
    static ref TX_SCORED: Counter = register_counter!("transactions_scored_total", "Transactions successfully scored by RiskForge").unwrap();
    static ref TX_DEAD_LETTERED: Counter = register_counter!("transactions_dead_lettered_total", "Malformed input events and permanent RiskForge rejections isolated in the dead-letter topic").unwrap();
    static ref DECISIONS: IntCounterVec = register_int_counter_vec!("risk_decisions_total", "RiskForge decisions by band", &["decision"]).unwrap();
    static ref PROCESSING_TIME: Histogram = register_histogram!("transaction_processing_seconds", "Event processing duration through output publication, measured before offset commit").unwrap();
    static ref RISKFORGE_HTTP_TIME: Histogram = register_histogram!(
        "detector_riskforge_http_request_seconds",
        "RiskForge HTTP request duration until response headers or transport error"
    ).unwrap();
    static ref KAFKA_PUBLISH_TIME: HistogramVec = register_histogram_vec!(
        "detector_kafka_publish_seconds",
        "Kafka publish acknowledgement duration",
        &["destination"]
    ).unwrap();
    static ref SNAPSHOT_REPLAYS: Counter = register_counter!(
        "detector_request_snapshot_replays_total",
        "Consumed events that reused an existing persisted request snapshot"
    ).unwrap();
}

const SCHEMA_VERSION: &str = "riskforge-transaction-v1";
const HISTORY_SECONDS: i64 = 86_400;
const MAX_HISTORY_TRANSACTIONS: usize = 2_000;
const REQUEST_SNAPSHOT_TTL_SECONDS: usize = 7 * 24 * 60 * 60;

fn required_str<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow!("{key} must be a non-empty string"))
}

fn required_i64(value: &Value, key: &str) -> Result<i64> {
    value
        .get(key)
        .and_then(Value::as_i64)
        .filter(|n| *n >= 0)
        .ok_or_else(|| anyhow!("{key} must be a non-negative integer"))
}

fn required_number(value: &Value, key: &str) -> Result<f64> {
    value
        .get(key)
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n >= 0.0)
        .ok_or_else(|| anyhow!("{key} must be a finite non-negative number"))
}

fn validate_event(event: &Value) -> Result<&Map<String, Value>> {
    let envelope = event
        .as_object()
        .ok_or_else(|| anyhow!("event envelope must be an object"))?;
    if envelope.len() != 2
        || event.get("schema_version").and_then(Value::as_str) != Some(SCHEMA_VERSION)
    {
        return Err(anyhow!(
            "event envelope must contain only the supported schema_version and transaction"
        ));
    }
    let tx = event
        .get("transaction")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("transaction must be an object"))?;
    let allowed = [
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        "card1",
        "addr1",
        "addr2",
        "ProductCD",
        "card6",
        "P_emaildomain",
        "R_emaildomain",
        "C1",
        "C2",
        "C11",
        "C13",
        "D2",
        "D3",
        "D4",
        "D8",
        "D10",
        "D11",
        "D15",
    ];
    if let Some(unknown) = tx.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(anyhow!("unknown transaction field: {unknown}"));
    }
    let tx_value = Value::Object(tx.clone());
    let transaction_id = required_str(&tx_value, "TransactionID")?;
    if transaction_id.chars().count() > 64 {
        return Err(anyhow!("TransactionID must be at most 64 characters"));
    }
    required_i64(&tx_value, "TransactionDT")?;
    required_number(&tx_value, "TransactionAmt")?;
    if !tx.get("card1").is_some_and(Value::is_i64) {
        return Err(anyhow!(
            "card1 must be an integer, matching RiskForge's request schema"
        ));
    }
    for field in ["ProductCD", "card6", "P_emaildomain", "R_emaildomain"] {
        if let Some(value) = tx.get(field) {
            if !value.is_null() && !value.is_string() {
                return Err(anyhow!("{field} must be a string or null"));
            }
        }
    }
    for field in [
        "addr1", "addr2", "C1", "C2", "C11", "C13", "D2", "D3", "D4", "D8", "D10", "D11", "D15",
    ] {
        if let Some(value) = tx.get(field) {
            if !value.is_null() && !value.as_f64().is_some_and(|number| number.is_finite()) {
                return Err(anyhow!("{field} must be a finite number or null"));
            }
        }
    }
    Ok(tx)
}

fn is_retryable_status(status: StatusCode) -> bool {
    status.is_server_error()
        || matches!(
            status,
            StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_EARLY | StatusCode::TOO_MANY_REQUESTS
        )
}

async fn history_source_exceeds_limit(
    conn: &mut redis::aio::Connection,
    tx: &Map<String, Value>,
) -> Result<bool> {
    let now = required_i64(&Value::Object(tx.clone()), "TransactionDT")?;
    let lower = now - HISTORY_SECONDS;
    for key in redis_keys(tx) {
        let count: usize = conn
            .zcount(&key, format!("({lower}"), format!("({now}"))
            .await
            .with_context(|| format!("counting point-in-time history in {key}"))?;
        if count > MAX_HISTORY_TRANSACTIONS {
            return Ok(true);
        }
    }
    Ok(false)
}

fn is_out_of_order(transaction_dt: i64, last_seen: Option<i64>) -> bool {
    last_seen.is_some_and(|last| transaction_dt < last)
}

async fn reject_out_of_order_timestamp(
    conn: &mut redis::aio::Connection,
    tx: &Map<String, Value>,
) -> Result<bool> {
    const WATERMARK_KEY: &str = "riskforge:v1:transaction_dt_watermark";
    let current = required_i64(&Value::Object(tx.clone()), "TransactionDT")?;
    let last_seen: Option<i64> = conn
        .get(WATERMARK_KEY)
        .await
        .context("reading the global TransactionDT watermark")?;
    Ok(is_out_of_order(current, last_seen))
}

async fn advance_timestamp_watermark(
    conn: &mut redis::aio::Connection,
    tx: &Map<String, Value>,
) -> Result<()> {
    const WATERMARK_KEY: &str = "riskforge:v1:transaction_dt_watermark";
    let current = required_i64(&Value::Object(tx.clone()), "TransactionDT")?;
    let last_seen: Option<i64> = conn
        .get(WATERMARK_KEY)
        .await
        .context("reading the global TransactionDT watermark")?;
    if last_seen.is_none_or(|last| current > last) {
        let _: () = conn
            .set(WATERMARK_KEY, current)
            .await
            .context("advancing the global TransactionDT watermark")?;
    }
    Ok(())
}

async fn load_request_snapshot(
    conn: &mut redis::aio::Connection,
    snapshot_key: &str,
) -> Result<Option<Value>> {
    let stored: Option<String> = conn
        .get(snapshot_key)
        .await
        .context("checking persisted RiskForge request snapshot")?;
    stored
        .map(|encoded| {
            serde_json::from_str(&encoded)
                .context("stored RiskForge request snapshot is invalid JSON")
        })
        .transpose()
}

async fn load_or_store_request_snapshot(
    conn: &mut redis::aio::Connection,
    snapshot_key: &str,
    request: &Value,
) -> Result<Option<Value>> {
    let encoded = serde_json::to_string(request)?;
    let inserted: Option<String> = redis::cmd("SET")
        .arg(snapshot_key)
        .arg(encoded)
        .arg("NX")
        .arg("EX")
        .arg(REQUEST_SNAPSHOT_TTL_SECONDS)
        .query_async(conn)
        .await
        .context("persisting RiskForge request snapshot")?;
    if inserted.is_some() {
        return Ok(Some(request.clone()));
    }

    let stored: String = conn
        .get(snapshot_key)
        .await
        .context("loading persisted RiskForge request snapshot")?;
    let snapshot: Value = serde_json::from_str(&stored)
        .context("stored RiskForge request snapshot is invalid JSON")?;
    if snapshot.get("transaction") != request.get("transaction") {
        return Ok(None);
    }
    Ok(Some(snapshot))
}

fn redis_keys(tx: &Map<String, Value>) -> Vec<String> {
    let mut keys = vec![format!("riskforge:v1:card1:{}", tx["card1"])];
    if let (Some(a1), Some(a2)) = (
        tx.get("addr1").and_then(Value::as_f64),
        tx.get("addr2").and_then(Value::as_f64),
    ) {
        keys.push(format!("riskforge:v1:address:{a1}:{a2}"));
    }
    keys
}

async fn load_history(
    conn: &mut redis::aio::Connection,
    tx: &Map<String, Value>,
) -> Result<Vec<Value>> {
    let now = required_i64(&Value::Object(tx.clone()), "TransactionDT")?;
    let lower = now - HISTORY_SECONDS;
    let mut unique = BTreeMap::<String, Value>::new();

    for key in redis_keys(tx) {
        let members: Vec<String> = conn
            .zrangebyscore(&key, format!("({lower}"), format!("({now}"))
            .await
            .with_context(|| format!("reading point-in-time history from {key}"))?;
        for member in members {
            let previous: Value = serde_json::from_str(&member)
                .context("invalid transaction stored in Redis history")?;
            let id = required_str(&previous, "TransactionID")?.to_owned();
            let timestamp = required_i64(&previous, "TransactionDT")?;
            if timestamp >= now {
                return Err(anyhow!(
                    "Redis returned non-prior history; refusing to score"
                ));
            }
            unique.insert(
                id,
                json!({
                    "TransactionDT": timestamp,
                    "TransactionAmt": required_number(&previous, "TransactionAmt")?,
                    "card1": previous.get("card1").cloned(),
                    "addr1": previous.get("addr1").cloned().unwrap_or(Value::Null),
                    "addr2": previous.get("addr2").cloned().unwrap_or(Value::Null)
                }),
            );
        }
    }
    Ok(unique.into_values().collect())
}

async fn store_history(conn: &mut redis::aio::Connection, tx: &Map<String, Value>) -> Result<()> {
    let timestamp = required_i64(&Value::Object(tx.clone()), "TransactionDT")?;
    let member = serde_json::to_string(&Value::Object(tx.clone()))?;
    for key in redis_keys(tx) {
        let _: () = conn.zadd(&key, &member, timestamp).await?;
        let _: () = conn
            .zrembyscore(&key, "-inf", timestamp - HISTORY_SECONDS)
            .await?;
        let _: () = conn.expire(&key, 172_800).await?;
    }
    Ok(())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push(HEX[(byte >> 4) as usize] as char);
        encoded.push(HEX[(byte & 0x0f) as usize] as char);
    }
    encoded
}

async fn dead_letter(
    producer: &FutureProducer,
    consumer: &StreamConsumer,
    message: &BorrowedMessage<'_>,
    topic: &str,
    payload: &[u8],
    reason: &str,
) -> Result<()> {
    let record = json!({
        "source_topic": message.topic(),
        "source_partition": message.partition(),
        "source_offset": message.offset(),
        "error": reason,
        "raw_payload_hex": hex_encode(payload),
    });
    let encoded = serde_json::to_vec(&record)?;
    let publish_started = Instant::now();
    let publish_result = producer
        .send(
            FutureRecord::to(topic)
                .key("invalid-event")
                .payload(&encoded),
            Duration::from_secs(5),
        )
        .await;
    KAFKA_PUBLISH_TIME
        .with_label_values(&["dead_letter"])
        .observe(publish_started.elapsed().as_secs_f64());
    publish_result.map_err(|(error, _)| anyhow!("dead-letter publish failed: {error}"))?;
    consumer.commit_message(message, CommitMode::Sync)?;
    TX_DEAD_LETTERED.inc();
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    // Register metric collectors and decision series before the first
    // Kafka message so Prometheus can scrape zero-valued metrics at startup.
    let _ = &*TX_RECEIVED;
    let _ = &*TX_SCORED;
    let _ = &*TX_DEAD_LETTERED;
    let _ = &*PROCESSING_TIME;
    let _ = &*RISKFORGE_HTTP_TIME;
    let _ = &*KAFKA_PUBLISH_TIME;
    let _ = KAFKA_PUBLISH_TIME.with_label_values(&["output"]);
    let _ = KAFKA_PUBLISH_TIME.with_label_values(&["dead_letter"]);
    let _ = &*SNAPSHOT_REPLAYS;

    for decision in ["ALLOW", "REVIEW", "BLOCK"] {
        let _ = DECISIONS.with_label_values(&[decision]);
    }

    let metrics_route = warp::path("metrics").map(|| {
        let encoder = TextEncoder::new();
        let mut buffer = Vec::new();
        encoder
            .encode(&prometheus::gather(), &mut buffer)
            .expect("encode Prometheus metrics");
        String::from_utf8(buffer).expect("Prometheus metrics are UTF-8")
    });
    tokio::spawn(warp::serve(metrics_route).run(([0, 0, 0, 0], 8001)));

    let broker = env::var("KAFKA_BROKER").unwrap_or_else(|_| "redpanda:9092".into());
    let input = env::var("KAFKA_TOPIC").unwrap_or_else(|_| "raw-transactions".into());
    let output = env::var("OUT_TOPIC").unwrap_or_else(|_| "processed-transactions".into());
    let dead_letter_topic =
        env::var("DLQ_TOPIC").unwrap_or_else(|_| "fraudpulse-dead-letter".into());
    let redis_url = env::var("REDIS_URL").unwrap_or_else(|_| "redis://redis:6379/".into());
    let riskforge_url =
        env::var("RISKFORGE_URL").unwrap_or_else(|_| "http://riskforge:8000/v1/risk/score".into());

    let redis_client = redis::Client::open(redis_url)?;
    let mut redis_conn = redis_client
        .get_async_connection()
        .await
        .context("connecting to Redis")?;
    let http = Client::builder().timeout(Duration::from_secs(5)).build()?;
    let consumer: StreamConsumer = ClientConfig::new()
        .set("bootstrap.servers", &broker)
        .set("group.id", "fraudpulse-riskforge-v1")
        .set("auto.offset.reset", "earliest")
        .set("enable.auto.commit", "false")
        .create()?;
    let producer: FutureProducer = ClientConfig::new()
        .set("bootstrap.servers", &broker)
        .create()?;
    let metadata = consumer.fetch_metadata(Some(&input), Duration::from_secs(5))?;
    let partition_count = metadata
        .topics()
        .iter()
        .find(|topic| topic.name() == input)
        .map(|topic| topic.partitions().len())
        .ok_or_else(|| anyhow!("Kafka input topic {input} is not available"))?;
    if partition_count != 1 {
        return Err(anyhow!(
            "Kafka input topic {input} must have exactly one partition for globally ordered card/address history; found {partition_count}"
        ));
    }
    consumer.subscribe(&[&input])?;

    eprintln!(
        "FraudPulse detector started: {input} -> {output}; malformed events -> {dead_letter_topic}"
    );
    loop {
        let message = consumer.recv().await?;
        let started = Instant::now();
        TX_RECEIVED.inc();
        let payload = message.payload().unwrap_or_default();
        let event: Value = match serde_json::from_slice(payload) {
            Ok(event) => event,
            Err(error) => {
                dead_letter(
                    &producer,
                    &consumer,
                    &message,
                    &dead_letter_topic,
                    payload,
                    &format!("invalid JSON: {error}"),
                )
                .await?;
                continue;
            }
        };
        let tx = match validate_event(&event) {
            Ok(tx) => tx,
            Err(error) => {
                dead_letter(
                    &producer,
                    &consumer,
                    &message,
                    &dead_letter_topic,
                    payload,
                    &error.to_string(),
                )
                .await?;
                continue;
            }
        };
        let key = required_str(&Value::Object(tx.clone()), "TransactionID")?.to_owned();
        let snapshot_key = format!("riskforge:v1:request:{key}");
        let existing_snapshot = load_request_snapshot(&mut redis_conn, &snapshot_key).await?;
        if existing_snapshot.is_some() {
            SNAPSHOT_REPLAYS.inc();
        }
        // A persisted snapshot identifies an event already admitted to the
        // ordered stream; retries must bypass the watermark check even if the
        // watermark advanced before a later publish/commit failure.
        if existing_snapshot.is_none() && reject_out_of_order_timestamp(&mut redis_conn, tx).await?
        {
            dead_letter(
                &producer,
                &consumer,
                &message,
                &dead_letter_topic,
                payload,
                "TransactionDT is older than the last successfully scored event",
            )
            .await?;
            continue;
        }
        let request = if let Some(snapshot) = existing_snapshot {
            if snapshot.get("transaction") != Some(&Value::Object(tx.clone())) {
                dead_letter(
                    &producer,
                    &consumer,
                    &message,
                    &dead_letter_topic,
                    payload,
                    "TransactionID was reused with a different transaction payload",
                )
                .await?;
                continue;
            }
            snapshot
        } else {
            if history_source_exceeds_limit(&mut redis_conn, tx).await? {
                dead_letter(
                    &producer,
                    &consumer,
                    &message,
                    &dead_letter_topic,
                    payload,
                    "prior history exceeds RiskForge's per-key 2000-transaction limit",
                )
                .await?;
                continue;
            }
            let history = load_history(&mut redis_conn, tx).await?;
            if history.len() > MAX_HISTORY_TRANSACTIONS {
                dead_letter(
                    &producer,
                    &consumer,
                    &message,
                    &dead_letter_topic,
                    payload,
                    "deduplicated prior history exceeds RiskForge's 2000-transaction limit",
                )
                .await?;
                continue;
            }
            let candidate =
                json!({"transaction": Value::Object(tx.clone()), "history": history, "top_k": 3});
            match load_or_store_request_snapshot(&mut redis_conn, &snapshot_key, &candidate).await?
            {
                Some(snapshot) => snapshot,
                None => {
                    dead_letter(
                        &producer,
                        &consumer,
                        &message,
                        &dead_letter_topic,
                        payload,
                        "TransactionID was reused with a different transaction payload",
                    )
                    .await?;
                    continue;
                }
            }
        };

        let idempotency_key = format!("fraudpulse-{}", key);
        let http_started = Instant::now();
        let response_result = http
            .post(&riskforge_url)
            .header("Idempotency-Key", idempotency_key)
            .json(&request)
            .send()
            .await;
        RISKFORGE_HTTP_TIME.observe(http_started.elapsed().as_secs_f64());
        let response = response_result.context("RiskForge inference request failed")?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            let detail = body.chars().take(1024).collect::<String>();
            if status.is_client_error() && !is_retryable_status(status) {
                dead_letter(
                    &producer,
                    &consumer,
                    &message,
                    &dead_letter_topic,
                    payload,
                    &format!("RiskForge permanent HTTP {status}: {detail}"),
                )
                .await?;
                continue;
            }
            return Err(anyhow!("RiskForge temporary HTTP {status}: {detail}"));
        }
        let assessment: Value = response
            .json()
            .await
            .context("invalid RiskForge response")?;
        let decision = assessment
            .get("decision")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| anyhow!("RiskForge response omitted decision"))?;
        if !["ALLOW", "REVIEW", "BLOCK"].contains(&decision.as_str()) {
            return Err(anyhow!("RiskForge returned an unknown decision band"));
        }

        // Advance the monotonic timestamp watermark only after RiskForge
        // returns a valid decision. The single input partition and single
        // consumer serialize this check/update; retries reuse their snapshot.
        advance_timestamp_watermark(&mut redis_conn, tx).await?;

        // Redis ZADD is idempotent for this serialized member. Persist history
        // before publishing so a Redis failure cannot follow a visible output.
        // If output publication fails, a retry excludes this event by the
        // strict TransactionDT upper bound and safely repeats the same ZADD.
        store_history(&mut redis_conn, tx).await?;

        let mut result = event.clone();
        result["risk_assessment"] = assessment;
        let publish_started = Instant::now();
        let publish_result = producer
            .send(
                FutureRecord::to(&output)
                    .key(&key)
                    .payload(&serde_json::to_vec(&result)?),
                Duration::from_secs(5),
            )
            .await;
        KAFKA_PUBLISH_TIME
            .with_label_values(&["output"])
            .observe(publish_started.elapsed().as_secs_f64());
        publish_result.map_err(|(error, _)| anyhow!("Kafka output publish failed: {error}"))?;

        TX_SCORED.inc();
        DECISIONS.with_label_values(&[&decision]).inc();
        PROCESSING_TIME.observe(started.elapsed().as_secs_f64());
        consumer.commit_message(&message, CommitMode::Sync)?;
        let delete_result: redis::RedisResult<usize> = redis_conn.del(&snapshot_key).await;
        if let Err(error) = delete_result {
            eprintln!("could not remove completed request snapshot {snapshot_key}: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn valid_event() -> Value {
        json!({
            "schema_version": SCHEMA_VERSION,
            "transaction": {
                "TransactionID": "txn-1",
                "TransactionDT": 1700000000_i64,
                "TransactionAmt": 125.50,
                "card1": 123456_i64,
                "addr1": 315.0,
                "addr2": 87.0,
                "ProductCD": "W",
                "card6": "debit",
                "D2": null
            }
        })
    }

    #[test]
    fn timestamp_watermark_rejects_older_events_but_allows_equal_and_newer() {
        assert!(is_out_of_order(99, Some(100)));
        assert!(!is_out_of_order(100, Some(100)));
        assert!(!is_out_of_order(101, Some(100)));
        assert!(!is_out_of_order(0, None));
    }

    #[test]
    fn accepts_valid_event_and_preserves_nulls() {
        let event = valid_event();
        let tx = validate_event(&event).expect("valid event");
        assert_eq!(tx["TransactionID"], "txn-1");
        assert!(tx["D2"].is_null());
    }

    #[test]
    fn rejects_unknown_transaction_fields() {
        let mut event = valid_event();
        event["transaction"]["is_fraud"] = json!(1);
        assert!(validate_event(&event)
            .unwrap_err()
            .to_string()
            .contains("unknown transaction field"));
    }

    #[test]
    fn rejects_wrong_schema_and_extra_envelope_fields() {
        let mut event = valid_event();
        event["schema_version"] = json!("v0");
        assert!(validate_event(&event).is_err());
        let mut event = valid_event();
        event["producer"] = json!("untrusted");
        assert!(validate_event(&event).is_err());
    }

    #[test]
    fn rejects_non_integer_card_key_and_negative_amount() {
        let mut event = valid_event();
        event["transaction"]["card1"] = json!(123456.0);
        assert!(validate_event(&event).is_err());
        let mut event = valid_event();
        event["transaction"]["TransactionAmt"] = json!(-1.0);
        assert!(validate_event(&event).is_err());
    }

    #[test]
    fn missing_address_does_not_create_shared_address_key() {
        let mut event = valid_event();
        event["transaction"]["addr1"] = Value::Null;
        event["transaction"]["addr2"] = Value::Null;
        let tx = validate_event(&event).expect("valid event");
        let keys = redis_keys(tx);
        assert_eq!(keys.len(), 1);
        assert!(keys[0].starts_with("riskforge:v1:card1:"));
    }

    #[test]
    fn retryable_http_statuses_are_classified_without_dropping_rate_limits() {
        assert!(is_retryable_status(StatusCode::REQUEST_TIMEOUT));
        assert!(is_retryable_status(StatusCode::TOO_EARLY));
        assert!(is_retryable_status(StatusCode::TOO_MANY_REQUESTS));
        assert!(is_retryable_status(StatusCode::INTERNAL_SERVER_ERROR));
        assert!(!is_retryable_status(StatusCode::UNPROCESSABLE_ENTITY));
        assert!(!is_retryable_status(StatusCode::CONFLICT));
    }

    #[test]
    fn transaction_id_over_64_characters_is_rejected() {
        let mut event = valid_event();
        event["transaction"]["TransactionID"] = Value::String("x".repeat(65));
        assert!(validate_event(&event).is_err());
    }

    #[test]
    fn dead_letter_payload_encoding_preserves_arbitrary_bytes() {
        assert_eq!(hex_encode(&[0x00, 0x7f, 0x80, 0xff]), "007f80ff");
    }
}
