use anyhow::{anyhow, Context, Result};
use rdkafka::{
    config::ClientConfig,
    consumer::{CommitMode, Consumer, StreamConsumer},
    message::Message,
    producer::{FutureProducer, FutureRecord},
};
use redis::AsyncCommands;
use reqwest::Client;
use serde_json::{json, Map, Value};
use std::{collections::BTreeMap, env, time::{Duration, Instant}};
use lazy_static::lazy_static;
use prometheus::{register_counter, register_histogram, register_int_counter_vec, Counter, Encoder, Histogram, IntCounterVec, TextEncoder};
use warp::Filter;

lazy_static! {
    static ref TX_RECEIVED: Counter = register_counter!("transactions_received_total", "Transactions consumed from Kafka").unwrap();
    static ref TX_SCORED: Counter = register_counter!("transactions_scored_total", "Transactions successfully scored by RiskForge").unwrap();
    static ref DECISIONS: IntCounterVec = register_int_counter_vec!("risk_decisions_total", "RiskForge decisions by band", &["decision"]).unwrap();
    static ref PROCESSING_TIME: Histogram = register_histogram!("transaction_processing_seconds", "End-to-end detector processing time").unwrap();
}

const SCHEMA_VERSION: &str = "riskforge-transaction-v1";
const HISTORY_SECONDS: i64 = 86_400;

fn required_str<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value.get(key).and_then(Value::as_str).filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow!("{key} must be a non-empty string"))
}

fn required_i64(value: &Value, key: &str) -> Result<i64> {
    value.get(key).and_then(Value::as_i64).filter(|n| *n >= 0)
        .ok_or_else(|| anyhow!("{key} must be a non-negative integer"))
}

fn required_number(value: &Value, key: &str) -> Result<f64> {
    value.get(key).and_then(Value::as_f64).filter(|n| n.is_finite() && *n >= 0.0)
        .ok_or_else(|| anyhow!("{key} must be a finite non-negative number"))
}

fn validate_event(event: &Value) -> Result<&Map<String, Value>> {
    let envelope = event.as_object().ok_or_else(|| anyhow!("event envelope must be an object"))?;
    if envelope.len() != 2 || event.get("schema_version").and_then(Value::as_str) != Some(SCHEMA_VERSION) {
        return Err(anyhow!("event envelope must contain only the supported schema_version and transaction"));
    }
    let tx = event.get("transaction").and_then(Value::as_object)
        .ok_or_else(|| anyhow!("transaction must be an object"))?;
    let allowed = [
        "TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "addr2",
        "ProductCD", "card6", "P_emaildomain", "R_emaildomain",
        "C1", "C2", "C11", "C13", "D2", "D3", "D4", "D8", "D10", "D11", "D15",
    ];
    if let Some(unknown) = tx.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(anyhow!("unknown transaction field: {unknown}"));
    }
    let tx_value = Value::Object(tx.clone());
    required_str(&tx_value, "TransactionID")?;
    required_i64(&tx_value, "TransactionDT")?;
    required_number(&tx_value, "TransactionAmt")?;
    if !tx.get("card1").is_some_and(Value::is_i64) {
        return Err(anyhow!("card1 must be an integer, matching RiskForge's request schema"));
    }
    for field in ["ProductCD", "card6", "P_emaildomain", "R_emaildomain"] {
        if let Some(value) = tx.get(field) {
            if !value.is_null() && !value.is_string() {
                return Err(anyhow!("{field} must be a string or null"));
            }
        }
    }
    for field in ["addr1", "addr2", "C1", "C2", "C11", "C13", "D2", "D3", "D4", "D8", "D10", "D11", "D15"] {
        if let Some(value) = tx.get(field) {
            if !value.is_null() && !value.as_f64().is_some_and(|number| number.is_finite()) {
                return Err(anyhow!("{field} must be a finite number or null"));
            }
        }
    }
    Ok(tx)
}

fn redis_keys(tx: &Map<String, Value>) -> Vec<String> {
    let mut keys = vec![format!("riskforge:v1:card1:{}", tx["card1"])];
    if let (Some(a1), Some(a2)) = (tx.get("addr1").and_then(Value::as_f64), tx.get("addr2").and_then(Value::as_f64)) {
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
                return Err(anyhow!("Redis returned non-prior history; refusing to score"));
            }
            unique.insert(id, json!({
                "TransactionDT": timestamp,
                "TransactionAmt": required_number(&previous, "TransactionAmt")?,
                "card1": previous.get("card1").cloned(),
                "addr1": previous.get("addr1").cloned().unwrap_or(Value::Null),
                "addr2": previous.get("addr2").cloned().unwrap_or(Value::Null)
            }));
        }
    }
    Ok(unique.into_values().collect())
}

async fn store_history(conn: &mut redis::aio::Connection, tx: &Map<String, Value>) -> Result<()> {
    let timestamp = required_i64(&Value::Object(tx.clone()), "TransactionDT")?;
    let member = serde_json::to_string(&Value::Object(tx.clone()))?;
    for key in redis_keys(tx) {
        let _: () = conn.zadd(&key, &member, timestamp).await?;
        let _: () = conn.zrembyscore(&key, "-inf", timestamp - HISTORY_SECONDS).await?;
        let _: () = conn.expire(&key, 172_800).await?;
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let metrics_route = warp::path("metrics").map(|| {
        let encoder = TextEncoder::new();
        let mut buffer = Vec::new();
        encoder.encode(&prometheus::gather(), &mut buffer).expect("encode Prometheus metrics");
        String::from_utf8(buffer).expect("Prometheus metrics are UTF-8")
    });
    tokio::spawn(warp::serve(metrics_route).run(([0, 0, 0, 0], 8001)));

    let broker = env::var("KAFKA_BROKER").unwrap_or_else(|_| "redpanda:9092".into());
    let input = env::var("KAFKA_TOPIC").unwrap_or_else(|_| "raw-transactions".into());
    let output = env::var("OUT_TOPIC").unwrap_or_else(|_| "processed-transactions".into());
    let redis_url = env::var("REDIS_URL").unwrap_or_else(|_| "redis://redis:6379/".into());
    let riskforge_url = env::var("RISKFORGE_URL").unwrap_or_else(|_| "http://riskforge:8000/v1/risk/score".into());

    let redis_client = redis::Client::open(redis_url)?;
    let mut redis_conn = redis_client.get_async_connection().await.context("connecting to Redis")?;
    let http = Client::builder().timeout(Duration::from_secs(5)).build()?;
    let consumer: StreamConsumer = ClientConfig::new()
        .set("bootstrap.servers", &broker)
        .set("group.id", "fraudpulse-riskforge-v1")
        .set("auto.offset.reset", "earliest")
        .set("enable.auto.commit", "false")
        .create()?;
    let producer: FutureProducer = ClientConfig::new().set("bootstrap.servers", &broker).create()?;
    consumer.subscribe(&[&input])?;

    eprintln!("FraudPulse detector started: {input} -> {output}");
    loop {
        let message = consumer.recv().await?;
        let started = Instant::now();
        TX_RECEIVED.inc();
        let payload = message.payload().ok_or_else(|| anyhow!("empty Kafka payload"))?;
        let event: Value = serde_json::from_slice(payload).context("invalid JSON event")?;
        let tx = validate_event(&event)?;
        let history = load_history(&mut redis_conn, tx).await?;
        let request = json!({"transaction": Value::Object(tx.clone()), "history": history, "top_k": 3});
        let key = required_str(&Value::Object(tx.clone()), "TransactionID")?.to_owned();

        // Do not acknowledge an input event when inference or output publication fails.
        let idempotency_key = format!("fraudpulse-{}", key);
        let response = http.post(&riskforge_url)
            .header("Idempotency-Key", idempotency_key)
            .json(&request)
            .send().await
            .context("RiskForge inference request failed")?;
        if !response.status().is_success() {
            return Err(anyhow!("RiskForge returned HTTP {}", response.status()));
        }
        let assessment: Value = response.json().await.context("invalid RiskForge response")?;
        let decision = assessment.get("decision").and_then(Value::as_str)
            .ok_or_else(|| anyhow!("RiskForge response omitted decision"))?;
        if !["ALLOW", "REVIEW", "BLOCK"].contains(&decision) {
            return Err(anyhow!("RiskForge returned an unknown decision band"));
        }
        TX_SCORED.inc();
        DECISIONS.with_label_values(&[decision]).inc();
        let mut result = event.clone();
        result["risk_assessment"] = assessment;
        producer.send(
            FutureRecord::to(&output).key(&key).payload(&serde_json::to_vec(&result)?),
            Duration::from_secs(5),
        ).await.map_err(|(e, _)| anyhow!("Kafka output publish failed: {e}"))?;

        // Update both entity histories only after a successful score and output.
        store_history(&mut redis_conn, tx).await?;
        PROCESSING_TIME.observe(started.elapsed().as_secs_f64());
        consumer.commit_message(&message, CommitMode::Sync)?;
    }
}
