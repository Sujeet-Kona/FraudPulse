"""Strict validation for the RiskForge streaming transaction envelope.

This module deliberately has no model-loading or feature-engineering logic.
It validates transport data only; RiskForge remains authoritative for features.
"""
from __future__ import annotations  # noqa: I001

import math
from typing import Any


SCHEMA_VERSION = "riskforge-transaction-v1"
MAX_TRANSACTION_ID_LENGTH = 64

REQUIRED_FIELDS = {
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "card1",
}
OPTIONAL_CATEGORICAL_FIELDS = {
    "ProductCD",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
}
OPTIONAL_NUMERIC_FIELDS = {
    "addr1",
    "addr2",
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
}
ALLOWED_FIELDS = (
    REQUIRED_FIELDS | OPTIONAL_CATEGORICAL_FIELDS | OPTIONAL_NUMERIC_FIELDS
)


class ContractError(ValueError):
    """Raised when an event violates the versioned transport contract."""


def _finite_number(value: Any, field: str, *, nullable: bool = False) -> float | int | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{field} must be a finite number")
    if not math.isfinite(value):
        raise ContractError(f"{field} must be a finite number")
    return value


def validate_transaction_envelope(payload: Any) -> dict[str, Any]:
    """Validate and return a shallow copy of a RiskForge v1 event envelope.

    Missing optional model inputs remain absent or null. No values are imputed.
    Unknown keys are rejected so schema drift cannot silently reach inference.
    """
    if not isinstance(payload, dict):
        raise ContractError("event envelope must be an object")
    if set(payload) != {"schema_version", "transaction"}:
        raise ContractError("event envelope must contain only schema_version and transaction")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ContractError(f"schema_version must equal {SCHEMA_VERSION!r}")

    transaction = payload.get("transaction")
    if not isinstance(transaction, dict):
        raise ContractError("transaction must be an object")

    missing = REQUIRED_FIELDS - transaction.keys()
    if missing:
        raise ContractError(f"missing required transaction fields: {', '.join(sorted(missing))}")
    unknown = transaction.keys() - ALLOWED_FIELDS
    if unknown:
        raise ContractError(f"unknown transaction fields: {', '.join(sorted(unknown))}")

    txid = transaction["TransactionID"]
    if not isinstance(txid, str) or not txid.strip():
        raise ContractError("TransactionID must be a non-empty string")
    if len(txid) > MAX_TRANSACTION_ID_LENGTH:
        raise ContractError("TransactionID must be at most 64 characters")

    timestamp = transaction["TransactionDT"]
    if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
        raise ContractError("TransactionDT must be a non-negative integer")

    amount = _finite_number(transaction["TransactionAmt"], "TransactionAmt")
    if amount < 0:
        raise ContractError("TransactionAmt must be non-negative")

    card1 = transaction["card1"]
    if isinstance(card1, bool) or not isinstance(card1, int):
        raise ContractError("card1 must be an integer, matching RiskForge's request schema")

    for field in OPTIONAL_CATEGORICAL_FIELDS:
        if (
            field in transaction
            and transaction[field] is not None
            and not isinstance(transaction[field], str)
        ):
            raise ContractError(f"{field} must be a string or null")

    for field in OPTIONAL_NUMERIC_FIELDS:
        if field in transaction:
            _finite_number(transaction[field], field, nullable=True)

    return {
        "schema_version": SCHEMA_VERSION,
        "transaction": dict(transaction),
    }
