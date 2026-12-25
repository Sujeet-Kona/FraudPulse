"""Parse bounded CSV files into the strict FraudPulse RiskForge v1 event contract."""
from __future__ import annotations  # noqa: I001

import csv
import io
from typing import Any

from services.riskforge_contract import (
    ALLOWED_FIELDS,
    ContractError,
    SCHEMA_VERSION,
    validate_transaction_envelope,
)

MAX_CSV_BYTES = 10 * 1024 * 1024
REQUIRED_FIELDS = ("TransactionID", "TransactionDT", "TransactionAmt", "card1")
CATEGORICAL_FIELDS = ("ProductCD", "card6", "P_emaildomain", "R_emaildomain")
NUMERIC_FIELDS = (
    "addr1", "addr2", "C1", "C2", "C11", "C13",
    "D2", "D3", "D4", "D8", "D10", "D11", "D15",
)


def _required_text(row: dict[str, str | None], field: str, row_number: int) -> str:
    value = row.get(field)
    if value is None or not value.strip():
        raise ContractError(f"CSV row {row_number}: {field} is required")
    return value.strip()


def parse_csv_events(contents: bytes) -> list[dict[str, Any]]:
    """Parse CSV bytes in file order; reject oversize, malformed or unknown data."""
    if len(contents) > MAX_CSV_BYTES:
        raise ContractError("CSV exceeds the 10 MiB upload limit")
    try:
        decoded = contents.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ContractError("CSV must be UTF-8 encoded") from error

    reader = csv.DictReader(io.StringIO(decoded))
    headers = reader.fieldnames
    if not headers:
        raise ContractError("CSV must include a header row")
    if len(headers) != len(set(headers)):
        raise ContractError("CSV contains duplicate column names")
    missing = set(REQUIRED_FIELDS) - set(headers)
    if missing:
        raise ContractError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    unknown = set(headers) - ALLOWED_FIELDS
    if unknown:
        raise ContractError(f"CSV contains unsupported columns: {', '.join(sorted(unknown))}")

    events: list[dict[str, Any]] = []
    previous_timestamp: int | None = None
    for row_number, row in enumerate(reader, start=2):
        if None in row:
            raise ContractError(f"CSV row {row_number}: contains extra columns")
        try:
            transaction: dict[str, Any] = {
                "TransactionID": _required_text(row, "TransactionID", row_number),
                "TransactionDT": int(_required_text(row, "TransactionDT", row_number)),
                "TransactionAmt": float(_required_text(row, "TransactionAmt", row_number)),
                "card1": int(_required_text(row, "card1", row_number)),
            }
            for field in CATEGORICAL_FIELDS:
                value = row.get(field)
                transaction[field] = value.strip() if value and value.strip() else None
            for field in NUMERIC_FIELDS:
                value = row.get(field)
                transaction[field] = float(value) if value and value.strip() else None
        except ValueError as error:
            raise ContractError(f"CSV row {row_number}: invalid numeric value") from error

        if previous_timestamp is not None and transaction["TransactionDT"] < previous_timestamp:
            raise ContractError(
                f"CSV row {row_number}: TransactionDT must be non-decreasing"
            )
        previous_timestamp = transaction["TransactionDT"]

        event = {"schema_version": SCHEMA_VERSION, "transaction": transaction}
        try:
            validate_transaction_envelope(event)
        except ContractError as error:
            raise ContractError(f"CSV row {row_number}: {error}") from error
        events.append(event)

    if not events:
        raise ContractError("CSV contains no transaction rows")
    return events
