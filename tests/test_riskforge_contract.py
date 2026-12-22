import unittest

from services.riskforge_contract import (
    ContractError,
    SCHEMA_VERSION,
    validate_transaction_envelope,
)


def valid_event():
    return {
        "schema_version": SCHEMA_VERSION,
        "transaction": {
            "TransactionID": "txn-1",
            "TransactionDT": 1700000000,
            "TransactionAmt": 125.50,
            "card1": 123456,
            "addr1": None,
            "addr2": None,
            "ProductCD": "W",
            "card6": "debit",
            "P_emaildomain": None,
            "R_emaildomain": None,
            "C1": 1.0,
            "C2": 1.0,
            "C11": 2.0,
            "C13": 1.0,
            "D2": None,
            "D3": 0.0,
            "D4": 0.0,
            "D8": None,
            "D10": 0.0,
            "D11": 0.0,
            "D15": None,
        },
    }


class RiskForgeContractTests(unittest.TestCase):
    def test_accepts_complete_event_and_preserves_nulls(self):
        event = valid_event()
        result = validate_transaction_envelope(event)
        self.assertEqual(result, event)
        self.assertIsNone(result["transaction"]["D2"])
        self.assertIsNone(result["transaction"]["addr1"])

    def test_accepts_omitted_optional_fields_without_imputation(self):
        event = valid_event()
        event["transaction"] = {
            "TransactionID": "txn-2",
            "TransactionDT": 5,
            "TransactionAmt": 0,
            "card1": 7,
        }
        result = validate_transaction_envelope(event)
        self.assertEqual(set(result["transaction"]), {
            "TransactionID", "TransactionDT", "TransactionAmt", "card1"
        })

    def test_rejects_missing_required_field(self):
        event = valid_event()
        del event["transaction"]["card1"]
        with self.assertRaisesRegex(ContractError, "missing required"):
            validate_transaction_envelope(event)

    def test_rejects_unknown_field(self):
        event = valid_event()
        event["transaction"]["is_fraud"] = 1
        with self.assertRaisesRegex(ContractError, "unknown transaction fields"):
            validate_transaction_envelope(event)

    def test_rejects_wrong_schema_version(self):
        event = valid_event()
        event["schema_version"] = "v0"
        with self.assertRaises(ContractError):
            validate_transaction_envelope(event)

    def test_rejects_negative_or_non_integer_timestamp(self):
        for value in (-1, 1.5, True):
            event = valid_event()
            event["transaction"]["TransactionDT"] = value
            with self.subTest(value=value), self.assertRaises(ContractError):
                validate_transaction_envelope(event)

    def test_rejects_negative_or_non_finite_amount(self):
        for value in (-0.01, float("nan"), float("inf"), True):
            event = valid_event()
            event["transaction"]["TransactionAmt"] = value
            with self.subTest(value=value), self.assertRaises(ContractError):
                validate_transaction_envelope(event)

    def test_rejects_invalid_optional_types(self):
        event = valid_event()
        event["transaction"]["ProductCD"] = 3
        with self.assertRaises(ContractError):
            validate_transaction_envelope(event)

        event = valid_event()
        event["transaction"]["D2"] = float("nan")
        with self.assertRaises(ContractError):
            validate_transaction_envelope(event)

    def test_rejects_blank_identifiers(self):
        event = valid_event()
        event["transaction"]["TransactionID"] = "  "
        with self.assertRaises(ContractError):
            validate_transaction_envelope(event)

    def test_rejects_transaction_id_longer_than_riskforge_limit(self):
        event = valid_event()
        event["transaction"]["TransactionID"] = "x" * 65
        with self.assertRaisesRegex(ContractError, "at most 64 characters"):
            validate_transaction_envelope(event)

    def test_rejects_non_integer_card1(self):
        for value in ("123456", 123456.0, True):
            event = valid_event()
            event["transaction"]["card1"] = value
            with self.subTest(value=value), self.assertRaises(ContractError):
                validate_transaction_envelope(event)

    def test_rejects_extra_envelope_fields(self):
        event = valid_event()
        event["producer"] = "untrusted"
        with self.assertRaises(ContractError):
            validate_transaction_envelope(event)


if __name__ == "__main__":
    unittest.main()
