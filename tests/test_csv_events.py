from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream-tools"))
sys.path.insert(0, str(ROOT))

from csv_events import parse_csv_events  # noqa: E402
from services.riskforge_contract import ContractError  # noqa: E402


class CsvEventTests(unittest.TestCase):
    def test_parses_valid_rows_in_file_order(self) -> None:
        content = (
            "TransactionID,TransactionDT,TransactionAmt,card1,addr1,addr2,ProductCD\n"
            "csv-1,100,12.5,101,20,30,W\n"
            "csv-2,101,22.5,102,21,31,C\n"
        ).encode()
        events = parse_csv_events(content)
        self.assertEqual([e["transaction"]["TransactionID"] for e in events], ["csv-1", "csv-2"])
        self.assertEqual(events[0]["transaction"]["ProductCD"], "W")

    def test_repository_sample_csv_is_contract_valid(self) -> None:
        sample = ROOT / "examples" / "sample_transactions.csv"
        events = parse_csv_events(sample.read_bytes())
        self.assertEqual(len(events), 3)
        self.assertEqual(
            [event["transaction"]["TransactionDT"] for event in events],
            [1_700_000_000, 1_700_000_001, 1_700_000_002],
        )

    def test_rejects_legacy_original_engine_columns(self) -> None:
        content = (
            "transaction_id,user_id,amount,location\n"
            "old-1,user-1,12.5,NY\n"
        ).encode()
        with self.assertRaisesRegex(ContractError, "unsupported columns"):
            parse_csv_events(content)

    def test_rejects_invalid_numeric_values(self) -> None:
        content = (
            "TransactionID,TransactionDT,TransactionAmt,card1\n"
            "csv-1,not-an-int,12.5,101\n"
        ).encode()
        with self.assertRaisesRegex(ContractError, "invalid numeric"):
            parse_csv_events(content)

    def test_rejects_out_of_order_timestamps(self) -> None:
        content = (
            "TransactionID,TransactionDT,TransactionAmt,card1\n"
            "csv-1,101,12.5,101\n"
            "csv-2,100,13.5,102\n"
        ).encode()
        with self.assertRaisesRegex(ContractError, "non-decreasing"):
            parse_csv_events(content)

    def test_rejects_files_over_ten_mib(self) -> None:
        with self.assertRaisesRegex(ContractError, "10 MiB"):
            parse_csv_events(b"x" * (10 * 1024 * 1024 + 1))

    def test_rejects_empty_data_rows(self) -> None:
        with self.assertRaisesRegex(ContractError, "no transaction rows"):
            parse_csv_events(
                b"TransactionID,TransactionDT,TransactionAmt,card1\n"
            )


if __name__ == "__main__":
    unittest.main()
