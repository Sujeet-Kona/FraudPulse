"""Copy the local RiskForge serving artifact after verifying its pinned SHA-256."""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

EXPECTED_SHA256 = "b6dd06fd9b5770e74ab1f02415a93c74ba2cbb3b7c4ab97aa3f66123959f77ca"
DEFAULT_SOURCE = Path("../RiskForge/artifacts/serving/riskforge_serving_artifact.joblib")
DESTINATION = Path("artifacts/serving/riskforge_serving_artifact.joblib")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    source = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DEFAULT_SOURCE
    if not source.is_file():
        print(f"Artifact not found: {source}", file=sys.stderr)
        print("Pass the source artifact path as the first argument.", file=sys.stderr)
        return 2

    source_hash = sha256(source)
    if source_hash != EXPECTED_SHA256:
        print(
            f"Source artifact SHA-256 mismatch: expected {EXPECTED_SHA256}, got {source_hash}",
            file=sys.stderr,
        )
        return 2

    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    if DESTINATION.exists():
        existing_hash = sha256(DESTINATION)
        if existing_hash == EXPECTED_SHA256:
            print(f"Verified artifact already present: {DESTINATION}")
            return 0
        print(
            f"Refusing to overwrite existing artifact with different hash: {DESTINATION}",
            file=sys.stderr,
        )
        return 2

    shutil.copy2(source, DESTINATION)
    destination_hash = sha256(DESTINATION)
    if destination_hash != EXPECTED_SHA256:
        DESTINATION.unlink(missing_ok=True)
        print("Copied artifact failed post-copy SHA-256 verification.", file=sys.stderr)
        return 2

    print(f"Verified and installed RiskForge artifact at {DESTINATION}")
    print(f"SHA-256: {destination_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
