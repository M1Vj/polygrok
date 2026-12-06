#!/usr/bin/env python3
"""Export the archived B01 data for strict JSON consumers."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE = Path("results/manifests/B01_killgate_xor_mem.json")
SOURCE_SHA256 = "5271178c4ac5f03ce690f20a8709d92842fb955bcc06b716abd049b401556edc"


def reject_constant(value: str) -> None:
    raise ValueError(f"Unexpected non-finite value in export: {value}")


def export_bytes(raw: bytes) -> bytes:
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("B01 archive digest mismatch; export refused")

    # Edit only the pinned NaN token and provenance keys; keep finite values
    # byte-for-byte instead of converting them through floating-point numbers.
    changes = (
        (b'"r2": NaN', b'"r2": null'),
        (
            b'  "integrity": {',
            f'  "source_file_sha256": "{SOURCE_SHA256}",\n  "source_integrity": {{'.encode(),
        ),
        (b'"polygrok-manifest-v1.1"', b'"polygrok-b01-strict-export-v1"'),
    )
    for old, new in changes:
        if raw.count(old) != 1:
            raise ValueError(f"Expected one archived marker: {old!r}")
        raw = raw.replace(old, new, 1)
    json.loads(raw, parse_constant=reject_constant)
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output path; will not overwrite")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / SOURCE
    try:
        if args.output.resolve().is_relative_to(source.parent.resolve()):
            raise ValueError("choose an output outside the archived manifest directory")
        data = export_bytes(source.read_bytes())
        with args.output.open("xb") as stream:
            stream.write(data)
    except (OSError, ValueError) as err:
        parser.exit(1, f"B01 export failed: {err}\n")


if __name__ == "__main__":
    main()
