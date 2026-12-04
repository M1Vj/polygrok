"""Deterministic SHA-256 verified JSON manifests and strict privacy hygiene checks."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple


SENSITIVE_PATTERNS = [
    re.compile(r"BEGIN\s+(RSA|EC|OPENSSH|PGP)?\s*PRIVATE KEY"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"xox[baprs]-[0-9A-Za-z\-]{10,}"),
    re.compile(r"ya29\.[0-9A-Za-z\-_]+"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
]


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object canonically for deterministic SHA-256 hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def compute_payload_sha256(payload: Dict[str, Any]) -> str:
    """Compute SHA-256 hex digest of a manifest payload (excluding integrity block)."""
    clean = {k: v for k, v in payload.items() if k != "integrity"}
    return hashlib.sha256(canonical_json_bytes(clean)).hexdigest()


def privacy_scan_text(text: str) -> List[str]:
    """Return list of matched sensitive pattern descriptions found in text (empty if clean)."""
    hits: List[str] = []
    for pat in SENSITIVE_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def write_manifest(
    path: str | Path,
    burst_id: str,
    payload: Dict[str, Any],
    metadata: Dict[str, Any] | None = None,
) -> Path:
    """Write a SHA-256 verified JSON manifest after scanning for privacy leaks."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    record: Dict[str, Any] = {
        "schema_version": "polygrok-manifest-v1.1",
        "burst_id": burst_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata or {},
        "payload": payload,
    }
    digest = compute_payload_sha256(record)
    record["integrity"] = {
        "algorithm": "sha256",
        "payload_sha256": digest,
    }
    serialized = json.dumps(record, indent=2, sort_keys=True) + "\n"
    hits = privacy_scan_text(serialized)
    if hits:
        raise ValueError(f"Refusing to write manifest {out_path}: privacy/secret pattern matched: {hits}")
    out_path.write_text(serialized, encoding="utf-8")
    return out_path


def verify_manifest(path: str | Path) -> Tuple[bool, str]:
    """Verify SHA-256 integrity and privacy cleanliness of a manifest file."""
    p = Path(path)
    if not p.is_file():
        return False, f"Missing manifest file: {p}"
    raw = p.read_text(encoding="utf-8")
    hits = privacy_scan_text(raw)
    if hits:
        return False, f"Privacy violation in {p}: {hits}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON in {p}: {exc}"
    expected = data.get("integrity", {}).get("payload_sha256")
    if not expected:
        return False, f"Missing integrity.payload_sha256 in {p}"
    actual = compute_payload_sha256(data)
    if actual != expected:
        return False, f"SHA-256 mismatch in {p}: expected {expected}, got {actual}"
    return True, actual
