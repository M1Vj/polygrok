import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path("scripts/export_b01_strict_json.py")
SOURCE = Path("results/manifests/B01_killgate_xor_mem.json")


def parse_strict(data):
    def reject(nonfinite):
        raise ValueError(nonfinite)

    return json.loads(data, parse_constant=reject)


def run_export(root, output):
    return subprocess.run(
        [sys.executable, root / SCRIPT, output], capture_output=True, check=False
    )


class StrictB01ExportTests(unittest.TestCase):
    def test_export_is_strict_reproducible_and_never_overwrites(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        tmp_path = Path(temp.name)
        original = (ROOT / SOURCE).read_bytes()
        left, right = (tmp_path / f"B01.{n}.json" for n in (1, 2))
        assert run_export(ROOT, left).returncode == 0
        assert run_export(ROOT, right).returncode == 0
        data = left.read_bytes()
        assert data == right.read_bytes()
        parsed = parse_strict(data)
        normalized = json.loads(original, parse_constant=lambda value: None)
        assert parsed["payload"]["pilot_fits"]["mc_by_d"]["128"]["r2"] is None
        assert parsed["payload"] == normalized["payload"]
        assert "integrity" not in parsed
        assert parsed["source_integrity"] == normalized["integrity"]
        assert parsed["source_file_sha256"] == hashlib.sha256(original).hexdigest()
        assert parsed["schema_version"] == "polygrok-b01-strict-export-v1"
        assert run_export(ROOT, left).returncode == 1
        assert left.read_bytes() == data
        assert run_export(ROOT, ROOT / SOURCE).returncode == 1
        assert (ROOT / SOURCE).read_bytes() == original


    def test_changed_source_refuses_without_creating_output(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        tmp_path = Path(temp.name)
        for relative_path in (SCRIPT, SOURCE):
            (tmp_path / relative_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative_path, tmp_path / relative_path)
        prior = (tmp_path / SOURCE).read_bytes()
        assert b'"r2": NaN' in prior
        (tmp_path / SOURCE).write_bytes(prior.replace(b'"r2": NaN', b'"r2": 0', 1))
        output = tmp_path / "B01.strict.json"
        result = run_export(tmp_path, output)
        assert result.returncode == 1
        assert b"digest mismatch" in result.stderr
        assert not output.exists()
