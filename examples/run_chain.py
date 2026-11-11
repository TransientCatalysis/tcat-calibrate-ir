#!/usr/bin/env python
"""The IR chain end to end on a fresh store, against a measured data spoke.

NOTE: THIS EXAMPLE NEEDS DATA THAT IS NOT PUBLIC. It reads a manifest and a
reference-spectrum calibration record from a data spoke (``tcat-data-psu-ir``)
checked out beside this repository; that spoke holds measured spectra and is
not released, so without it the script stops at its first line of work with
"private data spoke not found". A synthetic IR example that anyone can run is
planned; until it lands, read this file for the ORDER of the chain and the
command lines, which are the same on any 2-D single-beam dataset.

    TCAT_STORE=~/tcat-stores/ir-chain python examples/run_chain.py

    canonical manifest  --tcat-ingest-->                       canon
    ir_reference record --seed-->                              cal      (a deposit, as run_pipeline.py does)
    canon + cal         --tcat-calibrate-ir ir-absorbance-->   abs
    abs                 --tcat-peaks-ir pca-saliency-->        band spec
    abs + spec          --tcat-calibrate-ir ir-band-area-->    areas

Every command is the installed CLI, run as a subprocess, so what this exercises
is the contract surface and not a Python API. The ids it prints are what a
campaign notebook would pin.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_SPOKE = HERE.parents[1] / "tcat-data-psu-ir"
STORE = Path(os.environ.get("TCAT_STORE", Path.home() / "tcat-stores" / "ir-chain")).expanduser()


def run(*argv: str) -> str:
    cmd = list(argv) + ["--store", str(STORE)]
    print("$", " ".join(cmd), file=sys.stderr)
    proc = subprocess.run(cmd, text=True, capture_output=True)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        sys.exit(f"{argv[0]} failed with {proc.returncode}")
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    assert len(lines) == 1, f"stdout must carry exactly one id, got {lines!r}"
    return lines[0].strip()


def seed_calibration(path: Path) -> str:
    """Deposit the ir_reference record. There is no `tcat-calibrate --create`;
    the instrument owner deposits this once in a real deployment."""
    from tcat_tool.sdk.store.local import LocalStore

    document = json.loads(path.read_text(encoding="utf-8"))
    artifact_id = document["calibration_id"]
    local = LocalStore(STORE)
    if local.exists(artifact_id):
        return artifact_id
    with local.staging() as workdir:
        (Path(workdir) / "calibration.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        (Path(workdir) / "provenance.json").write_text(json.dumps({
            "artifact_id": artifact_id,
            "tool": {"name": "manual-deposit", "version": "0.1.0", "git_sha": "unknown", "conforming": False},
            "inputs": [], "parameters": {"source": path.name}, "data_schema_version": "0.1.0",
            "autonomy_level": "A0", "durability": "durable", "created_at": "2026-09-22T00:00:00Z",
            "host": "run_chain", "notes": "Seeded by examples/run_chain.py from the data spoke's record."},
            indent=2) + "\n", encoding="utf-8")
        local.put(Path(workdir), artifact_id, durability="durable")
    return artifact_id


def main() -> int:
    if not DATA_SPOKE.exists():
        sys.exit(f"private data spoke not found at {DATA_SPOKE}")
    STORE.mkdir(parents=True, exist_ok=True)
    canon = run("tcat-ingest", "--manifest", str(DATA_SPOKE / "manifests" / "ir-2054-dosing.json"),
                "--param", "converter=ir-spectra")
    cal = seed_calibration(DATA_SPOKE / "calibrations" / "cal-psu-ir1-ir-2054-dosing-reference.json")
    absorbance = run("tcat-calibrate-ir", "--in", canon, "--in", cal, "--param", "sensor_model=ir-absorbance")
    spec = run("tcat-peaks-ir", "--in", absorbance, "--param", "method=pca-saliency")
    areas = run("tcat-calibrate-ir", "--in", absorbance, "--in", spec, "--param", "sensor_model=ir-band-area",
                *sys.argv[1:])
    ids = {"canon": canon, "cal": cal, "absorbance": absorbance, "spec": spec, "areas": areas}
    print(json.dumps(ids, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
