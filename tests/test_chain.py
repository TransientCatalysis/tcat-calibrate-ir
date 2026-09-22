"""The two stages against the private PSU export, through the installed CLIs.

Skipped when the data spoke or the commands are absent; asserts non-vacuity when
present. A short window (200 frames, stride 10) keeps it under a minute; the
full-length reproduction lives in tcat-spectra's tests.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
DATA_SPOKE = HERE.parents[1] / "tcat-data-psu-ir"
MANIFEST = DATA_SPOKE / "manifests" / "ir-2054-dosing.json"
CAL = DATA_SPOKE / "calibrations" / "cal-psu-ir1-ir-2054-dosing-reference.json"

pytestmark = [pytest.mark.needs_data, pytest.mark.slow,
              pytest.mark.skipif(not MANIFEST.exists(), reason="private tcat-data-psu-ir not checked out beside this repo"),
              pytest.mark.skipif(not all(shutil.which(c) for c in ("tcat-ingest", "tcat-calibrate-ir", "tcat-peaks-ir")),
                                 reason="the IR commands are not installed on PATH")]


def _run(store, *argv):
    proc = subprocess.run([*argv, "--store", str(store)], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    assert len(lines) == 1, lines
    return lines[0]


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    sys.path.insert(0, str(HERE.parent / "examples"))
    import run_chain

    store = tmp_path_factory.mktemp("store")
    run_chain.STORE = store
    canon = _run(store, "tcat-ingest", "--manifest", str(MANIFEST), "--param", "converter=ir-spectra")
    cal = run_chain.seed_calibration(CAL)
    absorbance = _run(store, "tcat-calibrate-ir", "--in", canon, "--in", cal, "--param", "sensor_model=ir-absorbance")
    spec = _run(store, "tcat-peaks-ir", "--in", absorbance, "--param", "frames=0:1998")
    areas = _run(store, "tcat-calibrate-ir", "--in", absorbance, "--in", spec, "--param", "sensor_model=ir-band-area",
                 "--param", "frames=0:199", "--param", "stride=10")
    path = lambda aid: Path(subprocess.run(["tcat-store", "--store", str(store), "path", aid],
                                           capture_output=True, text=True).stdout.strip())
    return {"store": store, "canon": canon, "cal": cal, "absorbance": absorbance, "spec": spec, "areas": areas, "path": path}


def test_the_spec_carries_the_walkthroughs_seven_anchors(chain):
    spec = json.loads((chain["path"](chain["spec"]) / "model-spec.json").read_text())
    anchors = [b["anchor_cm1"] for b in spec["extensions"]["bands"]]
    assert np.allclose(anchors, [1848.81486, 2019.81095, 2089.23793, 2114.95163, 2177.95019, 2332.23237, 2363.08881], atol=1e-4)
    assert spec["family"] == "generated" and spec["provenance"]["inputs"] == [chain["absorbance"]]


def test_the_band_table_has_one_row_per_fitted_frame_and_validates(chain):
    from tcat_data import validate_dataset

    d = chain["path"](chain["areas"])
    rows = list(csv.DictReader((d / "band_areas.csv").open()))
    assert len(rows) == 20 and rows[0]["frame"] == "0" and rows[-1]["frame"] == "190"
    doc = json.loads((d / "dataset.json").read_text())
    report = validate_dataset(doc)
    assert not report.errors, [str(e) for e in report.errors]
    assert doc["layer"] == "derived" and doc["files"][0]["rows"] == 20
    assert [c["name"] for c in doc["corrections_applied"]] == ["beer_lambert_absorbance", "baseline_rubberband", "pseudo_voigt_band_fit"]


def test_frame_zero_matches_the_library_fitted_directly(chain):
    """The CLI adds artifact work around tcat_spectra and must not change a number."""
    from tcat_spectra.baseline import correct_frames
    from tcat_spectra.bandfit import fit_frames_trf
    from tcat_spectra.container import find_spectra_file, read_spectra

    d = chain["path"](chain["areas"])
    rows = list(csv.DictReader((d / "band_areas.csv").open()))
    arrays = read_spectra(find_spectra_file(chain["path"](chain["absorbance"])))
    spec = json.loads((chain["path"](chain["spec"]) / "model-spec.json").read_text())
    anchors = np.array([b["anchor_cm1"] for b in spec["extensions"]["bands"]])
    y = correct_frames(arrays.values[:1], "rubberband")
    fit = fit_frames_trf(arrays.wavenumber, y, anchors)[0]
    got = np.array([float(rows[0][f"area_{a:.0f}"]) for a in anchors])
    assert np.allclose(got, fit.areas, rtol=1e-9, atol=1e-12)


def test_the_report_records_a_verified_or_labelled_tangent(chain):
    report = json.loads((chain["path"](chain["areas"]) / "report.json").read_text())
    s = report["sensitivity"]
    assert s["jacobian_source"] in ("verified", "fd")
    assert len(s["audit"]) >= 1 and all("rel_gap" in a for a in s["audit"].values())
    assert (chain["path"](chain["areas"]) / "sensitivity.zarr.zip").exists()


def test_rerunning_the_chain_is_a_cache_hit_not_a_new_id(chain):
    again = _run(chain["store"], "tcat-calibrate-ir", "--in", chain["absorbance"], "--in", chain["spec"],
                 "--param", "sensor_model=ir-band-area", "--param", "frames=0:199", "--param", "stride=10")
    assert again == chain["areas"]
    other = _run(chain["store"], "tcat-calibrate-ir", "--in", chain["absorbance"], "--in", chain["spec"],
                 "--param", "sensor_model=ir-band-area", "--param", "frames=0:199", "--param", "stride=10",
                 "--param", "baseline=none", "--dry-run")
    assert other != chain["areas"]
