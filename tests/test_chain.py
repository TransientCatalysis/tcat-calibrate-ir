"""The two stages against a measured export that is not public, through the installed CLIs.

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
    # The walkthrough's own discovery: one whole-run saliency, every anchor a band.
    spec_plain = _run(store, "tcat-peaks-ir", "--in", absorbance, "--param", "frames=0:1998", "--param", "gas=none",
                      "--param", "segments=1")
    areas = _run(store, "tcat-calibrate-ir", "--in", absorbance, "--in", spec, "--param", "sensor_model=ir-band-area",
                 "--param", "frames=0:199", "--param", "stride=10")
    # The walkthrough's own model: seven bands, no gas templates, unweighted.
    areas_plain = _run(store, "tcat-calibrate-ir", "--in", absorbance, "--in", spec_plain,
                       "--param", "sensor_model=ir-band-area", "--param", "frames=0:199", "--param", "stride=10",
                       "--param", "weighting=none", "--param", "baseline=rubberband")
    path = lambda aid: Path(subprocess.run(["tcat-store", "--store", str(store), "path", aid],
                                           capture_output=True, text=True).stdout.strip())
    return {"store": store, "canon": canon, "cal": cal, "absorbance": absorbance, "spec": spec, "areas": areas,
            "spec_plain": spec_plain, "areas_plain": areas_plain, "path": path}


SEVEN = [1848.81486, 2019.81095, 2089.23793, 2114.95163, 2177.95019, 2332.23237, 2363.08881]


def test_the_plain_spec_carries_the_walkthroughs_seven_anchors(chain):
    spec = json.loads((chain["path"](chain["spec_plain"]) / "model-spec.json").read_text())
    anchors = [b["anchor_cm1"] for b in spec["extensions"]["bands"]]
    assert np.allclose(anchors, SEVEN, atol=1e-4)
    assert spec["family"] == "generated" and spec["provenance"]["inputs"] == [chain["absorbance"]]


def test_the_default_spec_decides_each_gas_wing_by_bic_and_discovers_per_regime(chain):
    """gas=auto: the CO2 wings (2332/2363) are the nu3 envelope and are absorbed; the CO
    candidates (2115/2178) are NOT, because the template alone loses to template plus
    bands by BIC -- 2115 is a surface carbonyl. segments=auto adds what a regime
    supports by BIC on its own frames."""
    spec = json.loads((chain["path"](chain["spec"]) / "model-spec.json").read_text())
    anchors = [b["anchor_cm1"] for b in spec["extensions"]["bands"]]
    for a in SEVEN[:5]:
        assert any(abs(a - b) < 1e-4 for b in anchors), a
    assert not any(abs(a - b) < 1e-4 for a in SEVEN[5:] for b in anchors)
    tests = {t["species"]: t["decision"] for t in spec["extensions"]["gas_absorption_tests"]}
    assert tests == {"co": "template-and-bands", "co2": "template-only"}
    gas = {g["species"]: g["absorbed_anchors_cm1"] for g in spec["extensions"]["gas_species"]}
    assert set(gas) == {"co", "co2"} and gas["co"] == [] and np.allclose(sorted(gas["co2"]), SEVEN[5:], atol=1e-4)
    names = [f["name"] for f in spec["free_parameters"]]
    assert names.count("T_gas") == 1 and names.count("width_gas") == 1 and "a_gas_co" in names
    assert spec["extensions"]["gas_temperature"] == {"mode": "resolved", "from": "co2"}
    seg = spec["extensions"]["segments"]
    assert seg["mode"] == "auto" and len(seg["regimes"]) >= 2
    assert all(len(v) >= 1 for v in seg["found_in"].values())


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

    d = chain["path"](chain["areas_plain"])
    rows = list(csv.DictReader((d / "band_areas.csv").open()))
    arrays = read_spectra(find_spectra_file(chain["path"](chain["absorbance"])))
    spec = json.loads((chain["path"](chain["spec_plain"]) / "model-spec.json").read_text())
    anchors = np.array([b["anchor_cm1"] for b in spec["extensions"]["bands"]])
    y = correct_frames(arrays.values[:1], "rubberband")
    fit = fit_frames_trf(arrays.wavenumber, y, anchors)[0]
    got = np.array([float(rows[0][f"area_{a:.0f}"]) for a in anchors])
    assert np.allclose(got, fit.areas, rtol=1e-9, atol=1e-12)


def test_the_default_fit_carries_a_noise_model_a_held_gas_temperature_and_conditional_sigmas(chain):
    """weighting=noise and gas_temperature=resolved are the defaults; what they add
    must be in the table and the report, and the temperature must be the resolved
    species' value, inside its bounds, held for every frame."""
    d = chain["path"](chain["areas"])
    rows = list(csv.DictReader((d / "band_areas.csv").open()))
    report = json.loads((d / "report.json").read_text())
    for tag in ("1849", "2020", "2089", "2115"):
        assert all(float(r[f"area_sigma_{tag}"]) >= 0 for r in rows)
    assert all(float(r["chi2_per_n"]) > 0 for r in rows)
    assert "area_gas_co" in rows[0] and "area_gas_co2" in rows[0]
    assert "temperature_gas" not in rows[0] and "width_gas" not in rows[0] and "width_gas_co" not in rows[0]
    assert report["gas_temperature"]["held"] == ["temperature", "width"]
    assert report["lineshape"]["family"] == "pseudo-voigt" and report["sensitivity"]["audited_tangent"] == "eta"
    gt = report["gas_temperature"]
    assert gt["mode"] == "resolved" and gt["from"] == "co2" and not gt["at_bound"]
    assert 300.0 < gt["T_K"] < 500.0 and gt["sigma_T_K"] < 30.0
    w = report["weighting"]
    assert w["method"] == "noise" and w["median_birge_ratio"] > 0 and "Birge" in w["notes"]
    # The marginal sigma is never below the conditional one, and the profile audit ran.
    for tag in ("1849", "2020", "2089", "2115"):
        assert all(float(r[f"area_sigma_marginal_{tag}"]) >= float(r[f"area_sigma_{tag}"]) - 1e-12 for r in rows)
    m = report["sensitivity"]["marginal"]
    assert all(x >= 1.0 for x in m["median_inflation"]) and "eta" in m["variance_share"]
    audit = report["sensitivity"]["interval_audit"]["frames"]
    assert len(audit) >= 1 and all("state" in b for r in audit.values() for b in r.values())
    absorbance = json.loads((chain["path"](chain["absorbance"]) / "dataset.json").read_text())
    assert "noise_sigma" in absorbance["channels"]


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


def test_a_split_lineshape_fits_the_same_spec_under_a_different_id_with_an_asymmetry_column(chain):
    """lineshape is hashed; split adds an asym_<band> column and audits the eta tangent
    (eta is still fixed); free-eta adds eta_<band> and audits the reference scale
    instead, since d(area)/d(eta) is zero by construction there."""
    split = _run(chain["store"], "tcat-calibrate-ir", "--in", chain["absorbance"], "--in", chain["spec"],
                 "--param", "sensor_model=ir-band-area", "--param", "frames=0:199", "--param", "stride=10",
                 "--param", "lineshape=split")
    assert split != chain["areas"]
    rows = list(csv.DictReader((chain["path"](split) / "band_areas.csv").open()))
    rep = json.loads((chain["path"](split) / "report.json").read_text())
    assert "asym_2089" in rows[0] and all(abs(float(r["asym_2089"])) <= 1.0 for r in rows)
    assert rep["lineshape"] == {**rep["lineshape"], "family": "split", "source": "parameter"}
    assert rep["sensitivity"]["audited_tangent"] == "eta"
    free = _run(chain["store"], "tcat-calibrate-ir", "--in", chain["absorbance"], "--in", chain["spec"],
                "--param", "sensor_model=ir-band-area", "--param", "frames=0:199", "--param", "stride=10",
                "--param", "lineshape=free-eta")
    rows = list(csv.DictReader((chain["path"](free) / "band_areas.csv").open()))
    rep = json.loads((chain["path"](free) / "report.json").read_text())
    assert "eta_2089" in rows[0] and all(0.0 <= float(r["eta_2089"]) <= 1.0 for r in rows)
    assert rep["sensitivity"]["audited_tangent"] == "reference_scale"
    assert all(x == 0.0 for x in rep["sensitivity"]["marginal"]["variance_share"]["eta"])
