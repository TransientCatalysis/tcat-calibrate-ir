"""The IR chain end to end on an invented one-band movie: what the tool writes about
its output, what it refuses, and that it refuses by name.

Defects found by running the chain on hand-authored data: both stages crashed on a
dataset whose `provenance` is the bare artifact id the data standard allows; the
record they wrote copied the INPUT's provenance (its timestamp, notes and autonomy
level) under this tool's name; and a band specification with an empty or inverted box
came back as a traceback from inside the optimiser that named no band.

Every number here is invented: one pseudo-Voigt band on a flat reference.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from tcat_data import ManifestEntry, validate_dataset
from tcat_data.schema import CURRENT_SCHEMA_VERSION
from tcat_spectra.container import SpectralArrays, channel_documents, write_spectra
from tcat_spectra.lineshape import profiles
from tcat_tool.sdk import provenance as prov
from tcat_tool.sdk.store import LocalStore

from tcat_calibrate_ir.cli import CALIBRATE

EXAMPLE = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples" / "dataset-prbs-co-ox.json"
pytestmark = pytest.mark.skipif(not EXAMPLE.exists(), reason="data-standard examples not beside this clone")

SIGNAL = "canon-movie-2026-01-01-aaaaaa"
REFERENCE = "cal-reference-2026-01-01-bbbbbb"
INPUT_NOTES = "The narrative of the measurement: the cell was purged for an hour."
CENTRE, WIDTH, QUIET, ACTIVE = 2072.0, 24.0, 24, 36


def _movie():
    """Single-beam spectra of one band whose height rises and falls, after a quiet lead-in."""
    rng = np.random.default_rng(11)
    wn = np.linspace(2190.0, 1950.0, 121)
    height = np.concatenate([np.zeros(QUIET), 0.04 * np.sin(np.linspace(0.2, np.pi - 0.2, ACTIVE)) ** 2 + 0.01])
    absorbance = np.stack([np.asarray(profiles(wn, np.array([CENTRE, h, WIDTH]), 0.5)).sum(axis=1) for h in height])
    reference = np.full(wn.size, 0.6)
    intensity = reference * 10.0 ** (-absorbance) + 2e-4 * rng.standard_normal(absorbance.shape)
    return wn, np.round(intensity, 5), reference


def _commit(store: LocalStore, artifact_id: str, write) -> None:
    with store.staging() as work:
        write(work)
        prov.write_record(prov.build_record(
            tool_version="0.0.0", artifact_id=artifact_id, tool_name="tcat-ingest", inputs=[],
            parameters={}, durability="durable"), work)
        store.put(work, artifact_id, durability="durable")


def _store(root: Path, *, provenance: str = "inline") -> tuple[LocalStore, dict]:
    """A store holding the single-beam dataset and its reference calibration."""
    store = LocalStore(root / "store")
    wn, intensity, reference = _movie()
    arrays = SpectralArrays(wavenumber=wn, values=intensity, quantity="single_beam_intensity",
                            reference=reference, attrs={"quantisation_step": 1e-5})
    document = json.loads(EXAMPLE.read_text())
    document["schema_version"] = CURRENT_SCHEMA_VERSION
    document["dataset_id"] = "movie"
    document["measurement_type"] = "ir_transient"
    document.pop("calibration_ref", None)
    document["notes"] = INPUT_NOTES
    document["maturity"] = {"rung": "reviewed", "entered_at": "2026-01-01",
                            "review_scope": "the spectra, against the instrument log"}
    document["channels"] = channel_documents(arrays)
    document["time_base"] = {"dt_s": 1.0, "n_samples": int(intensity.shape[0]),
                             "t0_absent_reason": "Invented: there is no wall clock."}
    if provenance == "bare":
        document["provenance"] = "raw-movie-2026-01-01-dddddd"
    else:
        assert isinstance(document["provenance"], dict) and document["provenance"]["created_at"]

    def write_signal(work):
        write_spectra(work / "movie.zarr.zip", arrays)
        document["files"] = [ManifestEntry.from_file(work / "movie.zarr.zip", repo_root=work, format="zarr",
                                                     shape=list(arrays.shape)).to_dict()]
        (work / "dataset.json").write_text(json.dumps(document, indent=2))

    _commit(store, SIGNAL, write_signal)
    _commit(store, REFERENCE, lambda work: (work / "calibration.json").write_text(json.dumps({
        "calibration_id": REFERENCE, "kind": "ir_reference",
        "entries": [{"valid_from": "2026-01-01T00:00:00Z"}]})))
    return store, document


def _run(store: LocalStore, *argv) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = CALIBRATE.main([*argv, "--store", str(store.root)])
    return rc, out.getvalue().strip(), err.getvalue()


def _absorbance(store: LocalStore) -> str:
    rc, aid, err = _run(store, "--in", SIGNAL, "--in", REFERENCE, "--param", "sensor_model=ir-absorbance")
    assert rc == 0, err
    return aid


def _spec(store: LocalStore, artifact_id: str, free: list[dict]) -> str:
    """A hand-written band specification, placed in the store as tcat-spec would place it."""
    document = {
        "schema_version": CURRENT_SCHEMA_VERSION, "spec_id": "one-band", "family": "other",
        "name": "One band, by hand", "parameter_transform": "none", "free_parameters": free,
        "extensions": {"bands": [{"anchor_cm1": 2070.0}], "lineshape": {"profile": "pseudo_voigt", "eta": 0.5}},
    }
    _commit(store, artifact_id, lambda work: (work / "model-spec.json").write_text(json.dumps(document)))
    return artifact_id


GOOD = [{"name": "mu_2070", "units": "cm-1", "bounds": [2050.0, 2090.0]},
        {"name": "h_2070", "units": "1", "bounds": [0.0, 0.5]},
        {"name": "w_2070", "units": "cm-1", "bounds": [8.0, 60.0]}]


def _bands(store: LocalStore, absorbance_id: str, spec_id: str) -> tuple[int, str, str]:
    return _run(store, "--in", absorbance_id, "--in", spec_id, "--param", "sensor_model=ir-band-area",
                "--param", "sensitivity=none")


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Both stages, run once on a dataset with INLINE provenance."""
    store, source = _store(tmp_path_factory.mktemp("inline"))
    absorbance_id = _absorbance(store)
    rc, bands_id, err = _bands(store, absorbance_id, _spec(store, "spec-one-band-2026-01-01-cccccc", GOOD))
    assert rc == 0, err
    return store, source, absorbance_id, bands_id


def _document(store: LocalStore, artifact_id: str) -> tuple[Path, dict]:
    directory = Path(store.get(artifact_id))
    return directory, json.loads((directory / "dataset.json").read_text())


def test_both_stages_run_on_a_dataset_whose_provenance_is_a_bare_id(tmp_path):
    """The data standard lets a hand-authored record give `provenance` as a bare
    artifact id. Both stages used to spread it as a mapping and die with a TypeError."""
    store, _ = _store(tmp_path, provenance="bare")
    absorbance_id = _absorbance(store)
    rc, bands_id, err = _bands(store, absorbance_id, _spec(store, "spec-one-band-2026-01-01-cccccc", GOOD))
    assert rc == 0, err
    assert store.exists(absorbance_id) and store.exists(bands_id)


@pytest.mark.parametrize("stage", ["absorbance", "bands"])
def test_the_derived_record_validates_and_cites_its_own_artifact(chain, stage):
    store, _, absorbance_id, bands_id = chain
    artifact_id = absorbance_id if stage == "absorbance" else bands_id
    directory, derived = _document(store, artifact_id)
    report = validate_dataset(derived)
    assert report.ok, report.render()
    assert derived["layer"] == "derived"
    assert derived["provenance"] == artifact_id
    for entry in derived["files"]:
        assert ManifestEntry.from_dict(entry).verify(directory)

    tool = json.loads((directory / "provenance.json").read_text())["tool"]
    assert (tool["name"], tool["version"], tool["spoke"]) == (CALIBRATE.name, CALIBRATE.version, "tcat-calibrate-ir")
    assert tool["source_digest"] == CALIBRATE.identity.digest


@pytest.mark.parametrize("stage", ["absorbance", "bands"])
def test_the_derived_record_inherits_only_what_is_true_of_the_output(chain, stage):
    store, source, absorbance_id, bands_id = chain
    artifact_id, parent = (absorbance_id, SIGNAL) if stage == "absorbance" else (bands_id, absorbance_id)
    _, derived = _document(store, artifact_id)

    for field in ("sample_id", "batch_id", "lineage_id", "protocol", "instrument",
                  "measurement_type", "access_status", "license", "status"):
        assert derived[field] == source[field], field

    assert "maturity" not in derived and "stewards" not in derived
    text = json.dumps(derived)
    assert INPUT_NOTES not in text
    assert parent in derived["notes"], "the notes should say which record the narrative is in"
    for stale in (source["provenance"]["created_at"], source["provenance"]["notes"],
                  source["provenance"]["host"], source["provenance"]["artifact_id"]):
        assert stale not in text, stale


def test_one_computation_run_twice_writes_the_same_record(chain, tmp_path):
    """Declared deterministic: one id, one set of bytes. The record cites the
    provenance beside it instead of repeating it, so no clock reaches the payload."""
    store, _, absorbance_id, _ = chain
    again, _ = _store(tmp_path)
    assert _absorbance(again) == absorbance_id
    first, second = (Path(s.get(absorbance_id)) for s in (store, again))
    assert (first / "dataset.json").read_bytes() == (second / "dataset.json").read_bytes()
    assert (json.loads((first / "provenance.json").read_text())["content_sha256"]
            == json.loads((second / "provenance.json").read_text())["content_sha256"])


@pytest.mark.parametrize("free, named", [
    ([GOOD[0], GOOD[1], {"name": "w_2070", "units": "cm-1", "bounds": [1.0, 0.0]}],
     ["`w_2070`", "width", "[1.0, 0.0]", "inverted"]),
    ([{"name": "mu_2070", "units": "cm-1", "bounds": [2070.0, 2070.0]}, GOOD[1], GOOD[2]],
     ["`mu_2070`", "centre", "[2070.0, 2070.0]", "empty"]),
    ([{"name": "mu_2070", "units": "cm-1", "bounds": [2070.0, 2070.0]}, GOOD[1],
      {"name": "w_2070", "units": "cm-1", "bounds": [1.0, 0.0]}],
     ["`mu_2070`", "`w_2070`", "2 free parameter(s)"]),
    ([GOOD[0], GOOD[1], {"name": "w_2070", "units": "cm-1"}],
     ["`w_2070`", "not a [lower, upper] pair"]),
], ids=["an-inverted-width-box", "an-empty-centre-box", "both-named-at-once", "no-bounds-at-all"])
def test_a_band_box_no_fit_can_use_is_refused_by_name_before_any_fit(chain, monkeypatch, free, named):
    """The boxes `count=bic` used to write for a lone anchor (`[c, c]`, `[1.0, 0.0]`)
    reached the solver and came back as its traceback. Now: which specification, which
    parameter, which band, the bounds. It GATES: no fitter is called and nothing is
    committed."""
    from tcat_spectra import bandfit

    def never(*a, **k):
        raise AssertionError("a fitter was reached with a box no fit can use")

    monkeypatch.setattr(bandfit, "fit_frames_trf", never)
    monkeypatch.setattr(bandfit, "fit_frame_slsqp", never)
    store, _, absorbance_id, bands_id = chain
    before = sorted(store.iter_ids(prefix="conc"))
    spec_id = _spec(store, f"spec-bad-2026-01-01-{abs(hash(json.dumps(free))) % 16**6:06x}", free)
    rc, out, err = _bands(store, absorbance_id, spec_id)
    assert rc == 2 and out == "", err
    assert "model-spec one-band" in err and "Traceback" not in err
    for text in named:
        assert text in err, (text, err)
    assert sorted(store.iter_ids(prefix="conc")) == before


def test_the_spec_tcat_peaks_writes_for_one_band_is_one_this_tool_fits(chain):
    """The two halves of the lone-anchor defect together: discovery that keeps ONE
    band on a one-band movie (here by the prominence floor relative to the maximum)
    writes a specification the band fit accepts and recovers the band from."""
    peaks_cli = pytest.importorskip("tcat_peaks_ir.cli")
    store, _, absorbance_id, _ = chain
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = peaks_cli.PEAKS.main(["--in", absorbance_id, "--store", str(store.root),
                                   "--param", "method=pca-saliency",
                                   "--param", "prominence_reference=max"])
    assert rc == 0, err.getvalue()
    spec_id = out.getvalue().strip()
    spec = json.loads((Path(store.get(spec_id)) / "model-spec.json").read_text())
    assert len(spec["extensions"]["bands"]) == 1

    rc, bands_id, err = _bands(store, absorbance_id, spec_id)
    assert rc == 0, err
    directory, derived = _document(store, bands_id)
    rows = (directory / "band_areas.csv").read_text().splitlines()
    header = rows[0].split(",")
    (tag,) = [name.split("_", 1)[1] for name in header if name.startswith("centre_")]
    table = np.array([[float(x) for x in row.split(",")] for row in rows[1:]])
    active = table[:, header.index("frame")] >= QUIET
    centre = table[active, header.index(f"centre_{tag}")]
    width = table[active, header.index(f"fwhm_{tag}")]
    assert abs(np.median(centre) - CENTRE) < 1.0 and abs(np.median(width) - WIDTH) < 3.0
