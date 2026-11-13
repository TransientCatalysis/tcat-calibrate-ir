"""``tcat-calibrate-ir``: the transient-IR chain, as one CLI with two sensor models.

    tcat-calibrate-ir --in <canonical single-beam> --in <ir_reference cal> \\
        --param sensor_model=ir-absorbance                     -> 2-D absorbance dataset
    tcat-calibrate-ir --in <absorbance> --in <band model-spec> \\
        --param sensor_model=ir-band-area [--param baseline=... solver=... stride=...] \\
                                                               -> per-band areas vs frame

Both are implementations of the declared tool ``tcat-calibrate`` -- an
instrument signal plus a sensor model in, a derived dataset with a NEW quantity
out -- so a downstream fit consumes the band-area table exactly as it consumes
an MS mole-fraction trace. Every number comes from the library ``tcat_spectra``;
what lives here is the artifact work: route the inputs by document kind, refuse
to double-correct, canonicalise the hashed parameters so an inert one cannot
fork an id, and write a dataset document whose channels say what each column
means.

The baseline is applied at the BAND stage, never at the absorbance stage. It is
a modelling assumption, not a measurement, and keeping it out of the absorbance
artifact is what makes it a sensitivity axis rather than a fact baked into the
data. ``sensitivity=ift`` then puts d(area)/d(assumption) for every frame and
band in the artifact, by the implicit function theorem at the fitted optimum,
audited against finite-difference refits on sampled frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tcat_tool.sdk.contract import RunContext, Tool, ToolError, entry_point

from tcat_calibrate_ir import __version__

SPOKE = "tcat-calibrate-ir"
DECLARED = "tcat-calibrate"

SENSOR_MODELS = ("ir-absorbance", "ir-band-area")
BASELINES = ("none", "rubberband", "asls", "joint-spline")
SOLVERS = ("slsqp-reference", "trf-jax")
WARM_STARTS = ("none", "previous")
SENSITIVITIES = ("none", "ift")

#: The band-stage parameters and their defaults. Hashed under ir-band-area;
#: canonicalised AWAY under ir-absorbance, where an explicit value is refused.
BAND_DEFAULTS: dict[str, object] = {
    # joint-spline is the default (PI ruling, 2026-11-11; a contract change): a smooth
    # baseline fitted WITH the bands, so its coefficients enter the covariance and the
    # band's Lorentzian wings are not removed as baseline -- the rubberband (a lower
    # envelope) passes through the wings, and on a band with no neighbour it read the
    # area several per cent low. Known risk, kept in view: on a measured run with one
    # very broad band the spline and that band were nearly degenerate (an
    # ill-conditioned masked Hessian, a failed FD audit, profiles below the fit). The
    # certificates and the audit report that case; rubberband stays one parameter away.
    "baseline": "joint-spline",
    "solver": "trf-jax",
    "warm_start": "none",
    "stride": 1,
    "sensitivity": "ift",
    "weighting": "noise",
    "gas_temperature": "resolved",
    # `spec`: the family the model-spec's lineshape block names (pseudo_voigt unless it
    # says otherwise); or one of tcat_spectra.lineshape.SHAPES to override it. The
    # family changes every area, so it is hashed; `spec` is hashed as the word, since
    # the spec's own content is already in the input id.
    "lineshape": "spec",
    # 0 = the per-frame fit; > 0 couples the frames with a second-difference penalty of
    # that weight on the parameter trajectories (tcat_spectra.coupled). Canonicalised
    # away at 0 so every id minted before it existed keeps its meaning.
    "smoothness": 0,
}
WEIGHTINGS = ("none", "noise")
#: `resolved`: one temperature for the dataset from the most isolated gas species,
#: then held for every species in every frame; `fit`: one temperature per frame,
#: shared by the species; a number: held at that value in kelvin.
GAS_TEMPERATURES = ("resolved", "fit")
LINESHAPES = ("spec", "pseudo-voigt", "free-eta", "split")
OPTIONAL_WINDOWS_ABS = ("noise_frames",)
ASLS_DEFAULTS = {"baseline_lambda": 1e5, "baseline_p": 0.01, "baseline_iterations": 10}
SPLINE_DEFAULTS = {"baseline_bases": 6}
INTEGERS = {"stride", "baseline_iterations", "baseline_bases"}
CANONICALISED_AWAY_AT = {"smoothness": 0.0}
OPTIONAL_WINDOWS = ("frames", "window_cm1")
#: The --param keys this implementation reads (the SDK refuses any other by name).
KNOWN_PARAMETERS = frozenset({"sensor_model", "interpolation", "floor_policy", "noise_frames",
                              *BAND_DEFAULTS, *ASLS_DEFAULTS, *SPLINE_DEFAULTS,
                              *CANONICALISED_AWAY_AT, *OPTIONAL_WINDOWS})

CORRECTION_ABSORBANCE = "beer_lambert_absorbance"
CORRECTION_BANDS = "pseudo_voigt_band_fit"

#: How many frames get a finite-difference refit to audit the IFT tangent, and a
#: profile-likelihood walk per band to audit the linearised interval.
N_AUDIT = 3

#: Priors on the fixed upstream assumptions, for the MARGINAL area sigma
#: (V_cond <= V_marg; the propagation form, since none of these is estimated from
#: the frame). eta: the pseudo-Voigt mixing, 0.5 +/- 0.1 covers Gaussian-leaning to
#: Lorentzian-leaning bands. The reference spectrum's log10 error takes the
#: container's sigma_reference per wavenumber with the noise model's AR(1)
#: correlation. asls: one decade on lambda, half a decade on p. Constants of the
#: source (hashed through the digest), reported beside the numbers they produce.
MARGINAL_PRIORS = {"eta_sigma": 0.1, "log10_baseline_lambda_sigma": 1.0, "log10_baseline_p_sigma": 0.5}


# ------------------------------------------------------------------ flags

def _arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sensor-model", default=None, choices=SENSOR_MODELS,
                   help="which sensor model to apply (required; also --param sensor_model=...)")


def _num(name: str, value):
    """Canonicalise a number so `stride=1` and `stride=1.0` share an id. A value
    that is not a number is kept as given and refused when the tool RUNS: a
    dry run must still compute an id for it (the contract's rule 3), and
    tcat-conform probes exactly that."""
    try:
        return int(value) if name in INTEGERS else float(value)
    except (TypeError, ValueError):
        return value


def _parse_window(name: str, text) -> tuple[float, float]:
    try:
        lo, hi = str(text).split(":")
        lo, hi = float(lo), float(hi)
    except ValueError:
        raise ToolError(f"{name} must be 'lo:hi', got {text!r}")
    if not lo < hi:
        raise ToolError(f"{name}: lo must be < hi, got {text!r}")
    return lo, hi


def _hashed(args, params: dict) -> dict:
    """Everything that changes the numbers, and nothing that does not.

    Canonicalisation only -- no refusals. A dry run must compute an id for any
    value (contract rule 3), so type coercion happens here and every check that
    can say "no" lives in ``_validate``, which runs before any work. The band
    stage's parameters are hashed only under ``ir-band-area``; under
    ``ir-absorbance`` they are left out of the hash entirely, so the assumption
    is recorded exactly where it is made and an inert value cannot fork an id.
    The declared parameters this implementation does not vary
    (``interpolation``, ``floor_policy``) are hashed at their canonical value and
    refused at run time at any other -- never hashed unread: a hashed
    parameter the code ignores gives two ids to one computation.
    """
    out = dict(params)
    # ir-absorbance is the default: the stage every IR analysis enters by, and the
    # one whose inputs (a canonical dataset and a calibration) match the
    # declaration's minimum. ir-band-area must be asked for.
    sm = out.get("sensor_model") or args.sensor_model or "ir-absorbance"
    out["sensor_model"] = sm
    out["interpolation"] = out.get("interpolation", "hold_constant")
    out["floor_policy"] = out.get("floor_policy", "apply")
    if sm == "ir-band-area":
        for name, default in BAND_DEFAULTS.items():
            value = out.get(name, default)
            out[name] = value if isinstance(default, str) else _num(name, value)
        if out["gas_temperature"] not in GAS_TEMPERATURES:
            out["gas_temperature"] = _num("gas_temperature", out["gas_temperature"])   # a held kelvin value
        for name, inert in CANONICALISED_AWAY_AT.items():
            if out.get(name) == inert:
                del out[name]
        for name, default in ASLS_DEFAULTS.items():
            if out["baseline"] == "asls":
                out[name] = _num(name, out.get(name, default))
        for name, default in SPLINE_DEFAULTS.items():
            if out["baseline"] == "joint-spline":
                out[name] = _num(name, out.get(name, default))
    return out


def _validate(P: dict) -> None:
    """Every refusal, before any work. Explicit unimplemented values are refused
    rather than silently mapped to what is implemented, so an id never
    claims a treatment the run did not apply."""
    sm = P["sensor_model"]
    if sm not in SENSOR_MODELS:
        raise ToolError(f"sensor_model={sm!r} is not one this implementation knows; known: {SENSOR_MODELS}")
    if P["interpolation"] != "hold_constant":
        raise ToolError("only interpolation=hold_constant is implemented for IR (one reference spectrum per "
                        "calibration entry); refusing rather than applying a rule nothing reads")
    if P["floor_policy"] != "apply":
        raise ToolError("IR declares no floor, so floor_policy=preserve has nothing to preserve; refused")
    band_names = set(BAND_DEFAULTS) | set(ASLS_DEFAULTS) | set(SPLINE_DEFAULTS)
    if sm == "ir-absorbance":
        given = sorted(band_names & set(P))
        if given:
            raise ToolError(f"{given} are band-fit assumptions and ir-absorbance emits the unbaselined "
                            "absorbance; pass them to the ir-band-area stage")
    else:
        if "noise_frames" in P:
            raise ToolError("noise_frames belongs to the ir-absorbance stage, where the noise model is estimated")
        for name, allowed in (("baseline", BASELINES), ("solver", SOLVERS),
                              ("warm_start", WARM_STARTS), ("sensitivity", SENSITIVITIES),
                              ("weighting", WEIGHTINGS), ("lineshape", LINESHAPES)):
            if P[name] not in allowed:
                raise ToolError(f"{name}={P[name]!r}; known: {allowed}")
        if P["solver"] == "slsqp-reference" and P["weighting"] != "none":
            raise ToolError("slsqp-reference is the walkthrough verbatim and fits unweighted; pass "
                            "weighting=none with it, or use solver=trf-jax")
        if "smoothness" in P and not (isinstance(P["smoothness"], (int, float)) and P["smoothness"] > 0):
            raise ToolError(f"smoothness={P['smoothness']!r}; a positive penalty weight, or 0 / absent for the per-frame fit")
        if "smoothness" in P and P["weighting"] != "noise":
            raise ToolError("smoothness couples frames in whitened units and needs weighting=noise")
        gt = P["gas_temperature"]
        if gt not in GAS_TEMPERATURES and not (isinstance(gt, (int, float)) and 100.0 <= gt <= 2000.0):
            raise ToolError(f"gas_temperature={gt!r}; known: {GAS_TEMPERATURES} or a value in kelvin (100-2000)")
        for name in BAND_DEFAULTS.keys() | ASLS_DEFAULTS.keys() | SPLINE_DEFAULTS.keys():
            if name in P and name not in ("baseline", "solver", "warm_start", "sensitivity", "weighting",
                                          "gas_temperature", "lineshape") \
                    and not isinstance(P[name], (int, float)):
                raise ToolError(f"--param {name}={P[name]!r} is not a number")
        if P["stride"] < 1:
            raise ToolError("stride must be >= 1")
        for name in ASLS_DEFAULTS:
            if name in P and P["baseline"] != "asls":
                raise ToolError(f"{name} applies to baseline=asls only (baseline is {P['baseline']!r})")
        for name in SPLINE_DEFAULTS:
            if name in P and P["baseline"] != "joint-spline":
                raise ToolError(f"{name} applies to baseline=joint-spline only (baseline is {P['baseline']!r})")
        if P["solver"] == "slsqp-reference" and P["baseline"] == "joint-spline":
            raise ToolError("slsqp-reference is the walkthrough verbatim and has no jointly fitted baseline, "
                            "and joint-spline is the default baseline: pass baseline=rubberband (the "
                            "walkthrough's) with solver=slsqp-reference, or use solver=trf-jax")
    for name in OPTIONAL_WINDOWS:
        if name in P:
            _parse_window(name, P[name])


# ------------------------------------------------------------- documents

def _read_document(directory: Path) -> dict:
    for name in ("dataset.json", "document.json", "model-spec.json"):
        if (directory / name).exists():
            return json.loads((directory / name).read_text(encoding="utf-8"))
    for p in sorted(directory.glob("*.json")):
        if p.name == "provenance.json":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if any(k in d for k in ("dataset_id", "calibration_id", "spec_id")):
            return d
    raise ToolError(f"{directory}: no document found")


def _kind(document: dict) -> str:
    if "dataset_id" in document:
        return "dataset"
    if "calibration_id" in document:
        return "calibration"
    if "spec_id" in document:
        return "model-spec"
    return "unknown"


def _route(ctx: RunContext) -> dict[str, list[tuple[int, dict]]]:
    routed: dict[str, list[tuple[int, dict]]] = {"dataset": [], "calibration": [], "model-spec": []}
    for i in range(len(ctx.inputs)):
        doc = _read_document(ctx.input_path(i))
        k = _kind(doc)
        if k == "unknown":
            raise ToolError(f"input {i} ({ctx.inputs[i]}) is not a dataset, calibration or model-spec")
        routed[k].append((i, doc))
    if len(routed["dataset"]) != 1:
        raise ToolError(f"exactly one dataset input is needed, got {len(routed['dataset'])}")
    return routed


def _applied(document: dict) -> set[str]:
    return {c.get("name") for c in (document.get("corrections_applied") or [])}


#: Fields of the input record that are NOT true of the output, so a derived
#: record does not carry them. `maturity` and `stewards` say how much weight a
#: record bears and who answers for it: a review of the spectra is not a review of
#: what was computed from them. `notes` is the narrative of the measurement and
#: stays with the measurement, which the derived record cites -- and tcat-ingest
#: does not hash it, so copying it here would put unhashed text into this
#: artifact's bytes. `provenance` is the input's own.
NOT_INHERITED = frozenset({"maturity", "stewards", "notes", "provenance"})


def _inherit(document: dict) -> dict:
    """What a derived record takes from the record it was computed from."""
    return {k: v for k, v in document.items() if k not in NOT_INHERITED}


def _source_sentence(document: dict, artifact_id: str) -> str:
    return (f"Computed from dataset {document.get('dataset_id')} (artifact {artifact_id}). The "
            "narrative of the measurement -- pretreatment, deviations, why a run was flagged -- "
            "is in that record's notes and is not repeated here.")


def _commit_dataset(ctx: RunContext, derived: dict) -> None:
    """Validate the derived record, then write it.

    Its `provenance` is this artifact's own id. The record the SDK commits beside
    the document, in the same atomic rename, IS the provenance, stamped from the
    code that ran; repeating it inline would need a wall-clock `created_at` in a
    payload whose id promises fixed bytes. This function's predecessor instead
    spread the INPUT's inline record under this tool's block -- inheriting that
    record's timestamp, notes and autonomy level, and failing with a TypeError on
    a dataset whose provenance is the bare id the data standard also allows.

    The declaration says the output validates against `dataset`, so a record
    that does not is refused here and nothing is committed.
    """
    from tcat_data import validate_dataset

    derived["provenance"] = ctx.artifact_id
    report = validate_dataset(derived)
    if not report.ok:
        raise ToolError("the derived dataset record does not validate against the data standard, so "
                        f"nothing is committed:\n{report.render()}")
    (ctx.workdir / "dataset.json").write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")


def _entries(workdir: Path, names: list[str], **extra_by_name) -> list[dict]:
    """Manifest entries for the files this artifact holds. A derived dataset's
    ``files`` must be non-empty and checksummed like any other: the bytes beside
    the document are what a reader fetches, so they are described the same way."""
    from tcat_data import ManifestEntry

    out = []
    for name in names:
        extra = extra_by_name.get(name.replace(".", "_"), {})
        out.append(ManifestEntry.from_file(workdir / name, repo_root=workdir, **extra).to_dict())
    return out


def _select(arrays, params: dict):
    frames = np.arange(arrays.values.shape[0])
    wn_mask = np.ones(arrays.wavenumber.shape[0], bool)
    if "frames" in params:
        lo, hi = _parse_window("frames", params["frames"])
        frames = frames[(frames >= lo) & (frames <= hi)]
    if "window_cm1" in params:
        lo, hi = _parse_window("window_cm1", params["window_cm1"])
        wn_mask = (arrays.wavenumber >= lo) & (arrays.wavenumber <= hi)
    if frames.size < 1 or wn_mask.sum() < 3:
        raise ToolError("the frame or wavenumber window leaves nothing to analyse")
    return frames, wn_mask


# ------------------------------------------------------- stage 1: absorbance

def _absorbance(ctx: RunContext, routed) -> None:
    from tcat_spectra.beer_lambert import absorbance
    from tcat_spectra.container import (SpectralArrays, channel_documents, find_spectra_file, read_spectra,
                                        write_spectra)

    if routed["model-spec"]:
        raise ToolError("ir-absorbance takes no model-spec; the band model belongs to the ir-band-area stage")
    refs = [(i, d) for i, d in routed["calibration"] if d.get("kind") == "ir_reference"]
    others = [(i, d) for i, d in routed["calibration"] if d.get("kind") != "ir_reference"]
    if others:
        raise ToolError("ir-absorbance needs exactly one ir_reference calibration; got kinds "
                        + str(sorted(d.get("kind") for _, d in routed["calibration"])))
    if len(refs) != 1:
        raise ToolError(f"ir-absorbance needs exactly one ir_reference calibration, got {len(refs)}: which "
                        "background defines the absorbance is not something this tool should guess")
    idx, document = routed["dataset"][0]
    cal_idx, cal = refs[0]
    if CORRECTION_ABSORBANCE in _applied(document):
        raise ToolError("this dataset already records the absorbance conversion; applying it twice is silent "
                        "and wrong")
    arrays = read_spectra(find_spectra_file(ctx.input_path(idx)))
    if arrays.quantity != "single_beam_intensity":
        raise ToolError(f"ir-absorbance expects single_beam_intensity, the container holds {arrays.quantity!r}")
    if arrays.reference is None:
        raise ToolError("the canonical container carries no reference_intensity array; the ir_reference "
                        "calibration cites the export's column 1 and this container does not have it")

    # Tie the cited artifact to the bytes used: the calibration records the sha256
    # of the reference as a %.5f CSV; recompute it from the array in hand.
    expected = ((cal.get("extensions") or {}).get("reference_file") or {}).get("sha256")
    if not expected:
        # Used to log a WARNING and go on to mint a durable absorbance against a
        # background nothing tied to the cited record. The citation is the audit trail
        # of every absorbance; without the checksum it proves nothing.
        raise ToolError(
            f"calibration {cal.get('calibration_id')}: extensions.reference_file.sha256 is absent, so "
            "nothing ties the container's reference spectrum to the record this absorbance would cite. "
            "Record the sha256 of the reference as a two-column CSV (wavenumber_cm-1, "
            "single_beam_intensity, five decimals) in the calibration.")
    if expected:
        text = "wavenumber_cm-1,single_beam_intensity\n" + "".join(
            f"{w:.5f},{r:.5f}\n" for w, r in zip(arrays.wavenumber, arrays.reference))
        got = hashlib.sha256(text.encode()).hexdigest()
        if got != expected:
            raise ToolError("the container's reference_intensity does not hash to the reference the calibration "
                            f"cites ({got[:12]} vs {expected[:12]}); refusing to ratio against an unverified background")
        ctx.log("reference spectrum verified against the calibration's cited file")

    from tcat_spectra.noise import estimate as estimate_noise

    A = np.asarray(absorbance(arrays.values, arrays.reference))
    # The noise model, from the replicate frames before the first change (or the
    # window given). Written INTO the container so every consumer weights by it.
    frames = None
    if "noise_frames" in ctx.parameters:
        lo, hi = _parse_window("noise_frames", ctx.parameters["noise_frames"])
        frames = (int(lo), int(hi) + 1)
    step = float(arrays.attrs.get("quantisation_step", 1e-5))
    try:
        noise = estimate_noise(A, frames=frames, quantisation_step=step,
                               intensity_scale=float(np.median(arrays.values)))
    except ValueError as exc:
        raise ToolError(f"noise model: {exc}")
    ctx.log(f"noise from frames {noise.quiet_frames[0]}..{noise.quiet_frames[1] - 1}: mean sigma "
            f"{noise.mean_sigma:.2e}, correlation length {noise.correlation_length:.1f} samples")
    out = SpectralArrays(arrays.wavenumber, A, "absorbance", frame=arrays.frame,
                         attrs={**arrays.attrs, "reference_calibration": cal["calibration_id"],
                                "conversion": "A = -log10(I / I0), no baseline",
                                "noise": {"quiet_frames": list(noise.quiet_frames), "n_quiet": noise.n_quiet,
                                          "mean_sigma": noise.mean_sigma,
                                          "correlation_length_samples": noise.correlation_length,
                                          "quantisation_sigma": noise.quantisation_sigma,
                                          "method": "std of consecutive-frame differences / sqrt(2) over the replicate "
                                                    "frames before the first change; AR(1) correlation length from the "
                                                    "residual lag-1 autocorrelation along the axis; quantisation floor added "
                                                    "in quadrature; reference-error prior = the same per-spectrum sigma"}},
                         extra={"noise_sigma": noise.sigma, "sigma_reference": noise.sigma_reference})
    write_spectra(ctx.workdir / "absorbance.zarr.zip", out)

    derived = _inherit(document)
    derived["layer"] = "derived"
    derived["dataset_id"] = f"{document['dataset_id']}-abs"
    derived["calibration_ref"] = f"art://{cal['calibration_id']}"
    derived["channels"] = channel_documents(
        out, uncertainty={"kind": "sigma_column", "column": "noise_sigma",
                          "noise_model": {"family": "gaussian_heteroscedastic",
                                          "parameters": {"correlation_length_samples": noise.correlation_length,
                                                         "quiet_frames": list(noise.quiet_frames),
                                                         "quantisation_sigma": noise.quantisation_sigma},
                                          "notes": "Per-wavenumber sigma estimated from the replicate frames before the first "
                                                   "change (array noise_sigma), correlated along the axis with the stated AR(1) "
                                                   "length. The reference spectrum's own error is a common-mode offset that "
                                                   "frame differences cannot see; its prior width is the array sigma_reference "
                                                   "and it is propagated by the band stage's sensitivity block, not here."}},
        notes="Decadic absorbance against the cited reference spectrum; NO baseline applied.")
    derived["channels"]["noise_sigma"] = {"units": "1", "quantity": "absorbance_sigma",
                                          "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
                                          "notes": f"Frame-to-frame noise per wavenumber from {noise.n_quiet} replicate frames."}
    derived["channels"]["sigma_reference"] = {"units": "1", "quantity": "log10_reference_sigma_prior",
                                              "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
                                              "notes": "Prior width for an error in log10 I0(nu), used by the marginalisation."}
    derived["files"] = _entries(ctx.workdir, ["absorbance.zarr.zip"],
                                absorbance_zarr_zip={"format": "zarr", "shape": list(out.shape)})
    derived["corrections_applied"] = list(document.get("corrections_applied") or []) + [{
        "name": CORRECTION_ABSORBANCE,
        "description": "A = -log10(I / I0) against the reference single-beam spectrum the cited ir_reference "
                       "calibration names (the export's column 1). No baseline, no smoothing, no reordering.",
        "artifact_ref": f"art://{cal['calibration_id']}",
    }]
    derived["notes"] = ("DERIVED by tcat-calibrate-ir (ir-absorbance): single-beam intensity to decadic "
                        "absorbance against the cited reference. The baseline is deliberately NOT applied here; "
                        "it is a modelling assumption hashed at the band stage. "
                        + _source_sentence(document, ctx.inputs[idx]))
    _commit_dataset(ctx, derived)
    ctx.log(f"wrote absorbance.zarr.zip {A.shape} (range {A.min():.4f} .. {A.max():.4f})")


# ------------------------------------------------------- stage 2: band areas

def _spec_gas(spec: dict):
    """The gas-phase species a band model-spec declares, or None."""
    from tcat_spectra.bandfit import GasTemplates

    gas = (spec.get("extensions") or {}).get("gas_species") or []
    if not gas:
        return None
    species = tuple(g["species"] for g in gas)
    T_b = gas[0].get("T_bounds", [250.0, 800.0]); w_b = gas[0].get("width_bounds", [2.0, 16.0])
    return GasTemplates(species, T_bounds=(float(T_b[0]), float(T_b[1])), width_bounds=(float(w_b[0]), float(w_b[1])))


def _assignment(cols, tags, anchors, gas, fits, weighted: bool) -> dict:
    """Band -> species evidence in the report: class posteriors from the fitted centres
    against the literature windows, and dynamic groups from the area traces."""
    from tcat_spectra.assign import POSITION_SIGMA_CM1, dynamic_groups, position_posterior

    per_band = []
    for j, tag in enumerate(tags):
        centres = cols[f"centre_{tag}"]
        c_med = float(np.median(centres))
        post = position_posterior(c_med)
        per_band.append({"band": tag, "anchor_cm1": float(anchors[j]), "median_centre_cm1": c_med,
                         "centre_iqr_cm1": float(np.subtract(*np.percentile(centres, [75, 25]))),
                         "position_posterior": [{"class": c["name"], "probability": round(c["probability"], 4),
                                                 "window_cm1": [c["lo"], c["hi"]], "source": c["source"]}
                                                for c in post[:4]]})
    labels = list(tags) + ([f"gas_{s}" for s in gas.species] if gas else [])
    areas = np.column_stack([cols[f"area_{t}"] for t in tags] + ([cols[f"area_gas_{s}"] for s in gas.species] if gas else []))
    if weighted:
        # Birge-inflated conditional sigmas: model misfit must not read as evidence.
        birge = np.sqrt(np.maximum(cols["chi2_per_n"], 1.0))
        sig_bands = np.column_stack([cols[f"area_sigma_{t}"] for t in tags]) * birge[:, None]
        # Gas areas carry no sigma column yet: 5 % of the area plus a floor, stated here.
        sig_gas = (0.05 * np.abs(np.column_stack([cols[f"area_gas_{s}"] for s in gas.species])) + 1e-3) if gas else np.zeros((len(fits), 0))
        sigmas = np.column_stack([sig_bands, sig_gas]) if gas else sig_bands
        groups = dynamic_groups(areas, sigmas, labels)
        dyn = {"groups": groups["groups"], "linkage": groups["linkage"], "threshold": groups["threshold"],
               "pairs": {k: {"probability_shared": (None if not np.isfinite(v["probability_shared"]) else round(v["probability_shared"], 4)),
                             "correlation": (None if not np.isfinite(v.get("correlation", float("nan"))) else round(v["correlation"], 4)),
                             "scale": (None if not np.isfinite(v["scale"]) else v["scale"])}
                         for k, v in groups["pairs"].items()},
               "sigma_used": "area_sigma x sqrt(max(chi2_per_n, 1)) for bands; 5 % + 1e-3 for gas areas"}
    else:
        dyn = {"notes": "no noise model (weighting=none): correlations only",
               "correlation": np.corrcoef(areas.T).round(4).tolist(), "labels": labels}
    return {"position_sigma_cm1": POSITION_SIGMA_CM1, "per_band": per_band, "dynamics": dyn,
            "notes": "Two independent kinds of evidence, neither final: the class posterior is the literature "
                     "window convolved with a position uncertainty (coverage shifts, support, DFT scale), and "
                     "the dynamic groups are the traces that share one time course up to a scale under the "
                     "fit's own sigmas (BIC weight, complete linkage). A step experiment cannot separate "
                     "surface species by dynamics; PRBS-IR can (METHOD-REVIEW.md)."}


def _gas_temperature(ctx, spec, gas, mode, wn, A, anchors, sigma, rho):
    """Resolve the `gas_temperature` parameter into the templates' T handling and a report block.

    `resolved`: the gas has one temperature for the run, so it is estimated ONCE, from
    the species whose envelope is most isolated from the surface bands (the spec names
    it; else the largest anchor gap wins), jointly over up to 48 frames, and held for
    every species in every frame. `fit`: one T per frame, shared by the species. A
    number: held at that value."""
    from dataclasses import replace

    from tcat_spectra.gas import fit_temperature, isolation

    if mode == "fit":
        return gas, {"mode": "fit", "notes": "one rotational temperature and one instrument line width per frame, "
                                             "shared by the gas species"}
    if isinstance(mode, (int, float)):
        return replace(gas, T_fixed=float(mode)), {"mode": "held", "T_K": float(mode),
                                                   "notes": "temperature held at the given value; the shared instrument "
                                                            "line width is fitted per frame"}
    ext = spec.get("extensions") or {}
    named = (ext.get("gas_temperature") or {}).get("from") if isinstance(ext.get("gas_temperature"), dict) else None
    species = named if named in gas.species else max(gas.species, key=lambda s: isolation(s, anchors))
    # Up to 48 frames spread over the run, on the RAW absorbance: the local linear
    # baseline inside the window stands in for the global correction so that the
    # temperature does not inherit the baseline method's choice.
    idx = np.unique(np.linspace(0, A.shape[0] - 1, min(48, A.shape[0])).astype(int))
    T, sigma_T, width, chi2, n_obs = fit_temperature(wn, A[idx], species, sigma=sigma, rho=rho,
                                                     T_bounds=gas.T_bounds, width_bounds=gas.width_bounds,
                                                     T0=gas.T0, width0=gas.width0)
    at_bound = not (gas.T_bounds[0] + 1e-3 < T < gas.T_bounds[1] - 1e-3)
    ctx.log(f"gas temperature from {species}: {T:.1f} K (sigma {sigma_T:.1f}) over {len(idx)} frames, "
            f"width {width:.2f} cm-1, chi2/n {chi2 / n_obs:.2f}" + (" -- AT A BOUND" if at_bound else ""))
    if at_bound or not sigma_T < 100.0:
        ctx.log(f"WARNING: the run's gas temperature is not resolved by {species} (sigma {sigma_T:.0f} K); "
                f"every gas area is conditional on it -- pass gas_temperature=<K> from the cell thermocouple")
    rep = {"mode": "resolved", "from": species, "T_K": T, "sigma_T_K": sigma_T, "width_cm1": width,
           "held": ["temperature", "width"], "frames": int(len(idx)), "chi2_per_n": chi2 / n_obs, "at_bound": at_bound,
           "isolation_cm1": {s: isolation(s, anchors) for s in gas.species},
           "notes": "The gas has one temperature for the run and the spectrometer one line width; both are "
                    "estimated from the most isolated species and held for every species in every frame."}
    return replace(gas, T_fixed=T, width_fixed=width), rep


def _band_tag(anchor: float) -> str:
    """The name a band goes by: its anchor to the nearest cm-1. The free parameters of
    band `t` are `mu_t`, `h_t` and `w_t`, and the table's columns are `area_t`, ..."""
    return f"{anchor:.0f}"


def _spec_bands(spec: dict):
    """Anchors, tags, centre and width boxes, height caps, eta and the line shape of a
    band model-spec, every box paired with its band BY NAME and checked before any
    frame is read. Each refusal names the specification and the parameter.

    By name, not position: the free parameters of the band anchored at `a` are
    `mu_<tag>`, `h_<tag>`, `w_<tag>` with tag `round(a)` -- the names tcat-peaks-ir
    writes and a hand-written list uses. Pairing them by their order in
    `free_parameters`, as this used to, gave a band its neighbour's box whenever the
    list was not written in ascending wavenumber.

    Centre and width need `bounds: [lower, upper]`, finite, lower < upper: an empty
    or inverted box used to reach the solver and come back as its traceback. A
    height's bounds are optional, because the fit bounds every height by the
    FRAME's maximum, which a specification cannot know. When stated they are read:
    the upper bound caps the height (whichever of it and the frame maximum is
    lower), and the lower bound must be 0 -- a positive one asserts the band is
    present in every frame, the clean surface included, which this fit does not
    implement and must not silently drop.
    """
    sid = spec.get("spec_id")
    ext = spec.get("extensions") or {}
    bands = ext.get("bands")
    if not bands:
        raise ToolError(f"model-spec {sid}: no extensions.bands; a band model needs anchors")
    anchors = np.sort(np.array([b["anchor_cm1"] for b in bands], dtype=float))
    tags = [_band_tag(a) for a in anchors]
    clash = sorted({t for t in tags if tags.count(t) > 1})
    if clash:
        raise ToolError(
            f"model-spec {sid}: bands at {[float(a) for a in anchors if _band_tag(a) in clash]} cm-1 "
            f"share the name(s) {clash}. A band's parameters and table columns are named by its "
            "anchor to the nearest cm-1, so two bands within 1 cm-1 would overwrite each other's "
            "columns. Merge them or move one.")
    free = {f["name"]: f for f in spec.get("free_parameters", [])
            if f["name"].startswith(("mu_", "h_", "w_"))}
    expected = {f"{kind}_{t}" for t in tags for kind in ("mu", "h", "w")}
    missing, stray = sorted(expected - set(free)), sorted(set(free) - expected)
    if missing or stray:
        raise ToolError(
            f"model-spec {sid}: the band parameters do not name the bands. Bands {tags} need "
            "mu_<tag>, h_<tag> and w_<tag> each (tag = the anchor to the nearest cm-1)"
            + (f"; missing {missing}" if missing else "") + (f"; not a band of this spec {stray}" if stray else "")
            + ". Pairing is by name, never by position.")

    what = {"mu": "centre", "h": "height", "w": "width (FWHM)"}
    problems = []

    def box(name, optional=False):
        bounds = free[name].get("bounds")
        if bounds is None and optional:
            return None
        try:
            lo, hi = (float(b) for b in bounds)
        except (TypeError, ValueError):
            problems.append(f"`{name}`: bounds {bounds!r} are not a [lower, upper] pair of numbers")
            return None
        kind, band = name.split("_", 1)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            state = ("not finite" if not (math.isfinite(lo) and math.isfinite(hi))
                     else "empty" if lo == hi else "inverted")
            problems.append(f"`{name}` (the {what[kind]} of band {band}): bounds [{lo}, {hi}] are {state}")
            return None
        if kind == "h" and lo != 0.0:
            problems.append(f"`{name}` (the height of band {band}): lower bound {lo} is not 0. A positive "
                            "lower bound says the band is present in every frame; this fit does not "
                            "implement it. Give 0, or omit the height's bounds")
            return None
        return lo, hi

    centre = [box(f"mu_{t}") for t in tags]
    width = [box(f"w_{t}") for t in tags]
    height = [box(f"h_{t}", optional=True) for t in tags]
    if problems:
        raise ToolError(
            f"model-spec {sid}: {len(problems)} free parameter(s) have a box no fit can "
            "use (a bounded fit needs lower < upper):\n  " + "\n  ".join(problems)
            + f"\nThe specification's anchors are {[float(a) for a in anchors]} cm-1. Nothing was fitted. "
            "Give each band a centre box and a width box with room in them: by hand in the specification, "
            "or by re-running tcat-peaks-ir with a current build, which sizes a lone band's boxes from a "
            "declared spacing.")
    centre_bounds = np.array(centre, dtype=float)
    fwhm_bounds = np.array(width, dtype=float)
    height_cap = (None if all(h is None for h in height)
                  else np.array([np.inf if h is None else h[1] for h in height], dtype=float))
    eta = float((ext.get("lineshape") or {}).get("eta", 0.5))
    profile = (ext.get("lineshape") or {}).get("profile", "pseudo_voigt")
    spec_shape = {"pseudo_voigt": "pseudo-voigt", "pseudo-voigt": "pseudo-voigt", "free_eta": "free-eta",
                  "free-eta": "free-eta", "split": "split", "split_pseudo_voigt": "split"}.get(profile)
    if spec_shape is None:
        raise ToolError(f"model-spec {sid}: line shape {profile!r} is not implemented; known: pseudo_voigt, "
                        "free_eta, split")
    return anchors, tags, centre_bounds, fwhm_bounds, height_cap, eta, spec_shape


def _write_table(path: Path, columns: dict[str, np.ndarray]) -> None:
    names = list(columns)
    n = len(next(iter(columns.values())))
    with path.open("w", encoding="utf-8") as fh:
        fh.write(",".join(names) + "\n")
        for r in range(n):
            fh.write(",".join(_cell(columns[k][r]) for k in names) + "\n")


def _cell(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return repr(float(v))


def _band_areas(ctx: RunContext, routed) -> None:
    from tcat_spectra.baseline import bspline_basis, correct_frames, rubberband_support
    from tcat_spectra.bandfit import fit_frame_slsqp, fit_frames_trf, resolution_scores
    from tcat_spectra.container import find_spectra_file, read_spectra, write_arrays
    from tcat_spectra.lineshape import area_constant

    if routed["calibration"]:
        raise ToolError("ir-band-area takes the absorbance dataset and a band model-spec; a calibration here "
                        "would be the extinction coefficients of ir-coverage, which is not implemented")
    if len(routed["model-spec"]) != 1:
        raise ToolError(f"ir-band-area needs exactly one band model-spec, got {len(routed['model-spec'])}")
    idx, document = routed["dataset"][0]
    sidx, spec = routed["model-spec"][0]
    if CORRECTION_BANDS in _applied(document):
        raise ToolError("this dataset already records a band fit; fit the absorbance, not a fit")
    if CORRECTION_ABSORBANCE not in _applied(document):
        raise ToolError("the dataset does not record the absorbance conversion; run ir-absorbance first "
                        "(fitting bands to single-beam intensity fits the instrument, not the chemistry)")
    arrays = read_spectra(find_spectra_file(ctx.input_path(idx)))
    if arrays.quantity != "absorbance":
        raise ToolError(f"ir-band-area expects absorbance, the container holds {arrays.quantity!r}")

    P = ctx.parameters
    frames, wn_mask = _select(arrays, P)
    frames = frames[:: P["stride"]]
    wn = arrays.wavenumber[wn_mask]
    A = arrays.values[np.ix_(frames, np.flatnonzero(wn_mask))]
    anchors, tags, centre_bounds, fwhm_bounds, height_cap, eta, spec_shape = _spec_bands(spec)
    from tcat_spectra.lineshape import Shape
    shape = Shape(spec_shape if P["lineshape"] == "spec" else P["lineshape"])
    ne = shape.n_extra(len(anchors))
    gas = _spec_gas(spec)
    p = len(anchors)
    if anchors.min() < wn.min() or anchors.max() > wn.max():
        raise ToolError("an anchor lies outside the analysed wavenumber window")
    sigma = rho = None
    if P["weighting"] == "noise":
        if "noise_sigma" not in arrays.extra:
            raise ToolError("weighting=noise needs the absorbance container's noise_sigma array; re-run "
                            "ir-absorbance with the current tool, or pass weighting=none")
        sigma = np.asarray(arrays.extra["noise_sigma"])[wn_mask]
        L = float((arrays.attrs.get("noise") or {}).get("correlation_length_samples", 0.0))
        rho = float(np.exp(-1.0 / L)) if L > 0 else 0.0
    if gas is not None and P["solver"] == "slsqp-reference":
        raise ToolError("slsqp-reference is the walkthrough verbatim and knows no gas-phase templates; "
                        "use solver=trf-jax with this spec")
    if shape.kind != "pseudo-voigt" and P["solver"] == "slsqp-reference":
        raise ToolError("slsqp-reference is the walkthrough verbatim and fits one fixed eta; use solver=trf-jax "
                        f"for lineshape={shape.kind}")
    gas_temperature_report = None
    if gas is not None:
        # The run's temperature comes from EVERY frame of the container, not the analysed
        # window: a window before the dose holds no gas and would leave T unresolved.
        gas, gas_temperature_report = _gas_temperature(ctx, spec, gas, P["gas_temperature"], wn,
                                                       arrays.values[:, wn_mask], anchors, sigma, rho)

    # --- baseline (the assumption), then the fit -----------------------------
    hyper = {}
    if P["baseline"] == "asls":
        hyper = {"lam": P["baseline_lambda"], "p": P["baseline_p"], "n_iter": P["baseline_iterations"]}
    basis = None
    if P["baseline"] == "joint-spline":
        basis = bspline_basis(wn, n_bases=P["baseline_bases"])
    Y = correct_frames(A, P["baseline"], **hyper)
    ctx.log(f"{len(frames)} frames (stride {P['stride']}) x {len(wn)} wavenumbers; {p} bands"
            + (f" + {gas.n} gas species" if gas else "") + f"; baseline={P['baseline']} solver={P['solver']} "
            f"weighting={P['weighting']}" + (f" (rho {rho:.3f})" if sigma is not None else ""))
    if P["solver"] == "slsqp-reference":
        fits = [fit_frame_slsqp(wn, Y[i], anchors, eta=eta, centre_bounds=centre_bounds,
                                fwhm_bounds=fwhm_bounds, height_cap=height_cap) for i in range(len(frames))]
    else:
        fits = fit_frames_trf(wn, Y, anchors, eta=eta, centre_bounds=centre_bounds, fwhm_bounds=fwhm_bounds,
                              height_cap=height_cap,
                              basis=basis, gas=gas, sigma=sigma, rho=rho, warm_start=P["warm_start"], shape=shape)
    thetas = np.array([f.theta for f in fits])
    converged = np.array([f.converged for f in fits])
    ctx.log(f"converged {int(converged.sum())}/{len(fits)}; worst projected gradient "
            f"{max(f.grad_norm for f in fits):.2e}")
    coupling = None
    if P.get("smoothness"):
        from tcat_spectra.coupled import fit_frames_coupled

        cf = fit_frames_coupled(wn, Y, anchors, fits, smoothness=float(P["smoothness"]), eta=eta,
                                centre_bounds=centre_bounds, fwhm_bounds=fwhm_bounds, height_cap=height_cap,
                                basis=basis, gas=gas,
                                sigma=sigma, rho=rho, ftol=1e-6, xtol=1e-6, gtol=1e-6, shape=shape)
        fits = cf.fits
        thetas = np.array([f.theta for f in fits])
        coupling = {"smoothness": cf.smoothness, "chi2_data_per_frame_start": cf.chi2_data_start / len(fits),
                    "chi2_data_per_frame": cf.chi2_data / len(fits), "penalty": cf.penalty, "nfev": cf.nfev,
                    "converged": cf.converged,
                    "area_roughness_start": [float(x) for x in cf.roughness_start],
                    "area_roughness": [float(x) for x in cf.roughness],
                    "notes": "Second-difference penalty on every parameter trajectory in the fitter's scales; "
                             "area_sigma_* stay the UNCOUPLED conditional sigmas (conservative: coupling can only "
                             "shrink them, and its own covariance is not yet computed). Roughness = rms second "
                             "difference of the area trace."}
        ctx.log(f"coupled fit (smoothness {cf.smoothness:g}): chi2/frame {coupling['chi2_data_per_frame_start']:.1f} -> "
                f"{coupling['chi2_data_per_frame']:.1f}, nfev {cf.nfev}, converged {cf.converged}")
    resolution = np.array([resolution_scores(wn, f.theta, eta, shape=shape, extra=f.shape_params) for f in fits])

    # --- the table: one row per frame, one column per band per quantity ------
    cols: dict[str, np.ndarray] = {"frame": arrays.frame[frames]}
    channels: dict[str, dict] = {
        "frame": {"units": "1", "quantity": "frame_index",
                  "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
                  "notes": "Frame index of the input container (its time coordinate)."}}
    conditional = {"kind": "none", "noise_model": {"family": "unknown",
                   "notes": "Conditional on the baseline, the band list and the line shape; the report's "
                            "sensitivity block prices those assumptions, and no per-point sigma exists."}}
    for q, unit, qty, extract in (
            ("area", "cm-1", "band_area", lambda f, j: f.areas[j]),
            ("height", "1", "band_height", lambda f, j: f.theta[p + j]),
            ("fwhm", "cm-1", "band_fwhm", lambda f, j: f.theta[2 * p + j]),
            ("centre", "cm-1", "band_centre", lambda f, j: f.theta[j])):
        for j in range(p):
            key = f"{q}_{tags[j]}"
            cols[key] = np.array([extract(f, j) for f in fits])
            channels[key] = {"units": unit, "quantity": qty, "wavenumber_cm-1": float(anchors[j]),
                             "uncertainty": conditional,
                             "notes": {"area": "Integrated pseudo-Voigt area (absorbance x cm-1), from the closed form.",
                                       "height": "Fitted peak height (absorbance).",
                                       "fwhm": "Fitted full width at half maximum.",
                                       "centre": "Fitted centre; compare with the anchor to see drift against its box."}[q]}
    if ne:
        lab = shape.extra_label
        for j in range(p):
            key = f"{lab}_{tags[j]}"
            cols[key] = np.array([f.shape_params[j] for f in fits])
            channels[key] = {"units": "1", "quantity": {"eta": "band_eta", "asym": "band_asymmetry"}[lab],
                             "wavenumber_cm-1": float(anchors[j]), "uncertainty": conditional,
                             "notes": {"eta": "Fitted pseudo-Voigt mixing (1 = Gaussian, 0 = Lorentzian), per band.",
                                       "asym": "Fitted log width ratio: FWHM is w exp(-a) below the centre and w exp(+a) above; "
                                               "0 is symmetric."}[lab]}
    if sigma is not None:
        for j in range(p):
            key = f"area_sigma_{tags[j]}"
            cols[key] = np.array([f.area_sigma[j] for f in fits])
            channels[key] = {"units": "cm-1", "quantity": "band_area_sigma", "wavenumber_cm-1": float(anchors[j]),
                             "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
                             "notes": "Linearised CONDITIONAL standard error of the area from the whitened Jacobian "
                                      "(noise model of the absorbance, AR(1) along the axis); conditional on the "
                                      "baseline, band list and line shape."}
        cols["chi2_per_n"] = np.array([f.chi2 / len(wn) for f in fits])
        channels["chi2_per_n"] = {"units": "1", "quantity": "reduced_chi_square",
                                  "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
                                  "notes": "Whitened residual sum of squares over the number of wavenumbers; ~1 where "
                                           "the model explains the frame to the noise, larger where it does not."}
    if gas is not None:
        for gi, s in enumerate(gas.species):
            key = f"area_gas_{s}"
            cols[key] = np.array([f.gas_areas[gi] for f in fits])
            channels[key] = {"units": "cm-1", "quantity": "gas_area", "species": s.upper(), "uncertainty": conditional,
                             "notes": f"Gas-phase {s.upper()} fitted as one rovibrational envelope: amplitude x integral "
                                      "of the envelope at the run's temperature and line width."}
            if gas.n_W == gas.n:
                key = f"width_gas_{s}"
                cols[key] = np.array([gas.widths(f.gas)[gi] for f in fits])
                channels[key] = {"units": "cm-1", "quantity": "gas_line_width", "species": s.upper(), "uncertainty": conditional,
                                 "notes": f"Gaussian FWHM of the fitted {s.upper()} lines, per frame."}
        if gas.n_W == 1:
            cols["width_gas"] = np.array([f.gas[gas.n + gas.n_T] for f in fits])
            channels["width_gas"] = {"units": "cm-1", "quantity": "gas_line_width", "uncertainty": conditional,
                                     "notes": "One instrument line width shared by every gas envelope, fitted per frame."}
            if gas.n_T == gas.n:
                key = f"temperature_gas_{s}"
                cols[key] = np.array([gas.temperatures(f.gas)[gi] for f in fits])
                channels[key] = {"units": "K", "quantity": "gas_temperature", "species": s.upper(), "uncertainty": conditional,
                                 "notes": f"Rotational temperature of the fitted {s.upper()} envelope."}
        if gas.n_T == 1:                                   # fitted per frame, shared; a held T is in the report
            cols["temperature_gas"] = np.array([f.gas[gas.n] for f in fits])
            channels["temperature_gas"] = {"units": "K", "quantity": "gas_temperature", "uncertainty": conditional,
                                           "notes": "One rotational temperature shared by every gas-phase envelope "
                                                    "(the species share a cell). The best-resolved envelope sets it."}
    for j in range(p):
        key = f"resolution_{tags[j]}"
        cols[key] = resolution[:, j]
        channels[key] = {"units": "1", "quantity": "resolution_score", "wavenumber_cm-1": float(anchors[j]),
                         "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
                         "notes": "Geometric: the fraction of this band's area no neighbour can claim, in [0, 1]. "
                                  "Below ~0.2 the area should not be read quantitatively."}
    cols["rss"] = np.array([float((f.residual ** 2).sum()) for f in fits])
    cols["converged"] = converged
    cols["projected_gradient"] = np.array([f.grad_norm for f in fits])
    cols["n_at_bound"] = np.array([int(f.at_bound.sum()) for f in fits])
    cols["n_inert"] = np.array([int(f.inert_bands().sum()) for f in fits])
    for key, note in (("rss", "Residual sum of squares of the fitted frame."),
                      ("converged", "The solver's own success flag (1/0)."),
                      ("projected_gradient", "The KKT certificate: gradient on free coordinates, inward component on bounds."),
                      ("n_at_bound", "Parameters pinned to a box edge in this frame."),
                      ("n_inert", "Bands the fit switched off (height at zero) in this frame.")):
        channels[key] = {"units": "1", "quantity": key, "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
                         "notes": note}

    # --- the report --------------------------------------------------------
    report = {
        "sensor_model": "ir-band-area",
        "spec": {"artifact": ctx.inputs[sidx], "spec_id": spec.get("spec_id"), "n_bands": p,
                 "anchors_cm1": anchors.tolist(), "eta": eta},
        "frames": {"n_fitted": int(len(frames)), "first": int(frames[0]), "last": int(frames[-1]),
                   "stride": P["stride"]},
        "baseline": {"method": P["baseline"], **hyper, **({"n_bases": P["baseline_bases"]} if basis is not None else {})},
        "weighting": {"method": P["weighting"], **({
            "mean_sigma": float(np.mean(sigma)), "rho": rho,
            "median_chi2_per_n": float(np.median([f.chi2 for f in fits]) / len(wn)),
            # Birge ratio: sqrt(chi2 / dof). area_sigma is CONDITIONAL on the band model
            # being right; where the ratio exceeds 1 the residual carries model error the
            # noise model does not, and the conventional correction is to multiply every
            # sigma by it (Birge 1932). Reported, not applied, so the two are separable.
            "median_birge_ratio": float(np.median([np.sqrt(f.chi2 / max(len(wn) - len(f.u), 1)) for f in fits])),
            "notes": "area_sigma_* is conditional on the band model and the noise model; multiply by the "
                     "frame's sqrt(chi2_per_n) (Birge ratio) for a sigma that also carries the model misfit."}
            if sigma is not None else {})},
        "gas_species": (list(gas.species) if gas else []),
        "lineshape": {"family": shape.kind, "source": ("spec" if P["lineshape"] == "spec" else "parameter"),
                      "eta": (eta if shape.kind != "free-eta" else None),
                      "notes": {"pseudo-voigt": "one fixed eta for every band (the source walkthrough's model)",
                                "free-eta": "eta fitted per band; d(area)/d(eta) is then zero by construction and the "
                                            "mixing's uncertainty sits in the conditional covariance",
                                "split": "asymmetric: one log width ratio per band, eta fixed"}[shape.kind]},
        **({"gas_temperature": gas_temperature_report} if gas_temperature_report else {}),
        **({"coupling": coupling} if coupling else {}),
        "assignment": _assignment(cols, tags, anchors, gas, fits, sigma is not None),
        "solver": {"name": P["solver"], "warm_start": P["warm_start"], "converged": int(converged.sum()),
                   # Frames whose exact trust-region step failed its SVD and were re-solved
                   # with lsmr (tcat_spectra.bandfit.fit_frames_trf); their `converged` is
                   # the retry's own.
                   "frames_lsmr_after_svd_failure": int(sum(
                       getattr(f, "trust_region_solver", "exact") != "exact" for f in fits)),
                   "worst_projected_gradient": float(max(f.grad_norm for f in fits)),
                   "median_nfev": float(np.median([f.n_steps for f in fits]))},
        "per_band": [{"anchor_cm1": float(anchors[j]), "mean_area": float(cols[f"area_{tags[j]}"].mean()),
                      "mean_resolution": float(resolution[:, j].mean()),
                      "frames_inert": int(sum(f.inert_bands()[j] for f in fits)),
                      "frames_centre_at_bound": int(sum(f.at_bound[j] for f in fits)),
                      "frames_fwhm_at_bound": int(sum(f.at_bound[2 * p + j] for f in fits))}
                     for j in range(p)],
        "area_constant": float(area_constant(eta)),
    }
    if P["sensitivity"] == "ift" and coupling is not None:
        # The IFT differentiates a PER-FRAME optimum; a coupled optimum is stationary for
        # the penalised joint objective, not for any frame alone, so the per-frame tangents
        # are wrong there (measured: FD audit gaps orders of magnitude above the uncoupled ones). The
        # coupled system's own sensitivities are owed; until then say so rather than mint.
        report["sensitivity"] = {"method": "none", "jacobian_source": "none",
                                 "reason": "not computed for a coupled fit: the per-frame optimum the IFT "
                                           "linearises does not hold under a smoothness penalty; the coupled "
                                           "system's sensitivities are not implemented yet"}
    elif P["sensitivity"] == "ift":
        sigma_ref = np.asarray(arrays.extra["sigma_reference"])[wn_mask] if "sigma_reference" in arrays.extra else None
        report["sensitivity"], more = _sensitivity(ctx, wn, A, Y, fits, anchors, centre_bounds, fwhm_bounds, eta, P,
                                                   hyper, gas=gas, sigma=sigma, rho=rho, basis=basis,
                                                   sigma_reference=sigma_ref, shape=shape, height_cap=height_cap)
        for j in range(p):
            if f"area_sigma_marginal_{tags[j]}" in more:
                key = f"area_sigma_marginal_{tags[j]}"
                cols[key] = more[key]
                channels[key] = {"units": "cm-1", "quantity": "band_area_sigma_marginal", "wavenumber_cm-1": float(anchors[j]),
                                 "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
                                 "notes": "sqrt(area_sigma^2 + S Sigma_phi S^T): the conditional sigma widened by the IFT "
                                          "sensitivities to eta, the reference spectrum and the baseline hyperparameters "
                                          "under the report's marginal_priors. V_cond <= V_marg by construction."}
    (ctx.workdir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_table(ctx.workdir / "band_areas.csv", cols)

    # --- the dataset document ------------------------------------------------
    derived = _inherit(document)
    derived["layer"] = "derived"
    derived["dataset_id"] = f"{document['dataset_id']}-bands"
    derived["channels"] = channels
    derived["files"] = _entries(ctx.workdir, ["band_areas.csv"],
                                band_areas_csv={"format": "csv", "rows": int(len(frames))})
    tb = dict(document.get("time_base") or {})
    if tb:
        tb["n_samples"] = int(len(frames))
        if P["stride"] > 1 and "dt_s" in tb:
            tb["dt_s"] = float(tb["dt_s"]) * P["stride"]
        derived["time_base"] = tb
    derived["corrections_applied"] = list(document.get("corrections_applied") or []) + [{
        "name": "baseline_" + P["baseline"].replace("-", "_"),
        "description": f"Per-frame baseline {P['baseline']}" + (f" {hyper}" if hyper else "") + " -- an assumption, hashed.",
        "artifact_ref": f"art://{ctx.inputs[sidx]}",
    }, {
        "name": CORRECTION_BANDS,
        "description": (f"Sum of {p} pseudo-Voigt bands (eta={eta}) at the model-spec's anchors fitted to each frame "
                        f"within its boxes by {P['solver']}; areas from the closed form {float(area_constant(eta)):.4f} h w."),
        "artifact_ref": f"art://{ctx.inputs[sidx]}",
    }]
    derived["notes"] = ("DERIVED by tcat-calibrate-ir (ir-band-area): per-band integrated areas, heights, widths, "
                        "centres and resolution scores versus frame, one row per fitted frame. Areas are proportional "
                        "to the amount of the absorbing species only up to unknown extinction coefficients (ir-coverage). "
                        "report.json carries the convergence certificates and, under sensitivity=ift, d(area)/d(assumption). "
                        + _source_sentence(document, ctx.inputs[idx]))
    _commit_dataset(ctx, derived)
    ctx.log(f"wrote band_areas.csv ({len(frames)} rows, {len(cols)} columns) and report.json")


def _sensitivity(ctx, wn, A, Y, fits, anchors, centre_bounds, fwhm_bounds, eta, P, hyper, *, gas=None,
                 sigma=None, rho=0.0, basis=None, sigma_reference=None, shape=None,
                 height_cap=None) -> tuple[dict, dict]:
    """d(area)/d(assumption) per frame and band, by the IFT, FD-audited on a few frames;
    the marginal area sigma from those sensitivities under MARGINAL_PRIORS; and a
    profile-likelihood audit of the linearised interval on the audit frames.
    Returns (report block, extra table columns)."""
    from tcat_spectra.baseline import rubberband_support
    from tcat_spectra.bandfit import fit_frames_trf
    from tcat_spectra.container import write_arrays
    from tcat_spectra.profile import profile_area
    from tcat_spectra.sensitivity import (batched_area_sensitivities, batched_asls_chain, fd_refit_check,
                                          verdict)

    thetas = np.array([f.u for f in fits])
    free = np.array([~f.refused_columns_full() for f in fits])
    F, n = Y.shape
    p = len(anchors)
    from tcat_spectra.lineshape import DEFAULT_SHAPE
    shape = shape or DEFAULT_SHAPE
    d_eta, d_y, cond = batched_area_sensitivities(wn, Y, thetas, free, eta=eta, gas=gas, sigma=sigma, rho=rho,
                                                  basis=basis, shape=shape)
    ctx.log(f"IFT tangents for {F} frames; masked-Hessian condition max {cond.max():.1e}")

    # Chain rule through the baseline: y = A - b(A).  d area / d A = d_y @ (I - db/dA).
    d_A = np.empty_like(d_y)
    extra: dict[str, np.ndarray] = {}
    if P["baseline"] == "rubberband":
        eye = np.eye(n)
        for i in range(F):
            s = rubberband_support(A[i])
            B = np.zeros((n, n))
            xi = np.arange(n)
            # linear interpolation weights onto the support, as np.interp applies them
            k = np.searchsorted(s, xi, side="right") - 1
            k = np.clip(k, 0, len(s) - 2)
            t = (xi - s[k]) / (s[k + 1] - s[k])
            B[xi, s[k]] += 1.0 - t
            B[xi, s[k + 1]] += t
            d_A[i] = d_y[i] @ (eye - B)
    elif P["baseline"] == "asls":
        # One jit+vmap over frames, chunked; was a Python loop that took most of
        # a notebook's run time. Same numbers to 1e-10.
        d_A, d_lam, d_p = batched_asls_chain(A, d_y, lam=hyper["lam"], p=hyper["p"], n_iter=hyper["n_iter"])
        extra = {"d_area_d_baseline_lambda": d_lam, "d_area_d_baseline_p": d_p}
    else:
        d_A[:] = d_y

    # Bin the reference-spectrum sensitivity to 25 cm-1 for the JSON summary; the
    # full-resolution per-frame Jacobian goes to the Zarr beside it.
    edges = np.arange(math.floor(wn.min() / 25) * 25, math.ceil(wn.max() / 25) * 25 + 25, 25.0)
    bins = np.clip(np.digitize(wn, edges) - 1, 0, len(edges) - 2)
    binned = np.zeros((F, p, len(edges) - 1))
    for b in range(len(edges) - 1):
        binned[:, :, b] = d_A[:, :, bins == b].sum(axis=2)
    ln10 = math.log(10.0)

    # FD audit on a few frames: refit at eta +/- h and compare with the IFT column.
    # Audit where there is something to audit: the frames at the 15th, 50th and 85th
    # percentiles of total fitted signal. The first/middle/last choice put an empty
    # pre-dose frame in the audit, where every band sits on its zero bound and a
    # relative gap between two near-zero tangents read 0.94 -- a statement about
    # nothing. An empty frame is still checked, by the interval audit's at_bound states.
    signal = np.array([float(np.sum(f.areas)) for f in fits])
    order = np.argsort(signal)
    audit_frames = sorted({int(order[int(q * (F - 1))]) for q in (0.15, 0.5, 0.85)})[:N_AUDIT]
    fd = {}
    # What is audited depends on what is an assumption. With eta fixed, the eta
    # tangent is the natural check. With eta fitted that tangent is zero by
    # construction, so the audit turns to the data-side block instead: scale the
    # frame by (1 + h) and compare the refit with d_y . y, the same tangent that
    # feeds the reference-spectrum term of the marginal sigma.
    audit_what = "eta" if shape.kind != "free-eta" else "reference_scale"
    predicted = {}
    # The refit STARTS FROM THE AUDITED OPTIMUM. A finite difference is a local
    # statement; a refit from the cold start can land in another basin on one side of
    # the perturbation and not the other, and the "derivative" across two basins is a
    # discontinuity (measured on a split fit: every band's gap of order one on one frame,
    # from the cold start alone). Restarting at the optimum is also what makes the
    # audit test the tangent rather than the optimiser's path.
    for i in audit_frames:
        if audit_what == "eta":
            def refit(ph, i=i):
                return fit_frames_trf(wn, Y[i][None], anchors, eta=float(ph["eta"]), centre_bounds=centre_bounds,
                                      fwhm_bounds=fwhm_bounds, gas=gas, sigma=sigma, rho=rho, basis=basis, shape=shape,
                                      height_cap=height_cap, start=fits[i].u, workers=0)[0].areas
            fd[f"frame_{int(i)}"] = fd_refit_check(refit, None, {"eta": np.asarray(eta)}, ["eta"], rel_step=2e-3)["eta"]
            predicted[f"frame_{int(i)}"] = d_eta[i]
        else:
            def refit(ph, i=i):
                return fit_frames_trf(wn, (Y[i] * float(ph["scale"]))[None], anchors, eta=eta, centre_bounds=centre_bounds,
                                      fwhm_bounds=fwhm_bounds, gas=gas, sigma=sigma, rho=rho, basis=basis, shape=shape,
                                      height_cap=height_cap, start=fits[i].u, workers=0)[0].areas
            fd[f"frame_{int(i)}"] = fd_refit_check(refit, None, {"scale": np.asarray(1.0)}, ["scale"], rel_step=2e-3)["scale"]
            predicted[f"frame_{int(i)}"] = d_y[i] @ Y[i]
    source, audit = verdict(predicted, fd, tol=0.05, inert={f"frame_{int(i)}": fits[i].inert_bands() for i in audit_frames})
    ctx.log(f"FD audit on frames {audit_frames}: {source} "
            f"(worst relative gap {max(a['rel_gap'] for a in audit.values()):.2e})")

    # --- the marginal sigma: V_marg = V_cond + S Sigma_phi S^T over the fixed assumptions
    more: dict[str, np.ndarray] = {}
    marginal = None
    if sigma is not None:
        var_cond = np.array([f.area_sigma ** 2 for f in fits])                       # (F, p)
        var_eta = (d_eta * MARGINAL_PRIORS["eta_sigma"]) ** 2
        var_ref = np.zeros_like(var_cond)
        if sigma_reference is not None:
            # Sigma_ref = D R D with R the AR(1) correlation of the noise model: the
            # reference spectrum was recorded on the same instrument.
            idx = np.arange(n)
            R = rho ** np.abs(idx[:, None] - idx[None, :]) if rho > 0 else np.eye(n)
            SD = d_A * np.asarray(sigma_reference)[None, None, :]                    # (F, p, n)
            var_ref = np.einsum("fpi,ij,fpj->fp", SD, R, SD)
        var_base = np.zeros_like(var_cond)
        if extra:
            var_base = ((extra["d_area_d_baseline_lambda"] * hyper["lam"] * ln10 * MARGINAL_PRIORS["log10_baseline_lambda_sigma"]) ** 2
                        + (extra["d_area_d_baseline_p"] * hyper["p"] * ln10 * MARGINAL_PRIORS["log10_baseline_p_sigma"]) ** 2)
        var_marg = var_cond + var_eta + var_ref + var_base
        for j in range(p):
            more[f"area_sigma_marginal_{anchors[j]:.0f}"] = np.sqrt(var_marg[:, j])
        share = lambda v: [float(x) for x in np.nan_to_num(v.sum(axis=0) / np.maximum(var_marg.sum(axis=0), 1e-300))]
        marginal = {"priors": dict(MARGINAL_PRIORS, reference="sigma_reference per wavenumber, AR(1) rho of the noise model"),
                    "median_inflation": [float(x) for x in np.nanmedian(np.sqrt(var_marg / np.maximum(var_cond, 1e-300)), axis=0)],
                    "variance_share": {"conditional": share(var_cond), "eta": share(var_eta),
                                       "reference": share(var_ref), "baseline": share(var_base)},
                    "notes": "Propagation form: none of these assumptions is estimated from the frame, so the marginal "
                             "variance is the conditional one plus S Sigma_phi S^T; a prior-free envelope does not exist "
                             "for a fixed input. Inflation is the median over frames of sigma_marg / sigma_cond per band."}
        ctx.log("marginal sigma: median inflation per band " + ", ".join(f"{x:.2f}" for x in marginal["median_inflation"]))

    # --- profile audit: walk each band's area on the audit frames and compare with 1.96 sigma
    profiles = {}
    if sigma is not None:
        for i in audit_frames:
            f = fits[i]
            row = {}
            for j in range(p):
                pr = profile_area(wn, Y[i], anchors, j, f, eta=eta, centre_bounds=centre_bounds, fwhm_bounds=fwhm_bounds,
                                  gas=gas, sigma=sigma, rho=rho, basis=basis, shape=shape, height_cap=height_cap)
                lin = 1.96 * float(f.area_sigma[j])
                row[f"{anchors[j]:.0f}"] = {
                    "area": float(f.areas[j]), "linear_half_width": lin,
                    # A symmetric interval that reaches below zero is not an interval on an
                    # area; the profile stops at the bound and the two are not comparable.
                    "linear_crosses_zero": bool(float(f.areas[j]) - lin < 0.0),
                    "profile_lo": pr["area_lo"], "profile_hi": pr["area_hi"],
                    "state": f"{pr['state_lo']}/{pr['state_hi']}",
                    "profile_over_linear": (float((pr["area_hi"] - pr["area_lo"]) / (2 * lin))
                                            if lin > 0 and np.isfinite(pr["area_lo"]) and np.isfinite(pr["area_hi"]) else None),
                    "reference_moved": pr["reference_moved"], "n_refits": pr["n_refits"]}
            profiles[f"frame_{int(i)}"] = row
        ratios = [b["profile_over_linear"] for r in profiles.values() for b in r.values() if b["profile_over_linear"]]
        ctx.log(f"profile audit on frames {audit_frames}: {len(ratios)} two-sided bands, profile/linear width "
                + (f"median {np.median(ratios):.2f}, range {min(ratios):.2f}-{max(ratios):.2f}" if ratios else "n/a")
                + ("; REFERENCE MOVED" if any(b["reference_moved"] for r in profiles.values() for b in r.values()) else ""))

    # Full resolution for every frame is frames x bands x wavenumbers doubles (tens
    # of MB on a typical run) and does not compress: keep it for every 20th frame, keep the frame
    # mean at full resolution, and keep the 25 cm-1 bins for every frame.
    keep = np.arange(0, F, 20)
    write_arrays(ctx.workdir / "sensitivity.zarr.zip", {
        "d_area_d_eta": d_eta,
        "d_area_d_absorbance_sampled": d_A[keep].astype(np.float32),
        "sampled_frames": keep,
        "d_area_d_absorbance_mean": d_A.mean(axis=0),
        "d_area_d_absorbance_binned": binned.astype(np.float32),
        "bin_edges_cm1": edges,
        "wavenumber_cm-1": wn,
        "masked_hessian_condition": cond,
        "free_columns": free.astype(np.int8),
        **extra,
    }, {"what": "Implicit-function sensitivities of every band area in every fitted frame. "
                "d_area_d_absorbance_*[.., j, nu] is d(area_j)/d(A(nu)): binned to 25 cm-1 for every frame, "
                "at full resolution for the frame mean and for every 20th frame (sampled_frames). A reference-"
                "spectrum error dlog10(I0(nu)) enters as +dA(nu), so it is also d(area)/d(log10 I0). "
                f"jacobian_source: {source}."})
    return {
        "method": "ift",
        "jacobian_source": source,
        "audit": {k: {"frame": int(k.split("_")[1]), "rel_gap": v["rel_gap"], "per_band_gap": v.get("per_band_gap"),
                      "inert_excluded": v.get("inert_excluded", [])} for k, v in audit.items()},
        "audited_tangent": audit_what,
        **({"marginal": marginal} if marginal else {}),
        **({"interval_audit": {"frames": profiles, "threshold": "whitened chi2 + 3.84 (95 %), band height held, "
                               "everything else refit", "notes": "A profile has three states per side: crossed, "
                               "at_bound (the height reached 0 or the frame maximum), not_crossed. profile_over_linear "
                               "near 1 says the quadratic approximation holds for that band on that frame; a state "
                               "other than crossed/crossed says the linearised half-width is not an interval."}}
           if profiles else {}),
        "arrays": "sensitivity.zarr.zip",
        "masked_hessian_condition_max": float(cond.max()),
        "per_band": [{
            "anchor_cm1": float(anchors[j]),
            "d_area_d_eta_mean": float(d_eta[:, j].mean()),
            "d_area_d_eta_absmax": float(np.abs(d_eta[:, j]).max()),
            "area_change_for_1pct_uniform_reference_error_mean": float((d_A[:, j, :].sum(axis=1) * 0.01 / ln10).mean()),
            "most_sensitive_reference_bin_cm1": [float(edges[b]), float(edges[b + 1])]
            if (b := int(np.argmax(np.abs(binned[:, j, :]).mean(axis=0)))) is not None else None,
            **({"d_area_d_baseline_lambda_mean": float(extra["d_area_d_baseline_lambda"][:, j].mean()),
                "d_area_d_baseline_p_mean": float(extra["d_area_d_baseline_p"][:, j].mean())} if extra else {}),
        } for j in range(p)],
        "notes": ("Each number is d(area)/d(assumption) at the fitted optimum, holding the other assumptions fixed. "
                  "The uniform-reference figure is the area change for a 1 % multiplicative error in I0 at every "
                  "wavenumber; under a rubberband or asls baseline it is near zero because a uniform shift is "
                  "baseline. Refused columns (bounds, inert bands) contribute zero motion, which is wrong where the "
                  "bound itself depends on the data -- the FD audit is what would catch it, and jacobian_source says "
                  "whether it did."),
    }, more


# ------------------------------------------------------------------- tool

def _calibrate(ctx: RunContext) -> None:
    """The tool body. A library failure -- the spectra library raises ValueError
    (including its BoxError) and KeyError for an input it cannot use -- leaves as a
    ToolError naming the cause (exit 2, no traceback, nothing committed): it is a
    statement about an input, not a crash in this tool."""
    try:
        _calibrate_body(ctx)
    except ToolError:
        raise
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise ToolError(f"cannot calibrate {ctx.inputs[0]}: {type(exc).__name__}: {exc}") from exc


def _calibrate_body(ctx: RunContext) -> None:
    _validate(ctx.parameters)
    routed = _route(ctx)
    if ctx.parameters["sensor_model"] == "ir-absorbance":
        _absorbance(ctx, routed)
    else:
        _band_areas(ctx, routed)


def _name(args, inputs) -> str:
    sm = (dict(args.params).get("sensor_model") or args.sensor_model or "ir")
    return "abs" if sm == "ir-absorbance" else "bands"


CALIBRATE = Tool(
    spoke=SPOKE,
    version=__version__,
    libraries=("tcat_spectra",),
    name=DECLARED,
    prefix="conc",
    help="Transient IR: single-beam + reference -> absorbance (ir-absorbance); absorbance + band model-spec -> "
         "per-band areas vs frame with sensitivities (ir-band-area).",
    run=_calibrate,
    min_inputs=2,
    max_inputs=5,
    add_arguments=_arguments,
    hashed_parameters=_hashed,
    # Every --param key this implementation reads; any other is refused by name
    # before an id is computed, rather than hashed and ignored.
    known_parameters=KNOWN_PARAMETERS,
    artifact_name=_name,
    default_durability="durable",
    notes="tcat-calibrate-ir. Inputs routed by document kind: one dataset, plus an ir_reference calibration "
          "(ir-absorbance) or a band model-spec (ir-band-area).",
)

calibrate_main = entry_point(CALIBRATE)
