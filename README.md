# tcat-calibrate-ir

A **tool spoke**: one CLI, `tcat-calibrate-ir`, implementing the declared tool
`tcat-calibrate` for transient infrared spectroscopy. Its identity is
`tcat-calibrate@<version>+<digest8>`, where the digest covers this package's
source and the library it declares, `tcat-spectra`.

Two sensor models on one command, because the chain is not commutative and
both change the QUANTITY:

```
tcat-calibrate-ir --in <canonical single-beam> --in <ir_reference calibration> \
    --param sensor_model=ir-absorbance
        -> a derived 2-D dataset (frames x wavenumber) of decadic absorbance, -log10(I/I0),
           with NO baseline; the reference spectrum is a cited, swappable artifact

tcat-calibrate-ir --in <absorbance> --in <band model-spec> --param sensor_model=ir-band-area \
    [--param baseline=rubberband|asls|joint-spline|none] [--param solver=trf-jax|slsqp-reference] \
    [--param stride=1] [--param frames=a:b] [--param window_cm1=lo:hi] [--param sensitivity=ift|none]
        -> a derived tidy CSV: per band, integrated area, height, FWHM, centre and a geometric
           resolution score, one row per frame, plus a convergence certificate per frame; and a
           report.json carrying d(area)/d(assumption)
```

The band list comes in as a `model-spec` artifact (`tcat-peaks-ir` mints one from the
data; `tcat-spec` registers a literature list by hand) because it is a hypothesis
about the sample, and hypotheses are artifacts, never parameters.

## What it refuses, and what the records say

A band specification whose boxes have no room -- an empty centre box `[c, c]`, an inverted
width box `[1.0, 0.0]` -- is refused before any frame is fitted, naming the specification,
the parameter, the band and the bounds.

Each stage's `dataset.json` validates against the data standard (a record that would not
is refused and nothing is committed). Its `provenance` is the artifact's own id: the record
the SDK commits beside the document is the provenance, stamped from the code that ran, so
the document repeats neither a tool version nor a timestamp and two runs of one computation
write the same bytes. It inherits from its input what is true of the output and not the
input record's `maturity`, `stewards` or free-text `notes`. The input's own `provenance` may
be an inline record or the bare artifact id the standard allows; the tool does not read it.

## What the sensitivity block is

`sensitivity=ift` (the default) differentiates every fitted optimum with respect to
the assumptions held fixed while fitting, by the implicit function theorem: the
line-shape mixing `eta`, the absorbance at every wavenumber (hence the reference
spectrum: a reference error `dlog10 I0(nu)` enters as `+dA(nu)`), and the baseline's
hyperparameters under `asls`. One batched Hessian solve per run rather than
thousands of refits; the columns of parameters pinned to a bound or belonging to a
switched-off band are refused, not pseudo-inverted; and the tangents are audited
against a finite-difference refit on three frames, with `jacobian_source` recording
the verdict. Full-resolution arrays land in `sensitivity.zarr.zip` beside the
artifact; `report.json` summarises per band. This is the analytic form of the
data-side nuisance column the kinetics stack obtains by finite differences through
the MS chain, so the IR chain plugs into the same
V_cond <= V_marg <= V_env bracket.

## Install and check

```bash
pip install -e ".[fit,dev]"        # needs tcat-tool-standard, tcat-data-standard, tcat-spectra
tcat-conform tcat-calibrate-ir --as tcat-calibrate
pytest -q
```

## Provenance of the method

Gunnar L. Sly's (Penn State) *Fitting Transient IR Spectra Without Assuming the Chemistry*
walkthrough, 2026. `solver=slsqp-reference` is his algorithm verbatim and reproduces
his frozen outputs to the solver's own tolerance; `trf-jax` reaches a lower residual
on nearly every frame of the same measured run. The
bounds his notebook imposes make its ordering constraints redundant, which is why
this tool can use a plain box-constrained least squares.

## Contract

`__version__` is the contract version of this spoke's invocable surface; it moves
when a hashed parameter is added or an accepted value changes, never for a bug fix.
Re-run `tcat-spoke fingerprint` in any commit touching `src/`.
