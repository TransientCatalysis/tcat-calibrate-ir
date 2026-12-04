"""The test that matters: does the installed command obey the contract?

Everything else in a spoke's suite tests the science. This tests the interface,
and it is the one a reviewer should look at first -- because a tool that gets the
science right and the contract wrong will corrupt a shared cache, and that failure
is silent.

Run it in CI as a required check, or "conforms" is a claim rather than a fact.
"""

from __future__ import annotations

import shutil

import pytest

pytestmark = pytest.mark.conformance

COMMAND = "tcat-calibrate-ir"
DECLARED_AS = "tcat-calibrate"


@pytest.fixture(scope="module")
def report():
    if shutil.which(COMMAND) is None:
        pytest.skip(f"{COMMAND} is not installed; run `pip install -e .` first")
    from tcat_tool.conform import conform

    return conform(COMMAND, declared_as=DECLARED_AS)


def test_the_tool_conforms(report):
    assert report.ok, "\n" + report.render()


def test_stdout_carries_exactly_one_artifact_id(report):
    """The property every pipeline depends on. One stray print breaks every
    caller that captures the id with $(...)."""
    check = next(c for c in report.checks if "exactly one line" in c.rule)
    assert check.passed, check.detail


def test_ids_are_deterministic(report):
    """Without this, content addressing does not hold: the same computation yields
    two ids, the cross-site cache never hits, and nothing reports a problem."""
    check = next(c for c in report.checks if "deterministic" in c.rule)
    assert check.passed, check.detail


def test_a_changed_hashed_parameter_changes_the_id(report):
    """The worst failure available: a parameter that affects the output without
    entering the id makes the cache serve a stale artifact under an id that looks
    correct, silently, at every institution."""
    check = next(c for c in report.checks if "changed hashed parameter" in c.rule)
    assert check.passed, check.detail


def test_dry_run_does_no_work(report):
    """--dry-run must compute an id and exit, so a pipeline can be planned and
    staged before anything expensive is scheduled."""
    check = next(c for c in report.checks if "commits no artifact" in c.rule)
    assert check.passed, check.detail


def test_the_declaration_we_implement_exists():
    """A spoke building against a declaration that does not exist is building
    against nothing."""
    from tcat_tool.declare import tool

    assert tool(DECLARED_AS)["name"] == DECLARED_AS


def test_our_hashed_parameters_match_the_declaration():
    """If the hub says a parameter is hashed and this tool does not hash it, the
    two have drifted -- and the drift is invisible until a cache returns something
    stale. Checked under BOTH sensor models: the band stage must hash every band
    parameter the declaration lists, and the absorbance stage must hash NONE of
    them, because an inert value that entered the hash would fork an id for an
    identical computation."""
    from tcat_tool.declare import hashed_parameters

    from tcat_calibrate_ir.cli import (ASLS_DEFAULTS, BAND_DEFAULTS, CALIBRATE as TOOL, CANONICALISED_AWAY_AT,
                                       SPLINE_DEFAULTS)

    declared = set(hashed_parameters(DECLARED_AS))
    parser = TOOL.build_parser()
    band_args = parser.parse_args(["--in", "conc-x-2026-01-01-abcdef", "--in", "band-x-2026-01-01-abcdef",
                                   "--param", "sensor_model=ir-band-area", "--dry-run"])
    band = set(TOOL.hashed_parameters(band_args, {"sensor_model": "ir-band-area"}))
    always = {"sensor_model", "interpolation", "floor_policy"}
    assert always <= band
    # A parameter whose default is its inert value (smoothness 0) is canonicalised away
    # at the default, so ids minted before it existed keep their meaning.
    assert set(BAND_DEFAULTS) - set(CANONICALISED_AWAY_AT) <= band
    assert not set(CANONICALISED_AWAY_AT) & band
    assert set(BAND_DEFAULTS) <= declared
    coupled = set(TOOL.hashed_parameters(band_args, {"sensor_model": "ir-band-area", "smoothness": "1000"}))
    assert "smoothness" in coupled
    assert set(ASLS_DEFAULTS) | set(SPLINE_DEFAULTS) <= declared
    # Under the default baseline (joint-spline, since 2026-11-11) the spline's basis
    # count is hashed and the AsLS hyperparameters are canonicalised away.
    assert BAND_DEFAULTS["baseline"] == "joint-spline"
    assert set(SPLINE_DEFAULTS) <= band
    assert not set(ASLS_DEFAULTS) & band
    rubber = set(TOOL.hashed_parameters(band_args, {"sensor_model": "ir-band-area", "baseline": "rubberband"}))
    assert not (set(ASLS_DEFAULTS) | set(SPLINE_DEFAULTS)) & rubber

    abs_args = parser.parse_args(["--in", "canon-x-2026-01-01-abcdef", "--in", "cal-x-2026-01-01-abcdef", "--dry-run"])
    absorbance = set(TOOL.hashed_parameters(abs_args, {}))
    assert absorbance == always
    assert absorbance <= declared


def test_the_sandbox_is_not_importable_from_the_installed_environment(tmp_path):
    """`sandbox/` must never become an installed dependency of something that ships.

    Run in a SUBPROCESS from outside the repository, which is what CI does and
    what makes the question well posed. From the repo root the directory is found
    as an implicit namespace package via the current working directory, whether
    or not it is installed -- so a check run there answers a different question
    than it asks. The CI step had exactly that bug and could never have passed;
    nobody noticed because the job died at the install step before reaching it.
    """
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c",
         "import importlib.util; print(importlib.util.find_spec('sandbox'))"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "None", (
        f"sandbox is importable from the installed environment: {result.stdout.strip()}"
    )
