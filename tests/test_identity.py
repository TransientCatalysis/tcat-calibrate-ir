"""The declared libraries cover the measured import closure, and nothing more.

An undeclared library is a behaviour change that never reaches the id; a
spurious one re-hashes this tool for changes that cannot affect it.
"""

from tcat_tool.sdk.identity import import_closure

from tcat_calibrate_ir.cli import CALIBRATE


def test_declared_libraries_cover_the_measured_import_closure():
    measured = import_closure("tcat_calibrate_ir") - {"tcat_calibrate_ir"}
    assert measured <= set(CALIBRATE.libraries), measured - set(CALIBRATE.libraries)


def test_no_declared_library_is_spurious():
    measured = import_closure("tcat_calibrate_ir") - {"tcat_calibrate_ir"}
    assert set(CALIBRATE.libraries) <= measured, set(CALIBRATE.libraries) - measured


def test_the_tool_names_this_spoke_and_the_declared_tool():
    assert CALIBRATE.spoke == "tcat-calibrate-ir"
    assert CALIBRATE.name == "tcat-calibrate"
