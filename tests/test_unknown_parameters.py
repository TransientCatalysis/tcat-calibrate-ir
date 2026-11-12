"""An unknown --param key is refused by name, before an id is computed.

Accepted silently, a mistyped key (`--param solvr=x`) entered the hash, minted a
new id for an unchanged computation, and ran the default it meant to change
(contract 0.10.0: `Tool(known_parameters=...)`)."""

from __future__ import annotations

from tcat_calibrate_ir.cli import CALIBRATE

I = "conc-example-2026-01-01-aaaaaa"


def test_an_unknown_param_key_is_refused_by_name_and_nothing_is_printed(tmp_path, capsys):
    argv = [a.format(I=I) for a in ['--in', '{I}', '--in', '{I}']]
    rc = CALIBRATE.main([*argv, "--param", "bogus_key=1", "--dry-run",
                     "--store", str(tmp_path / "store")])
    captured = capsys.readouterr()
    assert rc == 2 and captured.out == ""
    assert "bogus_key" in captured.err
