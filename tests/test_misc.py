from __future__ import annotations

import numpy as np
import pytest

from conftest import REPO
from filmsim import spectral
from filmsim.cli import main
from filmsim.presets.migrate import MigrationError, migrate
from filmsim.schema.export import stale


def test_schemas_up_to_date():
    bad = stale(REPO / "schemas")
    assert not bad, f"schemas/ is stale ({bad}); run `filmsim schema export`"


def test_migration_v1_noop():
    data = {"schema_version": 1, "type": "development", "id": "x", "time_scale": 2}
    out, changed = migrate(dict(data))
    assert out == data and not changed


def test_migration_rejects_newer_and_unknown():
    with pytest.raises(MigrationError):
        migrate({"schema_version": 99})
    with pytest.raises(MigrationError):
        migrate({"schema_version": 0})
    with pytest.raises(MigrationError):
        migrate({"schema_version": "1"})


def test_effective_sensitivity_uses_filters_above():
    layers = [
        {"id": "f", "role": "filter", "transmittance": {"model": "edge", "cut_nm": 505, "slope_nm": 12, "pass": "above"}},
        {"id": "g", "role": "emulsion", "sensitivity": {"native_blue": 1.0, "sensitised": {"model": "bands", "bands": []}}},
    ]
    eff = spectral.effective_sensitivities(layers)
    wl = spectral.spectral_grid().wavelengths
    i450 = int(np.argmin(abs(wl - 450)))
    assert eff["g"]["own"][i450] > 0.9 and eff["g"]["effective"][i450] < 0.01
    eff2 = spectral.effective_sensitivities(list(reversed(layers)))
    assert eff2["g"]["effective"][i450] > 0.9


def test_embed_file_curve():
    c = spectral.embed_curve({"model": "file", "path": "curves/generic-cyan-dye.csv", "column": "density"},
                             [REPO / "presets"])
    assert c["model"] == "sampled" and len(c["values"]) == 81 and max(c["values"]) == pytest.approx(1.0, abs=0.01)


def test_cli_validate_and_resolve(capsys):
    ok = str(REPO / "presets/stocks/impossible-no-yellow-filter.json")
    assert main(["validate", ok]) == 0
    out = capsys.readouterr().out
    assert "WARNING" in out and "blue light" in out
    assert main(["resolve", ok, "--provenance"]) == 0
    out = capsys.readouterr().out
    assert '"$.layers[0].id"' in out and "generic-colour-neg-400" in out


def test_cli_validate_fails_on_error(tmp_path, capsys):
    p = tmp_path / "stocks" / "bad.json"
    p.parent.mkdir()
    p.write_text('{"schema_version": 1, "type": "stock", "id": "bad", "box_iso": -1}', encoding="utf-8")
    assert main(["validate", str(p)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_cli_schema_export(tmp_path):
    assert main(["schema", "export", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "stock.schema.json").exists() and (tmp_path / "resolved" / "session.schema.json").exists()
