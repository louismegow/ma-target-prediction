"""Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author."""
import json

from matk import config, utils


def test_root():
    assert (config.ROOT / "code" / "matk" / "config.py").exists()


def test_run_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUN_META", tmp_path)
    utils.write_run_meta("00_test", rows={"x": 3}, seconds=1.234, snapshot_date="2026-12-03")
    meta = json.loads((tmp_path / "00_test.json").read_text())
    assert meta["rows"] == {"x": 3}
    assert meta["seconds"] == 1.2
    assert meta["snapshot_date"] == "2026-12-03"
