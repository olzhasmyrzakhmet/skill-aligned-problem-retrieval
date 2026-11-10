import json

import pytest

from pilot import kjob


def test_ingest_p6_refuses_non_ok_status(tmp_path):
    (tmp_path / "train_full.json").write_text(json.dumps({"status": "oom", "attempts": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not 'ok'"):
        kjob.ingest_p6(tmp_path)
