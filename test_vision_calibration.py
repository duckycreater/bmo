import json
import tempfile
from pathlib import Path

from vision_calibration import generate_flux_calibration, load_calibration


def labelled_rows():
    rows = []
    for index in range(12):
        rows.append({
            "label": "positive", "peak_inflow": .5 + index * .002,
            "net_flux": .32 + index * .002, "downstream": .08,
            "camera_quality": .85,
        })
        rows.append({
            "label": "negative", "peak_inflow": .08 + index * .001,
            "net_flux": .03 + index * .001, "downstream": .01,
            "camera_quality": .82,
        })
    return rows


def test_generated_calibration_is_checksummed_and_enforce_ready():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "calibration.json"
        generate_flux_calibration(labelled_rows(), path)
        loaded = load_calibration(path)
        assert loaded.enforce_ready
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["flux"]["min_inflow"] = 999
        path.write_text(json.dumps(payload), encoding="utf-8")
        assert not load_calibration(path).enforce_ready
