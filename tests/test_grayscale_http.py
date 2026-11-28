"""End-to-end HTTP, persistence and evidence-archive tests for grey ruler tools."""

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (str(ROOT), "/opt/pointwise-env/site-packages"):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import numpy as np

from lightbench.web import create_app

RULER_RAW = [52, 92, 132, 172, 212]
RULER_X = [20, 60, 100, 140, 180]
RULER_Y = 10
DARK_A, DARK_B = (30, 20), (34, 20)
BRIGHT_A, BRIGHT_B = (220, 30), (260, 30)


def build_rgb(raw_table, shape=(40, 320), base=32):
    data = np.full(shape, base, dtype=np.uint8)
    for x, value in raw_table.items():
        data[:, x] = value
    rgb = np.repeat(data[..., None], 3, axis=2)
    return rgb


def png(array):
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def upload(client, ws, rgb, name):
    support = np.ones(rgb.shape[:2], dtype=np.uint8) * 255
    response = client.post(
        f"/api/workspaces/{ws}/captures",
        data={
            "photo": (png(rgb), "photo.png"),
            "support": (png(support), "support.png"),
            "name": name, "captured_at": "2026-11-28T09:00:00+00:00",
            "orientation": "upright", "light_mode": "transmitted",
            "specimen_kind": "slit-card", "specimen_part": "optical-field",
            "mm_per_pixel": "0.1",
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 201, response.get_json()
    return response.get_json()["id"]


def main():
    app = create_app(data_root="/tmp/lightbench-grey-test")
    client = app.test_client()

    ws = client.post("/api/workspaces", json={"title": "Grey ruler survey", "location": "Bench 4"}).get_json()["id"]

    raw_table = {x: value for x, value in zip(RULER_X, RULER_RAW, strict=True)}
    raw_table.update({DARK_A[0]: 72, DARK_B[0]: 74, BRIGHT_A[0]: 112, BRIGHT_B[0]: 152})
    capture = upload(client, ws, build_rgb(raw_table), "Grey ruler witness")

    from lightbench.grayscale import card_unit, display_code

    g, b = 2.0, 0.1
    codes = [display_code(g * card_unit(raw) + b) for raw in RULER_RAW]
    params = {
        "gain_low": 1.65, "gain_high": 2.35, "black_low": -0.55, "black_high": 0.55, "channel": "G",
        "rulers": [{"point": [x, RULER_Y], "screen_code": c} for x, c in zip(RULER_X, codes, strict=True)],
        "line_pairs": [
            {"points": [list(DARK_A), list(DARK_B)]},
            {"points": [list(BRIGHT_A), list(BRIGHT_B)]},
        ],
    }
    saved = client.post(f"/api/workspaces/{ws}/measure",
                        json={"operation": "grey-scheme", "captures": [capture], "params": params, "save": True})
    assert saved.status_code == 201, saved.get_json()
    scheme = saved.get_json()
    report = scheme["report"]
    assert report["decision"]["usable"] is True
    assert report["archive"]["separable_pairs"] == [2]
    assert scheme["operation"] == "grey-scheme"

    # Result view renders with the graycode overlay.
    view = client.get(f"/api/results/{scheme['id']}/view.png?layer=graycode")
    assert view.status_code == 200 and view.mimetype == "image/png"
    layers = client.get(f"/api/results/{scheme['id']}/layers").get_json()["layers"]
    assert "graycode" in layers

    # Numerical reproduction from the stored capture must match exactly.
    reproduction = client.post(f"/api/results/{scheme['id']}/reproduce").get_json()
    assert reproduction["match"] is True, reproduction

    # Repeat verification with a different in-range exposure.
    g2, b2 = 1.8, -0.2
    repeat_codes = [display_code(g2 * card_unit(raw) + b2) for raw in RULER_RAW]
    recheck_params = {
        "grey_finding": {"title": report["title"], "archive": report["archive"]},
        "exposure_summary": report["exposure_summary"], "channel": "G",
        "rulers": [{"point": [x, RULER_Y], "screen_code": c} for x, c in zip(RULER_X, repeat_codes, strict=True)],
        "line_pairs": [
            {"points": [list(DARK_A), list(DARK_B)]},
            {"points": [list(BRIGHT_A), list(BRIGHT_B)]},
        ],
    }
    recheck = client.post(
        f"/api/workspaces/{ws}/measure",
        json={"operation": "grey-recheck", "captures": [capture], "params": recheck_params, "save": True},
    )
    assert recheck.status_code == 201, recheck.get_json()
    rreport = recheck.get_json()["report"]
    assert rreport["decision"]["status"] == "verified"
    assert rreport["exposure_summary"]["capture_name"] == "Grey ruler witness"
    assert rreport["archive_reference"]["promised_separable_pairs"] == [2]

    # Reject a recheck whose archive is malformed.
    bad_archive = dict(recheck_params)
    bad_archive["grey_finding"] = {"title": "x", "archive": {"separable_pairs": [2]}}
    bad = client.post(f"/api/workspaces/{ws}/measure",
                      json={"operation": "grey-recheck", "captures": [capture], "params": bad_archive})
    assert bad.status_code == 400

    # Export an evidence bundle and verify its checksums independently.
    bundle_response = client.post(
        f"/api/workspaces/{ws}/exchange",
        json={"results": [scheme["id"], recheck.get_json()["id"]], "include_captures": True},
    )
    assert bundle_response.status_code == 200
    verification = client.post(
        "/api/exchange/verify",
        data={"bundle": (io.BytesIO(bundle_response.data), "evidence.zip")},
        content_type="multipart/form-data",
    )
    assert verification.status_code == 200, verification.get_json()
    checked = verification.get_json()
    assert checked["verified"] is True
    assert len(checked["results"]) == 2

    # A failed verdict is still persisted but is not review-eligible.
    impossible = [1, 2, 2, 8, 9]
    fail_params = dict(recheck_params)
    fail_params["rulers"] = [
        {"point": [x, RULER_Y], "screen_code": c} for x, c in zip(RULER_X, impossible, strict=True)
    ]
    failed = client.post(
        f"/api/workspaces/{ws}/measure",
        json={"operation": "grey-recheck", "captures": [capture], "params": fail_params, "save": True},
    ).get_json()
    assert failed["report"]["decision"]["status"] == "not_verified"
    detail = client.get(f"/api/results/{failed['id']}").get_json()
    assert detail["review"]["eligibility"]["eligible"] is False

    print("HTTP / PERSISTENCE / ARCHIVE CHECKS PASSED")


if __name__ == "__main__":
    main()
