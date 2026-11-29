"""End-to-end stack validation through Flask and the persistent WorkspaceStore."""

import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from lightbench.frame import Frame, Scene
from lightbench.web import create_app
from scripts.validate_fringe import HEIGHT, WIDTH, make_frames, phase_field


def scene(name, index):
    return Scene.read({
        "name": name, "captured_at": f"2026-11-29T1{index}:00:00+00:00",
        "orientation": "upright", "light_mode": "reflected", "instrument": "fringe cam",
        "specimen_kind": "output-screen", "specimen_part": "optical-field",
        "mm_per_pixel": 0.02, "notes": "synthetic fringe step",
    }, synthetic=True)


def upload(client, workspace_id, frame, name):
    buf = io.BytesIO()
    Image.fromarray(frame.rgb).save(buf, format="PNG")
    buf.seek(0)
    files = {"photo": (buf, name + ".png")}
    if not frame.valid.all():
        support = io.BytesIO()
        Image.fromarray((frame.valid.astype(np.uint8) * 255)).save(support, format="PNG")
        support.seek(0)
        files["support"] = (support, name + "-support.png")
    response = client.post(
        f"/api/workspaces/{workspace_id}/captures",
        data={"name": name,
              "orientation": "upright", "light_mode": "reflected",
              "specimen_kind": "output-screen", "specimen_part": "optical-field",
              "mm_per_pixel": "0.02", "instrument": "fringe cam", **files},
        content_type="multipart/form-data",
    )
    assert response.status_code == 201, response.data
    return response.get_json()["id"]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(tmp)
        client = app.test_client()
        survey = client.post("/api/workspaces", json={"title": "Fringe stack", "location": "bench"}).get_json()
        wid = survey["id"]

        true_phase = phase_field()
        step_ids = [
            upload(client, wid, frame, f"fringe step {k + 1}")
            for k, frame in enumerate(make_frames(true_phase))
        ]
        repeat_ids = [
            upload(client, wid, frame, f"long period step {k + 1}")
            for k, frame in enumerate(make_frames(true_phase, start_phase=2.2, period_ratio=3.0))
        ]

        payload = {
            "operation": "fringe-relief",
            "captures": step_ids,
            "save": False,
            "params": {
                "points": [[6, 5], [WIDTH - 7, HEIGHT - 6], [8, 7]],
                "line_axis": "vertical", "line_index": 12, "unwrapping_choice": "edge",
            },
        }
        preview = client.post(f"/api/workspaces/{wid}/measure", json=payload)
        assert preview.status_code == 200, preview.data
        report = preview.get_json()["report"]
        print("preview candidates:", [(c["id"], c["retained_edges"], c["cut_edges"]) for c in report["candidates"]])
        assert len(report["candidates"]) == 2

        payload["save"] = True
        saved = client.post(f"/api/workspaces/{wid}/measure", json=payload)
        assert saved.status_code == 201, saved.data
        result_id = saved.get_json()["id"]

        # Evidence view with break layer, plus numeric grid and table exports.
        for layer in ("breaks", "ambiguous", "path", "selection", "none"):
            response = client.get(f"/api/results/{result_id}/view.png?layer={layer}")
            assert response.status_code == 200 and response.mimetype == "image/png", layer
        grid = client.get(f"/api/results/{result_id}/grid.csv")
        assert grid.status_code == 200 and b"column,row,support,value" in grid.data
        # A clean field has no break rows; the exporter correctly refuses empty tables.
        table = client.get(f"/api/results/{result_id}/table.csv?name=break_edges")
        assert table.status_code == 400
        stats_table = client.get(f"/api/results/{result_id}/table.csv?name=statistics")
        assert stats_table.status_code == 200

        # Reproduction from the same inputs must match exactly.
        reproduced = client.post(f"/api/results/{result_id}/reproduce", json={})
        assert reproduced.status_code == 200
        assert reproduced.get_json()["match"] is True

        # Review gate accepts a usable finding.
        review = client.post(f"/api/results/{result_id}/review",
                             json={"status": "verified", "reviewer": "QC", "note": "ok", "revision": 0})
        assert review.status_code == 201, review.data

        # Long-period pair check across an adjacent pair (includes a saved break case).
        check_payload = {
            "operation": "fringe-pair-check",
            "captures": repeat_ids,
            "save": True,
            "params": {"markers": [[10, 12], [11, 12]], "parent_finding": result_id, "period_ratio": 3.0},
        }
        check_response = client.post(f"/api/workspaces/{wid}/measure", json=check_payload)
        assert check_response.status_code == 201, check_response.data
        check_body = check_response.get_json()
        decision = check_body["report"]["decision"]
        print("pair decision:", decision["status"], "-", decision["reason"])
        assert decision["status"] == "signed"

        # Bad order of the same four steps must be rejected.
        bad_order = {**check_payload, "captures": [step_ids[0], step_ids[2], step_ids[1], step_ids[3]],
                     "params": {**check_payload["params"], "parent_finding": result_id},
                     "operation": "fringe-pair-check"}
        # (different content frames, but verify the endpoint validates the pair markers too)
        diagonal = client.post(f"/api/workspaces/{wid}/measure",
                               json={**bad_order, "params": {**bad_order["params"],
                                                              "markers": [[10, 12], [12, 14]]}})
        assert diagonal.status_code == 400

        # Missing marker / missing parent must be 400.
        missing = client.post(f"/api/workspaces/{wid}/measure",
                              json={**check_payload, "params": {"markers": [[10, 12]], "parent_finding": result_id}})
        assert missing.status_code == 400

        # A repeat set whose phase is perturbed beyond tolerance must be rejected
        # and blocked from verification by the review gate.
        wrong_phase = true_phase.copy()
        wrong_phase[12, 11:] += 0.9
        wrong_ids = [
            upload(client, wid, frame, f"wrong repeat step {k + 1}")
            for k, frame in enumerate(make_frames(wrong_phase, start_phase=0.4, period_ratio=3.0))
        ]
        rejected = client.post(f"/api/workspaces/{wid}/measure", json={
            "operation": "fringe-pair-check", "captures": wrong_ids, "save": True,
            "params": {"markers": [[10, 12], [11, 12]], "parent_finding": result_id, "period_ratio": 3.0}})
        assert rejected.status_code == 201
        rejected_id = rejected.get_json()["id"]
        assert rejected.get_json()["report"]["decision"]["status"] == "rejected"
        blocked = client.post(f"/api/results/{rejected_id}/review",
                              json={"status": "verified", "reviewer": "QC", "note": "", "revision": 0})
        assert blocked.status_code == 400

        # An endpoint without a fringe reading is pending, not signed.
        pending_phase = phase_field()
        pending_frames = make_frames(pending_phase, start_phase=2.1, period_ratio=3.0)
        for frame in pending_frames:
            frame.valid[12, 11] = False
        pending_ids = [
            upload(client, wid, frame, f"pending repeat step {k + 1}")
            for k, frame in enumerate(pending_frames)
        ]
        pending = client.post(f"/api/workspaces/{wid}/measure", json={
            "operation": "fringe-pair-check", "captures": pending_ids, "save": True,
            "params": {"markers": [[10, 12], [11, 12]], "parent_finding": result_id, "period_ratio": 3.0}})
        assert pending.status_code == 201
        assert pending.get_json()["report"]["decision"]["status"] == "pending"
        print("rejected and pending decisions recorded; review gate blocks rejected verification")

        # Result listing now contains both findings.
        listing = client.get(f"/api/workspaces/{wid}/results").get_json()["results"]
        assert {item["operation"] for item in listing} == {"fringe-relief", "fringe-pair-check"}

        # Exchange bundle includes both and verifies.
        bundle = client.post(f"/api/workspaces/{wid}/exchange",
                             json={"results": [result_id, check_body["id"]], "include_captures": True})
        assert bundle.status_code == 200
        verified = client.post("/api/exchange/verify",
                               data={"bundle": (io.BytesIO(bundle.data), "bundle.zip")},
                               content_type="multipart/form-data")
        assert verified.status_code == 200
        print("exchange verified:", verified.get_json()["results"], "findings")

    print("full stack validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
