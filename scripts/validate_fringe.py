"""Offline validation for the fringe profilometry module (not part of the app).

Run: python -I scripts/validate_fringe.py
Builds synthetic four-step frames from a known phase field, injects an extra
whole cycle around a small loop, half-cycle edges, missing steps and zero
modulation, and checks the graph unwrapping and the long-period pair check.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from lightbench.frame import Frame, Scene
from lightbench.fringe import (
    PAIR_LIMIT_CYCLES,
    SIGNING_TOLERANCE,
    fringe_relief,
    pair_check,
    wrapped_phase,
)

HEIGHT, WIDTH = 48, 60


def scene(name):
    return Scene.read({
        "name": name, "captured_at": "2026-11-29T10:00:00+00:00",
        "orientation": "upright", "light_mode": "reflected", "instrument": "fringe cam",
        "specimen_kind": "output-screen", "specimen_part": "optical-field",
        "mm_per_pixel": 0.02, "notes": "synthetic",
    }, synthetic=True)


def phase_field():
    y, x = np.indices((HEIGHT, WIDTH))
    # True height in fringe cycles: slow ramp plus a smooth low-amplitude bump,
    # so adjacent wrapped changes stay small and 8-bit quantisation noise is low.
    return 0.06 * x / (WIDTH - 1) + 0.03 * np.sin(2 * np.pi * y / 30.0)


def make_frames(true_phase, start_phase=0.0, valid=None, period_ratio=1.0, dark=None):
    y, x = np.indices((HEIGHT, WIDTH))
    frames = []
    valid = np.ones((HEIGHT, WIDTH), dtype=bool) if valid is None else valid
    dark = np.zeros((HEIGHT, WIDTH), dtype=bool) if dark is None else dark
    for step in range(4):
        shift = start_phase + step * np.pi / 2.0
        wave = 0.5 + 0.4 * np.cos(2 * np.pi * period_ratio * true_phase + shift)
        level = np.rint(255 * wave).astype(np.uint8)
        level[dark] = 0
        rgb = np.repeat(level[:, :, None], 3, axis=2)
        frames.append(Frame(rgb, valid.copy(), scene(f"step {step + 1}")))
    return frames


def inject_loop(phase):
    """Introduce a +1-cycle vortex away from the scribe column.

    The wrapped readings around the small 2x2 cell then have a loop sum of one
    whole cycle, which no single height field can satisfy: one edge must cut.
    """
    phase = phase.copy()
    row, col = 24, 30
    phase[row, col] += 0.26
    phase[row + 1, col] += 0.52
    phase[row + 1, col - 1] += 0.78
    return phase


def inject_loop_on_scribe(phase, column):
    """Place a +1-cycle vortex whose cell straddles the scribe column.

    A genuine non-integrable reading cannot be rendered from a single height
    field: four wrapped edge changes of the same sign give a loop sum of one
    whole cycle, so every spanning tree leaves one conflicting edge.  The
    quality-weighted tree cuts the scribe edge itself; the line-locked tree
    keeps the scribe and pays for it with cuts elsewhere.
    """
    phase = phase.copy()
    row = 30
    phase[row, column] += 0.26
    phase[row + 1, column] += 0.52
    phase[row + 1, column - 1] += 0.78
    return phase


def main():
    failures = []

    def check(condition, message):
        print(("ok  " if condition else "FAIL ") + message)
        if not condition:
            failures.append(message)

    true_phase = phase_field()
    # Screen rectangle and zero-height reference.
    points = [[6, 5], [WIDTH - 7, HEIGHT - 6], [8, 7]]
    params = {"points": points, "line_axis": "vertical", "line_index": 12, "unwrapping_choice": "edge"}

    # Plain field: unwrapping must reproduce the true heights up to the anchor.
    frames = make_frames(true_phase)
    report, arrays = fringe_relief(frames, params)
    support = arrays["support"]
    anchor = true_phase[7, 8]
    expected = true_phase - anchor
    error = np.abs(arrays["main"][support] - expected[support])
    check(error.max() < 3e-3, f"clean field reproduces truth (max err {error.max():.2e})")
    check(report["statistics"]["cut_edges"] == 0, "clean field has no conflicting edges")
    check(report["statistics"]["half_cycle_edges"] == 0, "clean field has no half-cycle edges")
    check(report["statistics"]["scribe_fully_walkable"] is True, "scribe line walks in one segment")
    check(np.allclose(arrays["main"][7, 8], 0.0), "reference point height is exactly zero")

    # Extra whole cycle around a loop creates exactly one inconsistent cut.
    looped = inject_loop(true_phase)
    loop_frames = make_frames(looped)
    loop_report, loop_arrays = fringe_relief(loop_frames, dict(params, unwrapping_choice="edge"))
    check(loop_report["statistics"]["cut_edges"] >= 1, "extra-cycle loop forces at least one cut")
    check(all(item["kind"] in ("conflict", "half-cycle") for item in loop_report["break_edges"]),
          "break records carry their kind")
    check(loop_report["break_edge_count"] >= loop_report["statistics"]["cut_edges"],
          "break list covers every cut")
    # Reference-reachable points never silently row-reset: compare anchor row continuity.
    column = loop_arrays["main"][:, 12]
    kept = np.isfinite(column)
    steps = np.diff(column[kept])
    check(np.all(np.abs(steps) < 0.5 + 1e-6), "kept scribe steps never exceed half a cycle")

    # The line candidate should keep the scribe fully walkable when the extra
    # cycle lies on that very line: it must pay for that with cuts elsewhere.
    scribe_looped = inject_loop_on_scribe(true_phase, 12)
    scribe_frames = make_frames(scribe_looped)
    edge_report2, _ = fringe_relief(scribe_frames, dict(params, unwrapping_choice="edge"))
    line_report, _ = fringe_relief(scribe_frames, dict(params, unwrapping_choice="line"))
    check(edge_report2["statistics"]["scribe_fully_walkable"] is False,
          "edge candidate splits the scribe where the extra cycle crosses it")
    check(line_report["statistics"]["scribe_fully_walkable"] is True,
          "line candidate walks the scribe in one segment")
    check(line_report["statistics"]["retained_edges"] <= edge_report2["statistics"]["retained_edges"],
          "line candidate never retains more edges than the edge candidate")
    check(line_report["candidates"][1]["extra_cuts_vs_edge_candidate"] >= 0,
          "the line candidate reports how many extra cuts it accepted")

    # Missing fourth step at a patch and a zero-modulation point stay missing.
    valid = np.ones((HEIGHT, WIDTH), dtype=bool)
    valid[33:37, 40:44] = False
    dark = np.zeros((HEIGHT, WIDTH), dtype=bool)
    dark[15, 10] = True
    gap_frames = make_frames(true_phase, valid=valid, dark=dark)
    gap_phase = wrapped_phase(gap_frames)
    check(not gap_phase.measured[35, 42], "missing phase step leaves the point unsupported")
    check(not gap_phase.measured[15, 10], "two zero quantities leave the point unsupported")
    gap_report, gap_arrays = fringe_relief(gap_frames, params)
    check(not gap_arrays["support"][35, 42], "unsupported pixel is not assigned a height")
    check(gap_arrays["support"][7, 8], "reference still measured with gaps elsewhere")
    reachable = gap_arrays["support"].sum()
    check(reachable <= gap_report["statistics"]["measured_pixels"], "no heights fabricated outside support")

    # Half-cycle edge: build a phase field where one neighbour jump is exactly 0.5.
    half_phase = true_phase.copy()
    half_phase[24, 30:] = half_phase[24, 29] + 0.5 + np.arange(WIDTH - 30) * 0.001
    half_frames = make_frames(half_phase)
    half_report, half_arrays = fringe_relief(half_frames, params)
    check(half_report["statistics"]["half_cycle_edges"] >= 1, "exact half-cycle edge is reported")
    check(half_arrays["ambiguous"].sum() >= 2, "half-cycle break shows both endpoints on the map")

    # --- Long-period repeat set, ratio 3, arbitrary start phase ---
    pair = ((10, 12), (11, 12))
    markers = [[pair[0][0], pair[0][1]], [pair[1][0], pair[1][1]]]
    repeat_frames = make_frames(true_phase, start_phase=1.7, period_ratio=3.0)

    class StubStore:
        def find_result(self, result_id):
            class R:
                id = result_id
                operation = "fringe-relief"
                workspace_id = "w"
                captures = ["c1", "c2", "c3", "c4"]
                fingerprint = "fp"
            return R()

        def load_result_arrays(self, result):
            return arrays

        def find_capture(self, capture_id, workspace_id=None):
            class Handle:
                measurement = frames[0].metadata
            return Handle()

    check_params = {"markers": markers, "parent_finding": "x" * 32, "period_ratio": 3.0}
    check_report, check_arrays = pair_check(StubStore(), repeat_frames, check_params)
    check(check_report["decision"]["status"] == "signed",
          f"consistent pair is signed ({check_report['decision']['status']})")
    stored = expected[pair[1][1], pair[1][0]] - expected[pair[0][1], pair[0][0]]
    check(abs(check_report["statistics"]["repeat_difference_cycles"] - stored) < SIGNING_TOLERANCE,
          "common start phase cancels and difference matches the saved one within the signing tolerance")

    # Perturb the phase beyond the second endpoint so the pair reading changes.
    wrong_phase = true_phase.copy()
    wrong_phase[pair[1][1], pair[1][0]:] += 0.9
    wrong_frames = make_frames(wrong_phase, start_phase=0.4, period_ratio=3.0)
    reject_report, _ = pair_check(StubStore(), wrong_frames, check_params)
    check(reject_report["decision"]["status"] == "rejected"
          and reject_report["decision"]["usable"] is False,
          "mismatched repeat reading is a measured exclusion")

    # Endpoint with no fringe -> pending.
    pending_valid = np.ones((HEIGHT, WIDTH), dtype=bool)
    pending_valid[pair[1][1], pair[1][0]] = False
    pending_frames = make_frames(true_phase, start_phase=2.1, period_ratio=3.0, valid=pending_valid)
    pending_report, _ = pair_check(StubStore(), pending_frames, check_params)
    check(pending_report["decision"]["status"] == "pending",
          "missing endpoint evidence is pending rather than signed")

    # Pair over a broken edge can still be checked using the two endpoint heights.
    class LoopStore(StubStore):
        def load_result_arrays(self, result):
            return loop_arrays

    cut_item = next(item for item in loop_report["break_edges"] if item["kind"] == "conflict")
    broken_markers = [[cut_item["x1"], cut_item["y1"]], [cut_item["x2"], cut_item["y2"]]]
    broken_report, _ = pair_check(LoopStore(), repeat_frames,
                                  {"markers": broken_markers, "parent_finding": "y" * 32, "period_ratio": 3.0})
    check(broken_report["decision"]["status"] in ("signed", "rejected", "pending"),
          "pair evaluation runs even when the joining edge is broken")
    check(broken_report["statistics"]["saved_edge"] == "cut",
          "the broken joining edge is reported as a cut in the pair evidence")

    check(SIGNING_TOLERANCE == 0.025 and PAIR_LIMIT_CYCLES == 1.25,
          "signing tolerance and pair premise match the stated limits")

    print()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all fringe checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
