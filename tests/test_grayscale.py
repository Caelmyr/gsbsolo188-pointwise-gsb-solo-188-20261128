"""Exercise the neutral-panel grey-ruler scheme and its repeat verification."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (str(ROOT), "/opt/pointwise-env/site-packages"):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import numpy as np

from lightbench.frame import Frame, Scene
from lightbench.grayscale import card_unit, display_code, grey_scheme_recheck, grey_scheme_setup
from lightbench.values import InputError


def scene():
    return Scene.read({
        "name": "Grey ruler witness", "captured_at": "2026-11-28T09:00:00+00:00",
        "orientation": "upright", "light_mode": "transmitted",
        "instrument": "L-8 lightbox", "specimen_kind": "slit-card",
        "specimen_part": "optical-field", "mm_per_pixel": 0.1,
        "notes": "synthetic",
    }, synthetic=True)


def frame(raw, shape=(40, 320)):
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    rgb[..., 0] = rgb[..., 1] = rgb[..., 2] = raw
    valid = np.ones(shape, dtype=bool)
    return Frame(rgb, valid, scene())


# Five ruler pixels with raw codes giving card units 1,3,5,7,9 (raw = 20u+32).
RULER_RAW = [52, 92, 132, 172, 212]
RULER_X = [20, 60, 100, 140, 180]
RULER_Y = 10
# Faint/dark pair: very close raw codes (72 vs 74 -> units 2.0 vs 2.1).
DARK_A, DARK_B = (30, 20), (34, 20)
# Bright-edge pair: separated mid-ruler raw codes (112 vs 152 -> units 4.0 vs 6.0),
# far enough apart to stay separate across the whole feasible exposure region.
BRIGHT_A, BRIGHT_B = (220, 30), (260, 30)
# Spare pixels used only by the deliberate same-code cases.
SPARE_DARK, SPARE_BRIGHT = (40, 20), (300, 30)


def build_frame(raw_table):
    data = np.full((40, 320), 32, dtype=np.uint8)
    for x, value in raw_table.items():
        data[:, x] = value
    return frame(data)


def setup_params(screen_codes):
    return {
        "gain_low": 1.65, "gain_high": 2.35, "black_low": -0.55, "black_high": 0.55,
        "channel": "G",
        "rulers": [
            {"point": [x, RULER_Y], "screen_code": code}
            for x, code in zip(RULER_X, screen_codes, strict=True)
        ],
        "line_pairs": [
            {"points": [list(DARK_A), list(DARK_B)]},
            {"points": [list(BRIGHT_A), list(BRIGHT_B)]},
        ],
    }


def recheck_params(screen_codes, archive_report):
    params = {
        "grey_finding": {"title": archive_report["title"], "archive": archive_report["archive"]},
        "exposure_summary": archive_report["exposure_summary"],
        "channel": "G",
        "rulers": [
            {"point": [x, RULER_Y], "screen_code": code}
            for x, code in zip(RULER_X, screen_codes, strict=True)
        ],
        "line_pairs": [
            {"points": [list(DARK_A), list(DARK_B)]},
            {"points": [list(BRIGHT_A), list(BRIGHT_B)]},
        ],
    }
    return params


def main():
    # A real exposure g=2.0, b=0.1 drives the rulers' observed screen codes.
    g, b = 2.0, 0.1
    screen_codes = [display_code(g * card_unit(raw) + b) for raw in RULER_RAW]
    raw_table = {x: value for x, value in zip(RULER_X, RULER_RAW, strict=True)}
    raw_table.update({DARK_A[0]: 72, DARK_B[0]: 74, BRIGHT_A[0]: 112, BRIGHT_B[0]: 152,
                      SPARE_DARK[0]: 72, SPARE_BRIGHT[0]: 112})
    first = build_frame(raw_table)

    report, arrays = grey_scheme_setup(first, setup_params(screen_codes))
    assert report["decision"]["usable"] is True, report["decision"]
    assert report["curve"]["feasible"] is True
    assert 1.65 <= report["curve"]["gain"] <= 2.35
    assert -0.55 <= report["curve"]["black"] <= 0.55
    assert all(row["matches"] for row in report["rulers"])
    pairs = {item["pair"]: item for item in report["line_pairs"]}
    # The bright pair must stay separable; the faint pair may merge.
    assert pairs[2]["predicted_separable"] is True
    assert report["archive"]["separable_pairs"] == [2], report["archive"]
    assert set(report["archive"]["same_code_pairs"]) <= {1}
    assert arrays["graycode"].dtype == bool and arrays["graycode"].sum() == 9
    print("setup adopted; separable pairs:", report["archive"]["separable_pairs"],
          "merged:", report["archive"]["same_code_pairs"],
          "gain/black:", report["curve"]["gain"], report["curve"]["black"])

    # Repeat photo with a different valid exposure (still inside the saved ranges).
    g2, b2 = 1.8, -0.2
    repeat_codes = [display_code(g2 * card_unit(raw) + b2) for raw in RULER_RAW]
    repeat = build_frame(raw_table)  # same raw card, new display exposure codes
    recheck = grey_scheme_recheck(repeat, recheck_params(repeat_codes, report))
    rreport, rarrays = recheck
    assert rreport["decision"]["status"] == "verified", rreport["decision"]
    assert rreport["decision"]["common_explanation"] is True
    assert rreport["decision"]["promised_lines_separable"] is True
    assert rreport["exposure_summary"]["capture_name"] == "Grey ruler witness"
    assert rarrays["graycode"].sum() == 9
    print("recheck verified with fresh gain/black:",
          rreport["curve"]["gain"], rreport["curve"]["black"])

    # Rulers that no in-range exposure can explain -> not verified.
    impossible = [1, 2, 2, 8, 9]
    bad = grey_scheme_recheck(repeat, recheck_params(impossible, report))[0]
    assert bad["decision"]["status"] == "not_verified"
    assert bad["decision"]["common_explanation"] is False
    print("recheck not_verified when common explanation exhausted:", bad["decision"]["reason"])

    # Promised bright pair collapses to the same raw code -> not verified.
    collapsed = dict(raw_table)
    collapsed[BRIGHT_B[0]] = 112
    collapse_frame = build_frame(collapsed)
    collapse_params = recheck_params(repeat_codes, report)
    creport = grey_scheme_recheck(collapse_frame, collapse_params)[0]
    assert creport["decision"]["status"] == "not_verified"
    assert creport["decision"]["common_explanation"] is True
    assert creport["decision"]["promised_lines_separable"] is False
    pair2 = next(item for item in creport["line_pairs"] if item["pair"] == 2)
    assert pair2["actual_separable"] is False and pair2["actual_merged_code"] == 112
    print("recheck not_verified when promised lines merge:", creport["decision"]["reason"])

    # A setup whose rulers admit no common curve is not adopted, but still reports.
    no_curve = grey_scheme_setup(first, setup_params(impossible))[0]
    assert no_curve["decision"]["usable"] is False
    assert no_curve["curve"]["feasible"] is False
    print("setup not adopted without a common curve:", no_curve["decision"]["reason"])

    # A setup whose curve explains rulers but merges both line pairs is not adopted.
    merge_params = setup_params(screen_codes)
    merge_params["line_pairs"] = [
        {"points": [list(SPARE_DARK), list(SPARE_DARK)]},
        {"points": [list(SPARE_BRIGHT), list(SPARE_BRIGHT)]},
    ]
    merged = grey_scheme_setup(first, merge_params)[0]
    assert merged["decision"]["usable"] is False
    assert merged["archive"]["separable_pairs"] == []
    print("setup not adopted when both line pairs share a code:", merged["decision"]["reason"])

    # A setup point outside detector support is an input error: a first scheme
    # cannot be adopted without all five rulers and both line pairs.
    unsupported = frame(np.full((40, 320), 100, dtype=np.uint8))
    unsupported.valid[:] = True
    unsupported.valid[RULER_Y, RULER_X[0]] = False
    try:
        grey_scheme_setup(unsupported, setup_params(screen_codes))
    except InputError as exc:
        print("setup unsupported point rejected:", exc)
    else:
        raise AssertionError("expected InputError for unsupported ruler point")

    # A repeat photo missing one required ruler is inconclusive, not a failure.
    gappy = frame(np.full((40, 320), 100, dtype=np.uint8))
    gappy.valid[:] = True
    gappy.valid[RULER_Y, RULER_X[0]] = False
    gap_report = grey_scheme_recheck(gappy, recheck_params(repeat_codes, report))[0]
    assert gap_report["decision"]["status"] == "inconclusive", gap_report["decision"]
    assert gap_report["decision"]["usable"] is False
    assert gap_report["statistics"]["missing_points"] >= 1
    assert gap_report["curve"]["status"] == "not_attempted"
    print("recheck inconclusive on missing ruler:", gap_report["decision"]["reason"])

    # A missing member of the promised bright pair is also inconclusive.
    line_gap = frame(np.full((40, 320), 100, dtype=np.uint8))
    line_gap.valid[:] = True
    line_gap.valid[BRIGHT_B[1], BRIGHT_B[0]] = False
    line_gap_report = grey_scheme_recheck(line_gap, recheck_params(repeat_codes, report))[0]
    assert line_gap_report["decision"]["status"] == "inconclusive", line_gap_report["decision"]
    promised = next(item for item in line_gap_report["line_pairs"] if item["pair"] == 2)
    assert promised["measured"] is False and promised["actual_separable"] is None
    print("recheck inconclusive on missing promised line:", line_gap_report["decision"]["reason"])

    print("ALL GRAYSCALE CHECKS PASSED")


if __name__ == "__main__":
    main()
