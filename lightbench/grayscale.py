"""Neutral-panel grey-ruler scheme for lightbox film reading.

The card unit of a neutral grey patch is::

    unit = (raw_code - 32) / 20

where *raw_code* is any single, equal RGB channel of the original 8-bit photo.
The display device applies one shared affine exposure to every patch::

    screen_value = gain * unit + black
    screen_code  = half_up(screen_value), clamped to the 0..9 display codes.

A single exposure is fully described by one (gain, black) pair.  The setup
reads five fixed grey rulers together with their actual on-screen codes, and
fits one (gain, black) pair that explains all five readings inside the device
ranges.  Two engraved line pairs (one faint/dark, one bright edge) are also
marked: the scheme is only adopted when at least one pair stays separable on
the display.  A repeat photo is later checked against the saved archive with a
freshly fitted exposure rather than the original parameters.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from .colour import rgb_luma
from .values import InputError, integer, mapping, rounded, sequence, value_range

#: Raw neutral channel codes below this are below the physical ruler body.
RAW_LOW = 32
#: One card unit spans this many raw 8-bit codes.
RAW_STEP = 20
#: Display codes are limited to this inclusive top code.
TOP_CODE = 9
#: Minimum number of fixed grey rulers in a scheme.
RULER_COUNT = 5
#: Number of engraved line pairs (one faint/dark pair, one bright-edge pair).
LINE_PAIR_COUNT = 2
#: Tiny strict-inequality gap, expressed in screen-value units.
GAP = 1e-9
#: A fitted pair this close to a rounding boundary is treated as degenerate.
MARGIN_FLOOR = 1e-7
CHANNELS = {"R": 0, "G": 1, "B": 2}


def card_unit(raw_code):
    """Convert an original neutral channel code into card units."""
    return (float(raw_code) - RAW_LOW) / RAW_STEP


from decimal import Decimal, ROUND_HALF_UP


def half_up(value):
    """Round half away from zero (half-up for the non-negative screen values)."""
    return int(Decimal(repr(float(value))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def display_code(value):
    """Half-up rounding first, then the 0..9 display clamp."""
    return max(0, min(TOP_CODE, half_up(value)))


def validate_ranges(gain_low, gain_high, black_low, black_high):
    gain_low = value_range(gain_low, "Gain range lower bound", 0.001, 100.0)
    gain_high = value_range(gain_high, "Gain range upper bound", 0.001, 100.0)
    black_low = value_range(black_low, "Black level lower bound", -50.0, 50.0)
    black_high = value_range(black_high, "Black level upper bound", -50.0, 50.0)
    if gain_high <= gain_low:
        raise InputError("The gain range upper bound must exceed its lower bound.")
    if black_high <= black_low:
        raise InputError("The black level range upper bound must exceed its lower bound.")
    return gain_low, gain_high, black_low, black_high


def channel_index(channel):
    if channel not in CHANNELS:
        raise InputError("The neutral channel must be one of R, G or B.")
    return CHANNELS[channel]


def marked_point(raw, frame, label):
    coords = sequence(raw, label, 2, 2)
    x = integer(coords[0], f"{label} x", 0, frame.shape[1] - 1)
    y = integer(coords[1], f"{label} y", 0, frame.shape[0] - 1)
    if not frame.valid[y, x]:
        raise InputError(f"{label} lies outside the measured detector support.")
    return x, y


def optional_point(raw, frame, label):
    """Like marked_point, but report an unsupported point instead of raising.

    Returns ``(x, y, supported)``.  Coordinates are still strictly validated;
    a point inside the raster but outside the measured support is a genuinely
    missing reading and drives the repeat-verification ``inconclusive`` verdict.
    """
    coords = sequence(raw, label, 2, 2)
    x = integer(coords[0], f"{label} x", 0, frame.shape[1] - 1)
    y = integer(coords[1], f"{label} y", 0, frame.shape[0] - 1)
    return x, y, bool(frame.valid[y, x])


def neutral_reading(frame, x, y, channel):
    """Read the chosen neutral channel and its supporting RGB at one pixel."""
    rgb = frame.rgb[y, x].astype(int)
    code = int(rgb[channel])
    return {
        "x": x, "y": y, "raw_code": code, "card_unit": rounded(card_unit(code), 6),
        "rgb": rgb.tolist(),
    }


def observed_code(raw, label):
    return integer(raw, label, 0, TOP_CODE)


@dataclass(frozen=True)
class CurveFit:
    gain: float
    black: float
    feasible: bool
    margin: float
    status: str
    detail: str

    def screen_value(self, unit):
        if not self.feasible:
            return None
        return self.gain * unit + self.black

    def screen_code(self, unit):
        if not self.feasible:
            return None
        return display_code(self.screen_value(unit))


def _ruler_constraints(observations):
    """Build the strict half-plane inequalities for one exposure.

    Variables are (gain, black, margin).  Every constraint is written as
    ``linear form <= bound + margin`` so that a positive slack is feasible;
    the objective then drives that common margin as large as possible.  The
    gain and black level device boxes are handled identically.
    """
    rows, rhs = [], []

    def add(a_gain, a_black, bound):
        rows.append([float(a_gain), float(a_black), 1.0])
        rhs.append(float(bound))

    for unit, code in observations:
        if code <= 0:
            # gain*u + b <= 0.5 - GAP + margin
            add(unit, 1.0, 0.5 - GAP)
        elif code >= TOP_CODE:
            # -(gain*u + b) <= -8.5 - GAP + margin
            add(-unit, -1.0, -(8.5 + GAP))
        else:
            lower = code - 0.5
            upper = code + 0.5
            # -(gain*u + b) <= -lower - GAP + margin
            add(-unit, -1.0, -(lower + GAP))
            # gain*u + b <= upper - GAP + margin
            add(unit, 1.0, upper - GAP)
    return rows, rhs


def fit_curve(observations, gain_low, gain_high, black_low, black_high):
    """Find the maximum-margin (gain, black) pair explaining every ruler.

    The objective maximises the minimum slack across all rounding and device
    constraints, so the adopted pair sits as far as possible from every code
    boundary and from the gain/black range edges.
    """
    gain_low, gain_high, black_low, black_high = validate_ranges(
        gain_low, gain_high, black_low, black_high
    )
    rows, rhs = _ruler_constraints(observations)
    # Device boxes, expressed with the same margin slack as the codes.
    rows.extend([
        [-1.0, 0.0, 1.0], [1.0, 0.0, 1.0],
        [0.0, -1.0, 1.0], [0.0, 1.0, 1.0],
    ])
    rhs.extend([
        -gain_low - GAP, gain_high - GAP,
        -black_low - GAP, black_high - GAP,
    ])
    result = linprog(
        c=[0.0, 0.0, -1.0],
        A_ub=np.array(rows, dtype=float),
        b_ub=np.array(rhs, dtype=float),
        bounds=[(gain_low, gain_high), (black_low, black_high), (None, None)],
        method="highs",
    )
    if not result.success:
        return CurveFit(0.0, 0.0, False, 0.0, "infeasible", result.message)
    gain, black, margin = (float(v) for v in result.x)
    if margin < MARGIN_FLOOR:
        return CurveFit(gain, black, False, rounded(margin, 8), "degenerate",
                        "The five readings only meet on a rounding boundary.")
    # Independent re-check: the stored pair must reproduce every observed code.
    for unit, code in observations:
        if display_code(gain * unit + black) != code:
            return CurveFit(gain, black, False, rounded(margin, 8), "unverified",
                            "The numerical pair does not reproduce an observed display code.")
    return CurveFit(rounded(gain, 8), rounded(black, 8), True, rounded(margin, 8),
                    "feasible", "One shared exposure explains all five ruler codes.")


def _ruler_payload(frames, fit, channel):
    rulers = []
    for index, entry in enumerate(frames, start=1):
        x, y = entry["x"], entry["y"]
        if fit.feasible:
            value = rounded(fit.screen_value(entry["card_unit"]), 5)
            code = fit.screen_code(entry["card_unit"])
        else:
            value, code = None, None
        rulers.append({
            "ruler": index, "x": x, "y": y, "raw_code": entry["raw_code"],
            "rgb": entry["rgb"], "card_unit": entry["card_unit"],
            "observed_code": entry["observed_code"],
            "predicted_value": value, "predicted_code": code,
            "matches": code == entry["observed_code"] if code is not None else False,
        })
    return rulers


def _line_pair_payload(frame, raw, pair_index, channel, fit):
    label = f"Line pair {pair_index} ({'faint/dark' if pair_index == 1 else 'bright edge'})"
    points = sequence(mapping(raw, label).get("points"), label, 2, 2)
    marks, masks = [], []
    for part, point in enumerate(points, start=1):
        x, y = marked_point(point, frame, f"{label} point {part}")
        reading = neutral_reading(frame, x, y, channel)
        if fit.feasible:
            value = fit.screen_value(reading["card_unit"])
            reading["predicted_value"] = rounded(value, 5)
            reading["predicted_code"] = fit.screen_code(reading["card_unit"])
        else:
            reading["predicted_value"] = None
            reading["predicted_code"] = None
        reading["member"] = "a" if part == 1 else "b"
        marks.append(reading)
        masks.append((y, x))
    separable = bool(
        fit.feasible and marks[0]["predicted_code"] != marks[1]["predicted_code"]
    )
    same_code = None
    if fit.feasible and not separable:
        same_code = marks[0]["predicted_code"]
    return {
        "pair": pair_index,
        "kind": "faint/dark engraved lines" if pair_index == 1 else "bright-edge engraved lines",
        "points": marks,
        "predicted_separable": separable,
        "merged_code": same_code,
        "status": "still distinguishable" if separable else "same display code",
    }, masks


def _luma_planes(frame, marked, selection):
    light = rgb_luma(frame.rgb)
    main = np.where(frame.valid, light, np.nan).astype(np.float32)
    support = frame.valid.copy()
    graycode = np.zeros(frame.shape, dtype=bool)
    for y, x in marked:
        graycode[y, x] = True
    return {"main": main, "support": support, "graycode": graycode, "selection": selection}


def grey_scheme_setup(frame, params):
    """Fit and adopt the neutral-panel grey-ruler curve from one photo."""
    options = mapping(params, "Neutral-panel balance parameters")
    gain_low, gain_high, black_low, black_high = validate_ranges(
        options.get("gain_low", 1.65), options.get("gain_high", 2.35),
        options.get("black_low", -0.55), options.get("black_high", 0.55),
    )
    channel = channel_index(options.get("channel", "G"))
    ruler_entries = sequence(options.get("rulers"), "Five fixed grey rulers", RULER_COUNT, RULER_COUNT)

    readings, observations, marked, selection = [], [], [], np.zeros(frame.shape, dtype=bool)
    seen = set()
    for index, raw in enumerate(ruler_entries, start=1):
        entry = mapping(raw, f"Grey ruler {index}")
        x, y = marked_point(entry.get("point"), frame, f"Grey ruler {index} point")
        if (x, y) in seen:
            raise InputError(f"Grey ruler {index} repeats a point already used by another mark.")
        seen.add((x, y))
        reading = neutral_reading(frame, x, y, channel)
        reading["observed_code"] = observed_code(entry.get("screen_code"), f"Grey ruler {index} on-screen code")
        readings.append(reading)
        observations.append((reading["card_unit"], reading["observed_code"]))
        marked.append((y, x))
        selection[y, x] = True

    fit = fit_curve(observations, gain_low, gain_high, black_low, black_high)

    line_pairs = sequence(options.get("line_pairs"), "Engraved line pairs", LINE_PAIR_COUNT, LINE_PAIR_COUNT)
    pair_reports = []
    for pair_index, raw in enumerate(line_pairs, start=1):
        report, masks = _line_pair_payload(frame, mapping(raw, f"Line pair {pair_index}"),
                                           pair_index, channel, fit)
        pair_reports.append(report)
        for y, x in masks:
            # A pair may legitimately read as the same code at one location,
            # but it must not reuse a ruler point or a point from another pair.
            if (x, y) in seen:
                raise InputError(f"Line pair {pair_index} repeats a marked ruler or line point.")
        for y, x in masks:
            seen.add((x, y))
            marked.append((y, x))
            selection[y, x] = True

    separable_pairs = [item["pair"] for item in pair_reports if item["predicted_separable"]]
    merged_pairs = [item["pair"] for item in pair_reports if not item["predicted_separable"]]
    adopted = fit.feasible and bool(separable_pairs)
    if not fit.feasible:
        reason = "No single gain/black pair inside the device ranges explains all five ruler codes."
    elif not separable_pairs:
        reason = "The common curve explains the rulers, but neither engraved line pair stays distinguishable."
    else:
        reason = (
            "One in-range exposure explains all five ruler codes and keeps "
            + ", ".join(f"pair {number}" for number in separable_pairs)
            + " distinguishable."
        )

    statistics = {
        "ruler_count": RULER_COUNT,
        "common_curve_feasible": fit.feasible,
        "adopted_curve": adopted,
        "fitted_gain": fit.gain if fit.feasible else None,
        "fitted_black": fit.black if fit.feasible else None,
        "minimum_code_margin": fit.margin,
        "separable_line_pairs": len(separable_pairs),
        "same_code_line_pairs": len(merged_pairs),
    }
    report = {
        "title": "Neutral-panel balance grey-ruler scheme",
        "statistics": statistics,
        "rulers": _ruler_payload(readings, fit, channel),
        "line_pairs": pair_reports,
        "curve": {
            "feasible": fit.feasible, "status": fit.status, "detail": fit.detail,
            "gain": fit.gain if fit.feasible else None,
            "black": fit.black if fit.feasible else None,
            "margin": fit.margin,
            "gain_range": [gain_low, gain_high],
            "black_range": [black_low, black_high],
            "channel": options.get("channel", "G"),
            "raw_offset": RAW_LOW, "raw_step": RAW_STEP, "top_code": TOP_CODE,
        },
        "archive": {
            "separable_pairs": separable_pairs,
            "same_code_pairs": merged_pairs,
            "channel": options.get("channel", "G"),
            "gain_range": [gain_low, gain_high],
            "black_range": [black_low, black_high],
        },
        "exposure_summary": {
            "capture_name": frame.metadata.name,
            "captured_at": frame.metadata.captured_at,
            "instrument": frame.metadata.instrument,
            "light_mode": frame.metadata.light_mode,
            "orientation": frame.metadata.orientation,
            "mm_per_pixel": frame.metadata.mm_per_pixel,
            "gain_range": [gain_low, gain_high],
            "black_range": [black_low, black_high],
            "channel": options.get("channel", "G"),
        },
        "decision": {"usable": adopted, "status": "adopted" if adopted else "not_adopted", "reason": reason},
        "legend": (
            "Card unit = (neutral channel raw code − 32) / 20. Screen code = half-up(gain × unit + black) "
            "clamped to 0..9. The top code is a clipped ceiling, not a precise brightness."
        ),
    }
    return report, _luma_planes(frame, marked, selection)


def _load_archive(options):
    archive = mapping(options.get("grey_finding"), "Saved grey-ruler finding")
    saved = mapping(archive.get("archive"), "Saved grey-ruler archive")
    gain_low, gain_high = sequence(saved.get("gain_range"), "Saved gain range", 2, 2)
    black_low, black_high = sequence(saved.get("black_range"), "Saved black level range", 2, 2)
    channel_name = saved.get("channel", "G")
    channel = channel_index(channel_name)
    promised = sequence(saved.get("separable_pairs"), "Saved distinguishable line pairs", 1, LINE_PAIR_COUNT)
    same_code = sequence(saved.get("same_code_pairs", []), "Saved merged line pairs", 0, LINE_PAIR_COUNT)
    return {
        "gain_low": float(gain_low), "gain_high": float(gain_high),
        "black_low": float(black_low), "black_high": float(black_high),
        "channel": channel, "channel_name": channel_name,
        "promised_pairs": [integer(v, "Saved distinguishable line pair", 1, LINE_PAIR_COUNT) for v in promised],
        "same_code_pairs": [integer(v, "Saved merged line pair", 1, LINE_PAIR_COUNT) for v in same_code],
        "title": str(archive.get("title", "Saved grey-ruler scheme")),
    }


def grey_scheme_recheck(frame, params):
    """Re-check a repeat photo against the saved grey-ruler archive."""
    options = mapping(params, "Grey-ruler recheck parameters")
    archive = _load_archive(options)
    channel = archive["channel"]

    ruler_entries = sequence(options.get("rulers"), "Five repeat-photo grey rulers", RULER_COUNT, RULER_COUNT)
    readings, observations, marked, missing = [], [], [], []
    seen = set()
    for index, raw in enumerate(ruler_entries, start=1):
        entry = mapping(raw, f"Repeat grey ruler {index}")
        x, y, supported = optional_point(entry.get("point"), frame, f"Repeat grey ruler {index} point")
        if (x, y) in seen:
            raise InputError(f"Repeat grey ruler {index} repeats an earlier point.")
        seen.add((x, y))
        marked.append((y, x))
        if not supported:
            missing.append(f"ruler {index}")
            readings.append({
                "ruler": index, "x": x, "y": y, "raw_code": None, "rgb": None,
                "card_unit": None, "observed_code": observed_code(
                    entry.get("screen_code"), f"Repeat grey ruler {index} on-screen code"),
            })
            continue
        reading = neutral_reading(frame, x, y, channel)
        reading["ruler"] = index
        reading["observed_code"] = observed_code(entry.get("screen_code"), f"Repeat grey ruler {index} on-screen code")
        readings.append(reading)
        observations.append((reading["card_unit"], reading["observed_code"]))

    # A common exposure is only sought when all five rulers carry readings.
    fit = None
    if not missing:
        fit = fit_curve(
            observations,
            archive["gain_low"], archive["gain_high"],
            archive["black_low"], archive["black_high"],
        )
    common_explanation = bool(fit is not None and fit.feasible)

    # The engraved lines are read directly from the repeat photo; the curve is
    # not forced onto them and the heat-map interval never changes this read.
    line_entries = sequence(options.get("line_pairs"), "Repeat engraved line pairs",
                            LINE_PAIR_COUNT, LINE_PAIR_COUNT)
    line_reports = []
    for pair_index, raw in enumerate(line_entries, start=1):
        points = sequence(mapping(raw, f"Repeat line pair {pair_index}").get("points"),
                          f"Repeat line pair {pair_index} points", 2, 2)
        members = []
        for part, point in enumerate(points, start=1):
            x, y, supported = optional_point(point, frame, f"Repeat line pair {pair_index} point {part}")
            if (x, y) in seen:
                raise InputError(f"Repeat line pair {pair_index} repeats an earlier point.")
            seen.add((x, y))
            marked.append((y, x))
            if not supported:
                missing.append(f"line pair {pair_index} member {part}")
                members.append({
                    "member": "a" if part == 1 else "b", "x": x, "y": y,
                    "raw_code": None, "rgb": None, "card_unit": None, "measured": False,
                })
                continue
            reading = neutral_reading(frame, x, y, channel)
            reading["member"] = "a" if part == 1 else "b"
            reading["measured"] = True
            members.append(reading)

        measured_members = [item for item in members if item.get("measured")]
        pair_measured = len(measured_members) == 2
        if pair_measured:
            actual_separable = members[0]["raw_code"] != members[1]["raw_code"]
            merged_code = None if actual_separable else members[0]["raw_code"]
            clipped = any(reading["raw_code"] >= TOP_CODE for reading in members)
            status = "still distinguishable" if actual_separable else "same display code"
        else:
            actual_separable, merged_code, clipped = None, None, False
            status = "point missing"
        line_reports.append({
            "pair": pair_index,
            "kind": "faint/dark engraved lines" if pair_index == 1 else "bright-edge engraved lines",
            "points": members,
            "measured": pair_measured,
            "actual_separable": actual_separable,
            "actual_merged_code": merged_code,
            "touches_top_code": clipped,
            "status": status,
        })

    by_pair = {item["pair"]: item for item in line_reports}
    promised = archive["promised_pairs"]
    promised_rows = [by_pair[number] for number in promised]
    promised_missing = [item["pair"] for item in promised_rows if not item["measured"]]
    promised_ok = all(item["actual_separable"] is True for item in promised_rows)
    promised_failed = [item["pair"] for item in promised_rows if item["actual_separable"] is False]

    if missing:
        verdict, reason = (
            "inconclusive",
            "Required point(s) not measurable on this photo ("
            + "; ".join(dict.fromkeys(missing))
            + "); the verification stays open until the missing reading is supplied.",
        )
    elif not common_explanation:
        verdict, reason = (
            "not_verified",
            "All in-range exposures were exhausted: no single gain/black pair explains the five repeat ruler codes.",
        )
    elif promised_missing:
        verdict, reason = (
            "inconclusive",
            "The promised line pair " + ", ".join(f"pair {number}" for number in promised_missing)
            + " could not be read; the verification stays open.",
        )
    elif not promised_ok:
        verdict, reason = (
            "not_verified",
            "A line pair promised as distinguishable now reads as the same display code: "
            + ", ".join(f"pair {number}" for number in promised_failed) + ".",
        )
    else:
        verdict = "verified"
        reason = (
            "The five repeat rulers share one in-range exposure and the promised line pair "
            + ", ".join(f"pair {number}" for number in promised)
            + " still reads as separate codes."
        )

    statistics = {
        "common_curve_feasible": common_explanation,
        "fitted_gain": fit.gain if common_explanation else None,
        "fitted_black": fit.black if common_explanation else None,
        "minimum_code_margin": fit.margin if fit is not None else None,
        "missing_points": len(missing),
        "promised_line_pairs": len(promised),
        "promised_pairs_still_separable": sum(1 for item in promised_rows if item["actual_separable"] is True),
        "verdict": verdict,
    }

    def ruler_prediction(item):
        if fit is None or item["card_unit"] is None:
            return None
        return fit.screen_code(item["card_unit"])

    report = {
        "title": "Grey-ruler repeat verification",
        "statistics": statistics,
        "rulers": [
            {
                "ruler": item["ruler"], "x": item["x"], "y": item["y"], "raw_code": item["raw_code"],
                "rgb": item["rgb"], "card_unit": item["card_unit"], "observed_code": item["observed_code"],
                "predicted_code": ruler_prediction(item),
                "matches": (
                    ruler_prediction(item) == item["observed_code"] if ruler_prediction(item) is not None else False
                ),
            }
            for item in readings
        ],
        "line_pairs": line_reports,
        "curve": {
            "feasible": common_explanation,
            "status": fit.status if fit is not None else "not_attempted",
            "detail": fit.detail if fit is not None else "A ruler reading was missing, so no exposure was fitted.",
            "gain": fit.gain if common_explanation else None,
            "black": fit.black if common_explanation else None,
            "margin": fit.margin if fit is not None else None,
            "gain_range": [archive["gain_low"], archive["gain_high"]],
            "black_range": [archive["black_low"], archive["black_high"]],
            "channel": archive["channel_name"],
        },
        "archive_reference": {
            "title": archive["title"],
            "promised_separable_pairs": promised,
            "archived_same_code_pairs": archive["same_code_pairs"],
            "channel": archive["channel_name"],
        },
        "exposure_summary": mapping(options.get("exposure_summary", {}), "Saved exposure summary")
        if options.get("exposure_summary") is not None else {},
        "decision": {
            "usable": verdict == "verified",
            "status": verdict,
            "reason": reason,
            "common_explanation": common_explanation,
            "promised_lines_separable": promised_ok if not promised_missing else None,
        },
        "legend": (
            "Repeat ruler codes are explained by a freshly fitted in-range exposure; saved parameters are not "
            "replayed code by code. Engraved lines are read directly from this photo. Changing the heat-map "
            "interval does not change either check, and the top code is a clipped ceiling, not a brightness."
        ),
    }
    selection = np.zeros(frame.shape, dtype=bool)
    for y, x in marked:
        selection[y, x] = True
    planes = _luma_planes(frame, marked, selection)
    return report, planes
