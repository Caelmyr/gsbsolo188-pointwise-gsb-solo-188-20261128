"""Read native slit cards and paired output-screen exposures."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import rectangle
from .values import InputError, integer, rounded, sequence, value_range


def box_for(frame, options):
    height, width = frame.shape
    bounds = options.get("points") or [[width * .17, height * .18], [width * .83, height * .82]]
    ys, xs = rectangle(bounds, frame.shape)
    return [int(xs.start), int(ys.start), int(xs.stop) - 1, int(ys.stop) - 1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom + 1, left:right + 1] = True
    return mask, [[left, top], [right, top], [right, bottom], [left, bottom]]


def checked_box(frame, raw):
    left, top, right, bottom = sequence(raw, "Saved detector bounds", 4, 4)
    height, width = frame.shape
    left = integer(left, "Original left", 0, width - 1)
    top = integer(top, "Original top", 0, height - 1)
    right = integer(right, "Original right", left, width - 1)
    bottom = integer(bottom, "Original bottom", top, height - 1)
    return [left, top, right, bottom]


def same_grid(current, reference):
    if current.shape != reference.shape or current.metadata.orientation != reference.metadata.orientation:
        raise InputError("Use the same screen detector raster and orientation.")
    if abs(current.metadata.mm_per_pixel / reference.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the same calibrated screen spacing in both captures.")


def scope_planes(frame, bounds):
    scope, outline = box_members(frame.shape, bounds)
    light, valid = luminance_from_frame(frame)
    return scope, outline, light, scope & valid


def coverage(scope, observed):
    return {"window_pixels": int(scope.sum()), "observed_pixels": int(observed.sum()),
            "original_coverage": share(observed.sum(), scope.sum())}


def original(frame, light, x, y):
    valid = bool(frame.valid[y, x])
    return {"x": x, "y": y, "original": valid,
            "rgb": frame.rgb[y, x].astype(int).tolist() if valid else None,
            "linear_light": float(light[y, x]) if valid else None}


def station_rows(bounds, options):
    left, top, right, bottom = bounds
    rows = options.get("station_rows") or [round(top + (bottom - top) * p) for p in (.14, .33, .52, .71)]
    values = [integer(v, "Original slit station row", top, bottom)
              for v in sequence(rows, "Entrance, two seats and exit rows", 4, 4)]
    if len(set(values)) != 4:
        raise InputError("Use four separate native station rows.")
    return values


def slit_positions(bounds, options):
    left, top, right, bottom = bounds
    raw = options.get("slit_columns")
    if raw is None:
        raw = [round(left + (right - left) * p) for p in (.31, .34, .37, .40)]
    columns = [integer(x, "Original slit column", left, right)
               for x in sequence(raw, "Original slit test columns", 2, 24)]
    if len(columns) != len(set(columns)):
        raise InputError("List each original test column once.")
    return sorted(columns)


def slit_ledger(frame, options):
    bounds = box_for(frame, options)
    scope, outline, light, measured = scope_planes(frame, bounds)
    rows, xs = station_rows(bounds, options), slit_positions(bounds, options)
    floor = integer(options.get("open_byte_floor", 155), "Native opening level", 0, 255)
    seat = integer(options.get("selected_seat", 1), "Recorded seat", 1, 2)
    screen_row = integer(options.get("screen_row", bounds[-1] - 2), "Original screen row", bounds[1], bounds[-1])
    screen_x = options.get("screen_columns") or xs
    screen_x = [integer(x, "Original screen column", bounds[0], bounds[2])
                for x in sequence(screen_x, "Original screen test columns", 2, 24)]
    if len(set(screen_x)) != len(screen_x):
        raise InputError("List each screen test point once.")
    selection = np.zeros(frame.shape, dtype=bool)
    stations = []
    for name, y in zip(("entrance", "seat_a", "seat_b", "exit"), rows):
        table = []
        for x in xs:
            record = original(frame, light, x, y)
            opened = record["rgb"][0] >= floor if record["original"] else None
            table.append({**record, "open": opened})
            selection[y, x] = opened is True
        stations.append({"station": name, "row": y, "points": table,
                         "open_columns": [item["x"] for item in table if item["open"] is True]})
    stats = {**coverage(scope, measured), "slit_station_count": len(stations)}
    for station in stations:
        stats[station["station"] + "_open_count"] = len(station["open_columns"])
    return {
        "title": "Optical slit ledger", "annotation": outline, "statistics": stats, "slit_stations": stations,
        "guidance": {"bounds_xyxy": bounds, "grid": list(frame.shape), "orientation": frame.metadata.orientation,
                     "source_scale_mm": frame.metadata.mm_per_pixel, "station_rows": rows, "slit_columns": xs,
                     "selected_seat": seat, "screen_row": screen_row, "screen_columns": screen_x,
                     "open_byte_floor": floor},
        "legend": "Lists each native measurement and the visible opening columns of the marked slit plates.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": selection,
        "uncertain": scope & ~measured}


def profile_points(frame, bounds, options):
    left, top, right, bottom = bounds
    row = integer(options.get("screen_row", (top + bottom) // 2), "Original screen row", top, bottom)
    columns = options.get("screen_columns") or list(range(left, min(left + 10, right + 1)))
    columns = [integer(x, "Original screen column", left, right)
               for x in sequence(columns, "Original screen test columns", 1, 24)]
    if len(set(columns)) != len(columns):
        raise InputError("List each screen test point once.")
    return row, columns


def light_summary(values):
    return {"mean_light": rounded(np.mean(values), 8) if values.size else None,
            "min_light": rounded(np.min(values), 8) if values.size else None,
            "max_light": rounded(np.max(values), 8) if values.size else None}


def screen_switch(on, off, options):
    same_grid(on, off)
    guide = options.get("slit_finding")
    if guide:
        if guide.get("grid") != list(on.shape) or guide.get("orientation") != on.metadata.orientation:
            raise InputError("Choose the slit record belonging to this screen raster.")
        if abs(float(guide.get("source_scale_mm", 0)) / on.metadata.mm_per_pixel - 1) > .005:
            raise InputError("Use the detector spacing of the saved slit record.")
    bounds = checked_box(on, guide["bounds_xyxy"]) if guide else box_for(on, options)
    row, columns = profile_points(on, bounds, guide or options)
    scope, outline, on_light, on_measured = scope_planes(on, bounds)
    _, _, off_light, off_measured = scope_planes(off, bounds)
    paired = on_measured & off_measured
    output = []
    marks = np.zeros(on.shape, dtype=bool)
    for x in columns:
        a, b = original(on, on_light, x, row), original(off, off_light, x, row)
        output.append({"x": x, "y": row, "lamp_on": a, "lamp_off": b})
        marks[row, x] = paired[row, x]
    stats = {**coverage(scope, on_measured), "off_observed_pixels": int(off_measured.sum()),
             "paired_observed_pixels": int(paired.sum()), "screen_read_positions": len(output)}
    stats.update({"on_" + key: value for key, value in light_summary(on_light[on_measured]).items()})
    stats.update({"off_" + key: value for key, value in light_summary(off_light[off_measured]).items()})
    return {
        "title": "Screen shutter check", "annotation": outline, "statistics": stats,
        "screen_points": output,
        "legend": "Compares ordinary output screen readings with lamp on and off using the marked native sample positions.",
    }, {"main": np.where(on_measured, on_light, np.nan), "support": paired,
        "selection": marks, "uncertain": scope & ~paired}


def native_screen_row(frame, options):
    bounds = box_for(frame, options)
    left, top, right, bottom = bounds
    y = integer(options.get("row", (top + bottom) // 2), "Original screen row", top, bottom)
    scope, outline, light, measured = scope_planes(frame, [left, y, right, y])
    return {
        "title": "Native screen row", "annotation": outline, "statistics": coverage(scope, measured),
        "profile": [original(frame, light, x, y) for x in range(left, right + 1)],
        "legend": "Reads actual detector codes and support for each point on an original row.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": measured,
        "uncertain": scope & ~measured}
