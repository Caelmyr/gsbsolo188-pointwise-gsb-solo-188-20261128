"""Four-step phase-shifting fringe relief and independent long-period pair checks.

The four grayscale frames are ordered phase steps of one quarter cycle each.
With frames I1..I4 shifted by 0, pi/2, pi and 3pi/2, the in-phase quantity is
I1-I3 and the quadrature quantity is I4-I2; the argument of the pair is the
wrapped phase of the image point inside one fringe cycle.

Unwrapping is a two-dimensional graph problem.  Every four-neighbour edge of
measured points carries the signed wrapped change in cycles; edges of exactly
half a cycle have no direction evidence and are never used.  A spanning tree
rooted at the zero-height reference integrates one global height field, then
every original edge is checked against it: edges whose reading cannot coexist
with that field are cut, so every retained path from the reference gives the
same height.  Two integrations are offered, one minimising lost edges and one
locking the requested scribe line into a single walk.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, shortest_path

from .colour import rgb_luma
from .spatial import image_points
from .values import InputError, integer, member, rounded, sequence, value_range

PHASE_STEPS = 4
HALF_CYCLE = 0.5
HALF_EPSILON = 1e-9
RESIDUAL_TOLERANCE = 2e-3
LONG_PERIOD_RATIO = 3.0
PAIR_LIMIT_CYCLES = 1.25
SIGNING_TOLERANCE = 0.025
MAX_REPORT_BREAKS = 1200
PREVIEW_BREAKS = 40


@dataclass(frozen=True)
class FringePhase:
    phase: np.ndarray
    in_phase: np.ndarray
    quadrature: np.ndarray
    modulation: np.ndarray
    measured: np.ndarray


def _same_raster(frames):
    first = frames[0]
    for other in frames[1:]:
        if other.shape != first.shape:
            raise InputError("Choose four frames sharing the same detector raster.")
        if other.metadata.orientation != first.metadata.orientation:
            raise InputError("Choose four frames recorded with the same orientation.")
        if abs(other.metadata.mm_per_pixel / first.metadata.mm_per_pixel - 1.0) > 0.005:
            raise InputError("Choose four frames from the same calibrated camera position.")


def wrapped_phase(frames):
    """Return the wrapped phase in cycles plus the per-pixel evidence mask."""
    sequence(frames, "Phase-step frames", PHASE_STEPS, PHASE_STEPS)
    _same_raster(frames)
    lights = [rgb_luma(frame.rgb) for frame in frames]
    supported = np.logical_and.reduce([frame.valid for frame in frames])
    in_phase = lights[0] - lights[2]
    quadrature = lights[3] - lights[1]
    modulation = np.hypot(in_phase, quadrature)
    # A missing step or two identically zero quantities leaves the point out.
    measured = supported & (modulation > 0.0)
    phase = np.mod(np.arctan2(quadrature, in_phase) / (2.0 * np.pi), 1.0)
    return FringePhase(phase, in_phase, quadrature, modulation, measured)


def _wrap_cycle(delta):
    return np.mod(delta + HALF_CYCLE, 1.0) - HALF_CYCLE


def _rectangle_region(points, shape):
    corners = image_points(points, shape, "Screen rectangle", 2, 2)
    start = np.ceil(corners.min(axis=0)).astype(int)
    end = np.floor(corners.max(axis=0)).astype(int) + 1
    if np.any(start >= end):
        raise InputError("The screen rectangle does not cover a pixel centre.")
    height, width = shape
    col_start = int(np.clip(start[0], 0, width - 1))
    row_start = int(np.clip(start[1], 0, height - 1))
    col_end = int(np.clip(end[0], 1, width))
    row_end = int(np.clip(end[1], 1, height))
    region = np.zeros(shape, dtype=bool)
    region[row_start:row_end, col_start:col_end] = True
    bounds = [col_start, row_start, col_end - 1, row_end - 1]
    return region, bounds


def _reference_point(mark, region, measured):
    points = image_points([mark], measured.shape, "Zero-height reference", 1, 1)
    x, y = np.rint(points[0]).astype(int)
    if not region[y, x]:
        raise InputError("Place the zero-height reference inside the framed screen area.")
    if not measured[y, x]:
        raise InputError("The zero-height reference needs four usable fringe steps at that pixel.")
    return int(x), int(y)


def _edge_set(phase, measured):
    """Build every four-neighbour edge of measured points, split at half cycles."""
    height, width = measured.shape
    node_id = np.full(measured.shape, -1, dtype=np.int64)
    node_id[measured] = np.arange(int(measured.sum()), dtype=np.int64)

    horizontal = np.zeros((height, width - 1), dtype=bool)
    horizontal[:, :] = measured[:, :-1] & measured[:, 1:]
    hy, hx = np.nonzero(horizontal)
    u_h = node_id[hy, hx]
    v_h = node_id[hy, hx + 1]
    d_h = _wrap_cycle(phase[hy, hx + 1] - phase[hy, hx])
    coords_h = np.stack([hx, hy, hx + 1, hy], axis=1)

    vertical = np.zeros((height - 1, width), dtype=bool)
    vertical[:, :] = measured[:-1, :] & measured[1:, :]
    vy, vx = np.nonzero(vertical)
    u_v = node_id[vy, vx]
    v_v = node_id[vy + 1, vx]
    d_v = _wrap_cycle(phase[vy + 1, vx] - phase[vy, vx])
    coords_v = np.stack([vx, vy, vx, vy + 1], axis=1)

    u = np.concatenate([u_h, u_v])
    v = np.concatenate([v_h, v_v])
    delta = np.concatenate([d_h, d_v])
    coords = np.concatenate([coords_h, coords_v], axis=0)
    half_cycle = np.abs(delta) >= HALF_CYCLE - HALF_EPSILON
    return node_id, u[~half_cycle], v[~half_cycle], delta[~half_cycle], coords[~half_cycle], coords[half_cycle], delta[half_cycle]


def _increment_lookup(u, v, delta, node_count):
    """Sorted directed-edge keys and the wrapped increment for each direction."""
    keys = np.concatenate([u * node_count + v, v * node_count + u])
    values = np.concatenate([delta, -delta])
    order = np.argsort(keys)
    return keys[order], values[order]


def _integrate(node_count, u, v, delta, weights, reference_node):
    """Integrate one height field along a weighted spanning tree from the reference."""
    # A single upper-triangular entry per undirected edge: duplicated symmetric
    # entries corrupt minimum_spanning_tree's CSR output.
    low, high = np.minimum(u, v), np.maximum(u, v)
    graph = coo_matrix((weights, (low, high)), shape=(node_count, node_count)).tocsr()
    directed_tree = minimum_spanning_tree(graph)
    # minimum_spanning_tree keeps only the upper-triangular entry; the measured
    # graph is undirected, so mirror it before any traversal or component test.
    tree = (directed_tree + directed_tree.T).tocsr()
    component_labels = connected_components(tree, directed=False)[1]
    reference_component = component_labels[reference_node]

    distances, predecessors = shortest_path(
        tree, directed=False, unweighted=True, indices=reference_node, return_predecessors=True
    )
    reachable = np.isfinite(distances) & (component_labels == reference_component)

    # Vectorised parent-edge increments, then level-by-level integration so a
    # node is always filled from its parent one BFS level earlier.
    keys, values = _increment_lookup(u, v, delta, node_count)
    nodes = np.flatnonzero(reachable)
    parents = predecessors[nodes].astype(np.int64)
    lookup_keys = parents * node_count + nodes.astype(np.int64)
    positions = np.searchsorted(keys, lookup_keys)
    increments = values[positions]

    heights = np.full(node_count, np.nan, dtype=np.float64)
    heights[reference_node] = 0.0
    levels = distances[reachable].astype(np.int64)
    order = np.argsort(levels, kind="stable")
    sorted_nodes = nodes[order]
    sorted_parents = parents[order]
    sorted_increments = increments[order]
    sorted_levels = levels[order]
    # Process BFS levels 1 upward; level 0 is the reference already set to zero.
    boundaries = np.searchsorted(sorted_levels, np.arange(1, int(sorted_levels.max()) + 2))
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        heights[sorted_nodes[start:end]] = (
            heights[sorted_parents[start:end]] + sorted_increments[start:end]
        )
    return heights, reachable


def _edge_records(coords, delta, kind, limit):
    rows = []
    for (x1, y1, x2, y2), step in zip(coords[:limit], delta[:limit], strict=False):
        rows.append({
            "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
            "delta_cycles": rounded(float(step), 6), "kind": kind,
        })
    return rows


def _endpoint_mask(shape, coords):
    mask = np.zeros(shape, dtype=bool)
    if len(coords):
        mask[coords[:, 1], coords[:, 0]] = True
        mask[coords[:, 3], coords[:, 2]] = True
    return mask


def _canonical_keys(u, v, node_count):
    return np.minimum(u, v) * node_count + np.maximum(u, v)


def _line_edge_positions(axis, index, start, end):
    if axis == "vertical":
        return [(index, at, index, at + 1) for at in range(start, end)]
    return [(at, index, at + 1, index) for at in range(start, end)]


def _line_positions(axis, index, start, end):
    if axis == "vertical":
        return [(index, at) for at in range(start, end + 1)]
    return [(at, index) for at in range(start, end + 1)]


def _unwrapping_candidate(identifier, label, fringe, active, region, node_id, edges, reference_xy,
                          scribe, force_line, base_cut_keys=None):
    node_count = int(active.sum())
    u, v, delta, coords, ambiguous_coords, ambiguous_delta = edges
    # Shift every weight above zero: scipy's minimum_spanning_tree drops
    # zero-valued entries, which would silently fragment the measured grid.
    weights = np.abs(delta) + 1.0
    if force_line is not None and np.any(force_line):
        # Scribe edges keep the base shift while every other edge is pushed
        # higher, so Kruskal locks the line first without negative weights.
        weights = np.where(force_line, weights, weights + 1.0)

    reference_node = node_id[reference_xy[1], reference_xy[0]]
    heights, reachable_nodes = _integrate(node_count, u, v, delta, weights, reference_node)

    residual = heights[v] - heights[u] - delta
    conflicting = ~(np.isfinite(heights[u]) & np.isfinite(heights[v])) | (np.abs(residual) > RESIDUAL_TOLERANCE)
    cut_coords = coords[conflicting]
    cut_delta = delta[conflicting]
    cut_u, cut_v = u[conflicting], v[conflicting]

    height_plane = np.full(active.shape, np.nan, dtype=np.float64)
    measured_positions = np.nonzero(active)
    node_values = np.where(reachable_nodes, heights, np.nan)
    height_plane[measured_positions] = node_values
    support = np.isfinite(height_plane) & region

    cut_keys = _canonical_keys(cut_u, cut_v, node_count)
    if len(ambiguous_coords):
        ambiguous_a = node_id[ambiguous_coords[:, 1], ambiguous_coords[:, 0]]
        ambiguous_b = node_id[ambiguous_coords[:, 3], ambiguous_coords[:, 2]]
        ambiguous_keys = _canonical_keys(ambiguous_a, ambiguous_b, node_count)
    else:
        ambiguous_keys = np.array([], dtype=np.int64)

    segments, profile, fully_walkable, coverage = _scribe_report(
        scribe, node_id, active, height_plane, cut_keys, ambiguous_keys, node_count
    )

    retained_edges = int(len(delta) - len(cut_coords))
    summary = {
        "id": identifier, "label": label,
        "retained_edges": retained_edges,
        "cut_edges": int(len(cut_coords)),
        "half_cycle_edges": int(len(ambiguous_coords)),
        "reachable_pixels": int(reachable_nodes.sum()),
        "scribe_segments": len(segments),
        "scribe_fully_walkable": bool(fully_walkable),
        "scribe_coverage": rounded(coverage, 4),
        "preview_breaks": _edge_records(cut_coords, cut_delta, "conflict", PREVIEW_BREAKS),
    }
    if base_cut_keys is not None:
        extra = np.setdiff1d(cut_keys, base_cut_keys)
        summary["extra_cuts_vs_edge_candidate"] = int(len(extra))
    arrays = {
        "heights": height_plane, "support": support,
        "breaks": _endpoint_mask(active.shape, cut_coords),
        "ambiguous": _endpoint_mask(active.shape, ambiguous_coords),
        "cut_coords": cut_coords, "cut_delta": cut_delta,
        "ambiguous_coords": ambiguous_coords, "ambiguous_delta": ambiguous_delta,
        "segments": segments, "profile": profile, "cut_keys": cut_keys,
        "ambiguous_keys": ambiguous_keys, "summary": summary,
    }
    return arrays


def _scribe_report(scribe, node_id, measured, heights, cut_keys, ambiguous_keys, node_count):
    axis, index, start, end = scribe
    positions = _line_positions(axis, index, start, end)
    edge_positions = _line_edge_positions(axis, index, start, end)
    profile, segments = [], []
    current = []
    supported_count = 0
    for x, y in positions:
        usable = bool(measured[y, x]) and np.isfinite(heights[y, x])
        if usable:
            supported_count += 1
        current_entry = {
            "x": int(x), "y": int(y), "supported": bool(usable),
            "height_cycles": rounded(float(heights[y, x]), 6) if usable else None,
        }
        profile.append(current_entry)
        if usable:
            current.append(current_entry)
        elif current:
            segments.append(current)
            current = []
    if current:
        segments.append(current)

    edge_status = []
    for x1, y1, x2, y2 in edge_positions:
        a, b = int(node_id[y1, x1]), int(node_id[y2, x2])
        if a < 0 or b < 0:
            edge_status.append("missing")
            continue
        key = min(a, b) * node_count + max(a, b)
        if bool(np.isin(key, ambiguous_keys)):
            edge_status.append("half-cycle")
        elif bool(np.isin(key, cut_keys)):
            edge_status.append("cut")
        else:
            edge_status.append("retained")
    for entry, status in zip(profile, edge_status, strict=False):
        entry["edge_to_next"] = status

    fully_walkable = all(status == "retained" for status in edge_status) and all(
        item["supported"] for item in profile
    )
    coverage = supported_count / len(profile) if profile else 0.0
    segment_rows = [
        {"start_x": int(segment[0]["x"]), "start_y": int(segment[0]["y"]),
         "end_x": int(segment[-1]["x"]), "end_y": int(segment[-1]["y"]),
         "pixels": len(segment)}
        for segment in segments
    ]
    return segment_rows, profile, fully_walkable, coverage


def fringe_relief(frames, params):
    """Phase-shift wrapped phase, global reference unwrapping and scribe report."""
    fringe = wrapped_phase(frames)
    shape = fringe.measured.shape
    raw_points = params.get("points")
    points = sequence(raw_points, "Screen rectangle and reference marks", 3, 3) if raw_points is not None else None
    if points is None:
        raise InputError("Mark two screen-area corners and the zero-height reference point.")
    region, bounds = _rectangle_region(points[:2], shape)
    reference_xy = _reference_point(points[2], region, fringe.measured)
    # The graph is built only inside the framed screen area; nothing outside
    # the rectangle can be reached from the reference.
    active = fringe.measured & region
    if int(active.sum()) < 2:
        raise InputError("The framed screen area needs at least two measured fringe pixels.")

    axis = member(params.get("line_axis", "vertical"), ("vertical", "horizontal"), "Scribe line direction")
    left, top, right, bottom = bounds
    if axis == "vertical":
        index = integer(params.get("line_index", reference_xy[0]), "Scribe column", left, right)
        scribe = (axis, index, top, bottom)
    else:
        index = integer(params.get("line_index", reference_xy[1]), "Scribe row", top, bottom)
        scribe = (axis, index, left, right)

    node_id, u, v, delta, coords, ambiguous_coords, ambiguous_delta = _edge_set(fringe.phase, active)
    edges = (u, v, delta, coords, ambiguous_coords, ambiguous_delta)

    # Edges lying exactly on the requested raw-image scribe line.  The mask is
    # built from the filtered edge coordinates, so half-cycle exclusions cannot
    # shift it out of alignment with the edge arrays.
    axis, index = scribe[0], scribe[1]
    if axis == "vertical":
        force_line = (coords[:, 0] == index) & (coords[:, 2] == index)
    else:
        force_line = (coords[:, 1] == index) & (coords[:, 3] == index)

    edge_candidate = _unwrapping_candidate(
        "edge", "Keep the most original edges", fringe, active, region, node_id, edges,
        reference_xy, scribe, None,
    )
    line_candidate = _unwrapping_candidate(
        "line", "Keep the scribe line walkable", fringe, active, region, node_id, edges,
        reference_xy, scribe, force_line, base_cut_keys=edge_candidate["cut_keys"],
    )

    choice = member(params.get("unwrapping_choice", "edge"), ("edge", "line"), "Unwrapping candidate")
    chosen = edge_candidate if choice == "edge" else line_candidate
    other = line_candidate if choice == "edge" else edge_candidate

    path_mask = np.zeros(shape, dtype=bool)
    for x, y in _line_positions(*scribe):
        if chosen["support"][y, x]:
            path_mask[y, x] = True
    selection = np.zeros(shape, dtype=bool)
    selection[reference_xy[1], reference_xy[0]] = True

    break_rows = _edge_records(chosen["cut_coords"], chosen["cut_delta"], "conflict", MAX_REPORT_BREAKS)
    break_rows += _edge_records(
        chosen["ambiguous_coords"], chosen["ambiguous_delta"], "half-cycle",
        max(0, MAX_REPORT_BREAKS - len(break_rows)),
    )
    statistics = {
        "framed_pixels": int(region.sum()),
        "measured_pixels": int(active.sum()),
        "reachable_pixels": chosen["summary"]["reachable_pixels"],
        "retained_edges": chosen["summary"]["retained_edges"],
        "cut_edges": chosen["summary"]["cut_edges"],
        "half_cycle_edges": chosen["summary"]["half_cycle_edges"],
        "scribe_fully_walkable": chosen["summary"]["scribe_fully_walkable"],
        "scribe_coverage": chosen["summary"]["scribe_coverage"],
        "saved_candidate": choice,
    }
    report = {
        "title": "Phase-shift fringe relief",
        "statistics": statistics,
        "reference_point": {"x": reference_xy[0], "y": reference_xy[1]},
        "screen_rectangle_xyxy": bounds,
        "scribe_line": {"direction": axis, "index": index,
                        "start_x": scribe[2], "start_y": scribe[3]},
        "candidates": [edge_candidate["summary"], line_candidate["summary"]],
        "scribe_segments": chosen["segments"],
        "scribe_profile": chosen["profile"],
        "break_edges": break_rows,
        "break_edge_count": int(len(chosen["cut_coords"]) + len(chosen["ambiguous_coords"])),
        "discarded_candidate_breaks": other["summary"]["preview_breaks"],
        "legend": (
            "Heights are unwrapped phase in original fringe cycles, anchored at the zero-height reference. "
            "Edges of less than half a cycle join neighbouring points; exact half-cycle edges have no direction "
            "evidence and conflicting readings are cut so every retained path from the reference agrees. "
            "The two candidates trade retained edges against one continuous scribe-line walk."
        ),
    }
    arrays = {
        "main": chosen["heights"].astype(np.float64),
        "support": chosen["support"],
        "breaks": chosen["breaks"],
        "ambiguous": chosen["ambiguous"],
        "path": path_mask,
        "selection": selection,
        "wrapped": np.where(active, fringe.phase, np.nan),
        "modulation": np.where(active, fringe.modulation, np.nan),
    }
    return report, arrays


def _pair_points(markers, shape):
    points = image_points(markers, shape, "Checked pair", 2, 2)
    coords = np.rint(points).astype(int)
    if abs(int(coords[0, 0]) - int(coords[1, 0])) + abs(int(coords[0, 1]) - int(coords[1, 1])) != 1:
        raise InputError("Choose two four-neighbour adjacent pixels for the pair check.")
    return (int(coords[0, 0]), int(coords[0, 1])), (int(coords[1, 0]), int(coords[1, 1]))


def _fringe_finding(store, parent_id):
    result = store.find_result(parent_id)
    if result.operation != "fringe-relief":
        raise InputError("Choose a saved phase-shift fringe relief finding.")
    arrays = store.load_result_arrays(result)
    sources = [store.find_capture(capture_id, result.workspace_id) for capture_id in result.captures]
    return result, arrays, sources


def pair_check(store, frames, params):
    """Cancel the repeat set's common start phase at two endpoints and sign the pair."""
    parent_id = params.get("parent_finding")
    if not isinstance(parent_id, str) or not parent_id:
        raise InputError("Choose the saved fringe relief finding this pair belongs to.")
    result, saved_arrays, sources = _fringe_finding(store, parent_id)
    new_shape = frames[0].shape if frames else None
    if new_shape is None or saved_arrays["main"].shape != new_shape:
        raise InputError("The repeat frames must share the saved finding's detector raster.")
    _same_raster(frames)
    reference = sources[0]
    if reference.measurement.orientation != frames[0].metadata.orientation or abs(
        reference.measurement.mm_per_pixel / frames[0].metadata.mm_per_pixel - 1.0
    ) > 0.005:
        raise InputError("The repeat set must repeat the original camera position, orientation and spacing.")

    ratio = value_range(params.get("period_ratio", LONG_PERIOD_RATIO), "Long-period ratio", 1.0, 12.0)
    (x1, y1), (x2, y2) = _pair_points(params.get("markers"), new_shape)
    repeat = wrapped_phase(frames)

    endpoint_rows = []
    for x, y in ((x1, y1), (x2, y2)):
        endpoint_rows.append({
            "x": x, "y": y, "fringe_present": bool(repeat.measured[y, x]),
            "in_phase": rounded(float(repeat.in_phase[y, x]), 6) if repeat.measured[y, x] else None,
            "quadrature": rounded(float(repeat.quadrature[y, x]), 6) if repeat.measured[y, x] else None,
            "wrapped_long_cycles": rounded(float(repeat.phase[y, x]), 6) if repeat.measured[y, x] else None,
        })
    saved_support = saved_arrays["support"].astype(bool)
    saved_heights = saved_arrays["main"]
    pending_reason = None
    if not repeat.measured[y1, x1] or not repeat.measured[y2, x2]:
        missing = (x1, y1) if not repeat.measured[y1, x1] else (x2, y2)
        pending_reason = f"The repeat set has no fringe reading at pixel {missing}; await a retake."
    elif not saved_support[y1, x1] or not saved_support[y2, x2]:
        missing = (x1, y1) if not saved_support[y1, x1] else (x2, y2)
        pending_reason = f"The saved relief has no reference-reachable height at pixel {missing}."

    stored_delta = float(saved_heights[y2, x2] - saved_heights[y1, x1])
    if pending_reason is None:
        long_delta = _wrap_cycle(float(repeat.phase[y2, x2] - repeat.phase[y1, x1]))
        observed_delta = ratio * long_delta
        difference = abs(observed_delta - stored_delta)
        # A full reading that violates either the pair premise or the saved
        # difference is a measured exclusion; only missing evidence stays pending.
        signed = difference <= SIGNING_TOLERANCE and abs(observed_delta) <= PAIR_LIMIT_CYCLES
    else:
        long_delta = observed_delta = difference = None
        signed = False

    if pending_reason is not None:
        status, reason = "pending", pending_reason
        usable = False
    elif signed:
        status, reason = "signed", (
            f"Repeat and saved height differences agree within {SIGNING_TOLERANCE:g} original fringe cycles."
        )
        usable = True
    elif abs(observed_delta) > PAIR_LIMIT_CYCLES:
        status, reason = "rejected", (
            f"Measured exclusion: the repeat difference is {observed_delta:.4f} original cycles, beyond the "
            f"{PAIR_LIMIT_CYCLES:g} cycle pair premise."
        )
        usable = False
    else:
        status, reason = "rejected", (
            f"Measured exclusion: repeat difference {observed_delta:.4f} versus saved {stored_delta:.4f} "
            f"original cycles differ by {difference:.4f}, more than {SIGNING_TOLERANCE:g}."
        )
        usable = False

    saved_edge = "retained"
    stored_wrapped = saved_arrays.get("wrapped")
    endpoints_finite = all(np.isfinite(saved_heights[y, x]) for x, y in ((x1, y1), (x2, y2)))
    if stored_wrapped is not None and all(np.isfinite(stored_wrapped[y, x]) for x, y in ((x1, y1), (x2, y2))):
        wrapped_change = _wrap_cycle(float(stored_wrapped[y2, x2] - stored_wrapped[y1, x1]))
        if abs(wrapped_change) >= HALF_CYCLE - HALF_EPSILON:
            saved_edge = "half-cycle"
        elif endpoints_finite:
            # Compare the raw integrated difference with the wrapped edge
            # reading without wrapping: a whole-cycle slip is a real conflict.
            height_change = float(saved_heights[y2, x2] - saved_heights[y1, x1])
            if abs(height_change - wrapped_change) > RESIDUAL_TOLERANCE:
                saved_edge = "cut"

    main = np.full(new_shape, np.nan, dtype=np.float64)
    support = np.zeros(new_shape, dtype=bool)
    selection = np.zeros(new_shape, dtype=bool)
    if observed_delta is not None:
        main[y1, x1] = main[y2, x2] = observed_delta
    support[y1, x1] = support[y2, x2] = True
    selection[y1, x1] = selection[y2, x2] = True

    report = {
        "title": "Long-period fringe pair check",
        "statistics": {
            "period_ratio": ratio,
            "wrapped_long_difference_cycles": rounded(long_delta, 6) if long_delta is not None else None,
            "saved_difference_cycles": rounded(stored_delta, 6) if np.isfinite(stored_delta) else None,
            "repeat_difference_cycles": rounded(observed_delta, 6) if observed_delta is not None else None,
            "difference_margin_cycles": rounded(difference, 6) if difference is not None else None,
            "signing_tolerance_cycles": SIGNING_TOLERANCE,
            "pair_limit_cycles": PAIR_LIMIT_CYCLES,
            "saved_edge": saved_edge,
        },
        "decision": {"usable": usable, "status": status, "reason": reason},
        "parent_finding": {"id": result.id, "fingerprint": result.fingerprint},
        "pair": [{"x": x1, "y": y1}, {"x": x2, "y": y2}],
        "endpoint_readings": endpoint_rows,
        "legend": (
            f"The repeat fringe spans {ratio:g} original cycles per repeat cycle. Subtracting the two endpoint "
            "wrapped readings cancels this set's common start phase; under the 1.25-cycle pair premise it is "
            "unambiguous. Only this pair's evidence is recorded; every other saved break stays untouched."
        ),
    }
    arrays = {"main": main, "support": support, "selection": selection}
    return report, arrays
