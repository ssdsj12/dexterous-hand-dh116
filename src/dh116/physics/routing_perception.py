"""Calibrated stereo measurements for the routing task."""

from collections import Counter, deque
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import cv2
import numpy as np
from scipy.ndimage import convolve1d
from scipy.optimize import least_squares
from scipy.signal import savgol_coeffs, savgol_filter
from scipy.special import expit

from dh116.physics.bore import BoreSpec
from dh116.physics.stereo_match import wire_colour_mask
from dh116.physics.vision import StereoCalibration, rectify_rgb


# Order on the bore entry plane: +across, -across, +up, -up.
BORE_MARKER_COLORS = (
    (0.06, 0.95, 0.06),
    (0.06, 0.10, 0.95),
    (0.95, 0.06, 0.95),
    (0.06, 0.95, 0.95),
)
BORE_EXIT_MARKER_COLOR = (0.96, 0.04, 0.04)
PEG_MARKER_COLOR = (0.95, 0.95, 0.05)
PEG_MARKER_HEIGHT_M = 0.026
BORE_MARKER_RADIUS_M = 0.019
_MARKER_OFFSETS = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])


def bore_marker_centers(bore: BoreSpec, *, radius_m: float = BORE_MARKER_RADIUS_M) -> np.ndarray:
    """Place appearance-only markers around the upstream bore face."""
    across, forward, up = bore.frame.T
    entry = np.asarray(bore.center_m) - 0.5 * bore.axial_thickness_m * forward
    return entry + radius_m * (_MARKER_OFFSETS @ np.stack((across, up)))


def bore_exit_marker_center(bore: BoreSpec) -> np.ndarray:
    across, forward, up = bore.frame.T
    return np.asarray(bore.center_m) + 0.5 * bore.axial_thickness_m * forward + 0.017 * (across + up)


def peg_marker_centers(peg) -> np.ndarray:
    return np.asarray(peg.center_m) + np.array([
        [-peg.half_length_m, 0., PEG_MARKER_HEIGHT_M],
        [peg.half_length_m, 0., PEG_MARKER_HEIGHT_M],
    ])


@dataclass(frozen=True)
class BoreFitPrior:
    """Fixed board lattice, marker layout and the bore forward hemisphere."""

    slot: str
    grid_origin_m: tuple[float, float, float]
    grid_spacing_m: float = 0.05
    axial_thickness_m: float = 0.004
    forward_hint_xyz: tuple[float, float, float] = (0., 1., 0.)
    markers_radius_m: float = BORE_MARKER_RADIUS_M
    board_normal_xyz: tuple[float, float, float] = (1., 0., 0.)
    grid_axes_xyz: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0., 1., 0.), (0., 0., 1.),
    )

    marker_search_half_extent_m: tuple[float, float, float] | None = None
    measure_thickness: bool = False

    def __post_init__(self):
        origin = np.asarray(self.grid_origin_m, dtype=float)
        axes = np.asarray(self.grid_axes_xyz, dtype=float)
        hint = np.asarray(self.forward_hint_xyz, dtype=float)
        normal = np.asarray(self.board_normal_xyz, dtype=float)
        scales = np.asarray((self.grid_spacing_m, self.axial_thickness_m, self.markers_radius_m))
        if (
            not self.slot or origin.shape != (3,) or axes.shape != (2, 3) or hint.shape != (3,)
            or normal.shape != (3,) or not np.isfinite(normal).all()
            or not np.isfinite(origin).all() or not np.isfinite(hint).all()
            or not np.isfinite(scales).all() or np.any(scales <= 0)
            or not np.allclose(axes @ axes.T, np.eye(2)) or np.linalg.norm(hint) < 1e-9
            or np.linalg.norm(np.cross(normal, hint)) < 1e-9
        ):
            raise ValueError('invalid routing bore fit prior')
        if self.marker_search_half_extent_m is not None:
            extent = np.asarray(self.marker_search_half_extent_m, dtype=float)
            if extent.shape != (3,) or not np.isfinite(extent).all() or np.any(extent <= 0):
                raise ValueError('invalid XYZ marker search half extent')


@dataclass(frozen=True)
class RoutingWireEstimate:
    """Ordered centerline fragments and extension supported by both tip silhouettes."""

    points_m: np.ndarray
    segment_ids: np.ndarray
    visible_length_m: float
    tip_m: np.ndarray | None
    tip_tangent_xyz: np.ndarray | None
    valid: bool
    tip_valid: bool
    confidence: float
    occluded: bool
    fov_clipped: bool
    reason: str
    matched_fraction: float
    tip_source: str = 'measured'
    tip_confidence: float | None = None
    tip_rejection: str | None = None
    source: str = 'bilateral_orange_silhouette_epipolar_matching'

    def as_dict(self):
        return dict(
            points_m=self.points_m.tolist(), segment_ids=self.segment_ids.tolist(),
            visible_length_m=self.visible_length_m,
            tip_m=None if self.tip_m is None else self.tip_m.tolist(),
            tip_tangent_xyz=None if self.tip_tangent_xyz is None else self.tip_tangent_xyz.tolist(),
            valid=self.valid, tip_valid=self.tip_valid, confidence=self.confidence,
            occluded=self.occluded, fov_clipped=self.fov_clipped, reason=self.reason,
            matched_fraction=self.matched_fraction,
            tip_source=self.tip_source if self.tip_valid else 'unavailable',
            tip_confidence=(self.confidence if self.tip_confidence is None else self.tip_confidence)
            if self.tip_valid else 0.,
            tip_rejection=self.tip_rejection,
            source=self.source,
        )


@dataclass(frozen=True)
class RoutingBoreEstimate:
    """Raw continuous marker fit, with a separately classified board cell."""

    slot: str
    center_m: np.ndarray | None = None
    axis_xyz: np.ndarray | None = None
    entry_m: np.ndarray | None = None
    valid: bool = False
    confidence: float = 0.
    grid_cell: tuple[int, int] | None = None
    grid_residual_m: float | None = None
    reprojection_rms_px: float | None = None
    reason: str = 'markers_not_observed'
    fov_clipped: bool = False
    occluded: bool = False
    source: str = 'bilateral_colored_bore_face_marker_reprojection'
    temporal_samples: int = 0
    validation: str = 'raw'
    axial_thickness_m: float | None = None
    axis_source: str | None = None
    stereo_support: float | None = None

    def as_dict(self):
        return dict(
            slot=self.slot,
            center_m=None if self.center_m is None else self.center_m.tolist(),
            axis_xyz=None if self.axis_xyz is None else self.axis_xyz.tolist(),
            entry_m=None if self.entry_m is None else self.entry_m.tolist(),
            axial_thickness_m=self.axial_thickness_m,
            valid=self.valid, confidence=self.confidence, grid_cell=self.grid_cell,
            grid_residual_m=self.grid_residual_m, reprojection_rms_px=self.reprojection_rms_px,
            reason=self.reason, fov_clipped=self.fov_clipped, occluded=self.occluded,
            source=self.source, temporal_samples=self.temporal_samples, validation=self.validation,
            **({'axis_source': self.axis_source} if self.axis_source is not None else {}),
        )


@dataclass(frozen=True)
class RoutingPegEstimate:
    endpoints_m: np.ndarray | None = None
    axis_xyz: np.ndarray | None = None
    valid: bool = False
    temporal_samples: int = 0
    reason: str = 'peg_markers_not_observed'
    confidence: float = 0.
    epipolar_error_px: float | None = None
    stereo_support: float | None = None

    @property
    def center_m(self):
        return None if self.endpoints_m is None else self.endpoints_m.mean(axis=0)

    @property
    def length_m(self):
        return None if self.endpoints_m is None else float(np.linalg.norm(self.endpoints_m[1] - self.endpoints_m[0]))

    def as_dict(self):
        return dict(valid=self.valid, reason=self.reason, temporal_samples=self.temporal_samples,
                    center_m=None if self.center_m is None else self.center_m.tolist(),
                    endpoints_m=None if self.endpoints_m is None else self.endpoints_m.tolist(),
                    axis_xyz=None if self.axis_xyz is None else self.axis_xyz.tolist(), length_m=self.length_m)


@dataclass(frozen=True)
class RoutingStereoEstimate:
    wire: RoutingWireEstimate
    bores: tuple[RoutingBoreEstimate, ...]
    calibration_sha256: str
    peg: RoutingPegEstimate | None = None
    inference_calibration_sha256: str | None = None
    view_depth_axis_xyz: np.ndarray | None = None
    view_origin_xyz: np.ndarray | None = None
    landmark_instances: dict | None = None

    def as_dict(self):
        return dict(wire=self.wire.as_dict(), bores=[bore.as_dict() for bore in self.bores],
                    calibration_sha256=self.calibration_sha256,
                    peg=None if self.peg is None else self.peg.as_dict(),
                    **({'inference_calibration_sha256': self.inference_calibration_sha256}
                       if self.inference_calibration_sha256 is not None else {}),
                    **({'landmark_instances': self.landmark_instances} if self.landmark_instances else {}))


class _RectifiedPair:
    def __init__(self, calibration, workspace_bounds=None):
        self.k = calibration.K_left.numpy()
        self.inverse_k = np.linalg.inv(self.k)
        self.poses = (calibration.T_world_left.numpy(), calibration.T_world_right.numpy())
        self.focal_baseline = self.k[0, 0] * calibration.baseline_m
        self.workspace_bounds = workspace_bounds

    def in_workspace(self, points):
        if self.workspace_bounds is None:
            return np.ones(len(points), dtype=bool)
        lower, upper = self.workspace_bounds
        return np.all((points >= lower) & (points <= upper), axis=1)

    def workspace_masks(self, height, width):
        if self.workspace_bounds is None:
            return None
        corners = np.asarray(list(product(*zip(*self.workspace_bounds, strict=True))))
        if any(np.any((corners - pose[:3, 3]) @ pose[:3, 2] <= 0.) for pose in self.poses):
            raise ValueError('routing work volume must be in front of the calibrated cameras')
        masks = []
        for projected in self.project(corners):
            pixels = np.rint(projected).astype(np.int32)
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(pixels), 1)
            masks.append(mask.astype(bool))
        return tuple(masks)

    def triangulate(self, left, right):
        depth = self.focal_baseline / (left[:, 0] - right[:, 0])
        uv = (left + right) * 0.5
        uv[:, 0] = left[:, 0]
        optical = np.column_stack((uv, np.ones(len(uv)))) @ self.inverse_k.T
        pose = self.poses[0]
        return (optical * depth[:, None]) @ pose[:3, :3].T + pose[:3, 3]

    def project(self, points):
        pixels = []
        for pose in self.poses:
            optical = (points - pose[:3, 3]) @ pose[:3, :3]
            pixels.append((optical @ self.k.T)[:, :2] / optical[:, 2:])
        return np.stack(pixels)


def _components(mask):
    """Label only the foreground bounding rectangle and return its image offset."""
    binary = mask.astype(np.uint8)
    x, y, width, height = cv2.boundingRect(binary)
    if width == 0:
        return (x, y), np.empty((0, 0), dtype=np.int32), np.empty((0, 5), dtype=np.int32)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary[y:y + height, x:x + width], connectivity=8,
    )
    return (x, y), labels, stats


def _marker_pixels(image, supported):
    """Read one connected component per marker color; refuse competing blobs."""
    red, green, blue = np.moveaxis(image, -1, 0)
    chroma = (
        green - np.maximum(red, blue),
        blue - np.maximum(red, green),
        np.minimum(red, blue) - green,
        np.minimum(green, blue) - red,
    )
    points = []
    clipped = False
    for score in chroma:
        (x0, y0), _, stats = _components((score > 0.14) & supported)
        ids = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 2) + 1
        if len(ids) != 1:
            return None, clipped, 'ambiguous_markers' if len(ids) else 'markers_not_observed'
        marker_id = ids[0]
        x, y, width, height, area = stats[marker_id]
        x, y = x + x0, y + y0
        x_start, y_start = max(x - 1, 0), max(y - 1, 0)
        xs, ys = slice(x_start, x + width + 1), slice(y_start, y + height + 1)
        clipped |= (
            x == 0 or y == 0 or x + width == score.shape[1] or y + height == score.shape[0]
            or not supported[ys, xs].all()
        )
        # Reject larger colored scene surfaces as marker evidence.
        if width > 24 or height > 24 or area > 250:
            return None, clipped, 'ambiguous_markers'
        # Chroma in an antialiased fringe gives subpixel information discarded by the mask.
        weights = np.maximum(score[ys, xs] - 0.025, 0.0)
        rr, cc = np.indices(weights.shape)
        points.append((
            x_start + 0.5 + np.average(cc, weights=weights),
            y_start + 0.5 + np.average(rr, weights=weights),
        ))
    return np.asarray(points), clipped, 'observed'


def _colored_tag_pixels(image, valid, *, yellow, count):
    r, g, b = np.moveaxis(image, -1, 0)
    score = np.minimum(r, g) - b if yellow else r - np.maximum(g, b)
    mask = (score > 0.23) & valid
    mask &= (np.abs(r - g) < 0.18) if yellow else (g < 0.42)
    (x0, y0), _, stats = _components(mask)
    ids = [i for i, (_, _, w, h, area) in enumerate(stats) if i and 2 <= area <= 220 and max(w, h) <= 20]
    if len(ids) != count:
        return None
    points = []
    for i in ids:
        x, y, w, h, _ = stats[i]
        x, y = x + x0, y + y0
        x0_patch, y0_patch = max(x - 1, 0), max(y - 1, 0)
        roi = np.s_[y0_patch:y + h + 1, x0_patch:x + w + 1]
        weights = np.maximum(score[roi] - 0.07, 0.) * valid[roi]
        rr, cc = np.indices(weights.shape)
        points.append((x0_patch + .5 + np.average(cc, weights=weights),
                       y0_patch + .5 + np.average(rr, weights=weights)))
    return np.asarray(points)


def _triangulate_tags(images, masks, pair, near_m, far_m, *, yellow, count):
    points = [_colored_tag_pixels(image, valid, yellow=yellow, count=count)
              for image, valid in zip(images, masks, strict=True)]
    if any(p is None for p in points):
        return None, None
    left, right = points
    matches = []
    orders = [right] if count == 1 else [right, right[::-1]]
    for match in orders:
        disparity = left[:, 0] - match[:, 0]
        vertical = np.abs(left[:, 1] - match[:, 1])
        if (np.any(vertical > 1.8) or np.any(disparity < pair.focal_baseline / far_m)
                or np.any(disparity > pair.focal_baseline / near_m)):
            continue
        xyz = pair.triangulate(left, match)
        if pair.in_workspace(xyz).all():
            matches.append((float(np.square(vertical).sum()), xyz, np.stack((left, match))))
    return min(matches, key=lambda row: row[0])[1:] if matches else (None, None)


def _fit_peg(images, masks, pair, near_m, far_m):
    endpoints, _ = _triangulate_tags(images, masks, pair, near_m, far_m, yellow=True, count=2)
    if endpoints is None:
        return RoutingPegEstimate()
    endpoints = endpoints[np.argsort(endpoints[:, 0])]
    direction = endpoints[1] - endpoints[0]
    length = np.linalg.norm(direction)
    if not .05 <= length <= .155 or direction[0] < .9 * length:
        return RoutingPegEstimate(reason='peg_marker_geometry_inconsistent')
    endpoints[:, 2] -= PEG_MARKER_HEIGHT_M
    return RoutingPegEstimate(endpoints, direction / length, True, reason='ok')


def _fit_bore(images, masks, pair, prior, near_m, far_m):
    observed = [_marker_pixels(image, mask) for image, mask in zip(images, masks)]
    clipped = any(row[1] for row in observed)
    if clipped or any(row[0] is None for row in observed):
        reason = 'markers_fov_clipped' if clipped else next(row[2] for row in observed if row[0] is None)
        return RoutingBoreEstimate(prior.slot, reason=reason, fov_clipped=clipped,
                                   occluded=reason == 'markers_not_observed')
    pixels = np.stack([row[0] for row in observed])
    left, right = pixels
    disparity = left[:, 0] - right[:, 0]
    if (
        np.any(np.abs(left[:, 1] - right[:, 1]) > 2.0)
        or np.any(disparity < pair.focal_baseline / far_m)
        or np.any(disparity > pair.focal_baseline / near_m)
    ):
        return RoutingBoreEstimate(prior.slot, reason='invalid_marker_correspondences')

    xyz = pair.triangulate(left, right)
    initial_center = xyz.mean(axis=0)
    hint = np.asarray(prior.forward_hint_xyz, dtype=float)
    hint /= np.linalg.norm(hint)
    normal = np.asarray(prior.board_normal_xyz, dtype=float)
    normal /= np.linalg.norm(normal)
    tilt_first = np.cross(normal, hint)
    tilt_first /= np.linalg.norm(tilt_first)
    basis = np.stack((tilt_first, np.cross(hint, tilt_first)))
    guess = np.cross(xyz[2] - xyz[3], xyz[0] - xyz[1])
    guess /= np.linalg.norm(guess).clip(1e-9)
    tilt = basis @ guess / max(0.2, float(hint @ guess))

    def direction(tilt):
        forward = hint + tilt @ basis
        return forward / np.linalg.norm(forward)

    def residual(x):
        axis = direction(x[3:])
        across = normal - (normal @ axis) * axis
        across /= np.linalg.norm(across)
        up = np.cross(across, axis)
        positions = x[:3] + prior.markers_radius_m * (_MARKER_OFFSETS @ np.stack((across, up)))
        return (pair.project(positions) - pixels).ravel()

    fit = least_squares(
        residual, np.r_[initial_center, tilt],
        loss='soft_l1', f_scale=0.6, max_nfev=60,
    )
    axis = direction(fit.x[3:])
    reprojection = float(np.sqrt(np.mean(fit.fun**2)))
    max_error = float(np.linalg.norm(fit.fun.reshape(2, 4, 2), axis=-1).max())
    if not fit.success or reprojection > 1.0 or max_error > 2.0 or axis @ hint < 0.35:
        return RoutingBoreEstimate(prior.slot, reason='inconsistent_bore_pose',
                                   reprojection_rms_px=reprojection)

    entry = fit.x[:3]
    thickness = prior.axial_thickness_m
    if prior.measure_thickness:
        exit_tag, exit_pixels = _triangulate_tags(images, masks, pair, near_m, far_m, yellow=False, count=1)
        if exit_tag is None:
            return RoutingBoreEstimate(prior.slot, reason='exit_tag_not_observed', occluded=True)
        across = normal - (normal @ axis) * axis
        across /= np.linalg.norm(across)
        up = np.cross(across, axis)
        exit_origin = entry + .017 * (across + up)
        projection = pair.project(np.stack((exit_origin, exit_origin + .008 * axis)))
        origin_px, span_px = projection[:, 0], projection[:, 1] - projection[:, 0]
        span_norm = np.square(span_px).sum()
        if span_norm < .25:
            thickness = float((exit_tag[0] - exit_origin) @ axis)
        else:
            thickness = .008 * float(np.sum(span_px * (exit_pixels[:, 0] - origin_px)) / span_norm)
        exit_residual = pair.project((exit_origin + thickness * axis)[None]) - exit_pixels
        if not .001 <= thickness <= .017 or np.linalg.norm(exit_residual) > 2.5:
            return RoutingBoreEstimate(prior.slot, reason='exit_tag_geometry_inconsistent')
    center = entry + 0.5 * thickness * axis
    if not pair.in_workspace(center[None])[0]:
        return RoutingBoreEstimate(prior.slot, reason='bore_outside_work_volume')
    grid_m = np.asarray(prior.grid_axes_xyz) @ (center - prior.grid_origin_m)
    spacing = prior.grid_spacing_m
    cell = np.round(grid_m / spacing).astype(int)
    offsets = np.abs(grid_m - cell * spacing)
    grid_clear = bool(np.all(offsets < 0.4 * spacing))
    confidence = float(np.clip(1 - reprojection, 0., 1.))
    return RoutingBoreEstimate(
        prior.slot, center_m=center, axis_xyz=axis, entry_m=entry, valid=True,
        confidence=confidence, grid_cell=tuple(map(int, cell)) if grid_clear else None,
        grid_residual_m=float(np.linalg.norm(offsets)), reprojection_rms_px=reprojection,
        reason='ok' if grid_clear else 'ambiguous_grid_cell',
        axial_thickness_m=thickness if prior.measure_thickness else None,
    )


@lru_cache(maxsize=16)
def _routing_savgol_operator(window, order):
    edge = window // 2
    response = savgol_filter(np.eye(window), window, order, axis=0)
    return savgol_coeffs(window, order), response[:edge], response[-edge:]

def _routing_savgol(values, window, order, *, axis=0):
    data = np.moveaxis(np.asarray(values), axis, 0)
    coeffs, left, right = _routing_savgol_operator(window, order)
    smoothed = convolve1d(data, coeffs, axis=0, mode='constant')
    smoothed[:len(left)] = left @ data[:window]
    smoothed[-len(right):] = right @ data[-window:]
    return np.moveaxis(smoothed, 0, axis)

@dataclass(frozen=True)
class _WireTrace:
    points_px: np.ndarray
    fov_clipped: bool
    end_clipped: bool


def _wire_traces(mask, supported, max_width_px, *, contour=None):
    """Extract one medial sample per column of each visible, unbranched ribbon."""
    (x0, y0), labels, stats = _components(mask & supported)
    traces = []
    for index, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        if width < 6 or area < 12:
            continue
        rows, columns = np.nonzero(labels[y:y + height, x:x + width] == index)
        counts = np.bincount(columns, minlength=width)
        low = np.full(width, height)
        high = np.full(width, -1)
        np.minimum.at(low, columns, rows)
        np.maximum.at(high, columns, rows)
        thickness = high - low + 1
        clean = np.flatnonzero((counts == thickness) & (thickness <= max_width_px))
        for run in np.split(clean, np.flatnonzero(np.diff(clean) > 1) + 1):
            if len(run) < 6:
                continue
            u = x0 + x + run
            lo, hi = y0 + y + low[run], y0 + y + high[run]
            # Camera pixel-coordinate convention places pixel centers at index + 0.5.
            v = 0.5 * (lo + hi) + 0.5
            if contour is not None:
                above = np.maximum(lo - 1, 0)
                below = np.minimum(hi + 1, mask.shape[0] - 1)
                outer_lo, inner_lo = contour[above, u], contour[lo, u]
                outer_hi, inner_hi = contour[below, u], contour[hi, u]
                span_lo, span_hi = inner_lo - outer_lo, inner_hi - outer_hi
                bounded = (outer_lo < 0.) & (outer_hi < 0.) & supported[above, u] & supported[below, u]
                edge_lo = np.divide(-outer_lo, span_lo, out=np.full_like(outer_lo, .5), where=span_lo > 1e-7)
                edge_hi = np.divide(-outer_hi, span_hi, out=np.full_like(outer_hi, .5), where=span_hi > 1e-7)
                v += np.where(bounded, .5 * (edge_lo - edge_hi), 0.)
            window = min(19, len(v) if len(v) % 2 else len(v) - 1)
            v = _routing_savgol(v, window, 2)
            left = np.maximum(u - 1, 0)
            right = np.minimum(u + 1, mask.shape[1] - 1)
            top = np.maximum(lo - 1, 0)
            bottom = np.minimum(hi + 1, mask.shape[0] - 1)
            clipped = (
                (u == 0) | (u == mask.shape[1] - 1) | (lo == 0) | (hi == mask.shape[0] - 1)
                | ~supported[top, u] | ~supported[bottom, u]
                | ~supported[np.floor(v).astype(int).clip(0, mask.shape[0] - 1), left]
                | ~supported[np.floor(v).astype(int).clip(0, mask.shape[0] - 1), right]
            )
            traces.append(_WireTrace(
                np.column_stack((u + 0.5, v)), bool(clipped.any()), bool(clipped[-3:].any()),
            ))
    return sorted(traces, key=lambda trace: trace.points_px[0, 0])


def _unique_crossings(query, sources, sign, disparity_bounds):
    """Return unique compatible subpixel intersections with each query epipolar row."""
    query_x, query_y, query_slope = query.T
    order = np.argsort(query_y, kind='stable')
    sorted_y = query_y[order]
    count = np.zeros(len(query), dtype=np.intp)
    min_x = np.full(len(query), np.inf)
    max_x = np.full(len(query), -np.inf)
    sum_x = np.zeros(len(query))
    sum_slope = np.zeros(len(query))
    for trace in sources:
        x, y = trace.points_px.T
        slope = np.diff(y)
        active = np.flatnonzero(np.abs(slope) >= 0.07)
        start = np.searchsorted(sorted_y, np.minimum(y[active], y[active + 1]))
        end = np.searchsorted(sorted_y, np.maximum(y[active], y[active + 1]))
        lengths = end - start
        pairs = int(lengths.sum())
        if not pairs:
            continue
        edge = np.repeat(active, lengths)
        walk = np.arange(pairs) + np.repeat(start - (np.cumsum(lengths) - lengths), lengths)
        row = order[walk]
        dy = slope[edge]
        target_x = x[edge] + (query_y[row] - y[edge]) / dy
        disparity = sign * (query_x[row] - target_x)
        plausible = ((dy * query_slope[row] > 0.) &
                     (disparity >= disparity_bounds[0]) & (disparity <= disparity_bounds[1]))
        ids, values = row[plausible], target_x[plausible]
        np.minimum.at(min_x, ids, values)
        np.maximum.at(max_x, ids, values)
        np.add.at(count, ids, 1)
        np.add.at(sum_x, ids, values)
        np.add.at(sum_slope, ids, dy[plausible])
    matched = np.full((len(query), 2), np.nan)
    usable = (count > 0) & (max_x - min_x <= 1.5)
    matched[usable, 0] = sum_x[usable] / count[usable]
    matched[usable, 1] = sum_slope[usable] / count[usable]
    return matched

def _matched_wire_fragments(traces, pair, bounds, *, images=None, masks=None, texture=None):
    fragments = []
    total_samples = 0
    for trace in traces[0]:
        pixels = trace.points_px
        if len(pixels) < 8:
            continue
        # A genuine cap does not have to provide a stable silhouette slope.
        sample = np.arange(2, len(pixels) - 2, 3)
        total_samples += len(sample)
        slope = np.gradient(pixels[:, 1])[sample]
        query = np.column_stack((pixels[sample], slope))
        right = _unique_crossings(query, traces[1], 1, bounds)
        found = np.isfinite(right[:, 0]) & (np.abs(slope) >= 0.07)
        left_px = pixels[sample]
        right_px = np.column_stack((right[:, 0], left_px[:, 1]))
        keep = np.zeros(len(left_px), dtype=bool)
        reverse = _unique_crossings(np.column_stack((right_px[found], right[found, 1])), traces[0], -1, bounds)
        keep[found] = np.abs(reverse[:, 0] - left_px[found, 0]) <= 1.5
        if images is not None:
            _recover_horizontal_matches(left_px, right_px, keep, slope, images, masks, bounds)
        if texture is not None:
            columns = np.floor(left_px[:, 0]).astype(int)
            candidate = texture[columns]
            disparity = left_px[:, 0] - candidate
            eligible = (~keep & (np.abs(slope) < .25) & (candidate >= 0.) &
                        (disparity >= bounds[0]) & (disparity <= bounds[1]))
            anchors = np.flatnonzero(keep)
            if len(anchors) >= 2 and eligible.any():
                nearest = np.min(np.abs(left_px[:, 0, None] - left_px[anchors, 0]), axis=1)
                prior = np.interp(left_px[:, 0], left_px[anchors, 0],
                                  (left_px[anchors, 0] - right_px[anchors, 0]))
                eligible &= (nearest > 35.) | (np.abs(disparity - prior) <= 2.5)
            right_px[eligible, 0] = candidate[eligible]
            keep |= eligible
        left_px, right_px = left_px[keep], right_px[keep]
        if len(left_px) < 4:
            continue
        points = pair.triangulate(left_px, right_px)
        inside = pair.in_workspace(points)
        left_px, right_px, points = left_px[inside], right_px[inside], points[inside]
        disparity = left_px[:, 0] - right_px[:, 0]
        bad_step = (
            (np.diff(left_px[:, 0]) > 10.)
            | (np.diff(right_px[:, 0]) <= 0.)
            | (np.abs(np.diff(disparity)) > 3.)
            | (np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.065)
        )
        for block in np.split(np.arange(len(points)), np.flatnonzero(bad_step) + 1):
            if len(block) < 4:
                continue
            window = min(11, len(block) if len(block) % 2 else len(block) - 1)
            smooth = _routing_savgol(points[block], window, 2, axis=0)
            if pair.in_workspace(smooth).all():
                fragments.append((left_px[block], smooth))
    return fragments, total_samples


def _recover_horizontal_matches(left, right, keep, slope, images, masks, bounds):
    """Search native texture only around nearby, reciprocal geometry anchors."""
    anchors = np.flatnonzero(keep)
    unresolved = np.flatnonzero(~keep & (np.abs(slope) < .15))
    if not len(unresolved):
        return
    if len(anchors) >= 2:
        closest = np.min(np.abs(left[unresolved, 0, None] - left[anchors, 0]), axis=1)
        unresolved = unresolved[closest < 22.]
    if not len(unresolved):
        return
    query = left[unresolved]
    prediction = query.copy()
    if len(anchors) >= 2:
        prediction[:, 0] -= np.interp(query[:, 0], left[anchors, 0], left[anchors, 0] - right[anchors, 0])
        search_radius = 8
    else:
        if (np.abs(slope) < .15).mean() < .80:
            return
        prediction[:, 0] -= .5 * sum(bounds)
        search_radius = max(8, int(np.ceil(.5 * (bounds[1] - bounds[0]))) + 1)
        stride = max(1, int(np.ceil(len(query) * (2 * search_radius + 1) / 30000.)))
        unresolved, query, prediction = unresolved[::stride], query[::stride], prediction[::stride]
    matched, accepted = _dlo_refine_epipolar(query, prediction, images, bounds, search_radius=search_radius)
    reciprocal, good = _dlo_refine_epipolar(matched, query, images[::-1], bounds, sign=-1)
    supported = _dlo_sample(masks[1], matched) > .45
    accepted &= good & supported & (np.abs(reciprocal[:, 0] - query[:, 0]) < .65)
    right[unresolved[accepted]] = matched[accepted]
    keep[unresolved[accepted]] = True


def _measure_tip(traces, fragments, pair, bounds, radius_m):
    left_end, right_end = (max(eye, key=lambda trace: trace.points_px[-1, 0]) for eye in traces)
    if left_end.end_clipped or right_end.end_clipped:
        return None, None
    last_px, points = fragments[-1]
    if left_end.points_px[-1, 0] - last_px[-1, 0] > 9.:
        return None, None
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    back_m = np.r_[np.cumsum(lengths[::-1])[::-1], 0.]
    useful = back_m <= 0.075
    if useful.sum() < 4 or np.ptp(back_m[useful]) < 0.019:
        return None, None
    tangent = -np.polynomial.polynomial.polyfit(back_m[useful], points[useful], 1)[1]
    tangent /= np.linalg.norm(tangent)
    image_ends = np.stack((left_end.points_px[-1], right_end.points_px[-1]))
    disparity = image_ends[0, 0] - image_ends[1, 0]
    if not bounds[0] <= disparity <= bounds[1]:
        return None, None
    # Match both silhouette cap extremities along the independently reconstructed tangent.
    projected = pair.project(np.stack((points[-1], points[-1] + 0.015 * tangent)))
    px_per_m = (projected[:, 1] - projected[:, 0]) / 0.015
    if np.any(px_per_m[:, 0] <= 0):
        return None, None
    delta = image_ends[:, 0] - projected[:, 0, 0]
    extension = float(delta @ px_per_m[:, 0] / np.sum(px_per_m[:, 0]**2))
    if not -0.012 <= extension <= 0.035 or np.max(np.abs(delta - extension * px_per_m[:, 0])) > 2.2:
        return None, None
    cap = points[-1] + extension * tangent
    residual = pair.project(cap[None])[:, 0, 1] - image_ends[:, 1]
    if np.max(np.abs(residual)) > 2.2:
        return None, None
    tip = cap - 0.6 * radius_m * tangent
    return (tip, tangent) if pair.in_workspace(tip[None])[0] else (None, None)


def _fit_wire(masks, supported, pair, near_m, far_m, radius_m):
    max_width_px = max(8, 3.5 * pair.k[0, 0] * radius_m / near_m)
    traces = [_wire_traces(mask, region, max_width_px) for mask, region in zip(masks, supported)]
    clipped = any(trace.fov_clipped for eye in traces for trace in eye)
    bilateral = all(traces)
    occluded = bool(traces[0]) != bool(traces[1]) or any(len(eye) > 1 for eye in traces)
    bounds = (pair.focal_baseline / far_m, pair.focal_baseline / near_m)
    fragments, sample_count = _matched_wire_fragments(traces, pair, bounds) if bilateral else ([], 0)
    if not fragments:
        reason = 'wire_stereo_ambiguous' if bilateral else 'wire_not_observed_in_both_views'
        return RoutingWireEstimate(
            np.empty((0, 3)), np.empty(0, dtype=int), 0., None, None, False, False, 0.,
            occluded, clipped, reason, 0.,
        )
    points = np.concatenate([block for _, block in fragments])
    segments = np.repeat(np.arange(len(fragments)), [len(block) for _, block in fragments])
    length = float(sum(np.linalg.norm(np.diff(block, axis=0), axis=1).sum() for _, block in fragments))
    matched_fraction = len(points) / sample_count
    tip, tangent = _measure_tip(traces, fragments, pair, bounds, radius_m)
    valid_tip = tip is not None
    if clipped:
        reason = 'wire_fov_clipped'
    elif occluded or len(fragments) > 1 or matched_fraction < 0.72:
        reason = 'wire_partial_stereo'
    else:
        reason = 'ok' if valid_tip else 'tip_not_observed'
    return RoutingWireEstimate(
        points, segments, length, tip, tangent, True, valid_tip, float(matched_fraction),
        occluded, clipped, reason, float(matched_fraction),
    )



def _dlo_sample(field, points):
    """Sample arrays at calibrated coordinates, with pixel centers at i + 0.5."""
    uv = (np.asarray(points) - .5).astype(np.float32)
    return cv2.remap(np.asarray(field, dtype=np.float32), uv[:, 0, None], uv[:, 1, None], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)[:, 0]


_THIN_KERNEL = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.float32)
_THIN_BITS = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
_THIN_COUNT = _THIN_BITS.sum(1)
_THIN_RISE = ((~_THIN_BITS) & np.roll(_THIN_BITS, -1, axis=1)).sum(1)
_THIN_CANDIDATES = (_THIN_COUNT >= 2) & (_THIN_COUNT <= 6) & (_THIN_RISE == 1)
_THIN_N, _THIN_E, _THIN_S, _THIN_W = _THIN_BITS[:, ::2].T
_THIN_PHASES = (
    _THIN_CANDIDATES & ~(_THIN_N & _THIN_E & _THIN_S) & ~(_THIN_E & _THIN_S & _THIN_W),
    _THIN_CANDIDATES & ~(_THIN_N & _THIN_E & _THIN_W) & ~(_THIN_N & _THIN_S & _THIN_W),
)


def _dlo_thin(binary):
    """Apply both Zhang-Suen phases with vectorized neighborhood bit codes."""
    image = binary.astype(np.uint8)
    for _ in range(max(image.shape)):
        unchanged = True
        for removable in _THIN_PHASES:
            code = cv2.filter2D(image, -1, _THIN_KERNEL, borderType=cv2.BORDER_CONSTANT)
            remove = removable[code] & image.astype(bool)
            unchanged &= not remove.any()
            image[remove] = 0
        if unchanged:
            break
    return image.astype(bool)


def _dlo_medial_path(skeleton, tangent, strength):
    """Choose an observed path with costs for local bend and tangent disagreement."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    pixels = np.column_stack(np.nonzero(skeleton))
    if len(pixels) < 6:
        return None
    support = np.pad(np.full(skeleton.shape, -1, dtype=int), 1, constant_values=-1)
    yy, xx = pixels.T + 1
    ids = np.arange(len(pixels))
    support[yy, xx] = ids
    edges = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        neighbor = support[yy + dy, xx + dx]
        exists = neighbor >= 0
        if dy and dx:
            # Remove a diagonal shortcut when the same corner has a four-connected path.
            exists &= (support[yy + dy, xx] < 0) & (support[yy, xx + dx] < 0)
        edges.append((ids[exists], neighbor[exists], dx, dy))
    if not any(len(src) for src, _, _, _ in edges):
        return None
    rows = np.concatenate([edge for src, dst, _, _ in edges for edge in (src, dst)])
    cols = np.concatenate([edge for src, dst, _, _ in edges for edge in (dst, src)])
    degree = np.bincount(rows, minlength=len(ids))
    endpoints = np.flatnonzero(degree == 1)
    if len(endpoints) == 2 and degree.max() <= 2:
        # On a single unbranched trail the choice of edge weights cannot change the route.
        cost = np.ones(len(rows))
    else:
        direction = tangent[:, yy - 1, xx - 1].T
        direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(1e-6)
        reliability = strength[yy - 1, xx - 1]
        weights = []
        for src, dst, dx, dy in edges:
            length = np.hypot(dx, dy)
            delta = np.array([dx, dy]) / length
            align = .5 * (np.abs(direction[src] @ delta) + np.abs(direction[dst] @ delta))
            bend = 1. - np.abs(np.sum(direction[src] * direction[dst], axis=1))
            weight = length * (1. + 1.5 * (1. - align) + .5 * bend)
            weight /= (.35 + .65 * (reliability[src] + reliability[dst]) * .5)
            weights.extend((weight, weight))
        cost = np.concatenate(weights)
    order = np.lexsort((cols, rows))
    indptr = np.r_[0, np.cumsum(degree)]
    graph = csr_matrix((cost[order], cols[order], indptr), shape=(len(ids), len(ids)))
    if len(endpoints) < 2:
        endpoints = ids
    start = endpoints[np.lexsort((pixels[endpoints, 0], pixels[endpoints, 1]))[0]]
    distance, predecessors = dijkstra(graph, indices=start, return_predecessors=True)
    options = endpoints[np.isfinite(distance[endpoints])]
    goal = options[np.argmax(distance[options])]
    path = [goal]
    while path[-1] != start:
        path.append(predecessors[path[-1]])
    if len(path) < 6:
        return None
    return pixels[path[::-1], ::-1] + .5


def _dlo_traces(probability, reliability, tangent, supported):
    fg = (probability >= .50) & (reliability >= .12) & supported
    (x0, y0), labels, stats = _components(fg)
    traces = []
    # A real occlusion may split the wire. Keep the largest visible fragments separate.
    indices = np.argsort(stats[1:, 4])[::-1][:6] + 1
    for index in indices:
        x, y, w, h, area = stats[index]
        if area < 8 or max(w, h) < 6 or area > probability.size * .15:
            continue
        sx, sy = slice(x0 + x, x0 + x + w), slice(y0 + y, y0 + y + h)
        strength = .5 * (probability[sy, sx] + reliability[sy, sx])
        skeleton = _dlo_thin(labels[y:y + h, x:x + w] == index)
        line = _dlo_medial_path(skeleton, tangent[:, sy, sx], strength)
        if line is None:
            continue
        line += [x0 + x, y0 + y]
        velocity = np.gradient(line, axis=0)
        normal = velocity[:, [1, 0]] * [-1., 1.]
        normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-6)
        offsets = np.array([-1., -.5, 0., .5, 1.])
        sample = line[:, None] + offsets[None, :, None] * normal[:, None]
        weight = _dlo_sample(probability, sample.reshape(-1, 2)).reshape(len(line), -1)
        line += normal * ((weight @ offsets) / weight.sum(axis=1).clip(1e-5))[:, None]
        near_border = ((line < 1.5) | (line > np.asarray(probability.shape[::-1]) - 1.5)).any()
        traces.append((line, bool(near_border)))
    return traces


def _dlo_peak(logits, support):
    values = np.where(support, logits, -np.inf)
    y, x = np.unravel_index(np.argmax(values), values.shape)
    value = values[y, x]
    if not np.isfinite(value) or value < .15 or not (0 < x < values.shape[1] - 1 and 0 < y < values.shape[0] - 1):
        return None, 0.
    neighbors = values[[y, y, y - 1, y + 1], [x - 1, x + 1, x, x]]
    if not np.isfinite(neighbors).all():
        return None, 0.
    before, after = neighbors[::2], neighbors[1::2]
    curvature = before - 2. * value + after
    shift = np.divide(.5 * (before - after), curvature, out=np.zeros(2), where=curvature < -1e-6)
    return np.array([x + .5, y + .5]) + np.clip(shift, -.5, .5), float(expit(value))


def _dlo_bilateral_keypoint(heatmaps, supported, pair, bounds):
    peaks = [_dlo_peak(view, valid) for view, valid in zip(heatmaps, supported, strict=True)]
    a, b = peaks[0][0], peaks[1][0]
    if a is None or b is None or abs(a[1] - b[1]) > 1.8 or not bounds[0] <= a[0] - b[0] <= bounds[1]:
        return None, 0., None
    point = pair.triangulate(a[None], b[None])
    if not pair.in_workspace(point)[0]:
        return None, 0., None
    return point[0], min(peaks[0][1], peaks[1][1]), abs(float(a[1] - b[1])) * .5


def _dlo_peg_axis_peaks(row_score, alternatives, columns, geometry):
    """Rank a small set of bilateral peg modes using the measured mounting direction."""
    import torch
    from torch.nn import functional as F

    calibration, world_rotation, normal = geometry
    fx, fy, cx, cy, cx_right, fb = calibration.unbind()
    strength = row_score[:, 1:3]
    local = F.max_pool1d(strength, 9, stride=1, padding=4)
    strengths, rows = strength.masked_fill(strength < local, -torch.inf).topk(min(7, strength.shape[-1]), dim=-1)
    modes = alternatives[:, 1:3].gather(-1, rows)
    row_index = rows[..., None].expand(-1, -1, -1, 2)
    left = columns[:, 0, 1:3].gather(-2, row_index).gather(-1, (modes // 2)[..., None]).squeeze(-1)
    right = columns[:, 1, 1:3].gather(-2, row_index).gather(-1, (modes % 2)[..., None]).squeeze(-1)
    depth = fb / (left - right - cx + cx_right).clamp_min(1.e-3)
    camera = torch.stack(((left + .5 - cx) * depth / fx,
                          (rows + .5 - cy) * depth / fy, depth), dim=-1)
    world = camera @ world_rotation.T
    delta = world[:, 1, None] - world[:, 0, :, None]
    axial = delta @ normal
    transverse = torch.linalg.vector_norm(delta - axial[..., None] * normal, dim=-1)
    compatible = (axial >= .035) & (axial <= .34) & (transverse <= .035)
    score = strengths[:, 0, :, None] + strengths[:, 1, None, :] - 125. * transverse
    score = score.masked_fill(~compatible, -torch.inf)
    best = score.flatten(1).argmax(-1)
    select = torch.stack((best // rows.shape[-1], best % rows.shape[-1]), dim=-1)
    found = score.flatten(1).gather(-1, best[:, None]).isfinite()
    return rows.gather(-1, select[..., None]).squeeze(-1), found


def _dlo_multipeak_bilateral_landmarks(logits, supported, bounds, count):
    """Suppress spatial duplicates, then match distinct peaks along rectified rows."""
    import torch
    from torch.nn.functional import max_pool2d

    batch, _, channels, height, width = logits.shape
    values = logits.float()
    if supported is not None:
        values = values.masked_fill(~supported[:, :, None].bool(), -torch.inf)
    local = max_pool2d(values.flatten(0, 2)[:, None], 7, stride=1, padding=3).reshape_as(values)
    strength, index = values.masked_fill(values < local, -torch.inf).flatten(-2).topk(
        min(max(12, 4 * count), height * width), dim=-1)
    y, x = index // width, index % width
    flat = values.flatten(-2)
    side = torch.stack([flat.gather(-1, (index + delta).clamp(0, height * width - 1))
                        for delta in (-1, 1, -width, width)], dim=-1)
    before, after = side[..., ::2], side[..., 1::2]
    bend = before + after - 2. * strength[..., None]
    offset = torch.where(bend < -1.e-5, .5 * (before - after) / bend, 0.).nan_to_num().clamp(-.5, .5)
    xy = torch.stack((x + .5, y + .5), dim=-1) + offset
    disp = xy[:, 0, :, :, None, 0] - xy[:, 1, :, None, :, 0]
    rows = (xy[:, 0, :, :, None, 1] - xy[:, 1, :, None, :, 1]).abs()
    valid = ((x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
             & (strength >= .15) & side.isfinite().all(-1))
    admissible = ((disp >= bounds[0]) & (disp <= bounds[1]) & (rows <= 1.25)
                  & valid[:, 0, :, :, None] & valid[:, 1, :, None, :])
    score = (strength[:, 0, :, :, None] + strength[:, 1, :, None, :] - rows).masked_fill(~admissible, -torch.inf)
    pixels, confidences = [], []
    modes = strength.shape[-1]
    for _ in range(count):
        best, match = score.flatten(-2).max(-1)
        mode = torch.stack((match // modes, match % modes), dim=1)
        selected = xy.gather(-2, mode[..., None, None].expand(batch, 2, channels, 1, 2)).squeeze(-2)
        shared_y = selected[..., 1].mean(1, keepdim=True).expand_as(selected[..., 1])
        confidence = strength.gather(-1, mode[..., None]).squeeze(-1).sigmoid()
        pixels.append(torch.where(best[:, None, :, None].isfinite(),
                                  torch.stack((selected[..., 0], shared_y), dim=-1), 0.))
        confidences.append(torch.where(best[:, None, :].isfinite(), confidence, 0.))
        neighbors = (xy - selected[..., None, :]).abs().amax(-1) <= 3.
        score = score.masked_fill(neighbors[:, 0, :, :, None] | neighbors[:, 1, :, None, :], -torch.inf)
    return torch.stack(pixels, dim=-2), torch.stack(confidences, dim=-1)


def _dlo_joint_epipolar_landmark_peaks(logits, supported, bounds, *, suppress=False, peg_geometry=None,
                                      max_instances=1, compact_logits=False):
    """Find sparse bilateral landmark peaks on a shared calibrated epipolar row."""
    import torch

    if type(max_instances) is not int or max_instances < 1:
        raise ValueError('max_instances must be a positive integer')
    if max_instances > 1:
        return _dlo_multipeak_bilateral_landmarks(logits, supported, bounds, max_instances)
    count, _, _, height, width = logits.shape
    values = logits if compact_logits else logits.float()
    if supported is not None:
        values = values.masked_fill(~supported[:, :, None].bool(), -torch.inf)
    # Retain two x modes per row, then select the strongest admissible pair.
    scores = values
    if suppress:
        from torch.nn.functional import max_pool2d
        local = max_pool2d(values.flatten(0, 2)[:, None], (1, 5), stride=1, padding=(0, 2)).reshape_as(values)
        scores = values.masked_fill(values < local, -torch.inf)
    strengths, columns = scores.topk(2, dim=-1)
    strengths = strengths.float()
    disparity = columns[:, 0, ..., :, None] - columns[:, 1, ..., None, :]
    candidate_conf = torch.minimum(strengths[:, 0, ..., :, None], strengths[:, 1, ..., None, :])
    allowed = ((disparity >= bounds[0]) & (disparity <= bounds[1]) & (candidate_conf >= .15))
    score = strengths[:, 0, ..., :, None] + strengths[:, 1, ..., None, :]
    score = score.masked_fill(~allowed, -torch.inf)
    row_score, alternatives = score.flatten(-2).max(-1)
    rows = row_score.argmax(-1)
    if peg_geometry is not None:
        peg_rows, found = _dlo_peg_axis_peaks(row_score, alternatives, columns, peg_geometry)
        rows[:, 1:3] = torch.where(found, peg_rows, rows[:, 1:3])
    chosen = alternatives.gather(-1, rows[..., None]).squeeze(-1)
    sample_rows = rows[:, None, :, None, None].expand(count, 2, -1, 1, 2)
    pair_mode = torch.stack((chosen // 2, chosen % 2), dim=1)
    cols = columns.gather(-2, sample_rows).squeeze(-2).gather(-1, pair_mode[..., None]).squeeze(-1)
    rows = rows[:, None].expand_as(cols)
    flat = values.flatten(-2)

    def sample(dy=0, dx=0):
        at = (rows + dy).clamp(0, height - 1) * width + (cols + dx).clamp(0, width - 1)
        return flat.gather(-1, at[..., None]).squeeze(-1).float()

    def parabola(before, peak, after):
        curvature = before - 2. * peak + after
        shift = torch.where(curvature < -1.e-5, .5 * (before - after) / curvature, 0.)
        return shift.nan_to_num(nan=0., posinf=0., neginf=0.).clamp(-.5, .5)

    peak = sample()
    x0, x2, y0, y2 = sample(dx=-1), sample(dx=1), sample(dy=-1), sample(dy=1)
    valid = (
        torch.isfinite(row_score.amax(-1))
        & ((rows > 0) & (rows < height - 1) & (cols > 0) & (cols < width - 1)).all(1)
        & torch.stack((x0, x2, y0, y2)).isfinite().all(0).all(1)
    )
    x = cols + .5 + parabola(x0, peak, x2)
    refined_disparity = x[:, 0] - x[:, 1]
    refined_valid = (refined_disparity >= bounds[0]) & (refined_disparity <= bounds[1])
    x = torch.where(refined_valid[:, None], x, cols + .5)
    shared_y = rows + .5 + parabola(y0.sum(1), peak.sum(1), y2.sum(1))[:, None]
    return torch.stack((x, shared_y), dim=-1), torch.where(valid[:, None], peak.sigmoid(), 0.)


def _dlo_v5_bilateral_pixels(prediction, supported, bounds):
    xy = prediction['landmark_xy']
    confidence = prediction['landmark_confidence']
    _, height, width = supported.shape

    def has_support(pixels):
        x, y = np.floor(pixels).astype(np.intp).transpose(2, 0, 1)
        inside = (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
        x, y = x.clip(1, width - 2), y.clip(1, height - 2)
        return inside & supported[np.arange(2)[:, None, None],
                                  y[:, :, None] + [0, 0, 0, -1, 1],
                                  x[:, :, None] + [0, -1, 1, 0, 0]].all(-1)

    disparity = xy[0, :, 0] - xy[1, :, 0]
    dy = np.abs(xy[0, :, 1] - xy[1, :, 1])
    keep = (has_support(xy) & (confidence >= expit(.15))).all(0)
    keep &= (dy <= .15) & (disparity >= bounds[0]) & (disparity <= bounds[1])
    return xy, confidence, dy, keep


def _dlo_v5_decode_landmark_points(prediction, supported, pair, bounds, images=None):
    xy, confidence, dy, keep = _dlo_v5_bilateral_pixels(prediction, supported, bounds)
    ids = np.flatnonzero(keep)
    points = pair.triangulate(xy[0, ids], xy[1, ids])
    result = [(None, 0., None)] * xy.shape[1]
    for index, xyz, valid in zip(ids, points, pair.in_workspace(points), strict=True):
        if valid:
            result[index] = xyz, float(confidence[:, index].min()), float(.5 * dy[index])
    return result


def _dlo_v5_bore_center(center_landmark, prior):
    """Use the observed bore center, with orientation only from the fixture prior."""
    center, confidence, rms = center_landmark
    slot = prior.slot if prior is not None else 'bore_0'
    source = 'bilateral_markerless_bore_center'
    if center is None:
        return RoutingBoreEstimate(slot, reason='bore_center_bilateral_landmark_unavailable', source=source)
    axis = np.asarray((0., 1., 0.) if prior is None else prior.forward_hint_xyz, dtype=float)
    axis /= np.linalg.norm(axis)
    thickness = .004 if prior is None else prior.axial_thickness_m
    return RoutingBoreEstimate(slot, center, axis, center - .5 * thickness * axis, True, confidence,
                               reprojection_rms_px=rms, reason='observed_markerless_center',
                               source=source, axis_source='fixture_orientation_prior')


def _dlo_v5_peg_from_pair(prediction, supported, pair, bounds, prior, landmarks=None, images=None):
    """Reproject the bilateral peg endpoints with their known common transverse plane."""
    if landmarks is None:
        landmarks = _dlo_v5_decode_landmark_points(prediction, supported, pair, bounds, images)
    if any(value[0] is None for value in landmarks[1:3]):
        return RoutingPegEstimate(reason='peg_bilateral_landmarks_unavailable')
    endpoints = np.stack((landmarks[1][0], landmarks[2][0]))
    pixels = pair.project(endpoints)
    normal = np.asarray((1., 0., 0.) if prior is None else prior.board_normal_xyz, dtype=float)
    normal /= np.linalg.norm(normal)
    reference = np.eye(3)[np.argmin(abs(normal))]
    tangent = np.cross(normal, reference)
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(normal, tangent)
    basis = np.stack((normal, tangent, bitangent), axis=1)

    pose = np.stack(pair.poses)
    cameras = pair.k @ pose[:, :3, :3].transpose(0, 2, 1)
    projection = cameras[:, None, :2] - pixels[..., None] * cameras[:, None, 2:3]
    projection /= np.linalg.norm(projection, axis=-1, keepdims=True)
    design = projection @ basis
    constrained = np.zeros((2, 2, 2, 4))
    constrained[:, 0, :, 0] = design[:, 0, :, 0]
    constrained[:, 1, :, 1] = design[:, 1, :, 0]
    constrained[..., 2:] = design[..., 1:]
    rhs = np.einsum('veij,vj->vei', projection, pose[:, :3, 3])
    fitted, _, rank, _ = np.linalg.lstsq(constrained.reshape(8, 4), rhs.reshape(8), rcond=None)
    if rank < 4:
        return RoutingPegEstimate(reason='peg_axis_fit_degenerate')
    fitted_points = np.column_stack((fitted[:2], np.broadcast_to(fitted[2:], (2, 2)))) @ basis.T
    length = fitted[1] - fitted[0]
    # Do not report an axis-prior fit that drifts away from the observed pixels.
    fit_valid = .035 <= length <= .34 and pair.in_workspace(fitted_points).all()
    if fit_valid:
        reprojection = np.linalg.norm(pair.project(fitted_points) - pixels, axis=-1)
        # Large corrections are an ambiguous measurement, even if a projected fit exists.
        fitted_shift = np.linalg.norm(fitted_points - endpoints, axis=1).max()
        if np.max(reprojection) <= 1.5 and fitted_shift <= .015:
            return RoutingPegEstimate(fitted_points, normal, True, reason='observed_markerless_axis_constrained')
    axis = endpoints[1] - endpoints[0]
    length = np.linalg.norm(axis)
    if .035 <= length <= .34:
        return RoutingPegEstimate(endpoints, axis / length, True, reason='observed_markerless')
    return RoutingPegEstimate(reason='peg_axis_inconsistent_with_bilateral_landmarks')


def _dlo_epipolar_rows(traces, height):
    """Index each observed segment in the epipolar rows it can intersect."""
    start = np.concatenate([path[:-1] for path, _ in traces])
    end = np.concatenate([path[1:] for path, _ in traces])
    lower = np.floor(np.minimum(start[:, 1], end[:, 1]) - .95).astype(np.intp).clip(0, height - 1)
    upper = np.floor(np.maximum(start[:, 1], end[:, 1]) + .95).astype(np.intp).clip(0, height - 1)
    lengths = upper - lower + 1
    ids = np.repeat(np.arange(len(start)), lengths)
    positions = np.arange(len(ids)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    rows = lower[ids] + positions
    lookup = ids[np.argsort(rows, kind='stable')]
    limits = np.r_[0, np.cumsum(np.bincount(rows, minlength=height))]
    return start, end - start, lookup, limits


def _dlo_refine_epipolar(left, right, images, bounds, *, radius=4, sign=1, search_radius=8):
    """Refine proposed horizontal matches with full-resolution, row-demeaned ZNCC."""
    if not len(left):
        return right, np.zeros(0, dtype=bool)
    gap = np.arange(-search_radius, search_radius + 1, dtype=np.float32)
    patch_y, patch_x = np.mgrid[-2:3, -radius:radius + 1].astype(np.float32)
    patch_x, patch_y = patch_x.ravel(), patch_y.ravel()
    height, width = images[0].shape
    ref_x, row_y = (left.astype(np.float32) - .5).T
    dest_x = right[:, 0].astype(np.float32) - .5

    def sample(image, x):
        yy = np.broadcast_to(row_y[:, None, None] + patch_y, (*x.shape, len(patch_y)))
        xx = x[..., None] + patch_x
        values = cv2.remap(image, xx.reshape(-1, len(patch_x)), yy.reshape(-1, len(patch_y)),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        values = values.reshape(*x.shape, 5, 2 * radius + 1)
        values -= values.mean(axis=-1, keepdims=True)
        return values.reshape(*x.shape, -1)

    reference = sample(images[0], ref_x[:, None])
    candidates = dest_x[:, None] + gap
    target = sample(images[1], candidates)
    energy = np.linalg.norm(reference, axis=2) * np.linalg.norm(target, axis=2)
    correlation = np.divide((reference * target).sum(axis=2), energy,
                            out=np.full_like(energy, -1.), where=energy > 1.e-4)
    disparity = sign * (ref_x[:, None] - candidates)
    inside = ((disparity >= bounds[0]) & (disparity <= bounds[1])
              & (candidates >= radius) & (candidates < width - radius)
              & (row_y[:, None] >= 2.) & (row_y[:, None] < height - 2.)
              & (ref_x[:, None] >= radius) & (ref_x[:, None] < width - radius))
    correlation[~inside] = -1.
    rows = np.arange(len(left))
    peak = correlation.argmax(axis=1)
    middle = correlation[rows, peak]
    remote = np.abs(np.arange(len(gap)) - peak[:, None]) > 2
    runner_up = np.max(correlation, axis=1, where=remote, initial=-1.)
    before = correlation[rows, (peak - 1).clip(0)]
    after = correlation[rows, (peak + 1).clip(max=len(gap) - 1)]
    curvature = before - 2. * middle + after
    shift = np.divide(.5 * (before - after), curvature,
                      out=np.zeros_like(middle), where=curvature < -1.e-5).clip(-.5, .5)
    valid = ((middle >= .66) & (middle - runner_up >= .035)
             & (peak > 0) & (peak < len(gap) - 1) & (before > -1.) & (after > -1.))
    refined = np.column_stack((candidates[rows, peak] + shift + .5, left[:, 1]))
    return refined, valid


def _dlo_native_midline(line, gray, scale):
    """Move the proposal toward the center of opposite native-image edges."""
    points = line * scale
    direction = np.gradient(points, axis=0)
    normal = direction[:, [1, 0]] * [-1., 1.]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1.e-6)
    offsets = np.arange(-4.5, 4.51, .5)
    samples = points[:, None] + normal[:, None] * offsets[None, :, None]
    profile = _dlo_sample(gray, samples.reshape(-1, 2)).reshape(len(points), -1)
    center = profile[:, 6:13]
    a, b = center - profile[:, 1:8], center - profile[:, 11:18]
    score = np.where(a * b > 0., np.minimum(np.abs(a), np.abs(b)), 0.)
    peak = score.argmax(axis=1)
    weight = np.where(score >= .8 * score.max(axis=1, keepdims=True), score, 0.)
    shift = (weight @ offsets[6:13]) / weight.sum(axis=1).clip(1.e-8)
    stable = (peak > 0) & (peak < 6) & (score.max(axis=1) >= .015)
    return (points + normal * np.where(stable, shift, 0.)[:, None]) / scale


def _dlo_match_path(left, epipolar_rows, disparity, reliability, bounds, images=None):

    start, axes, lookup, limits = epipolar_rows
    row = np.floor(left[:, 1]).astype(np.intp).clip(0, len(limits) - 2)
    counts = limits[row + 1] - limits[row]
    query = np.repeat(np.arange(len(left)), counts)
    selected = np.zeros_like(left)
    selected_ok = np.zeros(len(left), dtype=bool)
    if not len(query):
        return selected, selected_ok, np.zeros(len(left))
    lookup_offset = np.arange(len(query)) - np.repeat(np.cumsum(counts) - counts, counts)
    candidates = lookup[limits[row[query]] + lookup_offset]
    points, direction = start[candidates], axes[candidates]

    left_prior = _dlo_sample(disparity[0], left)
    prior = np.clip(left_prior, *bounds)
    desired = left[query, 0] - prior[query]
    y = left[query, 1]
    t_y = (y - points[:, 1]) / np.where(np.abs(direction[:, 1]) > .05, direction[:, 1], 1.)
    t_x = (desired - points[:, 0]) / np.where(np.abs(direction[:, 0]) > .05, direction[:, 0], 1.)
    vertical = np.abs(direction[:, 1]) > .30
    t = np.where(vertical, t_y, t_x).clip(0., 1.)
    right = points + direction * t[:, None]
    delta = left[query, 0] - right[:, 0]
    row_gap = np.abs(right[:, 1] - y)
    available = (row_gap <= .95) & (delta >= bounds[0]) & (delta <= bounds[1])
    if images is not None:
        tangent = np.gradient(left, axis=0)[query]
        alignment = np.abs(np.einsum('ni,ni->n', direction, tangent))
        lengths = np.linalg.norm(direction, axis=1) * np.linalg.norm(tangent, axis=1)
        available &= alignment >= .50 * lengths
    score = np.where(available, 2. * row_gap + .45 * np.abs(delta - prior[query]), np.inf)
    best_score = np.full(len(left), np.inf)
    np.minimum.at(best_score, query, score)
    best = np.full(len(left), len(query), dtype=np.intp)
    np.minimum.at(best, query, np.where(available & (score == best_score[query]),
                                      np.arange(len(query)), len(query)))
    found = np.flatnonzero(best < len(query))
    index = best[found]
    selected[found] = right[index]
    ambiguous = np.zeros(len(left), dtype=bool)
    np.logical_or.at(ambiguous, query, available & (np.abs(right[:, 0] - selected[query, 0]) > 2.5))
    right_prior = _dlo_sample(disparity[1], selected)
    left_conf = _dlo_sample(reliability[0], left)
    # A unique crossing can correct a learned depth bias. A horizontal ridge
    # additionally needs agreement with the independently fused right prediction.
    geometric = vertical[index] & (row_gap[index] < .35) & ~ambiguous[found]
    agreement = (np.abs(delta[index] - right_prior[found]) <= 2.4) & (np.abs(delta[index] - left_prior[found]) <= 2.4)
    if images is None:
        selected_ok[found] = geometric | agreement
    else:
        scale = np.array(images[0].shape[::-1]) / np.array(reliability.shape[1:][::-1])
        query_refine = found[~geometric]
        proposals = selected[query_refine]
        refined, valid = _dlo_refine_epipolar(left[query_refine] * scale, proposals * scale, images,
                                             np.asarray(bounds) * scale[0])
        refined /= scale
        # A feature match must still land on the independently detected right ridge.
        support = _dlo_sample(reliability[1], refined) if len(refined) else np.empty(0)
        valid &= support >= .20
        selected[query_refine[valid]] = refined[valid]
        selected_ok[found] = geometric
        selected_ok[query_refine[valid]] = True
    right_conf = _dlo_sample(reliability[1], selected)
    return selected, selected_ok, np.sqrt(left_conf * right_conf)


def _dlo_smooth(points, weights, segment_ids, segment_counts):
    """Confidence-weighted local linear fit on arc length, without boundary extrapolation."""
    if len(points) <= 4:
        return points
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1).clip(1e-5))]
    neighbor = np.arange(len(points))[:, None] + np.arange(-2, 3)
    valid = (neighbor >= 0) & (neighbor < len(points))
    neighbor = neighbor.clip(0, len(points) - 1)
    valid &= segment_ids[neighbor] == segment_ids[:, None]
    distance = arc[neighbor] - arc[:, None]
    w = weights[neighbor].clip(.08) * np.exp(-.5 * (distance / .012)**2) * valid
    wd = w * distance
    s0, s1, s2 = w.sum(1), wd.sum(1), (wd * distance).sum(1)
    denominator = s0 * s2 - s1**2
    stable = (denominator > 1.e-10) & (segment_counts[segment_ids] > 4)
    coeff = np.divide(s2[:, None] * w - s1[:, None] * wd, denominator[:, None],
                      out=np.zeros_like(w), where=stable[:, None])
    smooth = np.einsum('nm,nmk->nk', coeff, points[neighbor])
    movement = np.where(stable[:, None], smooth - points, 0.)
    scale = np.minimum(1., .006 / np.linalg.norm(movement, axis=1).clip(1e-8))
    return points + movement * scale[:, None]


def _dlo_fit_wire(prediction, supported, pair, bounds, tip_landmark, images=None):
    logits = [prediction[key] for key in ('wire', 'reliability')]
    wire, reliability = [
        np.reciprocal(1. + cv2.exp(np.negative(value, dtype=np.float64 if value.dtype == np.float64 else np.float32)))
        for value in logits
    ]
    traces = [_dlo_traces(p, r, t, support) for p, r, t, support in
              zip(wire, reliability, prediction['tangent'], supported, strict=True)]
    if images is not None:
        reliability *= supported
        scale = np.array(images[0].shape[::-1]) / np.array(wire.shape[1:][::-1])
        traces = [[(_dlo_native_midline(line, gray, scale), clipped) for line, clipped in view]
                  for view, gray in zip(traces, images, strict=True)]
    result = []
    measured = count = 0
    clipped = any(c for view in traces for _, c in view)
    occluded = not all(traces) or any(len(view) > 1 for view in traces)
    if all(traces):
        right_rows = _dlo_epipolar_rows(traces[1], wire.shape[1])
        for left, _ in traces[0]:
            if images is not None and len(left) >= 16:
                left = left[::2]
            count += len(left)
            right, keep, reliability_weight = _dlo_match_path(left, right_rows, prediction['disparity'],
                                                             reliability, bounds, images)
            good = np.flatnonzero(keep)
            points = pair.triangulate(left[good], right[good])
            inside = pair.in_workspace(points)
            good, points = good[inside], points[inside]
            measured += len(good)
            if len(good) < 4:
                continue
            jumps = (np.diff(good) > 3) | (np.linalg.norm(np.diff(points, axis=0), axis=1) > .075)
            segments = np.r_[0, np.cumsum(jumps)]
            lengths = np.bincount(segments)
            smoothed = _dlo_smooth(points, reliability_weight[good], segments, lengths)
            result.extend(path for path in np.split(smoothed, np.flatnonzero(jumps) + 1) if len(path) >= 4)
    source = 'bilateral_markerless_ridge_epipolar_matching'
    if not result:
        return RoutingWireEstimate(np.empty((0, 3)), np.empty(0, dtype=int), 0., None, None, False, False, 0.,
                                   occluded, clipped, 'no_bilateral_ridge_match', 0., source=source)
    tip, tip_confidence, _ = tip_landmark
    tip_tangent = None
    if tip is not None:
        nearest = min(result, key=lambda path: min(np.linalg.norm(path[0] - tip), np.linalg.norm(path[-1] - tip)))
        if np.linalg.norm(nearest[0] - tip) < np.linalg.norm(nearest[-1] - tip):
            nearest = nearest[::-1]
        if np.linalg.norm(nearest[-1] - tip) <= .100:
            tip_tangent = nearest[-1] - nearest[max(0, len(nearest) - 4)]
            length = np.linalg.norm(tip_tangent)
            tip_tangent = tip_tangent / length if length > 1e-6 else None
    tip_valid = tip_tangent is not None
    length = sum(np.linalg.norm(np.diff(block, axis=0), axis=1).sum() for block in result)
    fractions = measured / max(count, 1)
    confidence = min(.99, .45 + .50 * fractions)
    return RoutingWireEstimate(
        np.concatenate(result), np.repeat(np.arange(len(result)), [len(p) for p in result]),
        float(length), tip if tip_valid else None, tip_tangent, True, tip_valid, confidence,
        occluded or len(result) > 1, clipped, 'observed' if tip_valid else 'ridge_without_supported_tip',
        fractions, tip_source='bilateral_learned_landmark', tip_confidence=tip_confidence, source=source,
    )



def _dlo_fit_wire_geometry(prediction, supported, pair, bounds, images, tip_landmark, radius_m,
                           workspace_masks):
    """Trace the native stereo silhouettes without consulting learned disparity."""
    height, width = images.shape[-2:]
    traces, masks = [], []
    max_width_px = max(8, 3.5 * bounds[1] * radius_m / np.linalg.norm(pair.poses[1][:3, 3] - pair.poses[0][:3, 3]))
    for view in range(2):
        region = cv2.resize(supported[view].astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        if workspace_masks is not None:
            region &= workspace_masks[view]
        wire = cv2.resize(prediction['wire'][view], (width, height), interpolation=cv2.INTER_LINEAR)
        reliability = cv2.resize(prediction['reliability'][view], (width, height), interpolation=cv2.INTER_LINEAR)
        contour = np.minimum(wire, reliability + 2.)
        mask = (contour >= 0.) & region
        masks.append(mask)
        raw = _wire_traces(mask, region, max_width_px, contour=contour)
        paths = []
        for trace in raw:
            refined = _dlo_native_midline(trace.points_px, images[view], 1.)
            if np.all(np.diff(refined[:, 0]) > 0.):
                trace = replace(trace, points_px=refined)
            paths.append(trace)
        traces.append(paths)
    clipped = any(trace.fov_clipped for eye in traces for trace in eye)
    occluded = not all(traces) or any(len(eye) > 1 for eye in traces)
    source = 'bilateral_markerless_native_epipolar_geometry'
    fragments, samples = _matched_wire_fragments(
        traces, pair, bounds, images=images, masks=masks,
    ) if all(traces) else ([], 0)
    if not fragments:
        return RoutingWireEstimate(np.empty((0, 3)), np.empty(0, dtype=int), 0., None, None,
                                   False, False, 0., occluded, clipped, 'no_bilateral_geometry_match',
                                   0., source=source)

    lines = [points for _, points in fragments]
    points = np.concatenate(lines)
    segment_ids = np.repeat(np.arange(len(lines)), [len(line) for line in lines])
    length = float(sum(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in lines))
    line, occurrence = max(((line, idx) for line in lines for idx in (0, -1)),
                           key=lambda end: end[0][end[1], 1])
    positive_end = line[occurrence]
    tailward = line[3] if occurrence == 0 else line[-4]
    tangent = positive_end - tailward
    tangent_norm = np.linalg.norm(tangent)
    tip, confidence, _ = tip_landmark
    tip_source = 'bilateral_learned_landmark'
    if tip is None or np.linalg.norm(tip - positive_end) > .040:
        tip, _ = _measure_tip(traces, fragments, pair, bounds, radius_m)
        tip_source = 'bilateral_native_silhouette_cap'
        confidence = .65
    valid_tip = tip is not None and np.linalg.norm(tip - positive_end) <= .040 and tangent_norm > 1e-6
    match_fraction = min(1., len(points) / max(samples, 1))
    return RoutingWireEstimate(
        points, segment_ids, length, tip if valid_tip else None, tangent / tangent_norm if valid_tip else None,
        True, valid_tip, match_fraction, occluded or len(lines) > 1, clipped,
        'observed' if valid_tip else 'geometry_without_supported_positive_y_tip', match_fraction,
        tip_source=tip_source if valid_tip else 'none', tip_confidence=confidence if valid_tip else 0., source=source,
    )



_MARKERLESS_V5_WIRE = 'bilateral_markerless_native_epipolar_geometry'
_MARKERLESS_V6_WIRE = 'bilateral_markerless_full_resolution'
_MARKERLESS_V6_TIP = 'bilateral_supported_tip_landmark'


def _dlo_v6_ridges(wire, reliability, supported):
    """Reduce native logit rasters to one subpixel center and confidence per column."""
    import torch

    height = wire.shape[-2]
    native = torch.minimum(wire.float(), reliability.float() + 2.).masked_fill(~supported, -torch.inf)
    peak, row = native.max(dim=-2)
    before = native.gather(-2, (row - 1).clamp(0, height - 1).unsqueeze(-2)).squeeze(-2)
    after = native.gather(-2, (row + 1).clamp(0, height - 1).unsqueeze(-2)).squeeze(-2)
    curvature = before - 2. * peak + after
    offset = torch.where(curvature < -1.e-5, .5 * (before - after) / curvature, 0.).nan_to_num().clamp(-.5, .5)
    valid = (peak >= 0.) & (row > 0) & (row < height - 1) & torch.isfinite(before) & torch.isfinite(after)
    return torch.stack((row + .5 + offset, torch.where(valid, peak.sigmoid(), 0.)), dim=-1)


def _dlo_v6_texture_matches(images, ridges, disparity_band, *, packed_correlation=False):
    """Native resolution reciprocal horizontal matching, transferred as one x per left column."""
    import torch
    from torch.nn.functional import grid_sample, normalize

    batch, _, height, width = images.shape
    x_index = torch.arange(width, device=images.device)
    x = x_index.to(torch.float32) + .5
    offsets = torch.arange(-3, 4, device=images.device)
    # Demean every patch row, preventing constant silhouette/background from
    # producing a false along-line match.
    y_offsets = torch.tensor([-2., 0., 2.], device=images.device)
    xx = (x[:, None, None] + offsets) * (2. / width) - 1.
    yy = (ridges[..., :1] + y_offsets) * (2. / height) - 1.
    grid = torch.stack(torch.broadcast_tensors(xx, yy[..., None]), dim=-1)
    patch = grid_sample(images.reshape(batch * 2, 1, height, width), grid.reshape(batch * 2, width, -1, 2),
                        mode='bilinear', padding_mode='border', align_corners=False)
    patch = patch.reshape(batch, 2, width, 3, -1)
    features = (patch - patch.mean(-1, keepdim=True)).flatten(-2)
    energy = torch.linalg.vector_norm(features, dim=-1)
    features = normalize(features, dim=-1, eps=1.e-5)
    # The patches are short and the search band is small. Index only legal
    # disparities instead of allocating a W-by-W similarity matrix.
    right, valid_shift, reverse_left, valid_reverse = disparity_band
    row_l, row_r = ridges[..., 0].unbind(1)
    ok_l, ok_r = (ridges[..., 1] >= .5).unbind(1)
    row_gap = (row_l[..., None] - row_r[:, right]).abs()
    if packed_correlation:
        # At HD, a dense tensor-core dot product moves far less intermediate
        # data than gathering every color patch for each candidate disparity.
        vectors = features.to(torch.bfloat16) if features.is_cuda else features
        similarities = torch.bmm(vectors[:, 0], vectors[:, 1].transpose(1, 2))
        corr = similarities[:, x_index[:, None], right].float()
    else:
        corr = (features[:, 0, :, None] * features[:, 1, right]).sum(-1)
    allowed = valid_shift & ok_l[..., None] & ok_r[:, right] & (row_gap <= .90)
    allowed &= (energy[:, 0, :, None] > .012) & (energy[:, 1, right] > .012)
    cost = (corr - .18 * row_gap).masked_fill(~allowed, -torch.inf)
    best, mode = cost.max(dim=-1)
    matched = right.gather(1, mode.transpose(0, 1)).transpose(0, 1)
    mode_axis = torch.arange(right.shape[1], device=images.device)
    competitor = cost.masked_fill((mode_axis - mode[..., None]).abs() <= 2, -torch.inf).amax(dim=-1)
    reversed_cost = cost[:, reverse_left, mode_axis].masked_fill(~valid_reverse, -torch.inf)
    reverse_mode = reversed_cost.argmax(-1)
    reverse_x = reverse_left.gather(1, reverse_mode.transpose(0, 1)).transpose(0, 1)
    reciprocal = (reverse_x.gather(1, matched) - x_index).abs() <= 1
    before = cost.gather(-1, (mode - 1).clamp_min(0)[..., None]).squeeze(-1)
    after = cost.gather(-1, (mode + 1).clamp_max(right.shape[1] - 1)[..., None]).squeeze(-1)
    curvature = before - 2. * best + after
    offset = torch.where(curvature < -1.e-5, .5 * (before - after) / curvature, 0.).nan_to_num().clamp(-.5, .5)
    accepted = reciprocal & (best >= .60) & (best - competitor >= .055)
    return torch.where(accepted, matched + .5 - offset, -1.)




_MARKERLESS_V7_WIRE = 'bilateral_markerless_full_resolution_v7'
_MARKERLESS_V8_WIRE = 'bilateral_markerless_hd_wide_v8'
_MARKERLESS_V81_WIRE = 'bilateral_markerless_hd_wide_v81'
_TEMPORAL_DEPTH_WIRE_SOURCES = (_MARKERLESS_V7_WIRE, _MARKERLESS_V8_WIRE, _MARKERLESS_V81_WIRE)
_TEMPORAL_BORE_SOURCES = ('bilateral_markerless_v7_bore_center', 'bilateral_markerless_v8_bore_center', 'bilateral_markerless_v9_bore_center')


def _dlo_v7_ridge_depth(disparity, ridges, bounds):
    """Sample native stereo disparity on both ridges before the sparse CPU transfer."""
    import torch
    from torch.nn.functional import grid_sample

    batch, _, height, width = disparity.shape
    xx = torch.arange(width, device=disparity.device, dtype=torch.float32) + .5
    xx = xx.expand_as(ridges[..., 0])
    grid = torch.stack((xx * (2. / width) - 1., ridges[..., 0] * (2. / height) - 1.), dim=-1)
    values = grid_sample(disparity.float().reshape(batch * 2, 1, height, width),
                         grid.reshape(batch * 2, 1, width, 2),
                         mode='bilinear', padding_mode='border', align_corners=False)
    left, right = values.reshape(batch, 2, width).unbind(1)
    x_right = xx[:, 0] - left - .5
    i0 = x_right.floor().long().clamp(0, width - 1)
    i1 = (i0 + 1).clamp_max(width - 1)
    mix = (x_right - i0).clamp(0., 1.)

    def right_at(field):
        return torch.lerp(field.gather(1, i0), field.gather(1, i1), mix)

    right_y = right_at(ridges[:, 1, :, 0])
    right_probability = right_at(ridges[:, 1, :, 1])
    right_disp = right_at(right)
    disparity_error = (right_disp - left).abs()
    row_gap = (right_y - ridges[:, 0, :, 0]).abs()
    probability = torch.minimum(ridges[:, 0, :, 1], right_probability)
    supported = ((x_right >= 0.) & (x_right <= width - 1) & (probability >= .5) &
                 (left >= bounds[0]) & (left <= bounds[1]) & (right_disp >= bounds[0]) &
                 (right_disp <= bounds[1]) & (disparity_error <= 1.50) & (row_gap <= 1.35))
    agreement = torch.exp(-.45 * disparity_error.square() - .30 * row_gap.square())
    return torch.stack((.5 * (left + right_disp), torch.where(supported, probability * agreement, 0.)),
                       dim=-1)


def _dlo_v7_blend_disparity(columns, slopes, geometric, learned, quality, texture, bounds):
    """Use steep reciprocal intersections to debias nearby low-slope stereo estimates."""
    strength = np.abs(slopes)
    geom_ok = np.isfinite(geometric) & (geometric >= bounds[0]) & (geometric <= bounds[1])
    model_ok = (quality >= .24) & np.isfinite(learned) & (learned >= bounds[0]) & (learned <= bounds[1])
    residual = geometric - learned
    calibrators = np.flatnonzero(geom_ok & model_ok & (strength >= .35) & (np.abs(residual) <= 3.))
    if len(calibrators) >= 3:
        ordered = calibrators[np.argsort(columns[calibrators], kind='stable')]
        anchors = columns[ordered]
        offsets = residual[ordered]
        first = np.searchsorted(anchors, columns - 75., side='left')
        last = np.searchsorted(anchors, columns + 75., side='right')
        size = last - first
        # Index only the locally supported part of each row, preserving the
        # same Huber reference and the 75-pixel kernel support.
        candidates = first[:, None] + np.arange(size.max())
        near = candidates < last[:, None]
        candidates = np.minimum(candidates, len(anchors) - 1)
        gaps = columns[:, None] - anchors[candidates]
        huber = np.minimum(1., .65 / np.abs(offsets - np.median(offsets)).clip(1.e-8))
        weight = near * np.exp(-.5 * (gaps / 32.)**2) * huber[candidates]
        scale = weight.sum(axis=1)
        bias = np.divide((weight * offsets[candidates]).sum(axis=1), scale, out=np.zeros(len(columns)),
                         where=(size >= 3) & (scale > 0.))
        learned = learned + bias.clip(-1.75, 1.75)
        model_ok &= (learned >= bounds[0]) & (learned <= bounds[1])
    # Row crossings become ill-conditioned as a ridge approaches horizontal.
    # The smoothstep keeps the normal geometric estimate exactly at steep slopes.
    transition = np.clip((strength - .07) / (.35 - .07), 0., 1.)
    geometric_weight = (transition**2 * (3. - 2. * transition))**2
    texture_ok = (np.isfinite(texture) & (texture >= bounds[0]) & (texture <= bounds[1])
                  & (~model_ok | (np.abs(texture - learned) <= 1.25)))
    wg = np.where(geom_ok, .08 + .92 * geometric_weight, 0.)
    wm = np.where(model_ok, quality * (1. - geometric_weight), 0.)
    wt = np.where(texture_ok, .60 * (1. - geometric_weight), 0.)
    result = (wg * np.where(geom_ok, geometric, 0.) + wm * np.where(model_ok, learned, 0.)
              + wt * np.where(texture_ok, texture, 0.))
    total = wg + wm + wt
    return np.divide(result, total, out=np.full_like(result, np.nan), where=total > 0.)


def _dlo_v7_matched_fragments(traces, pair, bounds, texture, learned, *, column_step=3):
    """Batch both epipolar row searches and triangulate the fused sparse observations."""
    pixels = []
    slopes = []
    source = []
    for index, trace in enumerate(traces[0]):
        coords = trace.points_px
        subset = slice(2, len(coords) - 2, column_step)
        sampled = coords[subset]
        if len(sampled):
            pixels.append(sampled)
            slopes.append(np.gradient(coords[:, 1])[subset])
            source.append(np.full(len(sampled), index, dtype=int))
    if not pixels:
        return [], 0
    left = np.concatenate(pixels)
    trace_id = np.concatenate(source)
    slope = np.concatenate(slopes)
    right = _unique_crossings(np.column_stack((left, slope)), traces[1], 1, bounds)
    found = np.isfinite(right[:, 0]) & (np.abs(slope) >= .07)
    reverse = _unique_crossings(np.column_stack((right[found, 0], left[found, 1], right[found, 1])),
                                traces[0], -1, bounds)
    reciprocal = np.zeros(len(left), dtype=bool)
    reciprocal[found] = np.abs(reverse[:, 0] - left[found, 0]) <= 1.5
    geometric = np.where(reciprocal, left[:, 0] - right[:, 0], np.nan)
    columns = np.floor(left[:, 0]).astype(int)
    texture_disparity = np.where(texture[columns] >= 0., left[:, 0] - texture[columns], np.nan)
    d = _dlo_v7_blend_disparity(left[:, 0], slope, geometric, learned[columns, 0], learned[columns, 1],
                                texture_disparity, bounds)
    keep = np.isfinite(d)
    selected = left[keep]
    right = selected.copy()
    right[:, 0] -= d[keep]
    points = pair.triangulate(selected, right)
    inside = pair.in_workspace(points)
    indices = np.flatnonzero(keep)[inside]
    left_px, right_px, points = selected[inside], right[inside], points[inside]
    # Splits preserve an occlusion gap or genuine sign that matches cross paths.
    wrong_step = ((np.diff(trace_id[indices]) != 0) | (np.diff(left_px[:, 0]) > 10.) |
                  (np.diff(right_px[:, 0]) <= 0.) | (np.abs(np.diff(d[indices])) > 3.) |
                  (np.linalg.norm(np.diff(points, axis=0), axis=1) > .065))
    fragments = []
    for block in np.split(np.arange(len(points)), np.flatnonzero(wrong_step) + 1):
        if len(block) >= 4:
            window = min(11, len(block) if len(block) % 2 else len(block) - 1)
            smooth = _routing_savgol(points[block], window, 2, axis=0)
            if pair.in_workspace(smooth).all():
                fragments.append((left_px[block], smooth))
    return fragments, len(left)


def _dlo_v6_checked_peaks(coarse, refined, confidence, supported, bounds, *, max_shift=5.):
    """Accept a local refinement only when both cameras corroborate its geometry."""
    import torch

    _, _, height, width = supported.shape

    def consistent(xy):
        x, y = xy.floor().long().unbind(-1)
        safe = supported.expand(len(xy), -1, -1, -1).flatten(2)
        index = y.clamp(0, height - 1) * width + x.clamp(0, width - 1)
        inside = (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1)
        disparity = xy[:, 0, :, 0] - xy[:, 1, :, 0]
        return (safe.gather(-1, index) & inside).all(1) & (disparity >= bounds[0]) & (disparity <= bounds[1]) & (
            (xy[:, 0, :, 1] - xy[:, 1, :, 1]).abs() <= .85)

    update = ((refined - coarse).abs().amax(dim=(1, 3)) <= max_shift) & consistent(refined)
    result = torch.where(update[:, None, :, None], refined, coarse)
    return result, torch.where(consistent(result)[:, None], confidence, 0.)


def _dlo_v6_tip(landmark, supported, positive_end, end_tangent, local_tangent):
    point, confidence, _ = landmark
    if point is None or not supported or confidence < .80:
        return None, 'none'
    if positive_end is not None and point[1] < positive_end[1] - .040:
        return None, 'none'
    use_end_tangent = positive_end is not None and np.linalg.norm(point - positive_end) <= .040
    tangent = end_tangent if use_end_tangent and end_tangent is not None else local_tangent
    if tangent is None:
        return None, 'none'
    return (point, tangent, confidence), _MARKERLESS_V6_TIP


def _dlo_v6_traces(columns, height):
    keep = np.flatnonzero(columns[:, 1] >= .5)
    traces = []
    for run in np.split(keep, np.flatnonzero((np.diff(keep) > 1) |
                        (np.abs(np.diff(columns[keep, 0])) > 7.)) + 1):
        if len(run) < 6:
            continue
        y = columns[run, 0]
        window = min(11, len(y) if len(y) % 2 else len(y) - 1)
        points = np.column_stack((run + .5, _routing_savgol(y, window, 2)))
        clipped = (run == 0) | (y < 1.) | (y > height - 1.) | (run == len(columns) - 1)
        traces.append(_WireTrace(points, bool(clipped.any()), bool(clipped[-3:].any())))
    return traces


def _dlo_v6_local_tip_tangent(columns, uv, pair, neural_tangent):
    """Lift the observed near-tip image tangent at the triangulated tip depth."""
    x, y = uv[0]
    column = np.arange(len(columns)) + .5
    local = (columns[:, 1] >= .5) & (np.abs(columns[:, 0] - y) <= 4.) & (np.abs(column - x) <= 9.)
    if np.count_nonzero(local) >= 2:
        x_data, y_data = column[local], columns[local, 0]
        delta = x_data - x_data.mean()
        slope = np.dot(delta, y_data - y_data.mean()) / np.dot(delta, delta)
        image_axis = np.array([1., slope, 0.])
    elif np.linalg.norm(neural_tangent) > .1:
        image_axis = np.r_[neural_tangent, 0.]
    else:
        return None
    tangent = pair.poses[0][:3, :3] @ (pair.inverse_k @ image_axis)
    tangent /= np.linalg.norm(tangent)
    return tangent if tangent[1] >= 0. else -tangent


def _dlo_v6_wire(pair, bounds, columns, texture, height, tip, tip_xy, tip_supported, neural_tangent, *,
                 source_version=6, learned=None):
    traces = [_dlo_v6_traces(eye, height) for eye in columns]
    occluded = not all(traces) or any(len(eye) > 1 for eye in traces)
    clipped = any(trace.fov_clipped for eye in traces for trace in eye)
    fragments, samples = [], 0
    if all(traces):
        if learned is None:
            fragments, samples = _matched_wire_fragments(traces, pair, bounds, texture=texture)
        else:
            fragments, samples = _dlo_v7_matched_fragments(
                traces, pair, bounds, texture, learned, column_step=5 if source_version in (8, 9) else 3,
            )
    lines = [points for _, points in fragments]
    points = np.concatenate(lines) if lines else np.empty((0, 3))
    ids = np.repeat(np.arange(len(lines)), [len(line) for line in lines]).astype(int)
    length = float(sum(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in lines))
    positive_end = end_tangent = None
    if lines:
        line, end = max(((line, j) for line in lines for j in (0, -1)), key=lambda item: item[0][item[1], 1])
        positive_end = line[end]
        direction = positive_end - (line[3] if end == 0 else line[-4])
        norm = np.linalg.norm(direction)
        if norm > 1.e-6:
            end_tangent = direction / norm
    local = (_dlo_v6_local_tip_tangent(columns[0], tip_xy, pair, neural_tangent)
             if tip_supported and tip[0] is not None else None)
    terminal, source = _dlo_v6_tip(tip, tip_supported, positive_end, end_tangent, local)
    xyz, tangent, confidence = terminal if terminal is not None else (None, None, 0.)
    fraction = min(1., len(points) / max(samples, 1))
    return RoutingWireEstimate(
        points, ids, length, xyz, tangent, bool(lines), terminal is not None, fraction,
        occluded or len(lines) > 1, clipped,
        'observed' if terminal is not None else 'no_supported_bilateral_tip' if lines else 'no_bilateral_geometry_match',
        fraction, tip_source=source, tip_confidence=confidence,
        source={7: _MARKERLESS_V7_WIRE, 8: _MARKERLESS_V8_WIRE, 9: _MARKERLESS_V81_WIRE}.get(source_version, _MARKERLESS_V6_WIRE),
    )


def _dlo_refine_bore_pair(left, right, images, bounds):
    """Require the local center and a rim to corroborate a shared axial-disparity update."""
    left_triplet = np.vstack((left, left.mean(axis=0)))
    right_triplet = np.vstack((right, right.mean(axis=0)))
    estimates, valid = _dlo_refine_epipolar(left_triplet, right_triplet, images, bounds, radius=6)
    shift = estimates[:, 0] - right_triplet[:, 0]
    correction = shift[-1]
    if valid[-1] and abs(correction) <= 4. and np.any(valid[:2] & (np.abs(shift[:2] - correction) < 1.)):
        candidate = right + [correction, 0.]
        disparity = left[:, 0] - candidate[:, 0]
        if ((disparity >= bounds[0]) & (disparity <= bounds[1])).all():
            return candidate
    return right


def refine_routing_bore_rim(pair, gray, center):
    """Refine bearing-preserving range from reciprocal native-image gradients."""
    left, right = pair.project(np.asarray([center]))[:, 0]
    depth = float((center - pair.poses[0][:3, 3]) @ pair.poses[0][:3, 2])
    disparity = float(left[0] - right[0])
    if not np.isfinite([*left, *right, depth, disparity]).all() or depth <= 0.:
        return None
    bound = min(2., pair.focal_baseline * .012 / depth**2)
    height, width = gray[0].shape
    if np.any(np.minimum(left, right) < 17.) or np.any(np.maximum(left, right) > [width-17., height-17.]):
        return None

    # Pixel neighborhoods of several sizes rather than a model of the bore.
    # The center can be empty and see a completely different depth layer.
    yy, xx = np.mgrid[-3:4, -3:4]
    patch = np.column_stack((xx.ravel(), yy.ravel()))
    azimuth = np.pi * (np.arange(8) + .5) / 4.
    tile = (np.array([5., 8., 11.])[:, None, None]
            * np.column_stack((np.cos(azimuth), np.sin(azimuth)))).reshape(-1, 2)
    coords = tile[:, None] + patch
    annulus = np.linalg.norm(coords, axis=-1) >= 3.5
    sectors = np.tile(np.arange(8), 3)
    # Search beyond the admissible correction so a clipped optimum is rejected.
    candidates = np.arange(-12, 13) * .20
    shift = np.column_stack((candidates, np.zeros_like(candidates)))

    def gradients(image, point):
        roi = np.floor(point).astype(int)
        x, y = roi - 16
        crop = image[y:y+33, x:x+33].astype(np.float32)
        return (cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3, scale=.125),
                cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3, scale=.125)), np.array([x, y])

    image_l, offset_l = gradients(gray[0], left)
    image_r, offset_r = gradients(gray[1], right)

    def profile(fields, points):
        return np.stack([_dlo_sample(field, points.reshape(-1, 2)).reshape(points.shape[:-1])
                         for field in fields], axis=-1)

    def direction(reference, image, reference_center, candidate_center):
        a = profile(reference, reference_center + coords)
        b = profile(image, candidate_center + coords[:, None] + shift[None, :, None])
        # Ignore flat background and emphasize coherent foreground structure.
        weights = np.minimum(np.linalg.norm(a, axis=-1), .11)
        weights *= annulus * np.exp(-np.sum(patch**2, axis=-1) / 12.)
        energy_a = np.sum(a**2 * weights[..., None], axis=(1, 2))
        energy_b = np.sum(b**2 * weights[:, None, :, None], axis=(2, 3))
        similarity = np.sum(a[:, None]*b*weights[:, None, :, None], axis=(2, 3))
        similarity /= np.sqrt(np.maximum(energy_a[:, None]*energy_b, 1.e-18))
        i = np.arange(len(tile))
        k = similarity.argmax(axis=1)
        lo, hi = similarity[i, np.maximum(0, k-1)], similarity[i, np.minimum(len(candidates)-1, k+1)]
        peak = similarity[i, k]
        curvature = lo + hi - 2. * peak
        fraction = np.divide(.5*(lo-hi), curvature, out=np.zeros_like(peak), where=curvature < -1.e-5)
        correction = candidates[k] + .20 * np.clip(fraction, -.5, .5)
        remote = abs(np.arange(len(candidates))[None] - k[:, None]) >= 5
        second = np.max(np.where(remote, similarity, -1.), axis=1)
        valid = (k > 0) & (k < len(candidates)-1) & (peak >= .69) & (peak-second >= .009)
        valid &= (energy_a >= 1.e-5) & (curvature < -1.e-4)
        return correction, valid, peak

    lr, good_lr, quality_l = direction(image_l, image_r, left-offset_l, right-offset_r)
    rl, good_rl, quality_r = direction(image_r, image_l, right-offset_r, left-offset_l)
    sample = .5*(rl-lr)
    reciprocal = good_lr & good_rl & (abs(lr+rl) <= .55)

    def surrounds_center(selected):
        covered = np.isin(np.arange(4), sectors[selected] // 2)
        return np.any(covered[:2] & covered[2:])

    # The two sides of the foreground can have different disparities in
    # an oblique view. Estimate the disparity at the central bearing from
    # those side samples, without requiring a material return in the hole.
    weights = quality_l*quality_r
    offset = None
    if reciprocal.sum() >= 6 and surrounds_center(reciprocal):
        basis = np.column_stack((np.ones(reciprocal.sum()), tile[reciprocal]/11.))
        if np.linalg.cond(basis) <= 6.:
            measured = sample[reciprocal]
            coefficients = np.linalg.lstsq(basis, measured, rcond=None)[0]
            for _ in range(3):
                residual = abs(measured - basis @ coefficients)
                weight = np.sqrt(weights[reciprocal]*np.minimum(1., .20/residual.clip(1.e-8)))
                coefficients = np.linalg.lstsq(weight[:, None]*basis, weight*measured, rcond=None)[0]
            in_band = reciprocal.copy()
            in_band[reciprocal] = abs(measured-basis @ coefficients) <= .30
            if (in_band.sum() >= 5 and surrounds_center(in_band)
                    and abs(coefficients[0]) <= bound):
                offset = coefficients[0]

    # A diametric pair measures the center intercept without letting the
    # more heavily textured side of an oblique near face dominate it.
    opposite = np.flatnonzero(reciprocal.reshape(3,8)[:, :4] & reciprocal.reshape(3,8)[:, 4:])
    if len(opposite) >= 3:
        i = opposite//4*8 + opposite%4
        pairs = .5*(sample[i]+sample[i+4])
        estimate = float(np.median(pairs))
        consistent = abs(pairs-estimate) <= .20
        if (consistent.sum() >= 3 and len(np.unique(i[consistent] % 4)) >= 2
                and abs(estimate) <= bound):
            offset = float(np.median(pairs[consistent]))

    if offset is None:
        # With too few returns to check a tilt, require tighter reciprocal
        # consensus and cap the influence of a foreground surface peak.
        valid = reciprocal & (abs(sample) <= bound)
        for candidate in np.sort(sample[valid])[::-1]:
            cluster = valid & (abs(sample - candidate) <= .18)
            if cluster.sum() >= 4 and surrounds_center(cluster):
                offset = np.average(sample[cluster], weights=weights[cluster])
                break
    if offset is None:
        return None
    refined_disp = disparity + offset
    refined_uv = right.copy()
    refined_uv[0] = left[0] - refined_disp
    result = pair.triangulate(left[None], refined_uv[None])[0]
    return result if np.linalg.norm(result-center) <= .012 else None


def _dlo_decode_landmarks(prediction, supported, pair, bounds, images=None):
    if 'landmark_xy' not in prediction:
        return [_dlo_bilateral_keypoint(heatmap, supported, pair, bounds)
                for heatmap in prediction['landmarks'].transpose(1, 0, 2, 3)]
    xy, confidence = prediction['landmark_xy'], prediction['landmark_confidence']
    view, height, width = supported.shape
    pixel = np.floor(xy).clip(-1, max(height, width)).astype(np.intp)
    x, y = pixel.transpose(2, 0, 1)
    inside = (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)
    x, y = x.clip(1, width - 2), y.clip(1, height - 2)
    support = supported[np.arange(view)[:, None, None],
                        y[:, :, None] + [0, 0, 0, -1, 1],
                        x[:, :, None] + [0, -1, 1, 0, 0]].all(-1)
    disparity = xy[0, :, 0] - xy[1, :, 0]
    dy = np.abs(xy[0, :, 1] - xy[1, :, 1])
    keep = (inside & support & (confidence >= expit(.15))).all(0)
    keep &= (dy <= 1.8) & (disparity >= bounds[0]) & (disparity <= bounds[1])
    ids = np.flatnonzero(keep)
    if images is not None and keep[3:5].all():
        scale = np.array(images[0].shape[::-1]) / np.array([width, height])
        left, right = xy[:, 3:5] * scale
        candidate = _dlo_refine_bore_pair(left, right, images, np.asarray(bounds) * scale[0]) / scale
        candidate_x = np.floor(candidate[:, 0]).astype(np.intp)
        candidate_y = y[1, 3:5]
        candidate_inside = ((candidate_x > 0) & (candidate_x < width - 1)).all()
        if candidate_inside:
            candidate_inside = supported[1, candidate_y[:, None] + [0, 0, 0, -1, 1],
                                         candidate_x[:, None] + [0, -1, 1, 0, 0]].all()
        xyz = pair.triangulate(xy[0, 3:5], candidate)
        extent = np.linalg.norm(xyz[1] - xyz[0])
        if candidate_inside and .002 <= extent <= .045 and pair.in_workspace(xyz).all():
            xy = xy.copy()
            xy[1, 3:5] = candidate
    points = pair.triangulate(xy[0, ids], xy[1, ids])
    estimate = [(None, 0., None)] * xy.shape[1]
    for index, xyz, valid in zip(ids, points, pair.in_workspace(points), strict=True):
        if valid:
            estimate[index] = xyz, float(confidence[:, index].min()), float(.5 * dy[index])
    return estimate


def estimate_markerless_rectified(calibration, prediction, *, supported=None, near_m=.45, far_m=2.5,
                                  bore_priors=(), workspace_bounds_m=None, observe_compact_peg=True,
                                  images_gray=None, native_calibration=None, wire_radius_m=.005,
                                  native_workspace_masks=None):
    """Decode one calibrated rectified pair. Every reported 3D point has bilateral support."""
    if not calibration.rectified or not 0. < near_m < far_m:
        raise ValueError('markerless reconstruction requires rectified calibration and positive depth limits')
    grid = (calibration.height, calibration.width)
    shapes = dict(wire=(2, *grid), reliability=(2, *grid))
    if native_calibration is None:
        shapes.update(tangent=(2, 2, *grid), disparity=(2, *grid))
    if 'landmark_xy' in prediction:
        shapes.update(landmark_xy=(2, 5, 2), landmark_confidence=(2, 5))
    else:
        shapes.update(landmarks=(2, 5, *grid))
    prediction = {key: np.asarray(prediction[key]) for key in shapes}
    if any(prediction[key].shape != shape or not np.isfinite(prediction[key]).all() for key, shape in shapes.items()):
        raise ValueError('invalid markerless stereo predictions')
    if len(bore_priors) > 1:
        raise ValueError('markerless checkpoint observes one active bore per calibrated pair')
    supported = np.ones((2, *grid), dtype=bool) if supported is None else np.asarray(supported, dtype=bool)
    if supported.shape != (2, *grid):
        raise ValueError('markerless stereo support must have shape [2,H,W]')
    pair = _RectifiedPair(calibration, workspace_bounds_m)
    bounds = (pair.focal_baseline / far_m, pair.focal_baseline / near_m)
    images = None if images_gray is None else np.asarray(images_gray, dtype=np.float32)
    if images is not None and (images.ndim != 3 or images.shape[0] != 2
                               or any(im < g for im, g in zip(images.shape[1:], grid, strict=True))
                               or not np.isfinite(images).all()):
        raise ValueError('native grayscale stereo must be two finite matching images')
    decode_landmarks = _dlo_decode_landmarks if native_calibration is None else _dlo_v5_decode_landmark_points
    tip, *keys = decode_landmarks(prediction, supported, pair, bounds, images)
    if native_calibration is None:
        wire = _dlo_fit_wire(prediction, supported, pair, bounds, tip, images)
    else:
        if images is None or not native_calibration.rectified or images.shape[-2:] != (
            native_calibration.height, native_calibration.width,
        ):
            raise ValueError('native wire geometry requires matching rectified RGB calibration')
        native_pair = _RectifiedPair(native_calibration, workspace_bounds_m)
        if native_workspace_masks is None:
            native_workspace_masks = native_pair.workspace_masks(*images.shape[-2:])
        native_bounds = (native_pair.focal_baseline / far_m, native_pair.focal_baseline / near_m)
        wire = _dlo_fit_wire_geometry(
            prediction, supported, native_pair, native_bounds, images, tip, wire_radius_m, native_workspace_masks,
        )
    prior = bore_priors[0] if bore_priors else None
    if native_calibration is not None:
        peg = (_dlo_v5_peg_from_pair(prediction, supported, pair, bounds, prior,
                                    landmarks=(tip, *keys), images=images) if observe_compact_peg else None)
        bore = _dlo_v5_bore_center(keys[2], prior)
        return RoutingStereoEstimate(wire, (bore,), calibration.sha256, peg)
    peg = None
    if observe_compact_peg:
        peg = RoutingPegEstimate(reason='peg_bilateral_landmarks_unavailable')
        if all(point is not None for point, _, _ in keys[:2]):
            endpoints = np.stack([keys[0][0], keys[1][0]])
            axis = endpoints[1] - endpoints[0]
            length = np.linalg.norm(axis)
            if .035 <= length <= .34:
                peg = RoutingPegEstimate(endpoints, axis / length, True, reason='observed_markerless')
    slot = prior.slot if prior is not None else 'bore_0'
    source = 'bilateral_markerless_bore_rim_landmarks'
    bore = RoutingBoreEstimate(slot, reason='bore_bilateral_landmarks_unavailable', source=source)
    (entry, confidence0, rms0), (exit_point, confidence1, rms1) = keys[2:]
    if entry is not None and exit_point is not None:
        axis = exit_point - entry
        thickness = np.linalg.norm(axis)
        if .002 <= thickness <= .045:
            axis /= thickness
            center = (entry + exit_point) * .5
            cell = residual = None
            if prior is not None:
                if axis @ np.asarray(prior.forward_hint_xyz) < 0.:
                    entry, axis = exit_point, -axis
                local = np.asarray(prior.grid_axes_xyz) @ (center - prior.grid_origin_m)
                index = np.rint(local / prior.grid_spacing_m).astype(int)
                residual = float(np.linalg.norm(local - index * prior.grid_spacing_m))
                if residual <= .012:
                    cell = tuple(map(int, index))
            bore = RoutingBoreEstimate(slot, center, axis, entry, True, min(confidence0, confidence1),
                                       cell, residual, float(np.hypot(rms0, rms1) / np.sqrt(2.)),
                                       reason='observed_markerless', source=source, axial_thickness_m=float(thickness))
    return RoutingStereoEstimate(wire, (bore,), calibration.sha256, peg)


def load_stereo_dlo(path, *, device='cpu'):
    """Load an opt-in markerless predictor with an explicit input and feature contract."""
    import torch
    from dh116.physics.stereo_dlo_net import (
        DLO_CHECKPOINT_SCHEMA,
        DLO_CHECKPOINT_SCHEMA_V2,
        DLO_CHECKPOINT_SCHEMA_V3,
        DLO_CHECKPOINT_SCHEMA_V4,
        DLO_CHECKPOINT_SCHEMA_V5,
        DLO_CHECKPOINT_SCHEMA_V6,
        DLO_CHECKPOINT_SCHEMA_V7,
        DLO_CHECKPOINT_SCHEMA_V8,
        DLO_CHECKPOINT_SCHEMA_V9,
        DLO_V8_INPUT_SHAPE,
        StereoDLOFixtureNet,
    )

    state = torch.load(path, map_location='cpu', weights_only=True)
    versions = {
        DLO_CHECKPOINT_SCHEMA: 1, DLO_CHECKPOINT_SCHEMA_V2: 2,
        DLO_CHECKPOINT_SCHEMA_V3: 3, DLO_CHECKPOINT_SCHEMA_V4: 4, DLO_CHECKPOINT_SCHEMA_V5: 5, DLO_CHECKPOINT_SCHEMA_V6: 6,
        DLO_CHECKPOINT_SCHEMA_V7: 7, DLO_CHECKPOINT_SCHEMA_V8: 8, DLO_CHECKPOINT_SCHEMA_V9: 9,
    }
    if (not isinstance(state, dict) or state.get('schema') not in versions
            or type(state.get('fuse_epipolar')) is not bool
            or not isinstance(state.get('model'), dict)):
        raise ValueError('invalid markerless stereo checkpoint schema')
    shape = state.get('input_shape')
    version = versions[state['schema']]
    if not isinstance(shape, (list, tuple)) or len(shape) != 2 or any(type(v) is not int for v in shape):
        raise ValueError('invalid markerless stereo checkpoint resolution')
    if version in (8, 9):
        if tuple(shape) != DLO_V8_INPUT_SHAPE:
            raise ValueError('V8 markerless checkpoints require 1280x720 resolution')
    elif any(not 16 <= v <= 512 or v % 8 for v in shape):
        raise ValueError('invalid markerless stereo checkpoint resolution')
    model = StereoDLOFixtureNet(fuse_epipolar=state['fuse_epipolar'], version=version)
    model.load_state_dict(state['model'], strict=True)
    model.input_shape = tuple(shape)
    model.balanced_v82 = state.get('training_recipe') in (
        'balanced-background-hd-wide-calibrated-v8.2', 'candidate-c-studio-v8.3', 'candidate-c-studio-v8.4')
    model.source_studio_sha256 = tuple(state.get('source_studio_sha256', ()))
    model.source_calibration_sha256 = tuple(state.get('source_calibration_sha256', ()))
    model.inference_amp = state.get('inference_amp', 'bfloat16' if model.version >= 3 else None)
    if model.inference_amp not in (None, 'bfloat16', 'float16'):
        raise ValueError('unsupported markerless inference precision')
    return model.eval().to(device)


class RoutedStereoEstimator:
    """Estimate from stereo RGB with the routing tip at the positive image-column end."""

    def __init__(
        self, calibration: StereoCalibration, *, near_m: float = 0.45, far_m: float = 2.5,
        wire_radius_m: float = 0.005, bore_priors: tuple[BoreFitPrior, ...] = (),
        workspace_bounds_m=None, observe_compact_peg=False, peg_workspace_bounds_m=None, markerless_model=None,
        max_instances=1,
    ):
        if not isinstance(calibration, StereoCalibration):
            raise TypeError('StereoCalibration required')
        if not 0 < near_m < far_m or not np.isfinite(far_m) or not 0 < wire_radius_m < near_m:
            raise ValueError('invalid routing stereo depth bounds or wire radius')
        if len(bore_priors) > 1:
            raise ValueError('routing marker arrangement identifies a single bore per camera pair')
        self.calibration = calibration
        self.markerless_model = markerless_model
        if type(max_instances) is not int or max_instances < 1:
            raise ValueError('max_instances must be a positive integer')
        if max_instances > 1 and getattr(markerless_model, 'version', 0) < 6:
            raise ValueError('multiple optical instances require the native-resolution markerless model')
        self.max_instances = max_instances
        self.near_m = near_m
        self.far_m = far_m
        self.wire_radius_m = wire_radius_m
        self.bore_priors = tuple(bore_priors)
        self.observe_compact_peg = observe_compact_peg
        self.peg_workspace_bounds = None if peg_workspace_bounds_m is None else np.asarray(peg_workspace_bounds_m, dtype=float)
        if self.peg_workspace_bounds is not None:
            bounds = self.peg_workspace_bounds
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[0] >= bounds[1]).any():
                raise ValueError('ordered finite XYZ peg search bounds required')
        self._peg_masks = None
        self.workspace_bounds = None
        if workspace_bounds_m is not None:
            workspace = np.array(workspace_bounds_m, dtype=np.float64, copy=True)
            if workspace.shape != (2, 3) or not np.isfinite(workspace).all() or np.any(workspace[1] <= workspace[0]):
                raise ValueError('ordered finite XYZ routing work volume required')
            self.workspace_bounds = workspace
        self._bore_masks = {}
        self._workspace_masks = None
        self._workspace_calibration_sha256 = None

    def estimate(self, left_rgb, right_rgb) -> tuple[RoutingStereoEstimate, ...]:
        """Return independent measurements for each BCHW frame pair."""
        import torch

        native_model = getattr(self.markerless_model, 'version', 1) in (6, 7, 8, 9)
        if native_model and self.calibration.rectified:
            return self._estimate_markerless_v6(left_rgb, right_rgb, self.calibration)
        left_is_byte = isinstance(left_rgb, torch.Tensor) and left_rgb.dtype == torch.uint8
        right_is_byte = isinstance(right_rgb, torch.Tensor) and right_rgb.dtype == torch.uint8
        if left_is_byte != right_is_byte:
            raise ValueError('RGB stereo requires matching input dtypes')
        if left_is_byte:
            left_rgb, right_rgb = (eye.float().div_(255.) for eye in (left_rgb, right_rgb))
        if self.markerless_model is not None and self.calibration.rectified:
            return self._estimate_markerless(left_rgb, right_rgb, self.calibration, None, None)
        left, right, calibration, left_valid, right_valid = rectify_rgb(
            left_rgb, right_rgb, self.calibration, return_masks=True,
        )
        if native_model:
            return self._estimate_markerless_v6(left, right, calibration, left_valid, right_valid)
        if self.markerless_model is not None:
            return self._estimate_markerless(left, right, calibration, left_valid, right_valid)
        images = [image.detach().cpu() for image in (left, right)]
        supported = [mask.detach().cpu().numpy() for mask in (left_valid, right_valid)]
        wire = [wire_colour_mask(image).numpy() for image in images]
        colors = [image.permute(0, 2, 3, 1).numpy() for image in images]
        pair = _RectifiedPair(calibration, self.workspace_bounds)
        calibration_sha = calibration.sha256
        if self._workspace_calibration_sha256 != calibration_sha:
            self._workspace_masks = pair.workspace_masks(calibration.height, calibration.width)
            self._bore_masks.clear()
            if self.peg_workspace_bounds is not None:
                peg_pair = _RectifiedPair(calibration, self.peg_workspace_bounds)
                self._peg_masks = peg_pair.workspace_masks(calibration.height, calibration.width)
            for prior in self.bore_priors:
                if prior.marker_search_half_extent_m is not None:
                    center = np.asarray(prior.grid_origin_m)
                    extent = np.asarray(prior.marker_search_half_extent_m)
                    marker_pair = _RectifiedPair(calibration, (center - extent, center + extent))
                    self._bore_masks[prior.slot] = marker_pair.workspace_masks(calibration.height, calibration.width)
            self._workspace_calibration_sha256 = calibration_sha
        if self._workspace_masks is not None:
            supported = [mask & workspace[None] for mask, workspace in zip(supported, self._workspace_masks, strict=True)]
        results = []
        for lane, (left_mask, right_mask) in enumerate(zip(*wire)):
            views = [image[lane] for image in colors]
            valid = [mask[lane] for mask in supported]
            estimate = _fit_wire(
                (left_mask, right_mask), valid, pair, self.near_m, self.far_m, self.wire_radius_m,
            )
            bores = []
            for prior in self.bore_priors:
                marker_masks = self._bore_masks.get(prior.slot)
                marker_valid = valid if marker_masks is None else [
                    mask & marker_mask for mask, marker_mask in zip(valid, marker_masks, strict=True)
                ]
                bores.append(_fit_bore(views, marker_valid, pair, prior, self.near_m, self.far_m))
            peg = None
            if self.observe_compact_peg:
                peg_masks = valid if self._peg_masks is None else [
                    mask & workspace for mask, workspace in zip(valid, self._peg_masks, strict=True)
                ]
                peg_pair = pair if self.peg_workspace_bounds is None else _RectifiedPair(calibration, self.peg_workspace_bounds)
                peg = _fit_peg(views, peg_masks, peg_pair, self.near_m, self.far_m)
            results.append(RoutingStereoEstimate(estimate, tuple(bores), calibration_sha, peg))
        return tuple(results)

    def _estimate_markerless(self, left, right, calibration, left_valid, right_valid):
        import torch
        from torch.nn import functional as F

        from dh116.physics.stereo_dlo_net import DLO_INPUT_HEIGHT, DLO_INPUT_WIDTH
        from dh116.physics.vision import stere_resol__resize_calibration

        # Rectified native cameras already have full support. Defer their value
        # check to the prediction transfer to avoid three GPU synchronization
        # points per eye for finiteness and range.
        needs_rgb_validation = left_valid is None
        if needs_rgb_validation and (
            not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor)
            or left.shape != right.shape or left.ndim != 4
            or left.shape[1:] != (3, calibration.height, calibration.width) or left.shape[0] < 1
            or not left.is_floating_point() or left.dtype != right.dtype or left.device != right.device
        ):
            raise ValueError('RGB stereo requires matching float [B,3,H,W] tensors')
        shape = getattr(self.markerless_model, 'input_shape', (DLO_INPUT_HEIGHT, DLO_INPUT_WIDTH))
        device = next(self.markerless_model.parameters()).device
        version = getattr(self.markerless_model, 'version', 1)
        half_grid = version >= 3
        native_refinement = version >= 4
        geometry_matching = version >= 5
        raster_shape = tuple(side // 2 for side in shape) if half_grid else shape
        if self._workspace_calibration_sha256 != calibration.sha256:
            self._markerless_calibration = stere_resol__resize_calibration(
                calibration, raster_shape[1], raster_shape[0],
            )
            if geometry_matching:
                native_pair = _RectifiedPair(calibration, self.workspace_bounds)
                self._workspace_masks = native_pair.workspace_masks(calibration.height, calibration.width)
                fxb = float(self._markerless_calibration.K_left[0, 0]) * calibration.baseline_m
                self._markerless_geometry_bounds = (fxb / self.far_m, fxb / self.near_m)
            self._workspace_calibration_sha256 = calibration.sha256
        reduced = self._markerless_calibration
        images = None
        with torch.inference_mode():
            rgb = torch.stack((left, right), dim=1)
            gpu_images = native_refinement and rgb.device.type != 'cpu'
            if native_refinement:
                gray = rgb[:, :, 0].mul(.299).add(rgb[:, :, 1], alpha=.587).add(rgb[:, :, 2], alpha=.114)
                if not gpu_images:
                    images = gray.numpy()
            pair = rgb.to(device=device, dtype=torch.float32)
            if needs_rgb_validation:
                lower, upper = torch.aminmax(pair)
                rgb_bounds = torch.stack((lower, upper)).reshape(1, 1, 2).expand(pair.shape[0], 2, 2)
            if pair.shape[-2:] != tuple(shape):
                pair = F.interpolate(pair.flatten(0, 1), size=shape, mode='area').unflatten(0, (-1, 2))
            amp_dtype = getattr(self.markerless_model, 'inference_amp', None)
            amp_enabled = device.type == 'cuda' and amp_dtype is not None
            with torch.autocast(device_type='cuda', dtype=getattr(torch, amp_dtype or 'bfloat16'),
                                enabled=amp_enabled):
                if geometry_matching:
                    prediction = self.markerless_model.forward_half(pair, with_landmark_coordinates=False)
                elif half_grid:
                    prediction = self.markerless_model.forward_half(pair)
                else:
                    prediction = self.markerless_model(pair)
            support = None
            if not needs_rgb_validation:
                invalid = (~torch.stack((left_valid, right_valid), dim=1)).to(device=device, dtype=torch.float32)
                support = 1. - F.adaptive_max_pool2d(invalid, raster_shape)
            has_subpixel = geometry_matching or 'landmark_xy' in prediction
            channels = [prediction['wire'][:, :, None], prediction['reliability'][:, :, None]]
            if not geometry_matching:
                channels.extend((prediction['tangent'], prediction['disparity'][:, :, None]))
            support_index = sum(values.shape[2] for values in channels)
            if support is not None:
                channels.append(support[:, :, None])
            if not has_subpixel:
                channels.append(prediction['landmarks'])
            dense = torch.cat(channels, dim=2)
            payload = dense.flatten(2)
            if has_subpixel:
                if geometry_matching:
                    xy, confidence = _dlo_joint_epipolar_landmark_peaks(
                        prediction['landmarks'], None if support is None else support > .5,
                        self._markerless_geometry_bounds,
                    )
                else:
                    xy = prediction['landmark_xy'] * .5 if half_grid else prediction['landmark_xy']
                    confidence = prediction['landmark_confidence']
                landmarks = torch.cat((xy, confidence[..., None]), -1)
                payload = torch.cat((payload, landmarks.flatten(2)), -1)
            if needs_rgb_validation:
                payload = torch.cat((payload, rgb_bounds), -1)
            if gpu_images:
                payload = torch.cat((payload, gray.to(device).flatten(2)), -1)
            packed = payload.cpu().numpy()
        if gpu_images:
            image_size = calibration.height * calibration.width
            images = packed[..., -image_size:].reshape(-1, 2, calibration.height, calibration.width)
            packed = packed[..., :-image_size]
        if needs_rgb_validation:
            lower, upper = packed[0, 0, -2:]
            if not np.isfinite([lower, upper]).all() or lower < 0. or upper > 1.:
                raise ValueError('RGB stereo must be finite in [0,1]')
            packed = packed[..., :-2]
        estimates = []
        dense_size = int(dense[0, 0].numel())
        for lane_idx, lane in enumerate(packed):
            raster = lane[:, :dense_size].reshape(2, -1, *raster_shape)
            fields = dict(wire=raster[:, 0], reliability=raster[:, 1])
            if not geometry_matching:
                fields.update(tangent=raster[:, 2:4], disparity=raster[:, 4])
            if has_subpixel:
                points = lane[:, dense_size:].reshape(2, 5, 3)
                fields.update(landmark_xy=points[..., :2], landmark_confidence=points[..., 2])
            else:
                fields.update(landmarks=raster[:, support_index + int(support is not None):])
            estimate = estimate_markerless_rectified(
                reduced, fields, supported=None if support is None else raster[:, support_index] > .5,
                near_m=self.near_m, far_m=self.far_m,
                bore_priors=self.bore_priors, workspace_bounds_m=self.workspace_bounds,
                observe_compact_peg=self.observe_compact_peg,
                images_gray=None if images is None else images[lane_idx],
                native_calibration=calibration if geometry_matching else None,
                wire_radius_m=self.wire_radius_m, native_workspace_masks=self._workspace_masks,
            )
            estimates.append(replace(estimate, calibration_sha256=calibration.sha256,
                                     inference_calibration_sha256=reduced.sha256))
        return tuple(estimates)


    def _estimate_markerless_v6(self, left, right, calibration, left_valid=None, right_valid=None):
        import torch
        from torch.nn import functional as F

        from dh116.physics.vision import stere_resol__resize_calibration

        if (not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor)
                or left.shape != right.shape or left.ndim != 4
                or left.shape[1:] != (3, calibration.height, calibration.width) or left.shape[0] < 1
                or left.dtype != right.dtype or left.device != right.device
                or (left.dtype != torch.uint8 and not left.is_floating_point())):
            raise ValueError('RGB stereo requires matching uint8 or float [B,3,H,W] tensors')
        model = self.markerless_model
        fused_depth = model.version >= 7 and model.fuse_epipolar
        v7 = model.version >= 7
        hd_wide = model.version in (8, 9)
        adaptive_fixture = model.version == 9
        device = next(model.parameters()).device
        shape = tuple(getattr(model, 'input_shape', (calibration.height, calibration.width)))
        height, width = shape
        if hd_wide and ((calibration.height, calibration.width) != shape or abs(calibration.baseline_m - .16) > 1.e-9):
            raise ValueError('V8 markerless inference requires the native 1280x720, 0.16 m rectified pair')
        cache_key = (calibration.sha256, shape, device)
        if getattr(self, '_v6_cache_key', None) != cache_key:
            reduced = (calibration if shape == (calibration.height, calibration.width)
                       else stere_resol__resize_calibration(calibration, width, height))
            self._v6_pair = pair = _RectifiedPair(reduced, self.workspace_bounds)
            self._v6_bounds = (pair.focal_baseline / self.far_m, pair.focal_baseline / self.near_m)
            work = pair.workspace_masks(height, width)
            self._v6_support = (torch.ones((1, 2, height, width), dtype=torch.bool, device=device) if work is None
                                else torch.from_numpy(np.stack(work)[None]).to(device))
            self._v6_coarse_support = F.max_pool2d((~self._v6_support).float(), 2, 2) == 0.
            columns = torch.arange(width, device=device)[:, None]
            shifts = torch.arange(int(np.ceil(self._v6_bounds[0])), int(np.floor(self._v6_bounds[1])) + 1,
                                  device=device)
            right_x, left_x = columns - shifts, columns + shifts
            self._v6_band = (right_x.clamp(0, width - 1), right_x >= 0,
                             left_x.clamp(0, width - 1), left_x < width)
            self._v6_cache_key = cache_key
            self._v6_calibration_sha256 = reduced.sha256
            self._v81_peg_geometry = None
            if adaptive_fixture and self.observe_compact_peg:
                left_k, right_k = pair.k, reduced.K_right.numpy()
                prior = self.bore_priors[0] if self.bore_priors else None
                direction = np.array((1., 0., 0.) if prior is None else prior.board_normal_xyz)
                self._v81_peg_geometry = (
                    torch.tensor([left_k[0, 0], left_k[1, 1], left_k[0, 2],
                                  left_k[1, 2], right_k[0, 2], pair.focal_baseline],
                                 dtype=torch.float32, device=device) * .5,
                    torch.tensor(pair.poses[0][:3, :3], dtype=torch.float32, device=device),
                    torch.tensor(direction / np.linalg.norm(direction), dtype=torch.float32, device=device),
                )
        pair, bounds = self._v6_pair, self._v6_bounds
        byte_rgb = left.dtype == torch.uint8
        with torch.inference_mode():
            dtype = torch.bfloat16 if hd_wide and byte_rgb and device.type == 'cuda' else torch.float32
            plane = 3 * left.shape[-2] * left.shape[-1]
            packed_views = (adaptive_fixture and byte_rgb and left.device.type == 'cpu' and right.device == left.device
                            and left.stride() == right.stride() == (2 * plane, height * width, width, 1)
                            and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
                            and right.storage_offset() - left.storage_offset() == plane)
            if packed_views:
                images = left.as_strided((len(left), 2, *left.shape[1:]), (2 * plane, plane, *left.stride()[1:]))
                images = images.to(device, non_blocking=True).to(dtype=dtype)
            else:
                left_device, right_device = (image.to(device, non_blocking=v7) for image in (left, right))
                images = torch.stack((left_device, right_device), dim=1).to(dtype=dtype)
            if byte_rgb:
                images.mul_(1. / 255.)
                image_bounds = None
            else:
                image_bounds = torch.stack(torch.aminmax(images))
            if images.shape[-2:] != shape:
                images = F.interpolate(images.flatten(0, 1), size=shape, mode='area').unflatten(0, (-1, 2))
            support = self._v6_support
            if left_valid is not None:
                validity = torch.stack((left_valid, right_valid), dim=1).to(device, torch.float32)
                support = support & (F.interpolate(validity, size=shape, mode='area') > .999)
            coarse_support = (self._v6_coarse_support if left_valid is None
                              else F.max_pool2d((~support).float(), 2, 2) == 0.)
            gray = images[:, :, 0].float().mul(.299)
            gray.add_(images[:, :, 1], alpha=.587).add_(images[:, :, 2], alpha=.114)
            amp = getattr(model, 'inference_amp', None)
            with torch.autocast(device_type='cuda', dtype=getattr(torch, amp or 'bfloat16'),
                                enabled=device.type == 'cuda' and amp is not None):
                prediction = model.forward_half(images, with_landmark_coordinates=False)
                coarse_xy, confidence = _dlo_joint_epipolar_landmark_peaks(
                    prediction['landmarks'], coarse_support, (bounds[0] * .5, bounds[1] * .5), suppress=True,
                    peg_geometry=self._v81_peg_geometry, compact_logits=getattr(model, 'balanced_v82', False),
                )
                coarse_xy = 2. * coarse_xy
                refined_xy, matching, semantic_xy = model.refine_landmarks(
                    prediction, coarse_xy, return_support=True, return_semantic=True,
                )
            if model.fuse_epipolar:
                corr, reciprocal_error, shift = matching.float().unbind(-1)
                if v7:
                    reliable = ((corr >= .50) & (reciprocal_error <= 1.0)) | (shift <= .55)
                else:
                    reliable = ((corr >= .55) & (reciprocal_error <= .9)) | (shift <= .25)
                    # The legacy 9x9 template can track a moving hand near the tip.
                    reliable[:, 0] &= ((corr[:, 0] >= .72) & (reciprocal_error[:, 0] <= .55)) | (shift[:, 0] <= .25)
                refined_xy = torch.where(reliable[:, None, :, None], refined_xy, semantic_xy)
            refined_xy, confidence = _dlo_v6_checked_peaks(coarse_xy, refined_xy.float(), confidence, support,
                                                           bounds, max_shift=10. if adaptive_fixture else 5.)
            ridges = _dlo_v6_ridges(prediction['wire'], prediction['reliability'], support)
            texture = (_dlo_v6_texture_matches(gray, ridges, self._v6_band, packed_correlation=hd_wide)
                       if self._v6_band[0].shape[1] >= 3 else torch.full_like(ridges[:, 0, :, 0], -1.))
            tip = model.native_tip_support(prediction, refined_xy).float()
            channels = [ridges.flatten(1), texture, refined_xy.flatten(1), confidence.flatten(1), tip.flatten(1)]
            if v7:
                channels.append((semantic_xy[:, 0, :, 1] - semantic_xy[:, 1, :, 1]).abs())
            if fused_depth:
                learned = _dlo_v7_ridge_depth(prediction['disparity'], ridges, bounds)
                channels.append(learned.flatten(1))
            if adaptive_fixture:
                if model.fuse_epipolar:
                    agreement = (corr >= .48) & (reciprocal_error <= 1.25) & (shift <= 6.)
                    fixture_support = torch.where(agreement, corr.clamp(0., 1.) * torch.exp(-.4 * reciprocal_error), 0.)
                else:
                    fixture_support = confidence.amin(dim=1)
                channels.append(fixture_support)
            if self.max_instances > 1:
                instance_xy, instance_confidence = _dlo_joint_epipolar_landmark_peaks(
                    prediction['landmarks'], coarse_support, (bounds[0] * .5, bounds[1] * .5),
                    max_instances=self.max_instances,
                )
                channels.extend((2. * instance_xy.flatten(1), instance_confidence.flatten(1)))
            if adaptive_fixture and getattr(self, 'capture_cantilever_maps', False):
                # Reuse the same inference pass and native calibrated raster.
                contour = torch.minimum(prediction['wire'], prediction['reliability']+2.)
                self.cantilever_maps = contour.sigmoid().mul_(255.).round_().byte().cpu().numpy()
                self.cantilever_tip_maps = prediction['native_landmarks'][:,:,0].sigmoid().mul_(255.).round_().byte().cpu().numpy()
            payload = torch.cat(channels, dim=-1)
            if image_bounds is not None:
                payload = torch.cat((payload, image_bounds[None].expand(len(images), -1)), dim=-1)
            packed = payload.cpu().numpy()
        if image_bounds is not None:
            lower, upper = packed[0, -2:]
            if not np.isfinite([lower, upper]).all() or lower < 0. or upper > 1.:
                raise ValueError('RGB stereo must be finite in [0,1]')
            packed = packed[:, :-2]
        prior = self.bore_priors[0] if self.bore_priors else None
        estimates = []
        for lane in packed:
            ridge_data, horizontal, xy, xy_confidence, tip_data, trailing = np.split(
                lane, (4 * width, 5 * width, 5 * width + 20, 5 * width + 30, 5 * width + 36),
            )
            instances = None
            if self.max_instances > 1:
                from dh116.physics.stereo_dlo_net import LANDMARKS

                fields = len(LANDMARKS) * self.max_instances
                trailing, pixels, scores = np.split(trailing, (len(trailing) - 6 * fields, len(trailing) - 2 * fields))
                pixels = pixels.reshape(2, len(LANDMARKS), self.max_instances, 2)
                scores = scores.reshape(2, len(LANDMARKS), self.max_instances)
                instances = {
                    name: [{'left_xy': pixels[0, i, j].tolist(), 'right_xy': pixels[1, i, j].tolist(),
                            'confidence': float(scores[:, i, j].min())}
                           for j in np.flatnonzero((scores[:, i] >= .54).all(0))]
                    for i, name in enumerate(LANDMARKS)
                }
            xy, xy_confidence = xy.reshape(2, 5, 2).astype(float), xy_confidence.reshape(2, 5)
            tip_data = tip_data.reshape(2, 3)
            tip_supported = bool((tip_data[:, 0] >= .50).all())
            ids = np.flatnonzero((xy_confidence >= .54).all(0))
            xyz = pair.triangulate(xy[0, ids], xy[1, ids])
            points = [(None, 0., None)] * 5
            row_error = .5 * np.abs(xy[0, :, 1] - xy[1, :, 1])
            if v7:
                row_error = np.maximum(row_error, .5 * trailing[:5])
            for index, position, inside in zip(ids, xyz, pair.in_workspace(xyz), strict=True):
                if inside:
                    points[index] = position, float(xy_confidence[:, index].min()), float(row_error[index])
            depth = None
            if adaptive_fixture:
                fixture_support, trailing = trailing[-5:], trailing[:-5]
            if v7:
                depth = trailing[5:].reshape(width, 2) if fused_depth else np.zeros((width, 2))
            wire = _dlo_v6_wire(pair, bounds, ridge_data.reshape(2, width, 2), horizontal, height, points[0],
                                xy[:, 0], tip_supported, tip_data[0, 1:], source_version=model.version,
                                learned=depth)
            bore_source = (f'bilateral_markerless_v{model.version}_bore_center'
                           if v7 else 'bilateral_markerless_v6_bore_center')
            bore = replace(_dlo_v5_bore_center(points[3], prior), source=bore_source,
                           stereo_support=float(fixture_support[3]) if adaptive_fixture else None)
            peg = None
            if self.observe_compact_peg:
                peg = _dlo_v5_peg_from_pair(None, None, pair, bounds, prior, landmarks=points)
                if peg.valid:
                    if v7:
                        peg = replace(peg, reason=f'observed_markerless_v{model.version}', confidence=min(points[1][1], points[2][1]),
                                      epipolar_error_px=float(2. * max(row_error[1], row_error[2])),
                                      stereo_support=float(min(fixture_support[1:3])) if adaptive_fixture else None)
                    else:
                        peg = replace(peg, reason='observed_markerless_v6')
            estimates.append(RoutingStereoEstimate(wire, (bore,), calibration.sha256, peg,
                                                   self._v6_calibration_sha256, pair.poses[0][:3, 2],
                                                   pair.poses[0][:3, 3] if v7 else None, instances))
        return tuple(estimates)



def _dlo_v6_static_residual(delta, view_depth_axis):
    if view_depth_axis is not None:
        # Stereo has greater uncertainty along viewing depth than across the
        # image; compare an ellipsoid instead of a world-space sphere.
        delta = delta - .70 * (delta @ view_depth_axis)[..., None] * view_depth_axis
    return np.linalg.norm(delta, axis=-1).max(axis=-1)


def _dlo_v6_static_consensus(samples, radius, view_depth_axis, minimum=5):
    """Select a coherent group before a bounded-influence fit of a static feature."""
    if len(samples) < minimum:
        return None
    samples = np.stack(samples)
    distances = _dlo_v6_static_residual(samples[:, None] - samples[None, :], view_depth_axis)
    compatible = distances <= radius
    cohort = compatible[compatible.sum(axis=1).argmax()]
    if cohort.sum() < minimum:
        return None
    points = samples[cohort]
    center = np.median(points, axis=0)
    for _ in range(2):
        residual = _dlo_v6_static_residual(points - center, view_depth_axis)
        weights = np.minimum(1., (.35 * radius) / residual.clip(1.e-8))
        center = np.average(points, axis=0, weights=weights)
    return center, int(cohort.sum())


def _dlo_v7_static_residual(delta, depth_axis):
    if depth_axis is not None:
        delta = delta - .45 * (delta @ depth_axis)[..., None] * depth_axis
    return np.linalg.norm(delta, axis=-1).max(axis=-1)


def _dlo_v7_terminal_support(wire, point):
    if not wire.valid or len(wire.points_m) == 0:
        return False
    points = wire.points_m
    terminal = points[points[:, 1] >= np.max(points[:, 1]) - .060]
    return bool(np.min(np.linalg.norm(terminal - point, axis=1)) <= .025)


def stereo_landmarks_occluded(points, measured_links, camera_centers, *, link_radius_m=.018):
    """Check both camera rays against foreground link centers from proprioception."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    links = np.asarray(measured_links, dtype=float).reshape(-1, 3)
    eyes = np.asarray(camera_centers, dtype=float).reshape(-1, 3)
    rays = points[None] - eyes[:, None]
    distances = np.linalg.norm(rays, axis=-1)
    unit = rays / distances.clip(1.e-8)[..., None]
    offset = links[None] - eyes[:, None]
    depth = np.einsum('epd,eld->epl', unit, offset)
    distance_sq = np.einsum('eld,eld->el', offset, offset)[:, None] - depth ** 2
    return bool(((depth > 0.) & (depth < distances[..., None] - .008)
                 & (distance_sq <= link_radius_m ** 2)).any())


@dataclass(frozen=True)
class RoutingFixtureLock:
    bores: tuple[RoutingBoreEstimate, ...]
    peg: RoutingPegEstimate | None
    dense_pegs: tuple[RoutingPegEstimate, ...] = ()
    board_front_x_m: float | None = None

    def pegs_ready(self, count, *, require_dense):
        if not require_dense:
            return count == 0 or self.peg is not None
        return len(self.pegs_for_control(count)) == count

    def pegs_for_control(self, count):
        if count == 1 and self.peg is not None and self.peg.reason in (
            'locked_bilateral_optical_peg_consensus', 'locked_short_optical_peg_consensus',
        ):
            return (self.peg,)
        return self.dense_pegs if len(self.dense_pegs) == count else ()


class RoutingFixtureScan:
    """Commit static geometry once from independently qualified, clear stereo frames."""

    def __init__(self, bore_slots, *, min_samples=6, peg_min_samples=4, board_normal_xyz=(1., 0., 0.),
                 fuse_peg_transverse=False, allow_short_optical_peg=False, single_peg=True):
        self.fuse_peg_transverse = fuse_peg_transverse
        self.allow_short_optical_peg = allow_short_optical_peg
        self.bore_slots = tuple(bore_slots)
        self.min_samples = min_samples
        self.peg_min_samples = peg_min_samples
        self.dense_frames = []
        self.front_planes = []
        self.single_peg = single_peg
        self.bore_rim_centers = {slot: [] for slot in self.bore_slots}
        normal = np.asarray(board_normal_xyz, dtype=float)
        if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1.e-6:
            raise ValueError('fixture scan requires a calibrated board normal')
        self.board_normal = normal / np.linalg.norm(normal)
        self.samples = {slot: [] for slot in (*self.bore_slots, None)}
        self.calibration_sha = None
        self.lock = None

    def observe(self, estimate, *, occluded_fixtures=()):
        if self.lock is not None:
            return
        if self.calibration_sha is None:
            self.calibration_sha = estimate.calibration_sha256
        if self.calibration_sha != estimate.calibration_sha256:
            raise ValueError('fixture scan calibration changed')
        for bore in estimate.bores:
            if bore.slot in self.samples and bore.slot not in occluded_fixtures and self.supports_bore(bore):
                self.samples[bore.slot].append((bore.center_m[None], bore))
        peg = estimate.peg
        if (peg is not None and None not in occluded_fixtures and peg.valid and peg.endpoints_m is not None
                and .035 <= peg.length_m <= .34
                and self._supported(peg.confidence, peg.epipolar_error_px, peg.stereo_support,
                                    min_confidence=.40, max_error_px=2.5, min_support=.15)):
            self.samples[None].append((peg.endpoints_m, peg))

    @staticmethod
    def _supported(confidence, error, support, *, min_confidence=.70, max_error_px=1.1, min_support=.30):
        return (confidence >= min_confidence and error is not None and 0. <= error <= max_error_px
                and support is not None and support >= min_support)

    @classmethod
    def supports_bore(cls, bore):
        return (bore.valid and bore.center_m is not None and bore.axis_xyz is not None
                and cls._supported(bore.confidence, bore.reprojection_rms_px, bore.stereo_support))

    @classmethod
    def prefer_supported_bores(cls, original, enhanced):
        """Use at most one observation per slot and capture, without weakening support gates."""
        alternate = {bore.slot: bore for bore in enhanced if cls.supports_bore(bore)}
        return tuple(bore if cls.supports_bore(bore) else alternate.get(bore.slot, bore) for bore in original)

    def _consensus(self, key, *, peg_centers=False, bilateral_peg=False):
        readings = self.samples[key]
        minimum = self.peg_min_samples if key is None else self.min_samples
        if bilateral_peg:
            readings = [(ends, peg) for ends, peg in readings if peg.reason == 'observed_markerless_v9'
                        and peg.epipolar_error_px < 1.]
            minimum = max(minimum, 5)
        if len(readings) < minimum:
            return None
        points = np.stack([pts for pts, _ in readings])
        if peg_centers:
            points = points.mean(axis=1, keepdims=True)
        magnitude = np.linalg.norm(points[:, None] - points[None, :], axis=-1).max(axis=-1)
        compatible = magnitude <= .012
        candidates = compatible.sum(axis=1)
        chosen = int(candidates.argmax())
        ids = np.flatnonzero(compatible[chosen])
        if len(ids) < minimum or len(ids) * 2 <= len(readings):
            return None
        retained = points[ids]
        confidence = np.array([readings[i][1].confidence * readings[i][1].stereo_support for i in ids])
        center = np.median(retained, axis=0)
        for _ in range(2):
            error = np.linalg.norm(retained - center, axis=-1).max(axis=-1)
            weights = confidence * np.minimum(1., .004 / error.clip(1.e-8))
            center = np.average(retained, axis=0, weights=weights)
        return center, [readings[i][1] for i in ids]

    def has_bore_consensus(self):
        return all(self._consensus(slot) is not None for slot in self.bore_slots)

    def observe_front_plane(self, front_x):
        if self.lock is None and np.isfinite(front_x):
            self.front_planes.append(float(front_x))

    def observe_bore_rim(self, bore, center):
        if self.lock is None and center is not None and self.supports_bore(bore):
            self.bore_rim_centers[bore.slot].append(center)

    def observe_cloud(self, cloud, *, max_pegs=3, bore_centers=(), max_peg_length_m=.340,
                      hand_bounds=None, camera_origin=None, visible_face=False, plane_diagnostic=None):
        if self.lock is not None:
            raise ValueError('a sealed fixture pose cannot accept more depth returns')
        self.dense_frames.append(fit_routing_fixture_cloud(
            cloud, max_pegs=max_pegs, bore_centers=bore_centers, max_peg_length_m=max_peg_length_m,
            hand_bounds=hand_bounds, camera_origin=camera_origin, front_plane=self.observe_front_plane,
            visible_face=visible_face, plane_diagnostic=plane_diagnostic,
        ))

    def _dense_consensus(self):
        if not self.dense_frames:
            return ()
        counts = [len(frame) for frame in self.dense_frames]
        count = max(set(counts), key=lambda c: (counts.count(c), -c))
        supporters = [frame for frame in self.dense_frames if len(frame)==count]
        if not count or len(supporters) < 3:
            return ()
        locked = []
        for samples in zip(*supporters, strict=True):
            centers = np.stack([row.center_m for row in samples])
            median = np.median(centers, axis=0)
            inliers = [row for row in samples if np.linalg.norm(row.center_m-median) <= .020]
            if len(inliers) < 3:
                return ()
            endpoints = np.median(np.stack([row.endpoints_m for row in inliers]), axis=0)
            axis = endpoints[1]-endpoints[0]
            axis /= np.linalg.norm(axis)
            locked.append(replace(inliers[0], endpoints_m=endpoints, axis_xyz=axis,
                                  temporal_samples=len(inliers), reason='locked_dense_stereo_cylinder'))
        return tuple(locked)

    def seal(self):
        if self.lock is not None:
            return self.lock
        bores = []
        for slot in self.bore_slots:
            fit = self._consensus(slot)
            if fit is not None:
                center, rows = fit
                axis = np.median(np.stack([row.axis_xyz for row in rows]), axis=0)
                norm = np.linalg.norm(axis)
                if norm > 1.e-6:
                    position = center[0]
                    source = rows[0].source
                    rims = np.asarray(self.bore_rim_centers[slot])
                    if len(rims) >= 3:
                        center_rim = np.median(rims, axis=0)
                        inliers = np.linalg.norm(rims - center_rim, axis=1) <= .003
                        if inliers.sum() >= 3 and 2 * inliers.sum() > len(rims):
                            rim = np.median(rims[inliers], axis=0)
                            if np.linalg.norm(rim - position) <= .012:
                                position = rim
                                source += '+bilateral_rgb_rim_consensus'
                    bores.append(replace(rows[0], center_m=position, axis_xyz=axis / norm, entry_m=None,
                                         source=source, temporal_samples=len(rows), validation='locked'))
        peg = None
        fit = self._consensus(None, bilateral_peg=True) if self.single_peg else None
        authoritative = fit is not None
        reason = 'locked_bilateral_optical_peg_consensus' if authoritative else 'locked_clear_view_scan'
        if fit is None:
            fit = self._consensus(None)
        if fit is None:
            center_fit = self._consensus(None, peg_centers=True)
            if center_fit is not None:
                center, rows = center_fit
                # Use the installed board normal for direction and measured axial extents
                # for length when range jitter moves the endpoints in opposite directions.
                span = np.median([(row.endpoints_m[1] - row.endpoints_m[0]) @ self.board_normal for row in rows])
                if .035 <= span <= .34:
                    endpoints = center + np.array([[-.5], [.5]]) * span * self.board_normal
                    fit = endpoints, rows
                    reason = 'locked_clear_view_scan_center_board_normal'
        if fit is not None:
            endpoints, rows = fit
            axis = endpoints[1] - endpoints[0]
            length = np.linalg.norm(axis)
            if .035 <= length <= .34:
                peg = replace(rows[0], endpoints_m=endpoints, axis_xyz=axis / length,
                              temporal_samples=len(rows), reason=reason)
        dense_pegs = self._dense_consensus()
        if self.fuse_peg_transverse and not authoritative and peg is not None and len(dense_pegs) == 1:
            dense = dense_pegs[0]
            offset = peg.center_m - dense.center_m
            along = float(offset @ dense.axis_xyz)
            transverse = offset - along*dense.axis_xyz
            optical_ends = peg.endpoints_m @ dense.axis_xyz
            dense_ends = dense.endpoints_m @ dense.axis_xyz
            overlap = min(optical_ends.max(), dense_ends.max()) - max(optical_ends.min(), dense_ends.min())
            if (peg.axis_xyz @ dense.axis_xyz >= .97 and abs(along) <= .05
                    and np.linalg.norm(transverse) <= .025 and overlap >= .65*dense.length_m):
                dense_pegs = (replace(dense, endpoints_m=dense.endpoints_m+transverse,
                                      reason='locked_dense_extent_optical_transverse'),)
        if self.dense_frames and not authoritative:
            if dense_pegs:
                peg = dense_pegs[0]
            elif (self.allow_short_optical_peg and peg is not None and peg.temporal_samples >= 8
                  and .065 <= peg.length_m <= .140 and peg.axis_xyz @ self.board_normal >= .97):
                peg = replace(peg, reason='locked_short_optical_peg_consensus')
            else:
                peg = None
        front = None
        if len(self.front_planes) >= 3:
            planes = np.asarray(self.front_planes)
            inliers = planes[abs(planes-np.median(planes)) <= .012]
            if len(inliers) >= 3 and 2*len(inliers) > len(planes):
                front = float(np.quantile(inliers, .90) + .004)
        self.lock = RoutingFixtureLock(tuple(bores), peg, dense_pegs, front)
        return self.lock


class RoutingStereoTemporalFilter:
    """Fuse optical observations within one lane and reset on a new trial or calibration."""

    def __init__(self, bore_priors: tuple[BoreFitPrior, ...], *, wire_length_m: float | None = None,
                 markerless_fixture_consensus: bool = False, online_fixture_lock: bool = False):
        if wire_length_m is not None and (not np.isfinite(wire_length_m) or wire_length_m <= 0):
            raise ValueError('routing stereo requires a positive finite cable length')
        self.wire_length_m = wire_length_m
        self.markerless_fixture_consensus = markerless_fixture_consensus
        self.online_fixture_lock = online_fixture_lock
        self.priors = {prior.slot: prior for prior in bore_priors}
        self.stream = None

    def update(self, observation: RoutingStereoEstimate, *, timestamp_s: float, trial: int,
               occluded_fixtures=()) -> RoutingStereoEstimate:
        if not np.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError('routing stereo requires a finite nonnegative timestamp')
        stream = (trial, observation.calibration_sha256)
        if stream != self.stream:
            self.stream = stream
            self.time_s = -np.inf
            self.bore_samples = {slot: deque(maxlen=10) for slot in self.priors}
            self.bore_locks = {}
            self.bore_conflicts = Counter()
            self.peg_samples = deque(maxlen=10)
            self.peg_lock = None
            self.peg_conflicts = 0
            self.v6_peg_alternatives = deque(maxlen=10)
            self.v6_bore_alternatives = {}
            self.tip = None
            self.ridge = None
            self.v5_frame_interval_s = None
            self.v7_windows = 0
            self.v7_tip = None
            self.v7_fixture_samples = {}
            self.v7_fixture_fits = {}
            self.v7_fixture_conflicts = {}
            self.v7_fixture_suspended = set()
        if timestamp_s <= self.time_s:
            raise ValueError('routing stereo timestamps must advance within a trial')
        if (observation.wire.source in (_MARKERLESS_V5_WIRE, _MARKERLESS_V6_WIRE)
                and np.isfinite(self.time_s)):
            delta_s = timestamp_s - self.time_s
            previous = self.v5_frame_interval_s
            self.v5_frame_interval_s = delta_s if previous is None else .8 * previous + .2 * delta_s
        self.time_s = timestamp_s
        self.occluded_fixtures = occluded_fixtures
        self.view_depth_axis = observation.view_depth_axis_xyz
        self.v7_active = observation.wire.source in _TEMPORAL_DEPTH_WIRE_SOURCES
        self.v81_active = observation.wire.source == _MARKERLESS_V81_WIRE
        if self.v7_active:
            self.v7_windows += 1
            self.v7_view_origin = getattr(observation, 'view_origin_xyz', None)
        return replace(observation, wire=self._wire(observation.wire),
                       bores=tuple(map(self._bore, observation.bores)), peg=self._peg(observation.peg))

    def _peg(self, estimate):
        if estimate is None:
            return None
        if getattr(self, 'v7_active', False):
            return self._v7_static_peg(estimate)
        if (estimate.reason == 'observed_markerless_v6'
                or (self.peg_lock is not None and self.peg_lock.reason == 'locked_markerless_v6')):
            return self._v6_static_peg(estimate)
        if self.peg_lock is not None:
            if estimate.valid:
                agrees = np.max(np.linalg.norm(estimate.endpoints_m - self.peg_lock.endpoints_m, axis=1)) <= .012
                self.peg_conflicts = 0 if agrees else self.peg_conflicts + 1
            if self.peg_conflicts >= 3:
                return replace(self.peg_lock, valid=False, reason='static_peg_conflict')
            return self.peg_lock
        if not estimate.valid:
            return estimate
        self.peg_samples.append(estimate.endpoints_m)
        required = 7 if self.markerless_fixture_consensus else self.peg_samples.maxlen
        if len(self.peg_samples) < required:
            return estimate
        endpoints = np.stack(self.peg_samples)
        if self.markerless_fixture_consensus:
            distance = np.linalg.norm(endpoints[:, None] - endpoints[None], axis=-1).max(axis=2)
            axes = endpoints[:, 1] - endpoints[:, 0]
            lengths = np.linalg.norm(axes, axis=1)
            axes /= lengths[:, None]
            compatible = ((distance <= .010) & (axes @ axes.T >= np.cos(np.deg2rad(12.)))
                          & (np.abs(lengths[:, None] - lengths[None]) <= .008))
            retained = endpoints[compatible[compatible.sum(axis=1).argmax()]]
        else:
            median = np.median(endpoints, axis=0)
            retained = endpoints[np.linalg.norm(endpoints - median, axis=-1).max(axis=1) <= .010]
        if len(retained) >= 7:
            median = np.median(retained, axis=0)
            axis = median[1] - median[0]
            self.peg_lock = RoutingPegEstimate(median, axis / np.linalg.norm(axis), True, len(retained), 'locked')
            return self.peg_lock
        return estimate

    def _v81_fixture_consensus(self, key, points, confidence, error_px, stereo_support):
        previous = self.v7_fixture_fits.get(key)
        certified = (key not in self.occluded_fixtures
                     and points is not None and np.isfinite(points).all() and .70 <= confidence <= 1.
                     and error_px is not None and 0. <= error_px <= 1.1 and stereo_support is not None
                     and (.36 if self.online_fixture_lock else .30) <= stereo_support <= 1.)
        if not certified:
            return previous, 'occluded'
        history = self.v7_fixture_samples.setdefault(key, deque(maxlen=16))
        history.append((points, confidence * stereo_support / (1. + error_px)))
        if len(history) < 2:
            return None, 'awaiting_consensus'
        samples = np.stack([sample for sample, _ in history])
        weights = np.array([weight for _, weight in history])
        # Evaluate full XYZ distance so a jointly shifted depth cohort cannot
        # keep a good later cohort merged into an early biased fit.
        delta = samples[:, None] - samples[None, :]
        compatible = np.linalg.norm(delta, axis=-1).max(axis=-1) <= .012
        votes = compatible @ weights
        counts = compatible.sum(axis=-1)
        winner = int(np.argmax(np.where(counts >= 2, votes, -np.inf)))
        if counts[winner] < 2:
            return previous, 'occluded'
        rivals = votes[(~compatible[winner]) & (counts >= 2)]
        rival = float(rivals.max()) if rivals.size else 0.
        count = int(counts[winner])
        if votes[winner] <= rival + .18:
            return previous, 'occluded'
        members = samples[compatible[winner]]
        quality = weights[compatible[winner]]
        center = np.median(members, axis=0)
        for _ in range(2):
            residual = np.linalg.norm(members - center, axis=-1).max(axis=-1)
            center = np.average(members, axis=0, weights=quality * np.minimum(1., .004 / residual.clip(1.e-8)))
        locked = count >= (6 if self.online_fixture_lock else 4)
        fit = center, count, locked
        self.v7_fixture_fits[key] = fit
        return fit, 'locked' if locked else 'provisional'

    def _v7_fixture_consensus(self, key, points, confidence, error_px, stereo_support=None):
        if self.v81_active:
            return self._v81_fixture_consensus(key, points, confidence, error_px, stereo_support)
        certified = (points is not None and np.isfinite(points).all()
                     and np.isfinite(confidence) and .70 <= confidence <= 1.
                     and error_px is not None and np.isfinite(error_px) and 0. <= error_px <= 1.5)
        previous = self.v7_fixture_fits.get(key)
        if not certified:
            self.v7_fixture_conflicts.pop(key, None)
            return previous, 'conflict_fallback' if key in self.v7_fixture_suspended else 'occluded'
        if self.v7_windows > 30 and previous is not None and previous[2]:
            center, _, _ = previous
            if _dlo_v7_static_residual(points - center, self.view_depth_axis) <= .018:
                self.v7_fixture_conflicts.pop(key, None)
                self.v7_fixture_suspended.discard(key)
                return previous, 'confirmed'
            if self.view_depth_axis is not None and key not in self.v7_fixture_suspended:
                # A stable static pose can stay available when disagreement is
                # predominantly a depth-sensitive disparity error. A transverse
                # mismatch still needs the normal conflict confirmation.
                delta = points - center
                depth = delta @ self.view_depth_axis
                transverse = delta - depth[..., None] * self.view_depth_axis
                if np.max(np.abs(depth)) <= .080 and np.linalg.norm(transverse, axis=-1).max() <= .012:
                    self.v7_fixture_conflicts.pop(key, None)
                    return previous, 'conflict'
            rivals = self.v7_fixture_conflicts.setdefault(key, deque(maxlen=3))
            if any(_dlo_v7_static_residual(points - rival, self.view_depth_axis) > .018 for rival in rivals):
                rivals.clear()
            rivals.append(points)
            if len(rivals) == rivals.maxlen:
                self.v7_fixture_suspended.add(key)
            return previous, 'conflict_fallback' if key in self.v7_fixture_suspended else 'conflict'

        history = self.v7_fixture_samples.setdefault(key, deque(maxlen=30))
        history.append((points, confidence / (1. + error_px)))
        if len(history) < 2:
            return None, 'awaiting_consensus'
        samples = np.stack([sample for sample, _ in history])
        quality = np.array([weight for _, weight in history])
        radius = .018
        distance = _dlo_v7_static_residual(samples[:, None] - samples[None, :], self.view_depth_axis)
        compatible = distance <= radius
        counts = compatible.sum(axis=1)
        votes = compatible @ quality
        winner = int(np.argmax(np.where(counts >= 2, votes, -np.inf)))
        if counts[winner] < 2:
            return None, 'awaiting_consensus'
        runners = votes[(~compatible[winner]) & (counts >= 2)]
        rival_vote = float(runners.max()) if runners.size else 0.
        if votes[winner] <= rival_vote + .15:
            self.v7_fixture_fits.pop(key, None)
            return None, 'ambiguous_consensus'

        inliers = compatible[winner]
        members = samples[inliers]
        weights = quality[inliers]
        center = np.median(members, axis=0)
        for _ in range(2):
            residual = _dlo_v7_static_residual(members - center, self.view_depth_axis)
            influence = np.minimum(1., .006 / residual.clip(1.e-8))
            center = np.average(members, axis=0, weights=weights * influence)
        count = int(counts[winner])
        locked = count >= 5 and votes[winner] >= rival_vote + .5
        fit = (center, count, locked)
        self.v7_fixture_fits[key] = fit
        return fit, 'locked' if locked else 'provisional'

    def _v7_static_bore(self, observed):
        points = observed.center_m[None] if observed.valid and observed.center_m is not None else None
        fit, state = self._v7_fixture_consensus(observed.slot, points, observed.confidence,
                                                observed.reprojection_rms_px, observed.stereo_support)
        if fit is None:
            return replace(observed, valid=False, validation=state, temporal_samples=0)
        fitted, count, locked = fit
        center = fitted[0]
        if state == 'occluded' and not locked:
            state = 'provisional_occluded'
        return replace(observed, center_m=center, entry_m=None, grid_cell=None, axial_thickness_m=None,
                       temporal_samples=count, valid=state != 'conflict_fallback', validation=state,
                       axis_source='fixture_orientation_prior')

    def _v7_static_peg(self, observed):
        points = observed.endpoints_m if observed.valid else None
        if points is not None and not .035 <= np.linalg.norm(points[1] - points[0]) <= .34:
            points = None
        fit, state = self._v7_fixture_consensus(None, points, observed.confidence, observed.epipolar_error_px,
                                                observed.stereo_support)
        if fit is None:
            return replace(observed, valid=False, temporal_samples=0, reason=state + '_markerless_v7')
        endpoints, count, locked = fit
        axis = endpoints[1] - endpoints[0]
        return replace(observed, endpoints_m=endpoints, axis_xyz=axis / np.linalg.norm(axis),
                       valid=state != 'conflict_fallback', temporal_samples=count,
                       reason=('conflict_fallback_markerless_v7' if state == 'conflict_fallback' else
                               'locked_markerless_v7' if locked else 'provisional_markerless_v7'))

    def _v7_wire(self, wire):
        confidence = wire.confidence if wire.tip_confidence is None else wire.tip_confidence
        observed = (wire.tip_valid and wire.tip_m is not None and confidence >= .65
                    and np.isfinite(wire.tip_m).all())
        if not observed:
            return wire
        point = wire.tip_m
        velocity = np.zeros(3)
        previous = self.v7_tip
        if previous is not None:
            position, prior_velocity, timestamp = previous
            elapsed = self.time_s - timestamp
            if 0. < elapsed <= .35 + 1.e-9:
                predicted = position + elapsed * prior_velocity
                ray = self.view_depth_axis if self.v7_view_origin is None else predicted - self.v7_view_origin
                if ray is not None:
                    ray_norm = np.linalg.norm(ray)
                    if ray_norm > 1.e-9:
                        ray = ray / ray_norm
                        innovation = point - predicted
                        axial = float(innovation @ ray)
                        lateral = innovation - axial * ray
                        outlier = (abs(axial) > (.022 if self.v81_active else .035) and np.linalg.norm(lateral) <= .025
                                   and _dlo_v7_terminal_support(wire, predicted)
                                   and not _dlo_v7_terminal_support(wire, point))
                        if outlier:
                            # Preserve image-plane motion, correct only the unsupported depth.
                            point = predicted + lateral + np.clip(axial, -.010, .010) * ray
                            self.v7_tip = (point, prior_velocity, self.time_s)
                            return replace(wire, tip_m=point, tip_source='measured_depth_damped')
                speed_gain = 1. - np.exp(-elapsed / .12)
                velocity = (1. - speed_gain) * prior_velocity + speed_gain * (point - position) / elapsed
                velocity *= min(1., .50 / max(float(np.linalg.norm(velocity)), 1.e-9))
        self.v7_tip = (point, velocity, self.time_s)
        return wire


    def _v6_static_peg(self, observed):
        lock = self.peg_lock
        if not observed.valid:
            return lock if lock is not None else observed
        if lock is not None and _dlo_v6_static_residual(observed.endpoints_m - lock.endpoints_m,
                                                        self.view_depth_axis) <= .018:
            self.v6_peg_alternatives.clear()
            return lock
        history = self.peg_samples if lock is None else self.v6_peg_alternatives
        history.append(observed.endpoints_m)
        consensus = _dlo_v6_static_consensus(history, .024, self.view_depth_axis)
        if consensus is None:
            return lock if lock is not None else observed
        endpoints, count = consensus
        axis = endpoints[1] - endpoints[0]
        length = np.linalg.norm(axis)
        if not .035 <= length <= .34:
            return lock if lock is not None else observed
        self.peg_lock = RoutingPegEstimate(endpoints, axis / length, True, count, 'locked_markerless_v6')
        self.v6_peg_alternatives.clear()
        return self.peg_lock

    def _v6_static_bore(self, observed):
        slot = observed.slot
        lock = self.bore_locks.get(slot)
        usable = observed.valid and observed.confidence >= .54
        if not usable:
            return replace(lock, validation='occluded') if lock is not None else observed
        alternatives = self.v6_bore_alternatives.setdefault(slot, deque(maxlen=10))
        if lock is not None and _dlo_v6_static_residual((observed.center_m - lock.center_m)[None],
                                                        self.view_depth_axis) <= .018:
            alternatives.clear()
            return replace(lock, validation='confirmed')
        history = self.bore_samples.setdefault(slot, deque(maxlen=10)) if lock is None else alternatives
        history.append(observed)
        fit = _dlo_v6_static_consensus([sample.center_m[None] for sample in history], .024, self.view_depth_axis)
        if fit is None:
            return replace(lock, validation='conflict') if lock is not None else observed
        center, count = fit
        center = center[0]
        self.bore_locks[slot] = replace(
            observed, center_m=center, entry_m=observed.entry_m + center - observed.center_m,
            grid_cell=None, axial_thickness_m=None, temporal_samples=count, validation='locked',
        )
        alternatives.clear()
        return self.bore_locks[slot]

    def _center_only_bore(self, estimate):
        slot = estimate.slot
        lock = self.bore_locks.get(slot)
        observed = estimate.valid and estimate.confidence >= .54
        if lock is not None:
            if not observed:
                if self.bore_conflicts[slot] >= 3:
                    return replace(lock, valid=False, reason='static_fixture_conflict', validation='conflict_fallback')
                self.bore_conflicts[slot] = 0
                return replace(lock, validation='occluded')
            agrees = np.linalg.norm(lock.center_m - estimate.center_m) <= .016
            self.bore_conflicts[slot] = 0 if agrees else self.bore_conflicts[slot] + 1
            if self.bore_conflicts[slot] >= 3:
                return replace(lock, valid=False, reason='static_fixture_conflict', validation='conflict_fallback')
            return replace(lock, validation='confirmed' if agrees else 'conflict')
        if not observed:
            return estimate
        samples = self.bore_samples.setdefault(slot, deque(maxlen=10))
        samples.append(estimate)
        if len(samples) < 5:
            return estimate
        centers = np.stack([sample.center_m for sample in samples])
        nearby = np.linalg.norm(centers[:, None] - centers[None], axis=-1) <= .014
        inliers = nearby[nearby.sum(axis=1).argmax()]
        if np.count_nonzero(inliers) < 5:
            return estimate
        center = np.median(centers[inliers], axis=0)
        shift = center - estimate.center_m
        lock = replace(estimate, center_m=center, entry_m=estimate.entry_m + shift,
                       # A center-only estimate remains unavailable to 6-DoF consumers.
                       grid_cell=None, axial_thickness_m=None,
                       temporal_samples=int(inliers.sum()), validation='locked')
        self.bore_locks[slot] = lock
        return lock

    def _bore(self, estimate):
        if estimate.source in _TEMPORAL_BORE_SOURCES:
            return self._v7_static_bore(estimate)
        if estimate.source == 'bilateral_markerless_v6_bore_center':
            return self._v6_static_bore(estimate)
        if estimate.source == 'bilateral_markerless_bore_center':
            return self._center_only_bore(estimate)
        slot = estimate.slot
        samples = self.bore_samples[slot]
        lock = self.bore_locks.get(slot)
        prior = self.priors[slot]
        usable = estimate.valid and estimate.confidence >= 0.60 and (
            estimate.grid_cell is not None or (prior.measure_thickness and estimate.axial_thickness_m is not None)
        )
        alignment = np.cos(np.deg2rad(12.))
        if lock is not None:
            if not usable:
                if self.bore_conflicts[slot] >= 3:
                    return replace(lock, valid=False, reason='static_fixture_conflict', validation='conflict_fallback')
                self.bore_conflicts[slot] = 0
                return replace(lock, validation='occluded')
            agrees = (
                (prior.measure_thickness or lock.grid_cell == estimate.grid_cell)
                and np.linalg.norm(lock.center_m - estimate.center_m) <= 0.012
                and lock.axis_xyz @ estimate.axis_xyz >= alignment
            )
            if agrees:
                self.bore_conflicts[slot] = 0
                return replace(lock, validation='confirmed')
            self.bore_conflicts[slot] += 1
            if self.bore_conflicts[slot] < 3:
                return replace(lock, validation='conflict')
            # The calibrated board is fixed within a trial. Repeated disagreement
            # suspends use of the lock until corroboration, without fitting a later pose.
            return replace(lock, valid=False, reason='static_fixture_conflict', validation='conflict_fallback')
        if not usable:
            return estimate
        samples.append(estimate)
        required = 7 if self.markerless_fixture_consensus else samples.maxlen
        if len(samples) < required:
            return estimate
        cell, _ = Counter(sample.grid_cell for sample in samples).most_common(1)[0]
        same_cell = list(samples) if prior.measure_thickness else [sample for sample in samples if sample.grid_cell == cell]
        centers = np.stack([sample.center_m for sample in same_cell])
        directions = np.stack([sample.axis_xyz for sample in same_cell])
        if self.markerless_fixture_consensus:
            distance = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
            compatible = (distance <= .010) & (directions @ directions.T >= alignment)
            if prior.measure_thickness:
                thicknesses = np.array([sample.axial_thickness_m for sample in same_cell])
                compatible &= np.abs(thicknesses[:, None] - thicknesses[None]) <= .004
            inliers = compatible[compatible.sum(axis=1).argmax()]
        else:
            center_median = np.median(centers, axis=0)
            axis_median = np.median(directions, axis=0)
            axis_norm = np.linalg.norm(axis_median)
            if axis_norm <= 1e-9:
                return estimate
            inliers = (np.linalg.norm(centers - center_median, axis=1) <= .010) & (
                directions @ (axis_median / axis_norm) >= alignment
            )
        if np.count_nonzero(inliers) < 7:
            return estimate
        retained = [sample for sample, inlier in zip(same_cell, inliers, strict=True) if inlier]
        weights = np.array([sample.confidence for sample in retained])
        center = np.average(centers[inliers], axis=0, weights=weights)
        axis = np.average(directions[inliers], axis=0, weights=weights)
        axis /= np.linalg.norm(axis)
        thickness = (float(np.median([sample.axial_thickness_m for sample in retained]))
                     if prior.measure_thickness else None)
        grid_u = np.asarray(prior.grid_axes_xyz) @ (center - prior.grid_origin_m)
        lock = replace(
            retained[-1], center_m=center, axis_xyz=axis,
            entry_m=center - 0.5 * (thickness if thickness is not None else prior.axial_thickness_m) * axis,
            grid_cell=cell, axial_thickness_m=thickness,
            grid_residual_m=(None if cell is None else
                             float(np.linalg.norm(grid_u - prior.grid_spacing_m * np.asarray(cell)))),
            confidence=float(np.median(weights)),
            reprojection_rms_px=float(np.median([sample.reprojection_rms_px for sample in retained])),
            source='stereo_static_fixture_latch', temporal_samples=len(retained), validation='locked',
        )
        self.bore_locks[slot] = lock
        return lock

    def _ridge(self, wire):
        """Filter corresponding visible ridges without extending occluded segments."""
        if wire.source != 'bilateral_markerless_ridge_epipolar_matching':
            return wire
        eligible = (wire.valid and not wire.occluded and not wire.fov_clipped
                    and len(wire.points_m) >= 4 and wire.visible_length_m > .02)
        previous, self.ridge = self.ridge, None
        if not eligible:
            return wire
        points = wire.points_m
        if previous is not None and self.time_s - previous[0] <= 2. / 60. + 1e-9:
            old = previous[1]
            if np.linalg.norm(old[0] - points[-1]) < np.linalg.norm(old[0] - points[0]):
                old = old[::-1]
            if max(np.linalg.norm(old[0] - points[0]), np.linalg.norm(old[-1] - points[-1])) <= .012:
                old_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(old, axis=0), axis=1).clip(1e-8))]
                arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1).clip(1e-8))]
                ratio = arc[-1] / old_arc[-1]
                if .92 <= ratio <= 1.08:
                    matched = np.column_stack([np.interp(arc / ratio, old_arc, axis) for axis in old.T])
                    delta = matched - points
                    drift = np.linalg.norm(delta, axis=1)
                    if np.percentile(drift, 90) <= .012:
                        points = points + .30 * delta * np.minimum(1., .012 / drift.clip(1e-8))[:, None]
                        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
                        wire = replace(wire, points_m=points, visible_length_m=length)
        self.ridge = self.time_s, points
        return wire

    def _wire(self, wire):
        if wire.source in _TEMPORAL_DEPTH_WIRE_SOURCES:
            return self._v7_wire(wire)
        wire = self._ridge(wire)
        plausible_arc = self.wire_length_m is not None and (
            0.90 * self.wire_length_m <= wire.visible_length_m <= 1.10 * self.wire_length_m
        )
        has_tip_landmark = wire.tip_source in ('bilateral_learned_landmark', _MARKERLESS_V6_TIP)
        if wire.tip_valid and wire.occluded and not plausible_arc and not has_tip_landmark:
            # A fragment cap can agree between cameras even though it is not the end.
            wire = replace(wire, tip_valid=False, tip_m=None, tip_tangent_xyz=None,
                           tip_rejection='occluded_fragment')
        markerless_geometry = wire.source in (_MARKERLESS_V5_WIRE, _MARKERLESS_V6_WIRE)
        tip_confidence = (wire.tip_confidence if markerless_geometry and wire.tip_confidence is not None
                          else wire.confidence)
        observed = wire.tip_valid and tip_confidence >= .65 and (not wire.fov_clipped or
                                                               wire.tip_source == _MARKERLESS_V6_TIP)
        horizon_s = 3 / 60
        if markerless_geometry and self.v5_frame_interval_s is not None:
            # Sparse native captures can omit intermediate control windows.
            # At most one recorded-frame interval is bridged, capped at 250 ms.
            horizon_s = np.clip(1.1 * self.v5_frame_interval_s, horizon_s, .25)
        if self.tip is not None:
            position, tangent, velocity, time_s, confidence, count = self.tip
            delta_s = self.time_s - time_s
        if self.tip is None or delta_s > horizon_s + 1e-9:
            if observed:
                self.tip = (wire.tip_m, wire.tip_tangent_xyz, np.zeros(3), self.time_s, tip_confidence, 1)
            return wire
        displacement = velocity * delta_s
        norm = np.linalg.norm(displacement)
        prediction = position + displacement * min(1., 0.0125 / max(norm, 1e-9))
        error = wire.tip_m - prediction if observed else None
        if observed and (count < 2 or np.linalg.norm(error) <= 0.025 + 0.35 * delta_s):
            updated = wire.tip_m if markerless_geometry and delta_s > .10 else prediction + 0.65 * error
            velocity = 0.50 * velocity + 0.50 * (updated - position) / delta_s
            velocity *= min(1., 0.35 / max(np.linalg.norm(velocity), 1e-9))
            observed_tangent = wire.tip_tangent_xyz
            if tangent @ observed_tangent > 0.:
                observed_tangent = 0.35 * tangent + 0.65 * observed_tangent
                observed_tangent /= np.linalg.norm(observed_tangent)
            # Unstable bilateral observations may be useful for the current frame, but
            # should carry less weight once the tip is hidden. Use one 81-node segment scale.
            track_confidence = tip_confidence * np.exp(-np.linalg.norm(error) / 0.0125)
            self.tip = (updated, observed_tangent, velocity, self.time_s, track_confidence, count + 1)
            return replace(wire, tip_m=updated, tip_tangent_xyz=observed_tangent,
                           tip_source='measured_filtered', tip_confidence=tip_confidence)
        predicted_confidence = confidence * (1. - 0.25 * min(1., delta_s / horizon_s))
        prediction_supported = True
        if wire.source == _MARKERLESS_V5_WIRE:
            prediction_supported = len(wire.points_m) > 0 and np.linalg.norm(
                prediction - wire.points_m[np.argmax(wire.points_m[:, 1])]
            ) <= .040
        if count >= 3 and prediction_supported and not wire.fov_clipped and predicted_confidence >= 0.65:
            return replace(wire, tip_m=prediction, tip_tangent_xyz=tangent, tip_valid=True,
                           tip_source='predicted', tip_confidence=predicted_confidence)
        return replace(wire, tip_m=None, tip_tangent_xyz=None, tip_valid=False,
                       tip_source='unavailable', tip_confidence=0.)


def _angle_deg(first, second):
    cosine = (first @ second) / (np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))


def audit_routing_stereo(
    estimate: RoutingStereoEstimate, *, wire_truth_m=None, bore_truth_by_slot=None,
) -> dict:
    """Compare estimates to simulator geometry for reporting only."""
    report = dict(wire={}, bores={})
    if wire_truth_m is not None:
        truth = np.asarray(wire_truth_m, dtype=float)
        if truth.ndim != 2 or truth.shape[1] != 3 or len(truth) < 2 or not np.isfinite(truth).all():
            raise ValueError('wire audit requires finite ordered truth nodes')
        delta = np.diff(truth, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        useful = lengths > 0.
        if not useful.any() or lengths[-1] <= 0.:
            raise ValueError('wire audit requires a nondegenerate truth tip segment')
        truth_length = float(lengths.sum())
        wire = estimate.wire
        mean = median = p95 = None
        if wire.valid:
            displacement = wire.points_m[:, None] - truth[:-1][None, useful]
            fraction = (displacement * delta[useful]).sum(axis=2) / lengths[useful]**2
            nearest = displacement - np.clip(fraction, 0., 1.)[:, :, None] * delta[useful]
            error = np.min(np.linalg.norm(nearest, axis=2), axis=1)
            mean = float(np.mean(error) * 1000.)
            median, p95 = float(np.median(error) * 1000), float(np.percentile(error, 95) * 1000)
        report['wire'] = dict(
            truth_length_m=truth_length,
            visible_length_error_mm=float(1000 * (wire.visible_length_m - truth_length)) if wire.valid else None,
            centerline_mean_error_mm=mean, centerline_median_error_mm=median, centerline_p95_error_mm=p95,
            tip_error_mm=float(1000 * np.linalg.norm(wire.tip_m - truth[-1])) if wire.tip_valid else None,
            tangent_error_deg=_angle_deg(wire.tip_tangent_xyz, delta[-1]) if wire.tip_valid else None,
        )
    for bore in estimate.bores:
        truth = (bore_truth_by_slot or {}).get(bore.slot)
        if truth is not None:
            axis = truth.frame[:, 1]
            entry = np.asarray(truth.center_m) - 0.5 * truth.axial_thickness_m * axis
            report['bores'][bore.slot] = dict(
                center_error_mm=float(1000 * np.linalg.norm(bore.center_m - truth.center_m)) if bore.valid else None,
                entry_error_mm=float(1000 * np.linalg.norm(bore.entry_m - entry))
                if bore.valid and bore.axis_source is None else None,
                axis_error_deg=_angle_deg(bore.axis_xyz, axis) if bore.valid and bore.axis_source is None else None,
            )
    return report


def _identification_rejection(field, reason, **diagnostics):
    return dict(valid=False, reason=reason, uncertainty_m=None, **{field: None}, **diagnostics)


def _gravity_tangent_fit(horizontal_steps, down_steps):
    """Fit signed tangent rotation to integrated self-weight moment per unit weight."""
    segment_lengths = np.hypot(horizontal_steps, down_steps)
    length_from_tip = np.cumsum(segment_lengths[::-1])[::-1]
    cosine = horizontal_steps / segment_lengths
    angles = np.arctan2(down_steps, horizontal_steps)
    # Exact interval integration of the piecewise-linear measured centerline.
    # M(s)/q = integral_s^L (L-u) cos(theta(u)) du and theta' = M/(q L_g^3).
    moment_steps = horizontal_steps * (length_from_tip - segment_lengths / 2.0)
    left_moment = np.cumsum(moment_steps[::-1])[::-1]

    def integral(width):
        return width * (
            left_moment - cosine * width * (length_from_tip / 2.0 - width / 6.0)
        )

    prefix = np.r_[0.0, np.cumsum(integral(segment_lengths)[:-1])]
    moment_integral = prefix + integral(segment_lengths / 2.0)
    predictor = moment_integral - moment_integral.mean()
    observed = angles - angles.mean()
    norm_squared = float(predictor @ predictor)
    inverse_length_cubed = float(predictor @ observed) / norm_squared
    residual = observed - inverse_length_cubed * predictor
    amplification = float(np.abs(predictor).sum()) / norm_squared
    return inverse_length_cubed, angles, residual, segment_lengths, amplification


def estimate_gravity_length(
    centerline_xyz_m,
    velocities_xyz_m_s,
    *,
    gravity_world_m_s2,
    rest_span_m,
    position_uncertainty_m,
    boundary_verified,
):
    """Estimate L_g = (EI / weight_per_length)^(1/3) from a measured overhang.

    Positions and velocities are corresponding world XYZ samples ordered from
    the support end to a free physical tip. Boundary verification entails a
    settled, unsupported span downstream of the root and a uniform, naturally
    straight elastic rod. Fit the finite-length inextensible planar equilibrium
    under self-weight; the root angle is an inferred nuisance parameter.
    The uncertainties are absolute position and length uncertainty in meters.
    """
    field = 'gravity_length_m'
    if boundary_verified is not True:
        return _identification_rejection(field, 'unverified_cantilever_boundary')
    try:
        nodes = np.asarray(centerline_xyz_m, dtype=np.float64)
        velocities = np.asarray(velocities_xyz_m_s, dtype=np.float64)
        gravity = np.asarray(gravity_world_m_s2, dtype=np.float64)
        calibration = np.asarray([rest_span_m, position_uncertainty_m], dtype=np.float64)
    except (TypeError, ValueError):
        return _identification_rejection(field, 'invalid_gravity_measurement')
    if (
        nodes.ndim != 2 or nodes.shape[1:] != (3,) or len(nodes) < 8
        or velocities.shape != nodes.shape or gravity.shape != (3,) or calibration.shape != (2,)
        or not all(np.isfinite(values).all() for values in (nodes, velocities, gravity, calibration))
        or np.any(calibration <= 0.0) or np.linalg.norm(gravity) < 1e-6
    ):
        return _identification_rejection(field, 'invalid_gravity_measurement')

    span, position_error = calibration
    max_speed = float(np.linalg.norm(velocities, axis=1).max())
    if max_speed > 0.005:
        return _identification_rejection(field, 'not_quasi_static', max_speed_m_s=max_speed)

    down = gravity / np.linalg.norm(gravity)
    relative_nodes = nodes - nodes[0]
    z = relative_nodes @ down
    horizontal_tip = relative_nodes[-1] - z[-1] * down
    horizontal_span = np.linalg.norm(horizontal_tip)
    if horizontal_span < 0.15 * span:
        return _identification_rejection(field, 'insufficient_horizontal_excitation')
    horizontal = horizontal_tip / horizontal_span
    off_plane = relative_nodes @ np.cross(horizontal, down)
    off_plane_error = float(np.abs(off_plane).max())
    if off_plane_error > max(3.0 * position_error, 0.015 * span):
        return _identification_rejection(field, 'nonplanar_overhang', max_out_of_plane_m=off_plane_error)

    step_x = np.diff(relative_nodes @ horizontal)
    step_z = np.diff(z)
    lengths = np.hypot(step_x, step_z)
    measured_span = float(lengths.sum())
    relative_strain = abs(measured_span - span) / span
    if relative_strain > 0.01 + 2.0 * position_error / span:
        return _identification_rejection(
            field, 'unsupported_axial_strain',
            rest_span_m=float(span), measured_arc_length_m=measured_span,
        )
    if (
        np.any(lengths <= 10.0 * position_error) or np.any(step_x <= 0.015 * lengths)
        or lengths.max() > measured_span / 6.0
    ):
        return _identification_rejection(field, 'unsupported_centerline_sampling')

    slope, angles, residual, _, amplification = _gravity_tangent_fit(step_x, step_z)
    angle_noise = float(np.arcsin(2.0 * position_error / lengths.min()))
    if slope <= 0.0 or np.ptp(angles) <= max(0.035, 8.0 * angle_noise):
        return _identification_rejection(field, 'insufficient_gravity_bend')
    rms = float(np.sqrt(np.mean(residual**2)))
    if rms > max(0.01, 3.0 * angle_noise) or np.abs(residual).max() > max(0.035, 6.0 * angle_noise):
        return _identification_rejection(field, 'gravity_equilibrium_residual', tangent_residual_rad=rms)

    # A bound on differential angle error is propagated through the slope,
    # without assuming independent errors between neighboring tangent samples.
    # Include span/planarity mismatch and a resolution allowance for midpoint quadrature.
    geometry_error = (
        relative_strain + 4.0 * position_error / span
        + (off_plane_error / span) + (lengths.max() / measured_span)**2
    )
    slope_error = amplification * (angle_noise + rms) + 3.0 * slope * geometry_error
    if slope_error >= 0.6 * slope:
        return _identification_rejection(field, 'gravity_length_poorly_resolved', tangent_residual_rad=rms)
    length = slope ** (-1.0 / 3.0)
    uncertainty = max(length - (slope + slope_error) ** (-1.0 / 3.0),
                      (slope - slope_error) ** (-1.0 / 3.0) - length)
    return dict(
        valid=True, reason=None, gravity_length_m=length, uncertainty_m=float(uncertainty),
        model='planar_finite_length_self_weight_cantilever', tangent_residual_rad=rms,
        rest_span_m=float(span), measured_arc_length_m=measured_span, sample_count=len(nodes),
        max_out_of_plane_m=off_plane_error, max_speed_m_s=max_speed,
    )


def identify_suspended_overhang(
    centerline_xyz_m,
    velocities_xyz_m_s,
    rest_lengths_m,
    contact_indices,
    contact_normal_forces_n,
    mesh_names,
    *,
    gravity_world_m_s2,
    position_uncertainty_m,
    rod_assumptions_verified,
    capture_complete,
    substeps,
    clearance_verified,
):
    """Find a free overhang in one lane of a current, complete SDK contact snapshot.

    Pair indices give substep, material node and mesh. Normal forces are the
    corresponding unaveraged SDK values in N. The caller verifies that the
    rod is settled, uniform and intrinsically straight, and that all external
    loads and relevant clearances are covered by the snapshot.
    """
    field = 'gravity_length_m'
    if capture_complete is not True:
        return _identification_rejection(field, 'incomplete_contact_capture')
    if clearance_verified is not True:
        return _identification_rejection(field, 'unverified_overhang_clearance')
    if rod_assumptions_verified is not True:
        return _identification_rejection(field, 'unverified_rod_assumptions')
    try:
        nodes = np.asarray(centerline_xyz_m, dtype=np.float64)
        velocities = np.asarray(velocities_xyz_m_s, dtype=np.float64)
        rest = np.asarray(rest_lengths_m, dtype=np.float64)
        rows = np.asarray(contact_indices)
        forces = np.asarray(contact_normal_forces_n, dtype=np.float64)
        names = tuple(mesh_names)
    except (TypeError, ValueError):
        return _identification_rejection(field, 'invalid_overhang_snapshot')
    if (
        nodes.ndim != 2 or nodes.shape[1:] != (3,) or len(nodes) < 8 or velocities.shape != nodes.shape
        or rest.shape != (len(nodes) - 1,) or np.any(rest <= 0.0)
        or rows.ndim != 2 or rows.shape[1:] != (3,) or not np.issubdtype(rows.dtype, np.integer)
        or not isinstance(substeps, (int, np.integer)) or substeps < 2
        or not names or not all(isinstance(name, str) and name for name in names) or len(set(names)) != len(names)
        or np.any(rows < 0) or np.any(rows >= [substeps, len(nodes), len(names)])
        or len(np.unique(rows, axis=0)) != len(rows)
        or forces.shape != (len(rows),) or np.any(forces < -1e-5)
        or not all(np.isfinite(values).all() for values in (nodes, velocities, rest, forces))
    ):
        return _identification_rejection(field, 'invalid_overhang_snapshot')

    # Even an unloaded contact row can delimit the contact-bearing portion.
    if len(rows) == 0:
        return _identification_rejection(field, 'no_verified_free_overhang')

    frame_candidates = []
    for tip in (0, len(nodes) - 1):
        distance = np.abs(rows[:, 1] - tip)
        first_contact = int(distance.min())
        if first_contact < 8:
            continue
        support = (distance <= first_contact + 2) & (forces >= 0.005)
        slots = np.unique(rows[support, 2])
        support_meshes = [names[slot] for slot in slots]
        sides = {name.split('.')[0] for name in support_meshes}
        if (
            len(slots) < 2 or len(sides) != 1 or not sides.issubset({'left', 'right'})
            or any('.finger' not in name or not name.endswith('_link') for name in support_meshes)
            or np.any((distance <= first_contact + 2) & ~np.isin(rows[:, 2], slots))
        ):
            continue
        step_coverage = np.bincount(rows[support, 0], minlength=substeps)
        if any(len(np.unique(rows[support & (rows[:, 0] == step), 2])) < 2 for step in range(substeps)):
            continue

        direction = 1 if tip == 0 else -1
        root = tip + direction * (first_contact - 1)
        node_order = np.arange(root, tip - direction, -direction)
        rest_span = float(rest[min(tip, root):max(tip, root)].sum())
        estimate = estimate_gravity_length(
            nodes[node_order], velocities[node_order],
            gravity_world_m_s2=gravity_world_m_s2, rest_span_m=rest_span,
            position_uncertainty_m=position_uncertainty_m, boundary_verified=True,
        )
        estimate.update(
            node_indices=[int(root), int(tip)], support_meshes=support_meshes,
            supporting_substeps=np.flatnonzero(step_coverage).tolist(),
            support_peak_normal_force_n=float(forces[support].max()), rest_span_m=rest_span,
        )
        frame_candidates.append(estimate)

    if not frame_candidates:
        return _identification_rejection(field, 'no_verified_free_overhang')
    return max(frame_candidates, key=lambda result: (result['valid'], result['rest_span_m']))


def estimate_wire_diameter(
    surface_points_world_m,
    inward_normals_world,
    pad_normal_forces_n,
    *,
    wire_tangents_world,
    max_light_force_n,
    gap_bias_m,
    gap_bias_uncertainty_m,
    surface_position_uncertainty_m,
    max_compliance_m_per_n,
    force_uncertainty_n=0.0,
):
    """Bound the unloaded diameter from calibrated, lightly loaded pad gaps.

    Inputs are paired surface witnesses and inward normals, shape (N, 2, 3),
    true compressive normal loads (N, 2), and a local centerline tangent per
    paired section (N, 3). Geometry must be independently calibrated. Gap
    bias is the measured gap minus the physical gap. Compliance bounds total
    gap loss (rod and both pads) per N of the larger opposing force.
    """
    field = 'diameter_m'
    try:
        calibration = np.asarray(
            [max_light_force_n, gap_bias_m, gap_bias_uncertainty_m,
             surface_position_uncertainty_m, max_compliance_m_per_n, force_uncertainty_n],
            dtype=np.float64,
        )
    except (TypeError, ValueError):
        return _identification_rejection(field, 'missing_or_invalid_pad_calibration')
    if (
        calibration.shape != (6,) or not np.isfinite(calibration).all() or calibration[0] <= 0.0
        or np.any(calibration[2:] < 0.0)
    ):
        return _identification_rejection(field, 'missing_or_invalid_pad_calibration')
    force_cap, bias, bias_uncertainty, position_uncertainty, compliance, force_uncertainty = calibration

    try:
        points = np.asarray(surface_points_world_m, dtype=np.float64)
        normals = np.asarray(inward_normals_world, dtype=np.float64)
        tangents = np.asarray(wire_tangents_world, dtype=np.float64)
        forces = np.asarray(pad_normal_forces_n, dtype=np.float64)
    except (TypeError, ValueError):
        return _identification_rejection(field, 'invalid_pad_measurements')
    if (
        points.ndim != 3 or points.shape[1:] != (2, 3) or len(points) == 0
        or normals.shape != points.shape or tangents.shape != (len(points), 3)
        or forces.shape != (len(points), 2)
        or not all(np.isfinite(values).all() for values in (points, normals, tangents, forces))
    ):
        return _identification_rejection(field, 'invalid_pad_measurements')
    if np.any(forces <= force_uncertainty) or np.any(forces + force_uncertainty > force_cap):
        return _identification_rejection(field, 'outside_light_force_band')

    tangent_lengths = np.linalg.norm(tangents, axis=1)
    normal_lengths = np.linalg.norm(normals, axis=2)
    if np.any(tangent_lengths < 1e-8) or np.any(np.abs(normal_lengths - 1.0) > 0.01):
        return _identification_rejection(field, 'unsupported_pad_geometry')
    tangents = tangents / tangent_lengths[:, None]
    normals = normals / normal_lengths[..., None]
    opposed = np.sum(normals[:, 0] * normals[:, 1], axis=1) <= -np.cos(np.deg2rad(10.0))
    transverse = np.max(np.abs(np.einsum('nij,nj->ni', normals, tangents)), axis=1) <= np.sin(np.deg2rad(7.0))
    if not np.all(opposed & transverse):
        return _identification_rejection(field, 'unsupported_pad_geometry')
    axis = normals[:, 0] - normals[:, 1]
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    separation = points[:, 1] - points[:, 0]
    gap = np.sum(separation * axis, axis=1)
    offset = np.linalg.norm(separation - gap[:, None] * axis, axis=1)
    if np.any(gap <= 0.0) or np.any(offset > np.maximum(4.0 * position_uncertainty, 0.05 * gap)):
        return _identification_rejection(field, 'unsupported_pad_geometry')

    corrected = gap - bias
    gap_uncertainty = 2.0 * position_uncertainty + bias_uncertainty + np.linalg.norm(separation, axis=1) - gap
    compression_bound = compliance * (forces.max(axis=1) + force_uncertainty)
    lower = float(np.max(corrected - gap_uncertainty))
    upper = float(np.min(corrected + gap_uncertainty + compression_bound))
    if lower > upper:
        return _identification_rejection(field, 'inconsistent_calibrated_gaps')
    diameter = (lower + upper) / 2.0
    uncertainty = (upper - lower) / 2.0
    if lower <= 0.0 or uncertainty > 0.25 * diameter:
        return _identification_rejection(field, 'diameter_poorly_resolved')
    return dict(
        valid=True, reason=None, diameter_m=diameter, uncertainty_m=uncertainty,
        method='calibrated_opposed_pad_gaps_with_compression_bound',
        measured_gaps_m=gap.tolist(), compression_bounds_m=compression_bound.tolist(),
        gap_bias_m=float(bias), gap_bias_uncertainty_m=float(bias_uncertainty),
        diameter_interval_m=[lower, upper], sample_count=len(points),
    )


def _sample_routing_pad_surface(center_world, direction_world, surface):
    """Intersect a transverse ray with the first interior of the mesh SDF."""
    from scipy.spatial.transform import Rotation
    from dh116.physics.bore import trilinear_sdf_sample

    mesh, world_pose = surface
    values = np.asarray(mesh['values'])
    origin = np.asarray(mesh['origin'], dtype=np.float64)
    spacing = float(mesh['spacing'])
    pose = np.asarray(world_pose, dtype=np.float64)
    if (
        values.ndim != 3 or min(values.shape) < 3 or origin.shape != (3,) or pose.shape != (7,)
        or not np.isfinite(pose).all() or not np.isfinite(origin).all() or not np.isfinite(spacing)
        or spacing <= 0.0 or abs(np.linalg.norm(pose[3:]) - 1.0) > 0.005
    ):
        return None
    rotation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    point = (center_world - pose[:3]) @ rotation
    direction = direction_world @ rotation
    grid_end = origin + (np.asarray(values.shape) - 1.000002) * spacing
    moving = np.abs(direction) > 1e-12
    if np.any((point[~moving] < origin[~moving]) | (point[~moving] > grid_end[~moving])):
        return None
    crossings = (np.stack((origin[moving], grid_end[moving])) - point[moving]) / direction[moving]
    start = max(0.0, float(crossings.min(axis=0).max()) + 1e-10)
    end = float(crossings.max(axis=0).min()) - 1e-10
    if end <= start:
        return None
    sample_count = int(np.ceil(4.0 * (end - start) / spacing)) + 1
    if sample_count > 10000:
        return None
    distances = np.linspace(start, end, sample_count)

    def sample(offsets):
        return trilinear_sdf_sample(values, origin, spacing, point + offsets[:, None] * direction)

    sdf = sample(distances)
    if not np.isfinite(sdf).all() or sdf[0] <= 0.0:
        return None
    negative = np.flatnonzero(sdf <= 0.0)
    if len(negative) == 0:
        return None
    left, right = distances[negative[0] - 1:negative[0] + 1]
    for _ in range(16):
        mid = (left + right) / 2.0
        if sample(np.array([mid]))[0] > 0:
            left = mid
        else:
            right = mid
    surface_distance = (left + right) / 2.0
    local_point = point + surface_distance * direction
    gradient_step = np.eye(3) * (spacing / 4.0)
    sdf_plus = trilinear_sdf_sample(values, origin, spacing, local_point + gradient_step)
    sdf_minus = trilinear_sdf_sample(values, origin, spacing, local_point - gradient_step)
    gradient = (sdf_plus - sdf_minus) / (spacing / 2.0)
    magnitude = np.linalg.norm(gradient)
    if not np.isfinite(magnitude) or not (0.5 <= magnitude <= 1.5):
        return None
    normal_world = (gradient / magnitude) @ rotation.T
    if float(normal_world @ direction_world) >= -0.5:
        return None
    return center_world + surface_distance * direction_world, normal_world


def identify_opposed_pad_diameter(
    centerline_xyz_m,
    contact_indices,
    contact_normal_forces_n,
    contact_normals_world,
    mesh_names,
    pad_surfaces,
    *,
    capture_complete,
    substeps,
    calibration=None,
):
    """Read two actual pad surfaces at a common, persistently loaded rod node.

    Pass two {mesh_name: (SDF entry, live world XYZ/WXYZ pose)} bindings.
    Force and normal rows are current unaveraged SDK arrays with indices
    [substep, node, mesh]. The contact normals only orient a transverse ray.
    Surface points are the archive SDF zero sets, independent of the contact
    radius and native contact-point lever arm. A numeric diameter requires
    separately calibrated geometry, force band and total load-compression bound.
    """
    field = 'diameter_m'
    if capture_complete is not True:
        return _identification_rejection(field, 'incomplete_contact_capture')
    try:
        nodes = np.asarray(centerline_xyz_m, dtype=np.float64)
        rows = np.asarray(contact_indices)
        forces = np.asarray(contact_normal_forces_n, dtype=np.float64)
        normals = np.asarray(contact_normals_world, dtype=np.float64)
        names = tuple(mesh_names)
        pads = tuple(pad_surfaces)
        slots = [names.index(pad) for pad in pads]
    except (TypeError, ValueError):
        return _identification_rejection(field, 'invalid_pad_snapshot')
    if (
        nodes.ndim != 2 or nodes.shape[1:] != (3,) or len(nodes) < 3
        or rows.ndim != 2 or rows.shape[1:] != (3,) or not np.issubdtype(rows.dtype, np.integer)
        or not isinstance(substeps, (int, np.integer)) or substeps < 2
        or len(slots) != 2 or len(set(slots)) != 2 or len(set(names)) != len(names)
        or np.any(rows < 0) or np.any(rows >= [substeps, len(nodes), len(names)])
        or len(np.unique(rows, axis=0)) != len(rows)
        or forces.shape != (len(rows),) or normals.shape != (len(rows), 3)
        or np.any(forces < -1e-5) or not all(np.isfinite(a).all() for a in (nodes, forces, normals))
    ):
        return _identification_rejection(field, 'invalid_pad_snapshot')
    selected = np.isin(rows[:, 2], slots) & (forces >= 0.005)
    if np.any(np.abs(np.linalg.norm(normals[selected], axis=1) - 1.0) > 0.01):
        return _identification_rejection(field, 'invalid_pad_contact_normals')

    pairs = {
        (int(step), int(node), int(mesh)): int(index)
        for index, (step, node, mesh) in enumerate(rows) if selected[index]
    }
    persistent = [
        node for node in range(1, len(nodes) - 1)
        if all((step, node, mesh) in pairs for step in range(substeps) for mesh in slots)
    ]
    if not persistent:
        return _identification_rejection(field, 'no_persistent_same_station_pad_contact')
    final_step = substeps - 1

    def final_pair(node):
        return [pairs[(final_step, node, mesh)] for mesh in slots]

    node = max(persistent, key=lambda i: forces[final_pair(i)].min())
    indices = final_pair(node)
    tangent = nodes[node + 1] - nodes[node - 1]
    tangent_length = np.linalg.norm(tangent)
    if tangent_length < 1e-8:
        return _identification_rejection(field, 'unsupported_pad_geometry')
    tangent /= tangent_length
    sample_normals = normals[indices]
    if float(sample_normals[0] @ sample_normals[1]) > -np.cos(np.deg2rad(20.0)):
        return _identification_rejection(field, 'unsupported_pad_contact_directions')
    axis = sample_normals[0] - sample_normals[1]
    axis -= float(axis @ tangent) * tangent
    if np.linalg.norm(axis) < 1.0:
        return _identification_rejection(field, 'unsupported_pad_contact_directions')
    axis /= np.linalg.norm(axis)

    per_pad_forces = np.column_stack([
        np.bincount(rows[rows[:, 2] == slot, 0], weights=np.maximum(0.0, forces[rows[:, 2] == slot]),
                    minlength=substeps)
        for slot in slots
    ])
    provenance = dict(
        pad_meshes=list(pads), node_index=node, sdk_substep=int(final_step),
        supporting_substeps=list(range(substeps)), normal_forces_n=forces[indices].tolist(),
        pad_total_normal_forces_n=per_pad_forces[final_step].tolist(),
        peak_pad_normal_force_n=float(per_pad_forces.max()),
        geometry_source='live_link_pose_and_archive_mesh_sdf_zero_surface',
        force_source='owned_sdk_pair_compressive_normal_force',
    )
    try:
        surfaces = [
            _sample_routing_pad_surface(nodes[node], sign * axis, pad_surfaces[pad])
            for pad, sign in zip(pads, (-1.0, 1.0))
        ]
    except (KeyError, TypeError, ValueError):
        surfaces = [None, None]
    if any(surface is None for surface in surfaces):
        return _identification_rejection(field, 'pad_surface_unresolved', **provenance)
    points, inward_normals = np.asarray(surfaces).transpose(1, 0, 2)
    provenance.update(
        surface_points_world_m=points.tolist(), surface_inward_normals_world=inward_normals.tolist(),
        surface_gap_m=float(np.linalg.norm(points[1] - points[0])),
    )
    if np.any(np.sum(inward_normals * sample_normals, axis=1) < np.cos(np.deg2rad(15.0))):
        return _identification_rejection(field, 'pad_surface_contact_normal_mismatch', **provenance)
    required = (
        'max_light_force_n', 'gap_bias_m', 'gap_bias_uncertainty_m', 'surface_position_uncertainty_m',
        'max_compliance_m_per_n',
    )
    calibration = {} if calibration is None else calibration
    try:
        values = {key: calibration.get(key) for key in required}
        values['force_uncertainty_n'] = calibration.get('force_uncertainty_n', 0.0)
    except AttributeError:
        return _identification_rejection(field, 'missing_or_invalid_pad_calibration', **provenance)
    result = estimate_wire_diameter(
        points[None], inward_normals[None], per_pad_forces[final_step][None],
        wire_tangents_world=tangent[None], **values,
    )
    if result['valid'] and (
        per_pad_forces.min() <= float(values['force_uncertainty_n'])
        or per_pad_forces.max() + float(values['force_uncertainty_n']) > float(values['max_light_force_n'])
    ):
        return _identification_rejection(field, 'outside_light_force_band', **provenance)
    return dict(result, **provenance)


@dataclass(frozen=True)
class RoutingWireBeliefStep:
    """One measured 60 Hz command transition, ending at the specified tick."""

    tick: int
    action_24d: np.ndarray
    proprio: dict[str, np.ndarray]


@dataclass(frozen=True)
class RoutingWireBelief:
    """Material-ordered wire posterior with explicit observation support."""

    tick: int
    nodes_m: np.ndarray
    velocities_m_s: np.ndarray
    sigma_m: np.ndarray
    observed_mask: np.ndarray
    tip_accepted: bool
    rejected_observations: int

    @property
    def tip_m(self):
        return self.nodes_m[-1]

    @property
    def estimated_length_m(self):
        return float(np.linalg.norm(np.diff(self.nodes_m, axis=0), axis=1).sum())


def _belief_fragments(wire):
    if not wire.valid:
        return ()
    points = np.asarray(wire.points_m, dtype=float)
    labels = np.asarray(wire.segment_ids)
    if points.ndim != 2 or points.shape[-1] != 3 or labels.shape != (len(points),):
        raise ValueError('wire fragments require one segment id per 3D point')
    return tuple(block for block in np.split(points, np.flatnonzero(np.diff(labels)) + 1)
                 if len(block) >= 2 and np.isfinite(block).all())


def _belief_tip_measurement(wire):
    if not wire.tip_valid or wire.tip_m is None:
        return None
    confidence = wire.confidence if wire.tip_confidence is None else wire.tip_confidence
    tip = np.asarray(wire.tip_m, dtype=float)
    return tip if tip.shape == (3,) and np.isfinite(tip).all() and confidence >= .70 else None


def _belief_project_lengths(nodes, observed, step_m, *, iterations):
    """Resolve excess stretch preferentially on nodes without a visual anchor."""
    fitted = nodes.copy()
    mobility = np.where(observed, .08, 1.)
    for _ in range(iterations):
        for parity in (0, 1):
            left = np.arange(parity, len(fitted) - 1, 2)
            right = left + 1
            delta = fitted[right] - fitted[left]
            distance = np.linalg.norm(delta, axis=-1)
            correction = delta * ((distance - step_m) / np.maximum(distance, 1.e-9))[:, None]
            left_weight = mobility[left] / (mobility[left] + mobility[right])
            fitted[left] += left_weight[:, None] * correction
            fitted[right] -= (1. - left_weight[:, None]) * correction
    return fitted


class RoutingWireBeliefFilter:
    """Fuse ordered stereo fragments and one-step forecasts without label access.

    The caller supplies exogenous transitions in capture order. A stale or
    missing action sequence raises before updating any stored belief.
    """

    def __init__(self, predictor, wire_length_m, node_count=81, *, workspace_bounds_m=None):
        if not np.isfinite(wire_length_m) or wire_length_m <= 0 or node_count < 3:
            raise ValueError('positive wire length and at least three material nodes required')
        self.predictor = predictor
        self.material_s = np.linspace(0., wire_length_m, node_count)
        self.step_m = float(self.material_s[1])
        self.workspace_bounds = None if workspace_bounds_m is None else np.asarray(workspace_bounds_m, dtype=float)
        if (self.workspace_bounds is not None and
                (self.workspace_bounds.shape != (2, 3) or not np.isfinite(self.workspace_bounds).all()
                 or not (self.workspace_bounds[1] > self.workspace_bounds[0]).all())):
            raise ValueError('positive XYZ workspace extent required')
        self.belief = None
        self.visual_anchor = None

    def _limit_workspace(self, nodes):
        return nodes if self.workspace_bounds is None else nodes.clip(*self.workspace_bounds)

    def _visual_anchor_fit(self, wire, tick):
        fragments = _belief_fragments(wire)
        if not fragments:
            return None
        seed = max(fragments, key=lambda f: np.linalg.norm(f[-1] - f[0]))
        direction = seed[-1] - seed[0]
        length = np.linalg.norm(direction)
        if length < .035:
            return None
        direction *= (1. if direction[1] >= 0. else -1.) / length
        cloud = np.concatenate(fragments)
        base = seed.mean(axis=0)
        order = np.argsort((cloud - base) @ direction, kind='stable')
        points = cloud[order]
        axial = (points - base) @ direction
        off_axis = np.linalg.norm(points - base - axial[:, None] * direction, axis=1)
        # Only fit stations on an approximately straight visible span.
        # Keep one sample per small station bin and ignore crossing clutter.
        keep = off_axis < .08
        points, axial = points[keep], axial[keep]
        if len(points) < 4:
            return None
        _, unique = np.unique(np.round(axial / .002).astype(int), return_index=True)
        points = points[unique]
        if len(points) < 4:
            return None
        tip = _belief_tip_measurement(wire)
        tip_seen = False
        if tip is not None:
            delta = tip - points[-1]
            axial_gap = float(delta @ direction)
            lateral_gap = np.linalg.norm(delta - axial_gap * direction)
            tip_seen = -.012 <= axial_gap <= .35 and lateral_gap <= .030
            if tip_seen and axial_gap > .003:
                points = np.vstack((points, tip))
            elif tip_seen:
                points[-1] = tip
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        arc = np.r_[0., np.cumsum(steps)]
        total = self.material_s[-1]
        if arc[-1] < .08 or arc[-1] > 1.15 * total:
            return None
        if tip_seen:
            arc += total - arc[-1]
        else:
            arc += .5 * (total - arc[-1])
        nodes = np.stack([np.interp(self.material_s, arc, column) for column in points.T], axis=-1)
        before = np.minimum(self.material_s - arc[0], 0.)
        after = np.maximum(self.material_s - arc[-1], 0.)
        nodes += (before + after)[:, None] * direction
        observed = (np.abs(self.material_s[:, None] - arc[None]).min(axis=1) <= 1.1 * self.step_m)
        if tip_seen:
            nodes[-1] = tip
            observed[-1] = True
        sigma = np.where(observed, .005, .025)
        return RoutingWireBelief(tick, self._limit_workspace(nodes), np.zeros_like(nodes),
                                 sigma, observed, tip_seen, int(tip is not None and not tip_seen))

    def _predict(self, previous, transition):
        position, process_sigma = self.predictor(previous, transition)
        position = np.asarray(position, dtype=float)
        process_sigma = np.asarray(process_sigma, dtype=float)
        if (position.shape != previous.nodes_m.shape or process_sigma.shape != previous.sigma_m.shape
                or not np.isfinite(position).all() or not np.isfinite(process_sigma).all() or np.any(process_sigma < 0.)):
            raise ValueError('invalid one-step wire position or uncertainty')
        # Damp the carried velocity and bound the learned increment separately
        # to prevent the residual from becoming a new velocity every tick.
        carried = previous.velocities_m_s / 60.
        residual = position - previous.nodes_m - carried
        size = np.linalg.norm(residual, axis=1, keepdims=True)
        residual *= np.minimum(1., .0008 / np.maximum(size, 1.e-12))
        displacement = .78 * carried + residual
        unobserved = np.zeros(len(position), dtype=bool)
        position = self._limit_workspace(_belief_project_lengths(
            previous.nodes_m + displacement, unobserved, self.step_m, iterations=2))
        velocity = np.clip(60. * (position - previous.nodes_m), -.35, .35)
        sigma = np.hypot(previous.sigma_m, np.clip(process_sigma, .0015, .035)).clip(max=.080)
        return RoutingWireBelief(transition.tick, position, velocity, sigma, unobserved, False, 0)

    @staticmethod
    def _correspondences(nodes, points):
        edges = np.diff(nodes, axis=0)
        edge_sq = np.maximum(np.einsum('ij,ij->i', edges, edges), 1.e-10)
        delta = points[:, None] - nodes[None, :-1]
        u = (np.einsum('mni,ni->mn', delta, edges) / edge_sq).clip(0., 1.)
        residual = delta - u[..., None] * edges
        distance2 = np.einsum('mni,mni->mn', residual, residual)
        row = np.arange(len(points))
        segment = distance2.argmin(axis=1)
        return segment + u[row, segment], residual[row, segment], np.sqrt(distance2[row, segment])

    def _visual_recenter(self, nodes, fragments, confidence):
        # Recover a coherent offset using many observed material stations.
        # A single endpoint or an isolated hand reflection cannot move the prior.
        if not fragments or confidence < .50:
            return nodes
        points = np.concatenate([fragment[np.linspace(0, len(fragment) - 1, min(64, len(fragment)),
                                                       dtype=int)] for fragment in fragments])
        if len(points) < 12:
            return nodes
        station, offsets, distance = self._correspondences(nodes, points)
        eligible = distance <= .090
        if eligible.sum() < max(12, .70 * len(points)):
            return nodes
        common = np.median(offsets[eligible], axis=0)
        agree = eligible & (np.linalg.norm(offsets - common, axis=1) <= .016)
        if (agree.sum() < max(12, .65 * len(points)) or np.ptp(station[agree]) * self.step_m < .20
                or np.linalg.norm(common) < .022):
            return nodes
        return self._limit_workspace(nodes + .85 * common)

    def _assimilate(self, prior, wire, elapsed_steps):
        fragments = _belief_fragments(wire)
        reference = self.visual_anchor
        visual = self._visual_anchor_fit(wire, prior.tick) if wire.confidence >= .55 and wire.visible_length_m >= .25 else None
        consistent = None
        if visual is not None and reference is not None:
            common = visual.observed_mask & reference.observed_mask
            time_s = (prior.tick - reference.tick) / 60.
            if common.sum() >= 12 and time_s <= .65:
                error = np.linalg.norm(visual.nodes_m[common] - reference.nodes_m[common], axis=1)
                if np.median(error) <= .025 + .35 * time_s:
                    consistent = visual
        if visual is not None:
            self.visual_anchor = visual
        nodes = self._visual_recenter(prior.nodes_m, fragments, wire.confidence).copy()
        offsets = []
        indices = []
        rejected = 0
        for fragment in fragments:
            station, residuals, distance = self._correspondences(nodes, fragment)
            index = np.rint(station).astype(int)
            sigma = np.hypot(prior.sigma_m[index], .005)
            good = distance <= np.minimum(3. * sigma, .035)
            # Association follows increasing or decreasing material station.
            # Isolated regression across a loop cannot move an earlier grasp.
            if np.count_nonzero(good) >= 2:
                i = np.flatnonzero(good)
                signed = station[i] if station[i[-1]] >= station[i[0]] else -station[i]
                good[i] &= signed >= np.maximum.accumulate(signed) - .9
            rejected += int(np.count_nonzero(~good))
            offsets.extend(residuals[good])
            indices.extend(index[good])
        tip = _belief_tip_measurement(wire)
        tip_accepted = False
        if tip is not None:
            residual = tip - nodes[-1]
            # Full endpoint displacement is needed here, unlike an unlabelled
            # centerline sample whose tangential station is uncertain.
            gate = min(.028, 3. * float(np.hypot(prior.sigma_m[-1], .006)))
            tip_distance = np.linalg.norm(residual)
            tip_accepted = tip_distance <= gate
            if not tip_accepted and fragments and tip_distance <= .065:
                endpoints = [fragment[j] for fragment in fragments for j in (0, -1)]
                supported_end = max(endpoints, key=lambda endpoint: endpoint[1])
                tip_accepted = np.linalg.norm(tip - supported_end) <= .016
            rejected += int(not tip_accepted)
        displacement = np.zeros_like(nodes)
        observed = np.zeros(len(nodes), dtype=bool)
        if indices:
            indices = np.asarray(indices)
            offsets = np.asarray(offsets)
            for i in np.unique(indices):
                displacement[i] = np.median(offsets[indices == i], axis=0)
                observed[i] = True
        if consistent is not None and observed.sum() < .30 * len(nodes):
            # Repeated stereo support restores lost stations while hidden
            # samples remain in the predictive state.
            regain = consistent.observed_mask & ~observed
            difference = consistent.nodes_m[regain] - nodes[regain]
            distance = np.linalg.norm(difference, axis=1, keepdims=True)
            displacement[regain] = difference * np.minimum(1., .16 / np.maximum(distance, 1.e-9))
            observed[regain] = True
        if tip is not None and not tip_accepted and consistent is not None and consistent.tip_accepted and reference.tip_accepted:
            tip_dt = (prior.tick - reference.tick) / 60.
            tip_accepted = np.linalg.norm(tip - reference.tip_m) <= .018 + .30 * tip_dt
            rejected -= int(tip_accepted)
        if tip_accepted:
            tip_scale = min(1., .16 / max(float(np.linalg.norm(residual)), 1.e-9))
            displacement[-1] = residual * tip_scale
            observed[-1] = True

        variance = np.square(prior.sigma_m)
        noise = .004 + .006 * (1. - np.clip(wire.confidence, 0., 1.))
        gain = (variance / (variance + noise ** 2)).clip(.15, .80)
        corrections = displacement * gain[:, None]
        if observed.any():
            # A bounded, continuous correction between observed anchors fills
            # a hidden span without inventing extra visual measurements.
            stations = self.material_s[observed]
            index = np.searchsorted(stations, self.material_s)
            left = stations[np.maximum(index - 1, 0)]
            right = stations[np.minimum(index, len(stations) - 1)]
            distance = np.minimum(abs(self.material_s - left), abs(self.material_s - right))
            for axis in range(3):
                values = corrections[observed, axis]
                corrections[~observed, axis] = (
                    np.interp(self.material_s, stations, values) * np.exp(-distance / .22)
                )[~observed]
        nodes += corrections
        nodes = self._limit_workspace(_belief_project_lengths(nodes, observed, self.step_m, iterations=3))
        sigma = np.sqrt(np.where(observed, np.maximum((1. - gain) * variance, .003 ** 2), variance))
        velocity = np.clip(.7 * prior.velocities_m_s + .25 * corrections * (60. / elapsed_steps), -.35, .35)
        return RoutingWireBelief(prior.tick, nodes, velocity, sigma, observed, tip_accepted, rejected)

    def update(self, wire, *, tick, transitions=()):
        """Initialize visually or update with each real action between observations."""
        steps = tuple(transitions)
        if isinstance(tick, (bool, np.bool_)) or not isinstance(tick, (int, np.integer)) or tick < 0:
            raise ValueError('tick must be a nonnegative integer')
        if self.belief is None:
            if steps:
                raise ValueError('visual initialization cannot consume prior actions')
            self.belief = self._visual_anchor_fit(wire, tick)
            self.visual_anchor = self.belief
            return self.belief
        elapsed = tick - self.belief.tick
        if elapsed <= 0 or len(steps) != elapsed or any(
                not isinstance(step, RoutingWireBeliefStep) or step.tick != self.belief.tick + i
                for i, step in enumerate(steps, 1)):
            raise ValueError('strictly consecutive transitions between visual timestamps are required')
        for step in steps:
            action = np.asarray(step.action_24d)
            if action.shape != (24,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1.000001):
                raise ValueError('transition requires one finite bounded applied action_24d')
        predicted = self.belief
        for step in steps:
            predicted = self._predict(predicted, step)
        self.belief = self._assimilate(predicted, wire, elapsed)
        return self.belief


def project_routing_table_rays(points, camera_center_m, height_m):
    """Intersect visual rays with the known wire-center support plane."""
    eye = np.asarray(camera_center_m, dtype=float)
    rays = np.asarray(points, dtype=float) - eye
    scale = np.divide(height_m-eye[2], rays[:, 2], out=np.full(len(rays), np.nan),
                      where=np.abs(rays[:, 2]) > 1.e-6)
    scale[scale <= 0.] = np.nan
    return eye + scale[:, None] * rays


def routing_epipolar_information(tangent_xy):
    """Relative disparity information for a ridge under horizontal rectification."""
    tangents = np.asarray(tangent_xy, dtype=float)
    return tangents[..., 1]**2 / np.maximum(np.sum(tangents**2, axis=-1), 1.e-12)


def routing_grasp_aligned_arc(wire, eye, grasp):
    """Correct common optical range error from a supported connected fragment."""
    points = np.asarray(wire.points_m)
    if len(points) < 5:
        return points
    ray = grasp - eye
    ray /= max(1.e-9, np.linalg.norm(ray))
    residual = points-grasp
    depth = residual@ray
    side = np.linalg.norm(residual-depth[:, None]*ray, axis=1)
    candidates = np.flatnonzero((side < .010) & (abs(depth) <= .060))
    if not len(candidates):
        return points
    seed = candidates[np.argmin(side[candidates])]
    segment = wire.segment_ids[seed]
    selected = wire.segment_ids == segment
    nearby = candidates[selected[candidates]]
    if len(nearby) < 2:
        return points
    nearest = nearby[np.argsort(side[nearby])[:4]]
    bias = float(np.median(depth[nearest]))
    corrected = points.copy()
    directions = points[selected] - eye
    directions /= np.linalg.norm(directions, axis=1, keepdims=True).clip(1.e-8)
    corrected[selected] -= bias*directions
    return corrected


def routing_lifted_arc_on_grasp_plane(wire, eye, grasp, desk_tangent):
    """Estimate a lifted ribbon in the vertical plane through the measured grip."""
    normal = np.cross(desk_tangent, [0., 0., 1.])
    length = np.linalg.norm(normal)
    if length < .060 or not wire.valid:
        return np.empty((0, 3))
    normal /= length
    rays = wire.points_m - eye
    depths = np.linalg.norm(rays, axis=1)
    denominators = rays @ normal
    observable = abs(denominators) >= .35 * depths
    scale = np.divide((grasp-eye) @ normal, denominators, where=observable,
                      out=np.full(len(rays), np.nan))
    observable &= (scale > 0.) & (abs(scale-1.)*depths <= .160)
    points = eye + scale[:, None]*rays
    points[~observable] = np.nan
    return points


def routing_lifted_arc_support(ribbon, segment_ids, grasp, target_y, minimum_z, *,
                               half_band_m=.018, bracket=False):
    """Select a lifted stereo track connected to the right tactile grasp."""
    along = ribbon[:, 1]-target_y
    nearby = ((abs(along) <= half_band_m)
              & (minimum_z <= ribbon[:, 2]) & (ribbon[:, 2] <= grasp[2]+.012))
    ids, counts = np.unique(segment_ids[nearby], return_counts=True)
    for index in np.argsort(-counts):
        if counts[index] < 4:
            break
        segment = segment_ids == ids[index]
        supported = nearby & segment
        if bracket and not (along[supported].min() <= 0. <= along[supported].max()):
            continue
        if np.any(np.linalg.norm(ribbon[segment]-grasp, axis=1) <= .045):
            return supported
    return np.zeros(len(ribbon), dtype=bool)



def routing_airborne_scan_tip(wire, right_fk, forward):
    """Reject a proximal head peak and use a supported distal visible endpoint."""
    if not wire.valid:
        return wire
    direction = np.asarray(forward, dtype=float)
    direction /= max(np.linalg.norm(direction), 1.e-9)
    if wire.tip_valid and .012 <= (wire.tip_m-right_fk) @ direction <= .170:
        return wire
    candidates = []
    for segment in np.unique(wire.segment_ids):
        points = wire.points_m[wire.segment_ids == segment]
        if len(points) < 5:
            continue
        if (points[-1]-points[0]) @ direction < 0.:
            points = points[::-1]
        distance = (points[-1]-right_fk) @ direction
        tangent = points[-1]-points[-4]
        length = np.linalg.norm(tangent)
        if .012 <= distance <= .155 and np.linalg.norm(points[-1]-right_fk) <= .170 and length > .004:
            candidates.append((distance, points[-1], tangent/length))
    if not candidates or wire.fov_clipped:
        return replace(wire, tip_m=None, tip_tangent_xyz=None, tip_valid=False,
                       tip_source='unavailable', tip_rejection='unsupported_distal_endpoint')
    _, tip, tangent = max(candidates, key=lambda entry: entry[0])
    return replace(wire, tip_m=tip, tip_tangent_xyz=tangent, tip_valid=True,
                   tip_source='stereo_distal_endpoint', tip_rejection=None)


def stereo_tabletop_pickup(wire, camera_center_m, height_m):
    """Register initial probes on the known support plane from stereo wire pixels."""
    if not wire.valid:
        return None
    points = np.asarray(wire.points_m)
    points = points[np.abs(points[:, 2] - height_m) <= .024]
    if len(points) < 12:
        return None
    points = project_routing_table_rays(points, camera_center_m, height_m)
    points = points[np.isfinite(points).all(axis=1)]
    targets = []
    for y in (.1375, -.0625):
        near = points[np.abs(points[:, 1] - y) <= .10]
        if len(near) < 4:
            return None
        targets.append((np.median(near[:, 0]), y, height_m))
    return np.asarray(targets)


class _VisualTipRecovery:
    """A causal, grasp-relative reacquisition gate for a rejected visual end."""

    def __init__(self):
        self.samples = []
        self.target = None
        self.last_tick = -1

    def clear(self):
        self.samples.clear()
        self.target = None

    def update(self, wire, *, tick, grip, span, hand_bounds):
        if grip is None or tick - self.last_tick > 12:
            self.clear()
        if grip is None or wire is None:
            return None, False
        self.last_tick = tick
        tip = (None if wire.tip_source in ('predicted', 'unavailable') or wire.fov_clipped
               else _belief_tip_measurement(wire))
        if tip is None or not .35 * span <= np.linalg.norm(tip - grip) <= span + .022:
            self.clear()
            return None, False
        if hand_bounds is not None and np.any(
            ((tip >= hand_bounds[:, 0]) & (tip <= hand_bounds[:, 1])).all(axis=1)
        ):
            self.clear()
            return None, False
        if self.samples and any(np.linalg.norm(old - tip) > .015 for old in self.samples[-2:]):
            self.clear()
        self.samples.append(tip.copy())
        del self.samples[:-3]
        if len(self.samples) < 3:
            return None, False
        started = self.target is None
        self.target = np.median(self.samples, axis=0)
        return self.target, started


class RoutingControlWire:
    """Material-ordered, causal wire state from stereo fragments and wrist-pad motion."""

    def __init__(self, length_m, node_count):
        self.initializer = RoutingWireBeliefFilter(None, length_m, node_count)
        self.station = np.arange(node_count)
        self.state = None
        self.tick = -1
        self.last_visual_tick = -1
        self.grasps = {}
        self.tip_gate = None
        self.gripped_overhang_m = None
        self.tip_recovery = _VisualTipRecovery()
        self.tip_reacquisitions = 0

    def update(self, wire, *, tick, grasps, tip_guard=False, raw_wire=None, hand_bounds=None):
        if tick <= self.tick:
            raise ValueError('routing RGB control requires strictly increasing ticks')
        self.tip_gate = None
        self.gripped_overhang_m = None
        elapsed_ticks = tick - self.tick
        self.tick = tick
        cloud = ()
        if wire is not None and wire.confidence >= .40:
            cloud = _belief_fragments(wire)
        if self.state is None:
            if not cloud or wire.visible_length_m < .24:
                return None
            self.state = self.initializer._visual_anchor_fit(wire, tick)
            if self.state is None:
                return None
            self.last_visual_tick = tick
            return self.state

        previous = self.state.nodes_m
        predicted = previous.copy()
        anchor_stations, anchor_motion = [], []
        next_grasps = {}
        for name, position in grasps.items():
            position = np.asarray(position, dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                continue
            if name in self.grasps:
                index, last_position = self.grasps[name]
                step = position - last_position
                if np.linalg.norm(step) <= .025:
                    anchor_stations.append(index)
                    anchor_motion.append(step)
                    next_grasps[name] = index, position
            else:
                index = int(np.linalg.norm(previous - position, axis=1).argmin())
                if np.linalg.norm(previous[index] - position) <= .045:
                    next_grasps[name] = index, position
        self.grasps = next_grasps
        if anchor_stations:
            indexes = np.argsort(anchor_stations)
            stations = np.asarray(anchor_stations)[indexes]
            shifts = np.asarray(anchor_motion)[indexes]
            displacement = np.stack([np.interp(self.station, stations, shifts[:, j]) for j in range(3)], axis=1)
            outside = np.maximum(stations[0] - self.station, self.station - stations[-1]).clip(0)
            # An unheld material span can still rest on the tabletop. Wrist
            # motion constrains the contact vicinity, not a rigid translation.
            influence = np.exp(-outside * self.initializer.step_m / .105)
            predicted += displacement * influence[:, None]

        grip = next_grasps.get('right') if tip_guard else None
        if grip is not None:
            index, position = grip
            span_m = (len(self.station) - 1 - index) * self.initializer.step_m
            self.gripped_overhang_m = float(span_m)
            if index in anchor_stations:
                move = anchor_motion[anchor_stations.index(index)]
                # Preserve the estimated free end relative to the measured
                # pinch while the stereoscopic tip is obscured by a finger.
                prior = previous[-1] + move - position
                predicted[-1] = position + prior * min(1., (span_m + .012) / max(np.linalg.norm(prior), 1.e-8))

        support = np.zeros(len(predicted), bool)
        corrections = np.zeros_like(predicted)
        if cloud:
            for fragment in cloud:
                points = fragment[np.linspace(0, len(fragment)-1, min(48, len(fragment)), dtype=int)]
                arclength, residual, distance = RoutingWireBeliefFilter._correspondences(predicted, points)
                indices = np.rint(arclength[distance <= .055]).astype(int)
                values = residual[distance <= .055]
                for i in np.unique(indices):
                    corrections[i] = np.median(values[indices == i], axis=0)
                    support[i] = True
        tip = None if wire is None or wire.tip_source == 'predicted' else _belief_tip_measurement(wire)
        if tip_guard:
            # A nearest cloud point at the endpoint has no independent terminal
            # identity. Require the bilateral tip observation before using it.
            support[-1] = False
            if tip is not None:
                right = grasps.get('right')
                if right is not None and (np.linalg.norm(tip - right) <= .025
                                          and np.linalg.norm(predicted[-1] - right) >= .040):
                    self.tip_gate = 'foreground_grasp'
                elif np.linalg.norm(tip - predicted[-1]) > .025:
                    self.tip_gate = 'tip_innovation'
                elif grip is not None and np.linalg.norm(tip - grip[1]) > self.gripped_overhang_m + .012:
                    self.tip_gate = 'tip_outside_gripped_span'
        accepted_tip = (tip is not None and self.tip_gate is None
                        and np.linalg.norm(tip - predicted[-1]) <= (.025 if tip_guard else .065))
        if tip_guard and not accepted_tip:
            visual = raw_wire if raw_wire is not None else wire
            target, started = self.tip_recovery.update(
                visual, tick=tick, grip=None if grip is None else grip[1],
                span=self.gripped_overhang_m, hand_bounds=hand_bounds,
            )
            if target is not None:
                correction = target - predicted[-1]
                tip = predicted[-1] + correction * min(.65, .012 / max(np.linalg.norm(correction), 1.e-8))
                accepted_tip = True
                self.tip_reacquisitions += int(started)
                self.tip_gate = 'tip_reacquired' if started else 'tip_reacquiring'
        else:
            self.tip_recovery.clear()
        propagated_tip = predicted[-1].copy()
        if accepted_tip:
            support[-1] = True
            corrections[-1] = tip - predicted[-1]
        if support.any():
            distance = abs(self.station[:, None] - self.station[support]).min(1)
            for j in range(3):
                propagated = np.interp(self.station, self.station[support], corrections[support, j])
                predicted[:, j] += .65 * propagated * np.exp(-distance / 10.)
            if accepted_tip:
                predicted[-1] = .20 * predicted[-1] + .80 * tip
            self.last_visual_tick = tick
        if tick - self.last_visual_tick > 18:
            self.state = None
            self.grasps.clear()
            self.tip_recovery.clear()
            return None
        projected = _belief_project_lengths(predicted, support, self.initializer.step_m, iterations=2)
        if accepted_tip:
            projected[-1] = predicted[-1]
            if grip is not None and wire is not None and wire.tip_tangent_xyz is not None:
                tangent = np.asarray(wire.tip_tangent_xyz, dtype=float)
                norm = np.linalg.norm(tangent)
                prior_direction = projected[-1] - projected[-2]
                if norm > 1.e-6 and float(tangent @ prior_direction) > .5 * norm * np.linalg.norm(prior_direction):
                    prior_direction = .7 * prior_direction + .3 * tangent / norm * self.initializer.step_m
                    projected[-2] = projected[-1] - prior_direction
        elif tip_guard:
            # Preserve motion of the last clean terminal estimate while
            # rejecting point-cloud depth pulled toward the foreground hand.
            projected[-1] = propagated_tip
        velocity = ((projected - previous) * (60. / elapsed_ticks)).clip(-.5, .5)
        self.state = RoutingWireBelief(tick, projected, velocity, np.where(support, .006, .030),
                                      support, bool(accepted_tip and wire is not None), 0)
        return self.state


class CosseratBeliefPredictor:
    """Predict one control step and optionally estimate short-horizon risk."""

    _required = {
        'wrist_pos': (2, 3), 'wrist_rot': (2, 4), 'wrist_angular_vel': (2, 3), 'active_q': (2, 6),
        'pad_poses': (2, 6, 7), 'per_finger_n': (2, 5), 'palm_n': (2,),
        'fixtures': (6, 13), 'material': (5,),
    }
    _optional = {'pad_contact_xyz': (2, 6, 3), 'contact_normal': (2, 6, 3),
                 'per_finger_n_mask': (2, 5), 'palm_n_mask': (2,)}

    def __init__(self, model, material_s, *, device='cpu'):
        if getattr(model, 'architecture', None) != 'v2' or not getattr(model, 'action_chunk', False):
            raise ValueError('one-step prediction requires the action-chunk Cosserat-FGN v2 checkpoint')
        self.model = model.to(device).eval().requires_grad_(False)
        self.material_s = np.asarray(material_s, dtype=np.float32)
        if (self.material_s.ndim != 1 or len(self.material_s) < 3 or self.material_s[0] != 0.
                or not np.isfinite(self.material_s).all() or not (np.diff(self.material_s) > 0.).all()):
            raise ValueError('material stations must increase from zero')
        self.device = device

    @classmethod
    def from_checkpoint(cls, path, material_s, *, device='cpu'):
        from dh116.rl.routing_mpc import load_routing_mpc

        return cls(load_routing_mpc(path, device, variant='full').model, material_s, device=device)

    def __call__(self, belief, transition):
        return self._forecast(belief, transition, risk_steps=0)

    def risk_forecast(self, belief, transition):
        """Return H1 geometry and peak risk over up to four held-action steps."""
        return self._forecast(belief, transition, risk_steps=min(4, max(1, self.model.horizon)))

    def _forecast(self, belief, transition, *, risk_steps):
        import torch

        proprio = transition.proprio
        keys = proprio.keys()
        known = self._required | self._optional
        if self._required.keys() - keys or keys - known.keys():
            raise ValueError('belief predictor only accepts the declared exogenous sensor channels')
        state = {}
        for k, value in proprio.items():
            value = np.asarray(value)
            if value.shape != known[k] or not np.isfinite(value).all():
                raise ValueError(f'invalid exogenous field {k}')
            state[k] = value
        for field in ('per_finger_n', 'palm_n'):
            mask = state.pop(field + '_mask', None)
            if mask is not None:
                if mask.dtype != np.dtype(bool):
                    raise ValueError(f'{field} mask must be boolean')
                state[field] = np.where(mask, state[field], 0.)
        if len(belief.nodes_m) != len(self.material_s):
            raise ValueError('belief and predictor material stations have different sizes')
        state.update(nodes_xyz=belief.nodes_m, nodes_vel=belief.velocities_m_s, rest_material_s=self.material_s,
                     anchor_s=np.asarray(-1.), anchor_xyz=np.zeros(3))
        # A zero vector denotes no measured normal. It supplies no direction.
        state.setdefault('contact_normal', np.zeros((2, 6, 3)))
        state['applied_action'] = np.asarray(transition.action_24d)
        values = tuple(state.values())
        packed = np.concatenate([v.reshape(-1) for v in values], dtype=np.float32)
        with torch.inference_mode():
            device_values = torch.from_numpy(packed).to(self.device).split([v.size for v in values])
            tensors = {k: part.reshape((1, *v.shape))
                       for (k, v), part in zip(state.items(), device_values, strict=True)}
            action = tensors.pop('applied_action')[:, None]
            forecast = self.model(tensors, action.expand(-1, risk_steps, -1) if risk_steps else action)
            position = forecast['positions'][0, :, 0].mean(dim=0)
            sigma = forecast['position_std'][0, 0].amax(dim=-1, keepdim=True)
            geometry = torch.cat((position, sigma), dim=1).flatten()
            if risk_steps:
                logits = forecast.get('failure_logits')
                risk = geometry.new_ones(())
                expected = (*forecast['positions'].shape[:2], risk_steps, 5)
                if isinstance(logits, torch.Tensor) and logits.shape == expected:
                    risk = torch.where(logits.isfinite().all(), logits.amax().sigmoid(), risk)
                geometry = torch.cat((geometry, risk[None]))
            packed = geometry.cpu().numpy()
        xyz_sigma = packed[:self.material_s.size*4].reshape(-1, 4)
        return (xyz_sigma[:, :3], xyz_sigma[:, 3], float(packed[-1])) if risk_steps else (
            xyz_sigma[:, :3], xyz_sigma[:, 3])


def solve_routing_wire_banded(prior, vision, vision_weight, rays, anchors, spacing_m, *, previous_bias=0.,
                              ei_nm2=None, max_bias_m=.15, axial_precision=None, clamped_tangents=None):
    """IRLS on a material chain and one shared optical range offset.

    Each material edge contributes a tridiagonal displacement factor. Curvature
    uses a lagged second difference, so it does not widen the linear system.
    Identified tactile positions are eliminated as Dirichlet observations.
    """
    from scipy.linalg import solve_banded

    prior = np.asarray(prior, dtype=float)
    sensor = np.asarray(vision, dtype=float)
    weight = np.asarray(vision_weight, dtype=float)
    rays = np.asarray(rays, dtype=float)
    n = len(prior)
    if n < 3 or prior.shape != sensor.shape or prior.shape != rays.shape or prior.shape != (n, 3):
        raise ValueError('wire positions and rays must have shape (N, 3)')
    if weight.shape != (n,) or spacing_m <= 0. or any(not 0 <= i < n for i in anchors):
        raise ValueError('invalid material chain factors')
    if axial_precision is not None:
        axial_precision = np.asarray(axial_precision, dtype=float)
        if axial_precision.shape != (n,) or not np.isfinite(axial_precision).all() or (
                (axial_precision < 0.) | (axial_precision > 1.)).any():
            raise ValueError('invalid axial visual precision')
    fixed = np.array(sorted(anchors), dtype=int)
    unknown = np.ones(n, dtype=bool)
    unknown[fixed] = False
    known = np.zeros_like(prior)
    if len(fixed):
        known[fixed] = [anchors[k] for k in fixed]
    evidence = fixed[weight[fixed] > 0.]
    bias = float(np.clip(previous_bias, -max_bias_m, max_bias_m))
    bias_precision = 8.
    bias_mean = bias
    if len(evidence):
        distances = np.einsum('ij,ij->i', sensor[evidence] - known[evidence], rays[evidence])
        bias_mean = bias = float(np.clip(np.median(distances), -max_bias_m, max_bias_m))
        bias_precision = 20.
    x = prior.copy()
    x[fixed] = known[fixed]
    bend = .28 if ei_nm2 is None else float(np.clip(28.*ei_nm2, .10, .55))
    stiffness = 2.6
    clamped_tangents = clamped_tangents or {}
    # The per-edge tangent and Huber weights are relinearized from the last iterate.
    for _ in range(3):
        residual = x + bias*rays - sensor
        if axial_precision is None:
            robust = np.minimum(1., .008 / np.linalg.norm(residual, axis=1).clip(1.e-8))
            observed = np.maximum(weight, 0.) * robust * 6.
        else:
            axial_residual = np.sum(residual * rays, axis=1)
            transverse_residual = np.linalg.norm(residual - axial_residual[:, None] * rays, axis=1)
            transverse = np.maximum(weight, 0.) * np.minimum(1., .008 / transverse_residual.clip(1.e-8)) * 6.
            axial = np.maximum(weight, 0.) * axial_precision * np.minimum(
                1., .014 / np.abs(axial_residual).clip(1.e-8)) * 6.
            observation_matrix = transverse[:, None, None] * np.eye(3) + (
                axial - transverse)[:, None, None] * rays[:, :, None] * rays[:, None, :]
            observed = axial
        edges = np.diff(x, axis=0)
        target = edges * (spacing_m / np.maximum(np.linalg.norm(edges, axis=1), 1.e-8))[:, None]
        edge_weight = np.full(n-1, stiffness)
        for anchor, tangent in clamped_tangents.items():
            for edge in (anchor-1, anchor):
                if 0 <= edge < n-1:
                    neighbor = edge if edge == anchor-1 else edge+1
                    prediction = known[anchor] + np.sign(neighbor-anchor)*spacing_m*tangent
                    innovation = sensor[neighbor]-prediction
                    cross = innovation-(innovation@rays[neighbor])*rays[neighbor]
                    if weight[neighbor] <= 0. or np.linalg.norm(cross) <= .006:
                        extra = 1.5*bend
                        target[edge] = (stiffness*target[edge]+extra*spacing_m*tangent)/(stiffness+extra)
                        edge_weight[edge] += extra
        off = -edge_weight
        diag = np.full(n, .16) if axial_precision is not None else .16+observed
        diag[:-1] += edge_weight
        diag[1:] += edge_weight
        visual_rhs = (observed[:, None] * sensor if axial_precision is None
                      else np.einsum('nij,nj->ni', observation_matrix, sensor))
        rhs = .16 * prior + visual_rhs
        diag[1:-1] += bend
        rhs[1:-1] += bend*.5*(x[2:]+x[:-2])
        rhs[:-1] -= edge_weight[:, None]*target
        rhs[1:] += edge_weight[:, None]*target
        coupling = observed[:, None]*rays
        rhs_bias = float(np.sum(coupling*sensor)+bias_precision*bias_mean)
        h_bias = float(np.sum(coupling*rays)+bias_precision)
        rhs_bias -= float(np.sum(coupling[fixed]*known[fixed]))
        rhs[1:] -= off[:, None]*known[:-1]
        rhs[:-1] -= off[:, None]*known[1:]
        off[~(unknown[:-1] & unknown[1:])] = 0.
        rhs[fixed] = known[fixed]
        diag[fixed] = 1.
        coupling[fixed] = 0.
        if axial_precision is None:
            lhs = np.zeros((3, n))
            lhs[0, 1:], lhs[1], lhs[2, :-1] = off, diag, off
            factors = solve_banded((1, 1), lhs, np.column_stack((rhs, coupling)), check_finite=False)
            free, response = factors[:, :3], factors[:, 3:]
        else:
            observation_matrix[fixed] = 0.
            lhs = np.zeros((7, 3 * n))
            base = 3 * np.arange(n)
            for row in range(3):
                lhs[3, base + row] = diag + observation_matrix[:, row, row]
                for column in range(row + 1, 3):
                    coefficient = observation_matrix[:, row, column]
                    lhs[3 + row - column, base + column] = coefficient
                    lhs[3 + column - row, base + row] = coefficient
            lhs[0, 3:] = lhs[6, :-3] = np.repeat(off, 3)
            factors = solve_banded((3, 3), lhs, np.column_stack((rhs.ravel(), coupling.ravel())),
                                   check_finite=False)
            free, response = factors[:, 0].reshape(n, 3), factors[:, 1].reshape(n, 3)
        schur = max(h_bias-float(np.sum(coupling*response)), 1.e-8)
        bias = float(np.clip((rhs_bias-float(np.sum(coupling*free)))/schur, -max_bias_m, max_bias_m))
        x = free-bias*response
    return x, bias


def _routing_cloud_plane(points, axis, orientation, *, seed):
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), min(len(points), 3600), replace=False)]
    direction = np.eye(3)[axis]
    # Include an axis-constrained plane so perpendicular boards remain well
    # conditioned when returns are sparse or noisy.
    best = None
    best_count = 0
    for tri in rng.integers(0, len(sample), (96, 3)):
        a, b, c = sample[tri]
        cross = np.cross(b-a, c-a)
        length = np.linalg.norm(cross)
        if length <= 1.e-8:
            continue
        normal = cross/length
        if abs(normal@direction) < .99:
            continue
        normal *= np.sign(normal@direction)*orientation
        support = abs((sample-a)@normal) <= .009
        count = int(support.sum())
        if count > best_count:
            best_count = count
            best = normal, float(np.median(sample[support]@normal))
    return best if best_count >= max(30, int(.12*len(sample))) else None


def _routing_cylinder_section(y, depth, max_peg_length_m):
    """RANSAC on a partial cylindrical arc, with axial coverage as a check."""
    mid = np.median(y, axis=0)
    xy = y-mid
    rng = np.random.default_rng(44)
    best = None
    best_score = 0.
    for ia,ib,ic in rng.integers(0,len(xy),(112,3)):
        a,b,c = xy[[ia,ib,ic]]
        rows = 2.*np.stack((b-a,c-a))
        det = rows[0,0]*rows[1,1]-rows[1,0]*rows[0,1]
        if abs(det) <= 3.e-5:
            continue
        rhs = np.array((b@b-a@a,c@c-a@a))
        center = np.array((rhs[0]*rows[1,1]-rhs[1]*rows[0,1],
                           rows[0,0]*rhs[1]-rows[1,0]*rhs[0]))/det
        radius = np.linalg.norm(a-center)
        if not .010 <= radius <= .033:
            continue
        error = np.abs(np.linalg.norm(xy-center,axis=1)-radius)
        support = np.flatnonzero(error <= .005)
        if len(support) < 22 or len(support) < .23*len(xy):
            continue
        first,last = np.quantile(depth[support],[.025,.98])
        if first > .036 or last-first < .040 or last > max_peg_length_m:
            continue
        score = len(support)*(last-first)/(1.+np.median(error[support])/.004)
        if score > best_score:
            best_score=score
            best=(mid+center, first, last, radius, np.median(error[support]))
    return best, best_score


def _routing_bore_ring_center(points, center, axis):
    """Refine an optical hole center with well-sampled annular depth support."""
    straight = np.array([1., 0., 0.])
    cross = straight-(straight@axis)*axis
    if np.linalg.norm(cross) < .10:
        return None
    cross /= np.linalg.norm(cross)
    frame = np.column_stack((cross,np.cross(cross,axis)))
    delta = points-center
    radial = delta@frame
    near = (np.abs(delta@axis) <= .008) & (np.linalg.norm(radial,axis=-1) <= .033)
    if np.count_nonzero(near) < 28:
        return None
    radial = radial[near]
    grid = np.linspace(-.012,.012,17)
    a,b = np.meshgrid(grid,grid)
    offsets = np.column_stack((a.ravel(), b.ravel()))
    dx,dz = (radial[None]-offsets[:, None]).transpose(2,0,1)
    radius = np.hypot(dx,dz)
    angle = ((np.arctan2(dz,dx)+np.pi)*(4./np.pi)).astype(int)%8
    ring = (.006 <= radius) & (radius <= .018)
    coverage = np.column_stack([(ring & (angle == j)).sum(axis=1) for j in range(8)])
    scores = np.sqrt(coverage).sum(axis=1) - .65*(radius < .0045).sum(axis=1)
    scores -= 45.*np.linalg.norm(offsets,axis=1)
    enough = (coverage > 0).sum(axis=1) >= 7
    if not enough.any():
        return None
    index = int(np.argmax(np.where(enough,scores,-np.inf)))
    return center + frame@offsets[index]


def _routing_visible_board_face(points):
    """Find a connected vertical stereo surface, including its observed edges."""
    from scipy.ndimage import binary_closing, label

    xs = points[:, 0]
    origin = np.floor(points[:, 1:].min(axis=0) / .025) * .025
    yz_cell = np.floor((points[:, 1:] - origin) / .025).astype(int)
    shape = tuple(yz_cell.max(axis=0) + 3)
    bins = np.arange(xs.min(), xs.max() + .006, .006)
    offsets = np.flatnonzero(np.histogram(xs, bins)[0] >= 30)
    best = None
    best_score = 0.
    for offset in offsets:
        center = (bins[offset] + bins[offset + 1]) * .5
        subset = np.flatnonzero(abs(xs - center) <= .008)
        cells = yz_cell[subset] + 1
        occupancy = np.zeros(shape, dtype=bool)
        occupancy[tuple(cells.T)] = True
        labels, _ = label(occupancy | binary_closing(occupancy, structure=np.ones((3, 3))))
        component = labels[tuple(cells.T)]
        counts = np.bincount(component)
        counts[0] = 0
        region = subset[component == counts.argmax()]
        if len(region) < 45:
            continue
        face = points[region]
        width, height = np.ptp(np.quantile(face[:, 1:], [.06, .94], axis=0), axis=0)
        if width < .14 or height < .045:
            continue
        covered = np.unique(yz_cell[region], axis=0)
        # Reward connected two-dimensional coverage over noise or a thin rim.
        area = len(covered) * min(1., height / .18) * min(1., width / .30)
        if area > best_score:
            best = face, float(width), float(height)
            best_score = area
    return best


def fit_routing_fixture_cloud(points, *, max_pegs=3, bore_centers=(), max_peg_length_m=.340,
                              hand_bounds=None, camera_origin=None, front_plane=None,
                              visible_face=False, plane_diagnostic=None):
    """Fit cylinders attached to the visible face of the reconstructed fixture plate."""
    from scipy.spatial import cKDTree

    cloud = np.asarray(points, dtype=float)
    if cloud.ndim != 2 or cloud.shape[1] != 3:
        raise ValueError('fixture point cloud must have shape (N, 3)')
    points = cloud[np.isfinite(cloud).all(axis=1)]
    if hand_bounds is not None:
        for low, high in np.asarray(hand_bounds):
            points = points[~((points >= low) & (points <= high)).all(axis=1)]
    if len(points) < 150:
        if plane_diagnostic is not None:
            plane_diagnostic['status'] = 'too_few_depth_returns'
        return ()
    table = _routing_cloud_plane(points, 2, 1., seed=43)
    if table is None:
        if plane_diagnostic is not None:
            plane_diagnostic['status'] = 'table_plane_unavailable'
        return ()
    elevated = points@table[0]-table[1]
    above = points[elevated > (.06 if visible_face else .10)]
    if len(bore_centers):
        # A measured bore is forward of the plate on its mounting strut.
        # Reject foreground structures as plane candidates before fitting.
        front_limit = float(np.min(np.asarray(bore_centers)[:,0])) - (.028 if visible_face else .050)
        above = above[above[:,0] <= front_limit]
    if len(above) < 120:
        if plane_diagnostic is not None:
            plane_diagnostic.update(status='too_few_board_roi_returns', returns=len(above))
        return ()
    normal = np.array([1., 0., 0.])
    if visible_face:
        result = _routing_visible_board_face(above)
        if result is None:
            if plane_diagnostic is not None:
                plane_diagnostic.update(status='visible_face_unconnected_or_too_small', returns=len(above))
            return ()
        front, width, height = result
        intercept = float(np.median(front[:, 0]))
        if plane_diagnostic is not None:
            plane_diagnostic.update(status='accepted', returns=len(front), width_m=width,
                                    height_m=height, intercept_m=intercept)
        if front_plane is not None:
            front_plane(intercept)
    else:
        # Find the vertical plate above its fixtures. Resolve multiple physical
        # plate layers in the mounting direction, keeping only broad surfaces.
        high = above[above[:, 2] >= np.quantile(above[:, 2], .85)]
        board = _routing_cloud_plane(high, 0, 1., seed=42) if len(high) >= 30 else None
        if board is None:
            return ()
        observed_normal, offset = board
        in_plane = np.abs(high@observed_normal-offset) <= .012
        guess = float(np.median(high[in_plane, 0]))
        candidates = above[np.abs(above[:, 0]-guess) <= .058]
        layers = []
        for x in np.arange(guess+.052, guess-.053, -.003):
            layer = candidates[np.abs(candidates[:, 0]-x) <= .005]
            if len(layer) < max(28, .10*np.count_nonzero(in_plane)):
                continue
            extent = np.quantile(layer[:, 1:], .90, axis=0)-np.quantile(layer[:, 1:], .10, axis=0)
            if extent[0] >= .16 and extent[1] >= .21:
                layers.append(layer)
        strongest = max(map(len,layers), default=0)
        front = next((layer for layer in layers if len(layer) >= .63*strongest), high[in_plane])
        intercept = float(np.quantile(front[:, 0], .72))
        if front_plane is not None:
            extent = np.quantile(front[:, 1:], .9, axis=0)-np.quantile(front[:, 1:], .1, axis=0)
            if len(front) >= 28 and (extent >= [.14, .15]).all():
                front_plane(intercept)
    low_y, high_y = np.quantile(front[:, 1], [.01, .99]) + [-.04, .04]
    depth = points@normal-intercept
    mask = ((depth > .009) & (depth < .355) & (elevated > .090)
            & (points[:, 1] >= low_y) & (points[:, 1] <= high_y))
    if len(bore_centers):
        separation = np.linalg.norm(points[:, None, 1:]-np.asarray(bore_centers)[None, :, 1:], axis=-1)
        mask &= (separation.min(axis=1) > .064) & (separation.min(axis=1) < .65)
    cloud = points[mask]
    if len(cloud) < 24:
        return ()
    depth = depth[mask]
    side = np.array([0., 1., 0.])
    side -= (side@normal)*normal
    side /= np.linalg.norm(side)
    across = np.column_stack((side, np.cross(normal, side)))
    yz = cloud@across
    # A tube projects to a compact cluster in the cross-sectional plane.
    tree = cKDTree(yz)
    remaining = np.ones(len(yz), dtype=bool)
    found = []
    seeds = np.linspace(0, len(yz)-1, min(len(yz), 220), dtype=int)
    for _ in range(max_pegs*5):
        groups = [np.asarray(tree.query_ball_point(yz[i], .047), dtype=int)
                  for i in seeds if remaining[i]]
        groups = [g[remaining[g]] for g in groups]
        if not groups:
            break
        ids = max(groups, key=len)
        remaining[ids] = False
        if len(ids) < 24:
            break
        y = yz[ids]
        start, end = np.quantile(depth[ids], [.005, .985])
        if end < .046 or start > .036 or end-start < .037:
            continue
        model, confidence = _routing_cylinder_section(y, depth[ids], max_peg_length_m)
        if model is None:
            continue
        center, first, last, radius, error = model
        if camera_origin is not None:
            # A shallow visible ribbon can fit a large circle on the wrong
            # side of the rod. Re-estimate its ridge when the axial support
            # repeats across the whole protrusion and the cross-section is
            # thin. Recede from the visible stripe toward the cylinder axis.
            nearby = ((depth >= first) & (depth <= last)
                      & (np.abs(yz[:,0]-center[0]) <= .062)
                      & (np.abs(yz[:,1]-center[1]) <= .038))
            section = yz[nearby]
            bins = np.arange(section[:,1].min(),section[:,1].max()+.005,.003)
            if bins.size > 1:
                counts, bounds = np.histogram(section[:,1],bins)
                z_mode = bounds[counts.argmax()]+.0015
                ridge = section[np.abs(section[:,1]-z_mode) <= .006]
                if len(ridge) >= max(20,.36*len(section)):
                    lateral_bins = np.arange(ridge[:,0].min(),ridge[:,0].max()+.005,.003)
                    lateral_counts, lateral_bounds = np.histogram(ridge[:,0],lateral_bins)
                    y_mode = lateral_bounds[lateral_counts.argmax()]+.0015
                    core = ridge[np.abs(ridge[:,0]-y_mode) <= .009]
                    median = np.median(core,axis=0)
                    view = np.asarray(camera_origin)@across-median
                    view /= max(1.e-8,np.linalg.norm(view))
                    center = median-radius*np.array([.08,.48])*view
        # A shallow end ribbon can leak depth beyond a densely sampled
        # short cylinder. Trim it only after a sustained fall in occupancy.
        on_arc = np.abs(np.linalg.norm(y-center,axis=1)-radius) <= .006
        axial = depth[ids][on_arc]
        if camera_origin is not None and .065 <= last-first <= .16 and len(axial) >= 70:
            edges = np.arange(first,last+.008,.006)
            counts = np.histogram(axial, edges)[0]
            for j in range(max(7, len(counts)-6),len(counts)-2):
                before = np.median(counts[j-4:j])
                if before >= 4 and np.median(counts[j:]) <= .56*before:
                    last = float(edges[j]+.002)
                    break
        center_on_plane = across@center + intercept*normal
        # The attachment and the tip come from the same cylindrical consensus.
        # Only bridge the small part of the root occluded by the plate itself.
        root = max(0., first-.022)
        ends = center_on_plane + np.array([root,last])[:, None]*normal
        found.append((confidence, RoutingPegEstimate(
            ends, normal, True, reason='dense_stereo_cylinder',
            confidence=float(np.clip(1.-error/.012,.5,.98)), epipolar_error_px=0., stereo_support=.8,
        )))
    ranked = sorted(found,key=lambda item:item[0],reverse=True)[:max_pegs]
    return tuple(sorted((item[1] for item in ranked),key=lambda row:row.center_m[1]))



def routing_depth_wire_observation(wire, stereo_head, images, calibration, hand_bounds=None):
    """Refine sparse wire observations on the native pixel raster."""
    from dataclasses import replace

    if wire.points_m.size == 0:
        return wire
    pair = _RectifiedPair(calibration)
    xyz = np.concatenate((wire.points_m, wire.tip_m[None]), axis=0) if wire.tip_valid else wire.points_m.copy()
    left, right = pair.project(xyz)
    disp, quality = stereo_head.sparse(images, left, left[:, 0]-right[:, 0])
    refined_right = left.copy()
    refined_right[:, 0] -= disp
    metric = pair.triangulate(left, refined_right)
    observed = np.where((quality >= .36)[:, None], metric, xyz)
    keep = np.isfinite(observed).all(axis=-1)
    if hand_bounds is not None:
        in_hand = ((observed[:, None] >= hand_bounds[None, :, 0]) &
                   (observed[:, None] <= hand_bounds[None, :, 1])).all(axis=-1).any(axis=-1)
        keep &= ~in_hand
    count = len(wire.points_m)
    tip_ok = bool(wire.tip_valid and keep[-1])
    return replace(wire, points_m=observed[:count][keep[:count]], segment_ids=wire.segment_ids[keep[:count]],
                   tip_valid=tip_ok, tip_m=observed[-1] if tip_ok else None,
                   valid=wire.valid and keep[:count].sum() >= 5,
                   reason=wire.reason if keep[:count].sum() >= 5 else 'foreground_hand_occlusion')


def routing_depth_fixture_cloud(images, stereo_head, calibration, workspace_bounds):
    pair = _RectifiedPair(calibration, workspace_bounds)
    disparity = stereo_head.dense(images)
    # Native matching runs at full resolution. Thin the 3D returns for plane RANSAC.
    height, width = disparity.shape
    ys, xs = np.mgrid[0:height:3, 0:width:3]
    disp = disparity[ys, xs]
    valid = np.isfinite(disp)
    left = np.column_stack((xs[valid]+.5, ys[valid]+.5))
    right = left.copy()
    right[:, 0] -= disp[valid]
    points = pair.triangulate(left, right)
    return points[pair.in_workspace(points)]


class RoutingWorldAlignment:
    """Estimate a common optical range offset in the calibrated lane frame."""

    def __init__(self, camera_origin, *, table_z):
        self.camera_origin = np.asarray(camera_origin, dtype=float)
        self.depth_bias_m = 0.
        self.table_z = self.table_reference_z = float(table_z)
        self.depth_samples = deque(maxlen=7)
        self.fixture_offsets = {}

    def correct(self, points):
        xyz = np.asarray(points, dtype=float)
        rays = xyz-self.camera_origin
        length = np.linalg.norm(rays, axis=-1, keepdims=True)
        return xyz+self.depth_bias_m*rays/np.maximum(length, 1.e-9)

    def observe_grasps(self, points, anchors):
        if not {'left', 'right'} <= anchors.keys() or len(points) < 2:
            return
        points = np.asarray(points, dtype=float)
        residuals = []
        for side in ('left', 'right'):
            anchor = np.asarray(anchors[side])
            distances = np.linalg.norm(anchor-points, axis=1)
            closest = int(distances.argmin())
            if distances[closest] > .066:
                return
            ray = points[closest]-self.camera_origin
            ray /= max(np.linalg.norm(ray), 1.e-9)
            residual = anchor-points[closest]
            local = points[(distances <= .066) & (distances <= distances[closest]+.028)]
            if len(local) >= 4:
                average = local.mean(axis=0)
                matrix = local-average
                scales, basis = np.linalg.eigh(matrix.T@matrix)
                if scales[-1] >= 6.*max(scales[-2], 1.e-8):
                    tangent = basis[:, -1]
                    ray -= (ray@tangent)*tangent
                    residual = anchor-average
                    residual -= (residual@tangent)*tangent
            sensitivity = float(ray@ray)
            if sensitivity < .25:
                return
            along = float(residual@ray/sensitivity)
            if abs(along) > .022 or np.linalg.norm(residual-along*ray) > .012:
                return
            residuals.append(along)
        if abs(residuals[0]-residuals[1]) <= .007:
            self.depth_samples.append(float(np.mean(residuals)))
        if len(self.depth_samples) >= 3:
            target = float(np.clip(np.median(self.depth_samples), -.012, .012))
            self.depth_bias_m += .32*(target-self.depth_bias_m)

    def observe_table(self, pad_z, load_n, *, wire_radius):
        # Accept a gentle contact only close to the registered support plane.
        candidate = float(pad_z-wire_radius)
        if not (.45 <= load_n <= 2.5 and abs(candidate-self.table_reference_z) <= .004):
            return False
        self.table_z += .20*(candidate-self.table_z)
        return True

    def fixture(self, slot, optical_center):
        return self.correct(optical_center)+self.fixture_offsets.get(slot, 0.)

    def observe_fixture(self, slot, optical_center, axis, point, radius, half_length, load_n):
        if not .05 <= load_n <= .75:
            return False
        optical_center = np.asarray(optical_center)
        axis = np.asarray(axis)
        offset = self.fixture_offsets.get(slot, np.zeros(3))
        relative = np.asarray(point)-self.correct(optical_center)-offset
        axial = float(relative@axis)
        radial = relative-axial*axis
        distance = np.linalg.norm(radial)
        if abs(axial) > half_length+.006 or not .001 <= distance <= radius+.009:
            return False
        if abs(distance-radius) < .00035:
            return True
        update = np.clip(.22*(distance-radius), -.0006, .0006)*radial/distance
        revised = offset+update
        self.fixture_offsets[slot] = revised*min(1., .003/max(np.linalg.norm(revised), 1.e-9))
        return True


class RoutingGuideEvidence:
    """Measure material transfer at the stationary radial guide from native vision."""

    def __init__(self):
        self.samples = deque(maxlen=5)
        self.last_tick = None
        self.crossing_ready = False
        self.entry_ready = False
        self.entry_samples = deque(maxlen=3)
        self.entry_tick = None
        self.entry_age_windows = None
        self.entry_source = None
        self.exposure_m = None
        self.baseline_m = None
        self.transfer_m = 0.
        self.peak_m = 0.
        self.rollback = False
        self.source = None

    @staticmethod
    def _crossing_exposure(wire, center, axis, half_thickness, radial_clearance, right):
        if wire is None or not wire.valid or wire.tip_source not in (_MARKERLESS_V6_TIP, 'measured'):
            return None
        tip = _belief_tip_measurement(wire)
        if tip is None:
            return None
        depth = (tip-center)@axis
        if not half_thickness+.002 <= depth <= half_thickness+.095:
            return None
        if np.linalg.norm(tip-center-depth*axis) > radial_clearance+.006:
            return None
        for fragment in _belief_fragments(wire):
            pts = fragment if np.linalg.norm(fragment[-1]-tip) <= np.linalg.norm(fragment[0]-tip) else fragment[::-1]
            axial = (pts-center)@axis
            crossing = np.flatnonzero((axial[:-1] <= 0.) & (axial[1:] > 0.))
            if (len(crossing) != 1 or axial[0] > -half_thickness-.003
                    or np.linalg.norm(pts[-1]-tip) > .010 or axial[-1] <= half_thickness
                    or abs((pts[0]-right)@axis) > .065):
                continue
            idx = crossing[0]
            edge = pts[idx+1]-pts[idx]
            if np.linalg.norm(edge) > .022 or edge@axis < .65*np.linalg.norm(edge):
                continue
            through = pts[idx] - axial[idx]*edge/(axial[idx+1]-axial[idx])
            if np.linalg.norm(through-center) <= radial_clearance+.002:
                return float(depth-half_thickness)
        return None

    @staticmethod
    def _registered_entry(wire, stub, center, axis, half_thickness, radial_clearance, rim_load):
        # Extrapolate an independently calibrated free span to the *entrance*.
        # This hypothesis authorizes a bounded probe, never a distal gain.
        if stub is None or not wire.valid or wire.confidence < .75 or rim_load > .15:
            return None
        grip, direction, length, uncertainty = stub
        axial = float((grip-center)@axis)
        forward = float(direction@axis)
        if not -.070 <= axial < -half_thickness or forward < .97:
            return None
        entry_along = (-half_thickness-axial)/forward
        entry = grip+entry_along*direction-center+half_thickness*axis
        if np.linalg.norm(entry) > radial_clearance+.0015:
            return None
        depth = axial+forward*(length-max(.0025,uncertainty))
        if depth < -half_thickness+.0005:
            return None
        points = np.asarray(wire.points_m)-grip
        stations = points@axis
        radial = np.linalg.norm(points-stations[:,None]*axis,axis=1)
        near = (stations >= -.095) & (stations <= -.008) & (radial <= .032)
        supported = stations[near]
        if len(supported) < 3 or np.ptp(supported) < .012:
            return None
        return float(depth)

    @staticmethod
    def _entry_contradicted(wire, stub, center, axis, half_thickness, radial_clearance):
        if wire is None or not wire.valid or wire.tip_source not in (_MARKERLESS_V6_TIP, 'measured'):
            return False
        tip = _belief_tip_measurement(wire)
        if tip is None:
            return False
        relative = tip-center
        axial = float(relative@axis)
        radial = np.linalg.norm(relative-axial*axis)
        if radial > radial_clearance+.003:
            return False
        if stub is None:
            return axial < -half_thickness-.008
        grip, direction, length, uncertainty = stub
        supported_tip = float((tip-grip)@axis) >= length-.012
        predicted_axial = float((grip-center)@axis)+float(direction@axis)*(length-max(.0025,uncertainty))
        return supported_tip and axial < max(-half_thickness,predicted_axial)-.008

    def update(self, wire, *, tick, center, axis, half_thickness, radial_clearance,
               bore_load, left, right, guiding, calibrated_stub=None):
        self.crossing_ready = False
        self.entry_ready = False
        self.entry_source = None
        self.entry_age_windows = None
        self.exposure_m = None
        self.source = None
        if not guiding:
            self.baseline_m = None
            self.transfer_m = self.peak_m = 0.
            self.rollback = False
        if (left is None or right is None or not 0. <= bore_load < .30 or self._entry_contradicted(
                wire, calibrated_stub, center, axis, half_thickness, radial_clearance)):
            self.samples.clear()
            self.entry_samples.clear()
            self.last_tick = self.entry_tick = None
            self.rollback = guiding
            return
        if self.entry_samples and tick-self.entry_samples[-1][0] > 3:
            self.entry_samples.clear()
        if wire is not None:
            depth = self._registered_entry(
                wire, calibrated_stub, center, axis, half_thickness, radial_clearance, bore_load)
            if depth is None:
                self.entry_samples.clear()
            else:
                self.entry_samples.append((tick,depth))
        if len(self.entry_samples) == 3 and self.entry_samples[-1][0] == tick:
            depths = np.asarray([depth for _, depth in self.entry_samples])
            if depths[-1] >= max(depths)-.0015:
                self.entry_tick = tick
        if self.entry_tick is not None and tick-self.entry_tick <= 6 and bore_load <= .15:
            self.entry_age_windows = tick-self.entry_tick
            self.entry_ready = True
            self.entry_source = 'calibrated_optical_stub_with_visible_upstream_support'
        if self.last_tick is not None and tick-self.last_tick > 5:
            self.samples.clear()
        value = self._crossing_exposure(wire, center, axis, half_thickness, radial_clearance, right)
        if value is not None:
            if self.last_tick is not None and tick-self.last_tick > 3:
                self.samples.clear()
            self.last_tick = tick
            self.samples.append(value)
        if len(self.samples) < 3 or tick-self.last_tick > 3:
            return
        values = np.asarray(self.samples)
        median = float(np.median(values))
        spread = float(np.median(np.abs(values-median)))
        if spread > .005:
            return
        self.exposure_m = max(0., median-max(.0025,1.5*spread))
        self.crossing_ready = True
        self.source = 'bilateral_tip_and_ordered_stereo_arc'
        if guiding:
            if self.baseline_m is None:
                self.baseline_m = self.exposure_m
            self.rollback = self.exposure_m < self.peak_m-.004
            self.peak_m = max(self.peak_m,self.exposure_m)
            self.transfer_m = max(0., self.exposure_m-self.baseline_m)


class BandedRoutingWire:
    """Causal material trajectory with robust visual factors and measured FK anchors."""

    def __init__(self, length_m, node_count, camera_origin, *, camera_axes=None):
        self.initializer = RoutingWireBeliefFilter(None, length_m, node_count)
        self.camera_origin = np.asarray(camera_origin, dtype=float)
        self.camera_axes = None if camera_axes is None else np.asarray(camera_axes, dtype=float)
        self.nodes = node_count
        self.state = None
        self.tick = -1
        self.last_visual_tick = -1
        self.bias = 0.
        self.grasps = {}
        self.tip_gate = None
        self.gripped_overhang_m = None
        self.tip_reacquisitions = 0
        self.ribbon_depth_innovations = deque(maxlen=3)
        self.ribbon_depth_authority = None
        self.last_solver_ms = None
        self.visual_observation = None
        self.provisional_alignment = False
        self.send_anchor_epoch = None
        self.send_indices = None
        self.send_exit_local = None
        self.send_origin = None
        self.send_last_grip_tick = -20
        self.cantilever_angles = None
        self.cantilever_pose = None
        self.cantilever_fit_ms = None
        self._bore_distal = None
        self.bore_continuation_lower_m = None
        self._bore_last_feed = None
        self._bore_feed_windows = 0
        self._bore_retreat_windows = 0
        self._bore_retracted_tip = None
        self.bore_continuation_exposure_m = None
        self.guide_evidence = RoutingGuideEvidence()
        self._distal_samples = deque(maxlen=16)
        self._distal_uncertainty_m = None
        self.effective_overhang_m = None
        self.bore_calibrated_exposure_m = None
        self.bore_calibrated_tip_m = None
        self.fgn_prior_accepted = None
        self.fgn_prior_innovation_mm = None

    @property
    def bore_continuation_active(self):
        return self.bore_continuation_exposure_m is not None

    @staticmethod
    def _observed_distal_span(wire, pad, *, exit_axis=None, complete_arc=False):
        """Recover an endpoint association only with an optically supported distal arc."""
        tip = _belief_tip_measurement(wire)
        if tip is None or wire.tip_source == 'predicted':
            return None
        direction = tip-pad
        chord = np.linalg.norm(direction)
        advance = direction[1] if exit_axis is None else float(direction@exit_axis)
        if not (.030 if complete_arc else .052) <= chord <= .30 or advance <= .020:
            return None
        axis = direction/chord
        for fragment in _belief_fragments(wire):
            relative = fragment-pad
            station = relative@axis
            distance = np.linalg.norm(relative-station[:, None]*axis, axis=-1)
            eligible = (station >= (.005 if complete_arc else .012)) & (
                station <= chord+.020) & (distance <= .025)
            curve = fragment[eligible]
            if len(curve) < 4:
                continue
            curve = curve[np.argsort(station[eligible])]
            if (np.linalg.norm(curve[-1]-tip) > (.010 if complete_arc else .025)
                    or np.linalg.norm(curve[0]-pad) > (.022 if complete_arc else .045)):
                continue
            steps = np.linalg.norm(np.diff(np.vstack((pad,curve,tip)), axis=0), axis=-1)
            length = float(steps.sum())
            if (steps.max() <= (.025 if complete_arc else .050)
                    and (.030 if complete_arc else .060) <= length <= min(.32,1.30*chord)):
                return length
        return None

    def _hanging_distal_arc(self, wire, anchor, prior, index, forward=None):
        # The free side is registered before the right hand opens. Keep that
        # orientation when the camera sees both hanging strands.
        direction = prior[min(index+4,self.nodes-1)]-prior[index] if forward is None else forward
        direction = np.asarray(direction,dtype=float)
        norm = np.linalg.norm(direction)
        if norm < .015:
            return None
        direction = direction/norm
        registered_forward = direction.copy()
        reach = self.initializer.material_s[index:]-self.initializer.material_s[index]
        tip = _belief_tip_measurement(wire) if wire.tip_source != 'predicted' else None
        for endpoint in (tip,prior[-1]):
            if endpoint is None:
                continue
            chord = endpoint-anchor
            chord_norm = np.linalg.norm(chord)
            if (.12 <= chord_norm <= reach[-1]+.14 and chord[2] <= -.065
                    and direction[:2]@chord[:2] >= .035):
                direction = chord/chord_norm
                break
        fragments = []
        for fragment in _belief_fragments(wire):
            if len(fragment) < 3 or np.max((fragment-anchor)@registered_forward) < -.012:
                continue
            if (fragment[-1]-fragment[0])@direction < 0.:
                fragment = fragment[::-1]
            distance = (fragment-anchor)@direction
            start = int(np.argmin(np.linalg.norm(fragment-anchor,axis=1)))
            if (distance[0] < -.020 and start < len(fragment)-2
                    and np.linalg.norm(fragment[start]-anchor) <= .060):
                fragment, distance = fragment[start:], distance[start:]
            if distance[-1] <= .022 or distance[0] < -.028 or np.any(
                    np.linalg.norm(np.diff(fragment,axis=0),axis=1) > .060):
                continue
            fragments.append(fragment)

        points = [anchor]
        bridges = []
        tip_observed = False
        for fragment in sorted(fragments,key=lambda f:float((f[0]-anchor)@direction)):
            gap = np.linalg.norm(fragment[0]-points[-1])
            limit = .105 if len(points)==1 else .145
            if gap > limit or (fragment[0]-points[-1])@direction < -.025:
                continue
            if len(points)>1 and gap > .045 and (fragment[-1]-points[-1])@direction <= .018:
                continue
            if tip is not None and (tip-anchor)@direction > .06:
                tip_gaps = np.linalg.norm(fragment-tip,axis=1)
                near = int(tip_gaps.argmin())
                if near >= min(2,len(fragment)-1) and tip_gaps[near] <= .020:
                    fragment = fragment[:near+1].copy()
                    fragment[-1] = tip
                    tip_observed = True
            bridges.append(gap)
            points.extend(fragment)
            if tip_observed:
                break
        curve = np.asarray(points)
        if len(curve) < 6:
            return None
        edges = np.linalg.norm(np.diff(curve,axis=0),axis=1)
        arc = np.r_[0., np.cumsum(edges)]
        if abs(arc[-1]-reach[-1]) > (.145 if tip_observed else .070):
            return None
        if sum(bridges) > .42*arc[-1]:
            return None
        keep = np.r_[True, edges > 1.e-6]
        arc, curve = arc[keep], curve[keep]
        if tip_observed:
            # Keep the last material stations at their measured distances to
            # the tip. Reconcile length mismatch on the supported inner span.
            inner = arc[-1] - .125
            arc += ((reach[-1]-arc[-1])*np.minimum(arc/inner,1.) if inner > .15
                    else arc*(reach[-1]/arc[-1]-1.))
        fitted = np.column_stack([np.interp(reach,arc,column) for column in curve.T])
        if not tip_observed and reach[-1] > arc[-1]:
            start = max(0,int(np.searchsorted(arc,arc[-1]-.035))-1)
            tangent = curve[-1]-curve[start]
            tangent /= max(np.linalg.norm(tangent),1.e-9)
            fitted += np.maximum(0.,reach-arc[-1])[:,None]*tangent
        nearest = np.min(np.linalg.norm(fitted[:,None]-curve[None,1:],axis=-1),axis=1)
        visible = (nearest <= .016) & (reach <= arc[-1]+1.e-9)
        return fitted, visible, tip_observed

    def _align_working_span(self, wire, previous, grasps):
        """Lay out material stations backwards from the tip and the FK pads."""
        left, right = (np.asarray(grasps[name], dtype=float) for name in ('left', 'right'))
        chord = right-left
        length = np.linalg.norm(chord)
        if not .14 <= length <= .70:
            return None
        step = self.initializer.step_m
        tip = _belief_tip_measurement(wire) if wire is not None and wire.tip_source != 'predicted' else None
        span = self._observed_distal_span(wire, right) if wire is not None and wire.valid else None
        if span is None and tip is not None:
            distal = tip-right
            separation = np.linalg.norm(distal)
            if .045 <= separation <= .20 and distal@chord > 0.:
                span = float(separation)
            else:
                tip = None
        if span is None:
            # No measurable tip yet. Keep the intended short distal span
            # provisional until the distal optical arc becomes observable.
            span = self.gripped_overhang_m or .075
        right_index = self.nodes-1-int(np.rint(span/step))

        bridge = np.stack((left, right))
        if wire is not None and wire.valid:
            points = np.concatenate((bridge, wire.points_m))
            direction = chord/length
            t = (points-left)@direction
            off_axis = np.linalg.norm(points-left-t[:, None]*direction, axis=1)
            valid = (t > .017) & (t < length-.017) & (off_axis < .045)
            # Use one centroid per station bin so pixel samples cannot inflate
            # arc length through lateral stereo jitter.
            bins = np.rint(t[valid]/.018).astype(int)
            observed = points[valid]
            bridge = np.vstack((left, [np.median(observed[bins == b], axis=0) for b in np.unique(bins)], right)) if len(observed) else bridge
        arc = np.r_[0., np.linalg.norm(np.diff(bridge, axis=0), axis=1).cumsum()]
        separation = int(np.rint(arc[-1]/step))
        left_index = right_index-separation
        if not 1 <= left_index < right_index < self.nodes-1:
            return None
        nodes = previous.copy()
        stations = np.linspace(0.,arc[-1],separation+1)
        nodes[left_index:right_index+1] = np.column_stack([np.interp(stations,arc,c) for c in bridge.T])
        # Carry the free tail relative to the left anchor. Its shape is still
        # unobserved and never defines the material index of either hand.
        direction = bridge[1]-left
        direction /= max(np.linalg.norm(direction),1.e-8)
        nodes[:left_index] = left + np.arange(-left_index,0)[:,None]*step*direction
        tip_direction = tip-right if tip is not None else chord
        tip_direction /= max(np.linalg.norm(tip_direction),1.e-8)
        nodes[right_index+1:] = right + np.arange(1,self.nodes-right_index)[:,None]*step*tip_direction
        if tip is not None:
            nodes[right_index:] = np.linspace(right,tip,self.nodes-right_index)
        return nodes, {'left':left_index,'right':right_index}, tip is None

    def _send_constraint(self, frame, grasps, tick):
        """Keep the stationary material associations across brief load dropouts."""
        spacing = self.initializer.step_m
        epoch = frame.get('anchor_epoch')
        if self.send_indices is None or epoch != self.send_anchor_epoch:
            if self.send_indices is not None:
                self._reset_bore_continuation()
                self.send_origin = None
                self.send_last_grip_tick = -20
            self.cantilever_pose = self.cantilever_angles = None
            self.send_anchor_epoch = epoch
            left = int(np.clip(np.rint(frame['left_station_m']/spacing),1,self.nodes-4))
            right = int(np.clip(np.rint(frame['right_station_m']/spacing),left+2,self.nodes-2))
            self.send_indices = {'left':left,'right':right}
            # Register the outgoing direction once in the wrist frame. The
            # selected bore defines the approach direction at stage entry.
            self.send_exit_local = frame['right_rotation'].T@frame['exit_axis']
        self.grasps = self.send_indices.copy()
        if frame.get('retain_bore'):
            return None
        if 'right' in grasps:
            self.send_last_grip_tick = tick
        if 'right' not in grasps:
            return None
        if frame.get('physics_cantilever'):
            from dh116.physics.routing_cantilever import cantilever_send_tangent

            grip = frame['right_fk']
            wrist = frame['right_rotation']@self.send_exit_local
            idx = self.send_indices['right']
            left = max(self.send_indices['left'],idx-6)
            upstream = self.state.nodes_m[left:idx] if self.state is not None else []
            wire = self.visual_observation
            if wire is not None:
                # Use the local connected incoming ribbon rather than a
                # disparity estimate for the distant, partly hidden tip.
                points = np.asarray(wire.points_m)
                s = (grip-points)@wrist
                n = np.linalg.norm(grip-points-s[:,None]*wrist,axis=-1)
                incoming = points[(.020 < s) & (s < .078) & (n < .032)]
                if len(incoming) >= 3:
                    upstream = incoming
            return grip,cantilever_send_tangent(upstream,grip,wrist,frame['exit_axis'])
        direction = .65*frame['exit_axis'] + .35*(frame['right_rotation']@self.send_exit_local)
        direction /= max(1.e-9,np.linalg.norm(direction))
        return frame['right_fk'], direction

    def _send_distal_geometry(self, grip, direction, idx, tip, *, ei_nm2=None, weight_per_m=None):
        """Recover a clamped free stub, with a bounded fresh stereo endpoint update."""
        step = self.initializer.step_m
        count = self.nodes-1-idx
        span = count*step
        s = np.arange(count+1)/count
        distal = grip + (span*s)[:, None]*direction
        if ei_nm2 is not None and weight_per_m is not None and ei_nm2 > 0.:
            # Euler-Bernoulli cantilever under uniform self-weight, projected perpendicular to its axis.
            gravity = -np.array([0.,0.,1.])+direction[2]*direction
            droop = min(.018, weight_per_m*span**4/(8.*ei_nm2))
            distal += (droop*s*s*(6.-4.*s+s*s)/3.)[:, None]*gravity
        if tip is None:
            return distal, False
        rel = tip-grip
        chord = float(np.linalg.norm(rel))
        axial = float(rel@direction)
        if not (.50*span <= chord <= span+.015 and axial >= .88*chord):
            return distal, False
        residual = tip-distal[-1]
        lateral = residual-float(residual@direction)*direction
        cap = .014 if weight_per_m is not None else .009
        lateral *= min(1.,cap/max(np.linalg.norm(lateral),1.e-9))
        if weight_per_m is not None:
            # The admitted binocular endpoint's height does not have to
            # share the horizontal innovation budget with ray-depth error.
            lateral[2] = np.clip(residual[2],-.014,.014)
        distal += (s*s*(3.-2.*s))[:, None]*lateral
        return distal, True

    def _observe_effective_overhang(self, frame, grasps, tick, wire):
        self.bore_calibrated_tip_m = self.bore_calibrated_exposure_m = None
        if frame is None or ('right' not in grasps and not frame.get('retain_bore')
                             and tick-self.send_last_grip_tick > 5):
            self._distal_samples.clear()
            self._distal_uncertainty_m = self.effective_overhang_m = None
            return
        if (frame.get('bore_center') is None or frame.get('retain_bore')
                or 'right' not in grasps or wire is None or not wire.valid):
            return
        grip = np.asarray(grasps['right'], dtype=float)
        axis = np.asarray(frame['exit_axis'], dtype=float)
        tip = _belief_tip_measurement(wire)
        if tip is None or wire.tip_source not in (_MARKERLESS_V6_TIP, 'measured'):
            return
        nominal = (self.nodes-1-self.send_indices['right'])*self.initializer.step_m
        length = float(np.linalg.norm(tip-grip))
        forward = float((tip-grip)@axis)
        if not .45*nominal <= length <= 1.1*nominal or forward < .85*length:
            return
        arc = self._observed_distal_span(wire, grip, exit_axis=axis, complete_arc=True)
        have_arc = arc is not None and length <= arc <= 1.12*nominal
        if not have_arc and not (
                wire.tip_source == _MARKERLESS_V6_TIP and wire.tip_confidence is not None
                and wire.tip_confidence >= .90):
            return
        self._distal_samples.append((tick, length, grip.copy(), tip.copy(), have_arc))
        recent = [sample for sample in self._distal_samples if tick-sample[0] <= 20]
        lengths = np.array([sample[1] for sample in recent])
        median = float(np.median(lengths))
        inliers = [sample for sample in recent if abs(sample[1]-median) <= .007]
        if sum(sample[4] for sample in inliers) >= 3:
            inliers = [sample for sample in inliers if sample[4]]
        else:
            if len(inliers) < 4:
                return
            # A static rim or a cropped ridge can produce a repeatable endpoint.
            # Without an observed arc, identify the tip by its motion with the grip.
            first, last = inliers[0], inliers[-1]
            wrist_motion = float((last[2]-first[2])@axis)
            tip_motion = float((last[3]-first[3])@axis)
            if abs(wrist_motion) < .003 or not .55 <= tip_motion/wrist_motion <= 1.45:
                return
        values = np.array([sample[1] for sample in inliers])
        estimate = min(nominal, float(np.median(values)))
        if self.effective_overhang_m is not None:
            estimate = min(estimate, self.effective_overhang_m+.001)
        self.effective_overhang_m = estimate
        spread = 1.4826*float(np.median(abs(values-np.median(values))))
        self._distal_uncertainty_m = max(.0015, 1.5*spread)

    def _calibrated_bore_tip(self, continuation, constraint, frame):
        if self._bore_retracted_tip is not None:
            self.bore_calibrated_tip_m = self._bore_retracted_tip.copy()
            return
        if self.effective_overhang_m is None:
            return
        if continuation is None:
            if constraint is not None:
                grip, direction = constraint
                self.bore_calibrated_tip_m = grip + self.effective_overhang_m*direction
            return
        grip = continuation[0]
        direction = continuation[-1]-grip
        direction = direction/np.linalg.norm(direction)
        tip = grip + self.effective_overhang_m*direction
        self.bore_calibrated_tip_m = tip
        depth = float((tip-np.asarray(frame['bore_center']))@frame['exit_axis'])
        self.bore_calibrated_exposure_m = max(
            0., depth-frame['bore_half_thickness_m']-self._distal_uncertainty_m)

    def _reset_bore_continuation(self):
        self._bore_distal = self._bore_last_feed = self.bore_continuation_exposure_m = None
        self.bore_continuation_lower_m = None
        self._bore_retracted_tip = None
        self._bore_feed_windows = self._bore_retreat_windows = 0

    def _accept_bore_distal(self, distal, center, axis, thickness, wire, *, verified_overhang_m=None):
        self.bore_continuation_lower_m = None
        if verified_overhang_m is not None:
            grip = distal[0]
            axial = float((grip-center)@axis)
            span = min(verified_overhang_m, (len(distal)-1)*self.initializer.step_m+.5*self.initializer.step_m)
            # Use the sleeve axis for axial extent, not the unverified node count.
            # Bring the start's radial offset gradually towards the aperture.
            t = np.linspace(0.,1.,len(distal))
            radial = grip-center-axial*axis
            distal = grip + (span*t)[:,None]*axis - np.minimum(
                span*t/max(-axial,.010),1.)[:,None]*radial
        far = distal[-1]-center
        forward = float(far@axis)
        if np.linalg.norm(far-forward*axis) > .012 or forward <= thickness:
            self._bore_distal = self.bore_continuation_exposure_m = None
            self._bore_retreat_windows = 0
            return None
        tip = _belief_tip_measurement(wire) if wire is not None else None
        observed_length = self.effective_overhang_m
        if observed_length is not None:
            direction = distal[-1]-distal[0]
            tip_reference = distal[0] + direction*(observed_length/np.linalg.norm(direction))
            observed_forward = float((tip_reference-center)@axis)
        else:
            observed_forward = forward
        stroke = (tip-center)@axis if tip is not None else observed_forward
        retreat = tip is not None and stroke < observed_forward-.008
        if retreat:
            span = (len(distal)-1)*self.initializer.step_m
            measured = self._observed_distal_span(wire, distal[0], exit_axis=axis,
                                                  complete_arc=observed_length is not None)
            retreat = measured is not None and .87*(observed_length or span) <= measured <= span+.015
        self._bore_retreat_windows = self._bore_retreat_windows+1 if retreat else 0
        if self._bore_retreat_windows >= 3:
            self._reset_bore_continuation()
            self._bore_retracted_tip = tip
            return None
        self._bore_distal = distal
        self._bore_retracted_tip = None
        self.bore_continuation_exposure_m = forward-thickness
        if verified_overhang_m is not None and self._bore_retreat_windows == 0:
            # A material-cell reserve covers registration and unobserved free-end bend.
            self.bore_continuation_lower_m = max(
                0., self.bore_continuation_exposure_m-self.initializer.step_m)
        return distal

    def _continue_bore(self, frame, grasps, tick, wire):
        """Resolve a hidden bore segment from qualified FK motion and sleeve geometry."""
        center = frame.get('bore_center')
        thickness = frame.get('bore_half_thickness_m')
        load = frame.get('bore_load_n')
        # Light rim support can retain an independently registered continuation.
        # It cannot establish hidden threading from a new, loaded contact.
        load_limit = .45 if (self.bore_continuation_active
                             and frame.get('verified_overhang_m') is not None) else .30
        if (center is None or thickness is None or load is None
                or not 0. < thickness <= .012 or not 0. <= load < load_limit or 'left' not in grasps):
            self._reset_bore_continuation()
            return None
        center = np.asarray(center, dtype=float)
        axis = np.asarray(frame['exit_axis'], dtype=float)
        if (center.shape != (3,) or axis.shape != (3,) or not np.isfinite(center).all()
                or not np.isclose(np.linalg.norm(axis), 1.)):
            self._reset_bore_continuation()
            return None

        retaining = frame.get('retain_bore', False)
        if retaining or 'right' not in grasps:
            self._bore_last_feed = None
            self._bore_feed_windows = 0
            if not self.bore_continuation_active:
                return None
            if not retaining and tick-self.send_last_grip_tick > 5:
                self._reset_bore_continuation()
                return None
            return self._accept_bore_distal(self._bore_distal, center, axis, thickness, wire,
                                          verified_overhang_m=frame.get('verified_overhang_m'))

        grip = np.asarray(frame['right_fk'], dtype=float)
        offset = grip-center
        axial = float(offset@axis)
        radial = np.linalg.norm(offset-axial*axis)
        if not (axial < -thickness and radial <= .012
                and np.linalg.norm(grip-grasps['right']) <= .003):
            self._reset_bore_continuation()
            return None
        last = self._bore_last_feed
        self._bore_last_feed = tick, grip.copy()
        feed_m = 0. if last is None else float((grip-last[1])@axis)
        self._bore_feed_windows = (
            self._bore_feed_windows + 1 if last is not None and tick == last[0]+1
            and .00012 <= feed_m <= .012 else 0
        )
        if not self.bore_continuation_active and self._bore_feed_windows < 3:
            return None

        idx = self.send_indices['right']
        station = self.initializer.step_m*np.arange(self.nodes-idx)
        distal = grip-station[:, None]*offset/np.linalg.norm(offset)
        return self._accept_bore_distal(distal, center, axis, thickness, wire,
                                      verified_overhang_m=frame.get('verified_overhang_m'))

    def _ribbon_tip(self, tip, reference, grip, span, *, tick):
        ray = tip - self.camera_origin
        ray /= max(np.linalg.norm(ray), 1.e-9)
        residual = tip - reference
        depth = float(residual @ ray)
        transverse = residual - depth * ray
        if np.linalg.norm(transverse) > .015:
            self.ribbon_depth_innovations.clear()
            return tip, 'transverse_unverified'
        if abs(depth) <= .018:
            self.ribbon_depth_innovations.clear()
            return tip, 'stereo_depth_agreement'
        if self.ribbon_depth_innovations and tick - self.ribbon_depth_innovations[-1][0] > 6:
            self.ribbon_depth_innovations.clear()
        self.ribbon_depth_innovations.append((tick, depth))
        coherent = (len(self.ribbon_depth_innovations) == 3
                    and np.ptp([value for _, value in self.ribbon_depth_innovations]) <= .010
                    and .55 * span <= np.linalg.norm(tip - grip) <= span + .009)
        if coherent:
            return tip, 'coherent_depth_reacquired'
        # Shift only along the measured ray. The remaining lateral information
        # is still admissible to the bounded distal angular update.
        return tip - .90 * depth * ray, 'axial_outlier_downweighted'

    def update(self, wire, *, tick, grasps, forecast=None, ei_nm2=None, send_frame=None,
               anchor_stable=True, hanging_station_m=None, hanging_forward=None):
        from time import perf_counter

        elapsed = tick-self.tick
        if elapsed <= 0:
            raise ValueError('banded routing requires increasing sensor ticks')
        self.tick = tick
        fresh = wire is not None and wire.valid and len(wire.points_m) >= 5
        self.visual_observation = wire if fresh else None
        self.fgn_prior_accepted = None
        self.fgn_prior_innovation_mm = None
        entering_send = send_frame is not None and (
            self.send_indices is None or send_frame.get('anchor_epoch') != self.send_anchor_epoch)
        self.cantilever_fit_ms = None
        if send_frame is None:
            self.cantilever_pose = self.cantilever_angles = None
            self.send_indices = self.send_exit_local = self.send_origin = None
            self.send_anchor_epoch = None
            self.send_last_grip_tick = -20
            self._reset_bore_continuation()
        send_constraint = self._send_constraint(send_frame,grasps,tick) if send_frame is not None else None
        guiding = send_frame is not None and send_frame.get('sliding_guide', False)
        ribbon_supported = anchor_stable and not guiding and {'left', 'right'} <= grasps.keys()
        if not ribbon_supported or entering_send:
            self.ribbon_depth_innovations.clear()
        self.ribbon_depth_authority = None
        if not anchor_stable and send_frame is not None and not guiding:
            send_constraint = None
        if send_frame is not None and send_frame.get('bore_center') is not None and not send_frame.get('retain_bore'):
            optical_stub = (None if send_constraint is None or self.effective_overhang_m is None
                            or self._distal_uncertainty_m is None else
                            (*send_constraint,self.effective_overhang_m,self._distal_uncertainty_m))
            self.guide_evidence.update(
                wire if fresh else None, tick=tick, center=np.asarray(send_frame['bore_center']),
                axis=np.asarray(send_frame['exit_axis']), half_thickness=send_frame['bore_half_thickness_m'],
                radial_clearance=send_frame.get('bore_radial_clearance_m', .003),
                bore_load=send_frame['bore_load_n'], left=grasps.get('left'), right=grasps.get('right'),
                guiding=guiding, calibrated_stub=optical_stub,
            )
        if guiding and send_constraint is not None and self.guide_evidence.crossing_ready:
            grip, direction = send_constraint
            axis = np.asarray(send_frame['exit_axis'])
            physical_tip = np.asarray(send_frame['bore_center']) + (
                send_frame['bore_half_thickness_m'] + self.guide_evidence.exposure_m) * axis
            free_length = float((physical_tip-grip)@direction)
            if free_length > self.initializer.step_m:
                self.effective_overhang_m = free_length
                self.send_indices['right'] = int(np.clip(
                    self.nodes-1-np.ceil(free_length/self.initializer.step_m),
                    self.send_indices['left']+2, self.nodes-2))
                self._distal_uncertainty_m = .0025
        if not guiding:
            self._observe_effective_overhang(send_frame, grasps, tick, wire)
        continuation = self._continue_bore(send_frame, grasps, tick, wire) if send_frame is not None and not guiding else None
        if guiding:
            # A held physical guide is not a held material station. Publish the
            # conservative observed tip and transfer its geometry to bypass.
            self.bore_calibrated_tip_m = self.bore_calibrated_exposure_m = None
            if send_constraint is not None and self.guide_evidence.crossing_ready:
                self.bore_calibrated_tip_m = physical_tip
                self.bore_calibrated_exposure_m = self.guide_evidence.exposure_m
                continuation = np.linspace(grip, physical_tip, self.nodes-self.send_indices['right'])
                self._bore_distal = continuation
                self.bore_continuation_exposure_m = self.bore_calibrated_exposure_m
        else:
            self._calibrated_bore_tip(continuation, send_constraint, send_frame)
        if send_frame is None and not grasps and fresh:
            # Range bias and material motion are not observable without a
            # tactile anchor. Keep the native measurement as the public
            # observation and bootstrap only the internal material grid.
            self.grasps.clear()
            self.bias = 0.
            self.last_visual_tick = tick
            self.last_solver_ms = None
            self.state = self.initializer._visual_anchor_fit(wire, tick)
            return self.state
        if self.state is None:
            if not fresh:
                return None
            self.state = self.initializer._visual_anchor_fit(wire, tick)
            if self.state is None:
                return None
            self.last_visual_tick = tick
        previous = self.state.nodes_m
        prior = previous + self.state.velocities_m_s*min(elapsed/60., .05)
        dual = {'left', 'right'} <= grasps.keys()
        prior_alignment = None
        if send_frame is None and dual and (not {'left', 'right'} <= self.grasps.keys() or
                     (self.provisional_alignment and fresh and wire.tip_valid)):
            prior_alignment = self._align_working_span(wire, prior, grasps)
            if prior_alignment is not None:
                prior, self.grasps, self.provisional_alignment = prior_alignment
                previous = prior
        if forecast is not None:
            work = self.grasps.get('left', 0)
            self.fgn_prior_accepted = False
            if forecast.shape == prior.shape and np.isfinite(forecast).all():
                error = np.linalg.norm(forecast[work:]-prior[work:],axis=-1)
                self.fgn_prior_innovation_mm = 1000.*float(np.median(error))
                if (not entering_send and prior_alignment is None and self.fgn_prior_innovation_mm <= 18.
                        and (send_frame is None or error[-1] <= .025)):
                    prior = forecast
                    self.fgn_prior_accepted = True
        next_grasps = {}
        support = {}
        for name, point in grasps.items():
            p = np.asarray(point, dtype=float)
            idx = self.grasps.get(name)
            if idx is None:
                idx = int(np.linalg.norm(previous-p, axis=-1).argmin())
            if name == 'right' and not dual and fresh and self.nodes-1-idx < 5:
                span = self._observed_distal_span(wire, p)
                if span is not None:
                    idx = self.nodes-1-int(np.rint(span/self.initializer.step_m))
                    idx = int(np.clip(idx, 1, self.nodes-2))
            next_grasps[name] = idx
            if idx in support:
                support[idx] = .5*(support[idx]+p)
            else:
                support[idx] = p
        hanging = None
        if (send_frame is None and fresh and next_grasps.keys() == {'left'}
                and hanging_station_m is not None and hanging_forward is not None):
            left = next_grasps['left']
            register = int(np.rint(hanging_station_m/self.initializer.step_m))
            if 0 <= register < self.nodes-4 and register != left:
                support[register] = support.pop(left)
                left = next_grasps['left'] = register
            if left < self.nodes-4:
                hanging = self._hanging_distal_arc(wire,support[left],prior,left,hanging_forward)
                if hanging is not None:
                    prior[left:] = hanging[0]
                    self.bias = 0.
        if send_frame is not None:
            next_grasps = self.send_indices.copy()
            support = {idx: np.asarray(grasps[name],dtype=float)
                       for name, idx in next_grasps.items() if name in grasps}
            if send_constraint is not None:
                support[next_grasps['right']] = send_constraint[0]
            if support:
                stations = np.array(sorted(support),dtype=int)
                delta = np.stack([support[idx]-prior[idx] for idx in stations])
                correction = np.column_stack([
                    np.interp(np.arange(self.nodes),stations,c) for c in delta.T
                ])
                prior = prior + correction
            if self.send_origin is None:
                self.send_origin = prior.copy()
            left_idx = next_grasps['left']
            hold = support.get(left_idx,previous[left_idx])
            # The upstream tail has no right-hand inertial drive in this
            # phase. Translate it with the upstream grasp without integrating
            # a free model bias into its unobserved material coordinates.
            prior[:left_idx] = self.send_origin[:left_idx]+hold-self.send_origin[left_idx]
            right_idx = next_grasps['right']
            indices = np.arange(left_idx,right_idx+1)
            bounds = np.array([left_idx,right_idx],dtype=int)
            end_shift = np.stack((prior[left_idx]-self.send_origin[left_idx],
                                  prior[right_idx]-self.send_origin[right_idx]))
            baseline = self.send_origin[indices]+np.column_stack([
                np.interp(indices,bounds,component) for component in end_shift.T
            ])
            prior[indices] = baseline + np.clip(prior[indices]-baseline,-.032,.032)
            if send_constraint is None and continuation is None:
                prior[right_idx+1:] = previous[right_idx+1:]
        self.grasps = next_grasps
        self.gripped_overhang_m = ((self.nodes-1-next_grasps['right'])*self.initializer.step_m
                                  if 'right' in next_grasps else None)
        measured = np.zeros_like(prior)
        votes = np.zeros(self.nodes)
        if fresh:
            for fragment in _belief_fragments(wire):
                station, residual, distances = RoutingWireBeliefFilter._correspondences(prior, fragment)
                idx = np.rint(station).astype(int).clip(0, self.nodes-1)
                # Weak evidence still has a nonzero gradient when it disagrees with
                # the prediction. The robust factor controls innovation, not a gate.
                influence = wire.confidence/(1.+(distances/.035)**2)
                if send_frame is not None:
                    influence = np.where(distances <= .040,influence,0.)
                np.add.at(measured, idx, influence[:, None]*fragment)
                np.add.at(votes, idx, influence)
        tip = _belief_tip_measurement(wire) if wire is not None and wire.tip_source != 'predicted' else None
        distal = None
        if (send_constraint is not None and send_frame.get('wire_weight_per_m') is not None
                and tip is not None and not guiding and not send_frame.get('physics_cantilever')):
            # An admitted binocular endpoint observes the exposed stub independently of FK.
            # Keep the continuation only as a fallback for occlusion.
            _, visible_tip = self._send_distal_geometry(
                *send_constraint, next_grasps['right'], tip, ei_nm2=ei_nm2,
                weight_per_m=send_frame['wire_weight_per_m'])
            if visible_tip:
                continuation = None
        if continuation is not None:
            idx = next_grasps['right']
            distal = continuation
            accepted = tip is not None and np.linalg.norm(tip-distal[-1]) <= .008
            self.tip_gate = 'fk_bore_retained' if send_frame.get('retain_bore') else 'fk_bore_continuation'
            tip = None
            prior[idx:] = distal
            measured[idx:] = 0.
            votes[idx:] = 0.
        elif send_frame is not None and self._bore_retracted_tip is not None:
            accepted = tip is not None and np.linalg.norm(tip-self._bore_retracted_tip) <= .020
            self.tip_gate = 'stereo_bore_rollback' if accepted else 'distal_contact_unverified'
            if accepted:
                self._bore_retracted_tip = tip
                support[self.nodes-1] = tip
            else:
                tip = None
        elif send_constraint is not None and send_frame.get('physics_cantilever') and not guiding:
            from dh116.physics.routing_cantilever import cantilever_pixel_evidence, fit_live_cantilever

            idx = next_grasps['right']
            count = self.nodes-1-idx
            nominal = count*self.initializer.step_m
            verified = send_frame.get('verified_overhang_m')
            span = self.effective_overhang_m
            if verified is not None and (span is None or abs(span-verified) > .012):
                span = verified
            span = nominal if span is None else span
            probabilities = send_frame.get('probability_maps')
            evidence = (None if probabilities is None else cantilever_pixel_evidence(
                probabilities,send_frame.get('image'),send_frame.get('background'),
                projection=send_frame['projection'],segments=send_frame.get('static_segments',()),
                hand_bounds=send_frame.get('hand_bounds')))
            started = perf_counter()
            distal,angles,accepted = fit_live_cantilever(
                *send_constraint,span,ei_nm2,send_frame.get('wire_weight_per_m'),
                send_frame['projection'],evidence,count=count,previous=self.cantilever_angles,
                tip_maps=send_frame.get('tip_maps'),dark=send_frame.get('dark_wire',False))
            self.cantilever_fit_ms = (perf_counter()-started)*1e3
            self.cantilever_angles = angles if accepted or self.cantilever_angles is not None else None
            self.cantilever_pose = (send_constraint[0].copy(),send_frame['right_rotation'].copy())
            self.tip_gate = 'bilateral_cantilever' if accepted else 'c1_cantilever_prior'
            self.bore_calibrated_tip_m = distal[-1].copy()
            tip = None
            prior[idx:] = distal
            measured[idx:] = 0.
            votes[idx:] = 0.
        elif send_constraint is not None:
            idx = next_grasps['right']
            if ribbon_supported and tip is not None and self.effective_overhang_m is not None:
                grip, outgoing = send_constraint
                tip, self.ribbon_depth_authority = self._ribbon_tip(
                    tip, grip + self.effective_overhang_m * outgoing, grip, self.effective_overhang_m, tick=tick,
                )
            weight_per_m = send_frame.get('wire_weight_per_m')
            if weight_per_m is not None and fresh:
                optical_tip = _belief_tip_measurement(wire)
                if optical_tip is not None and tip is not None and abs(optical_tip[2]-tip[2]) <= .014:
                    tip = tip.copy()
                    tip[2] = optical_tip[2]
            distal, accepted = self._send_distal_geometry(
                *send_constraint,idx,tip,ei_nm2=ei_nm2,weight_per_m=weight_per_m)
            self.tip_gate = 'stereo_stub_agreement' if accepted else 'fk_stub_prediction'
            tip = None
            prior[idx:] = distal
            measured[idx:] = 0.
            votes[idx:] = 0.
        elif send_frame is not None:
            accepted = False
            self.tip_gate = 'distal_contact_unverified'
            tip = None
        else:
            accepted = False
            self.tip_gate = None
        if tip is not None and 'right' in grasps and 'right' in next_grasps:
            overhang = self.gripped_overhang_m
            distance = np.linalg.norm(tip-np.asarray(grasps['right']))
            if not .30*overhang <= distance <= overhang+.023:
                tip = None
        if tip is not None:
            # The endpoint is a unique material observation. Do not average
            # it with fragment correspondences that project onto the last node.
            votes[-1] = 2.
            measured[-1] = 2.*tip
        observed = votes > 0.
        if observed.any():
            self.last_visual_tick = tick
        if tick-self.last_visual_tick > 18 and not support:
            self.state = None
            return None
        measured[observed] /= votes[observed, None]
        rays = measured-self.camera_origin
        rays /= np.maximum(np.linalg.norm(rays, axis=-1), 1.e-8)[:, None]
        axial_precision = None
        certified_span = (self._distal_uncertainty_m is not None if send_frame is not None else
                          self.gripped_overhang_m is not None and self.gripped_overhang_m >= .035)
        if ribbon_supported and fresh and not self.provisional_alignment and certified_span:
            axial_innovation = np.abs(np.sum((measured - prior) * rays, axis=1) - self.bias)
            axial_precision = np.where(axial_innovation > .018, .12, .65)
        tangent = np.gradient(prior, axis=0)
        if self.camera_axes is not None:
            optical = (measured-self.camera_origin) @ self.camera_axes
            derivative = tangent @ self.camera_axes
            projected = derivative[:, :2]*optical[:, 2:] - optical[:, :2]*derivative[:, 2:]
            information = routing_epipolar_information(projected)
            # An optical material endpoint is a localized feature, outside the
            # aperture limitation of a constant-color ridge.
            if tip is not None:
                information[-1] = 1.
            axial_precision = information if axial_precision is None else information*axial_precision
        clamped = {}
        if ei_nm2 is not None and anchor_stable and not self.provisional_alignment:
            for idx in next_grasps.values():
                length = np.linalg.norm(tangent[idx])
                if length > 1.e-5:
                    clamped[idx] = tangent[idx]/length
        start = perf_counter()
        positions, self.bias = solve_routing_wire_banded(
            prior, measured, votes.clip(0., 2.), rays, support, self.initializer.step_m,
            previous_bias=self.bias, ei_nm2=ei_nm2, max_bias_m=.026, axial_precision=axial_precision,
            clamped_tangents=clamped,
        )
        if hanging is not None:
            points, mask, accepted = hanging
            positions[left:] = points
            observed[left:] = mask
            self.tip_gate = 'left_anchored_stereo' if accepted else 'left_anchored_partial'
        if distal is not None:
            positions[idx:] = distal
            observed[-1] = accepted
            if send_frame is not None and send_frame.get('physics_cantilever') and not guiding:
                self.cantilever_pose = (np.asarray(send_frame['right_fk']).copy(),
                                        np.asarray(send_frame['right_rotation']).copy())
        if send_frame is not None:
            tail_end = next_grasps['left']
            # Only observed tail points may depart from the transported
            # shape. A fresh camera dropout cannot accumulate as motion.
            tail_delta = positions[:tail_end]-prior[:tail_end]
            scale = np.minimum(1., .018/np.maximum(np.linalg.norm(tail_delta,axis=1),1.e-9))
            positions[:tail_end] = prior[:tail_end] + (
                observed[:tail_end]*scale)[:,None]*tail_delta
            if distal is None and self.tip_gate != 'stereo_bore_rollback':
                start_free = next_grasps['right']+1
                if (send_frame.get('physics_cantilever') and self.cantilever_pose is not None
                        and tick-self.send_last_grip_tick <= 5 and anchor_stable
                        and not send_frame.get('retain_bore') and not guiding):
                    from dh116.physics.routing_cantilever import transport_cantilever

                    grip,rotation = send_frame['right_fk'],send_frame['right_rotation']
                    positions[start_free:] = transport_cantilever(
                        previous[start_free:],*self.cantilever_pose,grip,rotation)
                    self.cantilever_pose = (grip.copy(),rotation.copy())
                    self.bore_calibrated_tip_m = positions[-1].copy()
                    self.tip_gate = 'cantilever_fk_dropout'
                else:
                    positions[start_free:] = previous[start_free:]
        self.last_solver_ms = (perf_counter()-start)*1000.
        velocity = ((positions-previous)*(60./elapsed)).clip(-.5,.5)
        self.state = RoutingWireBelief(tick, positions, velocity, np.where(observed,.006,.028),
                                       observed, accepted or (hanging is None and tip is not None), 0)
        return self.state


def _routing_wrist_arch(t, length, slopes):
    left, right = slopes
    return length*(left*t*(1.-t)**2 - right*t**2*(1.-t))


def _routing_midspan_is_settled(heights, *, positive=False, minimum_samples=8):
    heights = np.asarray(heights, dtype=float)
    if len(heights) < minimum_samples:
        return False
    edge = min(3, len(heights)//2)
    early, late = np.median(heights[:edge]), np.median(heights[-edge:])
    return ((not positive or min(early, late) >= .0003)
            and abs(late-early) < .001
            and np.median(abs(heights-np.median(heights))) < .0007)



def _fit_routing_gravity_sag(t, deflection, length, slopes):
    """Fit one gravity amplitude after subtracting the measured boundary shape."""
    shape = 16.*(t*(1.-t))**2
    measured = deflection - _routing_wrist_arch(t, length, slopes)
    weight = np.ones_like(shape)
    for _ in range(3):
        sag = float((weight*shape) @ measured / ((weight*shape) @ shape))
        residual = measured - sag*shape
        weight = np.minimum(1., .003/abs(residual).clip(1.e-8))
    return sag, float(np.median(abs(residual)))


def _fit_routing_fk_suspension(t, deflection, length, fk_slopes, *, stabilise_noisy_bins=False):
    """Jointly fit gravity sag and small grip-angle corrections on the interior arc."""
    sag, _ = _fit_routing_gravity_sag(t, deflection, length, fk_slopes)
    shape = 16.*(t*(1.-t))**2
    basis = np.column_stack((shape, length*t*(1.-t)**2, -length*t*t*(1.-t)))
    observed = deflection - _routing_wrist_arch(t, length, fk_slopes)
    penalty = .0006
    if stabilise_noisy_bins:
        residual = abs(observed-shape*sag)
        penalty *= 1.+np.clip((np.quantile(residual,.85)-.0015)/.0025, 0., 1.)
    prior = np.array([[0., 1., 0.], [0., 0., 1.]]) * np.sqrt(penalty)
    params = np.array([sag, 0., 0.])
    for _ in range(4):
        residual = observed-basis @ params
        weight = np.sqrt(np.minimum(1., .0015/abs(residual).clip(1.e-8)))
        params = np.linalg.lstsq(np.vstack((weight[:, None]*basis, prior)),
                                 np.r_[weight*observed, 0., 0.], rcond=None)[0]
    residual = float(np.median(abs(basis @ params-observed)))
    return float(params[0]), residual, np.asarray(fk_slopes) + params[1:]


def _routing_peg_clear_ei_rays(points, camera, peg_segment):
    """Exclude sightlines through the observed peg neighbourhood."""
    start, end = np.asarray(peg_segment, dtype=float)
    camera = np.asarray(camera, dtype=float)
    rays = np.asarray(points, dtype=float) - camera
    direction = end-start
    delta = camera-start
    rr = np.square(rays).sum(axis=1)
    dd = float(direction@direction)
    if dd <= 1.e-10:
        return np.ones(len(rays), dtype=bool)
    rd = rays@direction
    rc = rays@delta
    dc = float(direction@delta)
    rr_safe = np.maximum(rr, 1.e-12)
    # An interior closest pair, plus the minima on the four boundaries.
    determinant = np.maximum(rr*dd-rd**2, 1.e-20)
    t = (rd*dc-dd*rc)/determinant
    u = (rr*dc-rd*rc)/determinant
    interior = (t>=0.) & (t<=1.) & (u>=0.) & (u<=1.)
    closest = np.where(interior, np.linalg.norm(delta+t[:,None]*rays-u[:,None]*direction,axis=1), np.inf)
    for u_edge in (0.,1.):
        t_edge = np.clip((u_edge*rd-rc)/rr_safe,0.,1.)
        closest = np.minimum(closest, np.linalg.norm(delta+t_edge[:,None]*rays-u_edge*direction,axis=1))
    for t_edge in (0.,1.):
        u_edge = np.clip((dc+t_edge*rd)/dd,0.,1.)
        closest = np.minimum(closest, np.linalg.norm(delta+t_edge*rays-u_edge[:,None]*direction,axis=1))
    return closest > .025


def _routing_ei_temporal_curve(frames):
    """Keep station bins backed by at least six separate optical frames."""
    if len(frames) < 6:
        return None
    samples = np.full((len(frames),41), np.nan)
    observed_stations = samples.copy()
    for i,(stations,values) in enumerate(frames):
        bins = np.clip(np.rint(stations/.025).astype(int),0,40)
        samples[i,bins] = values
        observed_stations[i,bins] = stations
    accepted = np.isfinite(samples).sum(axis=0) >= 6
    if accepted.sum() < 9:
        return None
    return np.nanmedian(observed_stations[:,accepted],axis=0), np.nanmedian(samples[:,accepted],axis=0)


def _suspension_vertical_load(measured, signed_support):
    measured = np.asarray(measured, dtype=float)
    if measured.shape != (2,) or not np.isfinite(measured).all():
        return None
    total = float(measured.sum())
    if total <= 0. or measured.min() < (-.35 * total if signed_support else .010):
        return None
    return total


class RoutingEIProbe:
    """Identify bending stiffness from causal optical and tactile suspension samples."""

    def __init__(self, table_z, spacing_m, *, wire_length_m=None, nominal_weight_n=None,
                 camera_origin=None, settle_windows=0, inline_temporal=False):
        self.inline_temporal = bool(inline_temporal)
        self.span_frames = []
        self.table_z = float(table_z)
        self.spacing = float(spacing_m)
        self.wire_length_m = wire_length_m
        self.samples = []
        self.sample_ticks = []
        self.locked = None
        self.lock_tick = None
        self.lock_ms = None
        self.initial = None
        self.mode = None
        self.reason = 'waiting_for_suspended_span'
        self.previous_anchors = None
        self.previous_midspan = None
        self.midspan_history = []
        self.settle_windows = int(settle_windows)
        self.last_measurement = None
        self.nominal_weight_n = nominal_weight_n
        self.camera_origin = None if camera_origin is None else np.asarray(camera_origin, dtype=float)

    def _bimanual_sample(self, wire, anchors, vertical_loads_n, tick, end_tangents=None, peg_segment=None,
                         signed_support=False):
        if anchors is None or vertical_loads_n is None or wire is None or not wire.valid:
            return None
        left, right = np.asarray(anchors, dtype=float)
        anchor_pair = np.stack((left,right))
        old = self.previous_anchors
        self.previous_anchors = (tick,anchor_pair)
        if old is not None:
            elapsed = (tick-old[0])/60.
            if elapsed <= 0. or np.max(np.linalg.norm(anchor_pair-old[1],axis=1)) > .008*elapsed:
                self.previous_midspan = None
                self.midspan_history.clear()
                self.span_frames.clear()
                self.reason = 'suspension_not_quasistatic'
                return None
        chord = right-left
        length = float(np.linalg.norm(chord))
        if not .180 <= length <= .550 or min(left[2], right[2]) < self.table_z+.015:
            self.reason = 'bimanual_span_length_or_clearance'
            return None
        if abs(chord[2]) > .45*length:
            self.reason = 'bimanual_span_tilt'
            return None
        points = np.asarray(wire.points_m,dtype=float)
        across = np.cross(chord,[0.,0.,1.])
        across /= np.linalg.norm(across)
        planar_rays = self.camera_origin is not None
        if planar_rays:
            if self.inline_temporal and peg_segment is not None:
                points = points[_routing_peg_clear_ei_rays(points,self.camera_origin,peg_segment)]
            # An unloaded inter-hand span under gravity lies in the vertical
            # plane of the two tactile anchors. Preserve the image bearings.
            rays = points-self.camera_origin
            denom = rays@across
            total_depth = np.linalg.norm(rays, axis=1)
            visible = (abs(denom) >= .25*total_depth) & (total_depth > .1)
            scale = np.divide((left-self.camera_origin)@across, denom,
                              out=np.zeros_like(denom), where=visible)
            visible &= (scale > 0.) & (abs(scale-1.)*total_depth <= .080)
            points = self.camera_origin + scale[visible, None]*rays[visible]
        delta = points-left
        u = (delta@chord)/length**2
        mid = (.15 <= u) & (u <= .85) & (np.abs(delta@across) < .030)
        temporal = self.inline_temporal and end_tangents is not None
        if np.count_nonzero(mid) < (4 if temporal else 8) or (not temporal and np.ptp(u[mid]) < .33):
            self.reason = 'bimanual_span_optical_coverage'
            return None
        z = points[mid,2]
        if np.quantile(z,.10) < self.table_z+.015:
            self.reason = 'bimanual_span_not_suspended'
            return None
        t = u[mid]
        slope_values = None
        fk_slopes = None
        if end_tangents is None:
            deflection = left[2]+t*chord[2]-z
        else:
            along = chord / length
            down = np.array([0., 0., -1.]) + along[2]*along
            down /= np.linalg.norm(down)
            tangents = np.asarray(end_tangents, dtype=float)
            if tangents.shape != (2,3) or not np.isfinite(tangents).all():
                self.reason = 'suspension_end_tangent_unobservable'
                return None
            chord_projection = tangents @ along
            if np.any(abs(chord_projection) < .65):
                self.reason = 'suspension_end_tangent_unobservable'
                return None
            fk_slopes = (tangents @ down) / chord_projection
            deflection = delta[mid] @ down
        order = np.argsort(t)
        t, deflection = t[order], deflection[order]
        # One sample per projected station bin reduces unequal pixel density
        # and the effect of rays crossing a nearby hand or fixture.
        slots = np.rint(t/.025).astype(int)
        groups = [slots == slot for slot in np.unique(slots)]
        t = np.array([np.median(t[g]) for g in groups])
        deflection = np.array([np.median(deflection[g]) for g in groups])
        measured = np.asarray(vertical_loads_n, dtype=float)
        total = _suspension_vertical_load(measured, signed_support)
        finite_pair = measured.shape == (2,) and np.isfinite(measured).all()
        loads = {'hand_vertical_n': measured.tolist() if finite_pair else None,
                 'total_n': float(measured.sum()) if finite_pair else None,
                 'nominal_weight_n': self.nominal_weight_n}
        if total is None:
            if signed_support:
                self.last_measurement = loads
            self.reason = 'bimanual_vertical_load_unavailable'
            return None
        if self.nominal_weight_n is not None and not .72*self.nominal_weight_n <= total <= 1.30*self.nominal_weight_n:
            self.last_measurement = loads
            self.reason = 'suspension_gravity_imbalance'
            return None

        if temporal:
            frames = self.span_frames
            if frames and tick-frames[-1][0] > 8:
                frames.clear()
            frames.append((tick,t,deflection))
            frames[:] = [entry for entry in frames if tick-entry[0] <= 30]
            if len(frames) < 12 or tick-frames[0][0] < 14:
                self.reason = 'suspension_sag_unsettled'
                return None
            curve = _routing_ei_temporal_curve([(station,values) for _,station,values in frames])
            if curve is None:
                self.reason = 'suspension_temporal_station_coverage'
                return None
            t, deflection = curve
            # Compare temporal medians at the same stations. The center of
            # the span can be occluded even when both shoulders are stable.
            split = len(frames)//2
            bin_values = np.full((len(frames),41),np.nan)
            for i,(_,station,values) in enumerate(frames):
                bin_values[i,np.rint(station/.025).astype(int)] = values
            early, late = bin_values[:split], bin_values[split:]
            common = ((np.isfinite(early).sum(axis=0)>=3) & (np.isfinite(late).sum(axis=0)>=3))
            comparable_stations = np.flatnonzero(common)
            drift = abs(np.nanmedian(early[:, common], axis=0) - np.nanmedian(late[:, common], axis=0))
            midspan_bins = abs(comparable_stations - 20) <= 2
            if (len(comparable_stations) < 5 or np.median(drift) >= .001
                    or (midspan_bins.any() and np.median(drift[midspan_bins]) >= .0008)):
                self.reason = 'suspension_sag_unsettled'
                return None
        tf = t*(1.-t)

        def robust_fit(basis):
            params = np.linalg.lstsq(basis, deflection, rcond=None)[0]
            for _ in range(2):
                residual = basis @ params - deflection
                weight = np.sqrt(np.minimum(1., .003 / np.maximum(abs(residual), 1.e-8)))
                params = np.linalg.lstsq(weight[:, None]*basis, weight*deflection, rcond=None)[0]
            return params

        grid = np.linspace(0., 1., 17)
        q = grid*(1.-grid)
        if len(t) < 9 or np.ptp(t) < .40:
            self.reason = 'bimanual_span_optical_coverage'
            return None
        if fk_slopes is None:
            # Compatibility path for callers without measured boundary tangents.
            basis = np.column_stack((16.*tf**2, tf, tf*(t-.5)))
            clamped, end_rotation, asymmetry = map(float, robust_fit(basis))
            fitted_arc = 16.*clamped*q**2 + end_rotation*q + asymmetry*q*(grid-.5)
            residual = float(np.median(abs(basis @ [clamped, end_rotation, asymmetry]-deflection)))
            midspan = clamped + .25*end_rotation
        else:
            clamped, residual, slope_values = _fit_routing_fk_suspension(
                t, deflection, length, fk_slopes, stabilise_noisy_bins=self.inline_temporal)
            if np.any(abs(slope_values-fk_slopes) > .38):
                self.reason = 'suspension_end_tangent_unobservable'
                return None
            fitted_arc = 16.*clamped*q**2 + _routing_wrist_arch(grid, length, slope_values)
            near_midspan = abs(t-.5) <= .06
            midspan = float(np.median(deflection[near_midspan])) if near_midspan.any() else float(fitted_arc[len(grid)//2])
        previous_midspan = self.previous_midspan
        self.previous_midspan = (tick, midspan)
        measurement = dict(
            span_m=length, sag_m=clamped, midspan_sag_m=midspan,
            hand_vertical_n=measured.tolist(), fit_residual_m=residual,
            used_gravity_plane_rays=planar_rays,
            beam_fit='fk_regularized_hermite_clamped' if slope_values is not None else 'pinned_chord_end_moments',
            end_slopes=None if slope_values is None else slope_values.tolist(),
            nominal_fk_slopes=None if fk_slopes is None else fk_slopes.tolist(),
        )
        if slope_values is None:
            measurement.update(end_rotation_m=end_rotation, asymmetric_rotation_m=asymmetry)
        self.last_measurement = measurement
        sag_floor = max(.0015, 3.5*residual) if temporal else .0006
        if residual > .0035 or clamped < sag_floor or clamped > .12*length or (slope_values is None and midspan <= .0006):
            self.reason = 'bimanual_sag_or_weight_unobservable'
            return None
        if temporal:
            # The temporal curve above already requires two independent
            # groups of optical frames to agree along the span. Require the
            # midpoint to be positive and stable in consecutive qualified fits.
            if (previous_midspan is None or tick - previous_midspan[0] > 4
                    or not _routing_midspan_is_settled(
                        [previous_midspan[1], midspan], positive=True, minimum_samples=2)):
                self.reason = 'suspension_midspan_not_positive' if midspan < .0003 else 'suspension_sag_unsettled'
                return None
        if self.settle_windows and not self.inline_temporal:
            if slope_values is not None:
                if previous_midspan is None or tick-previous_midspan[0] > 4:
                    self.midspan_history.clear()
                self.midspan_history.append((tick, midspan))
                self.midspan_history = [v for v in self.midspan_history if tick-v[0] <= 12]
                history = self.midspan_history
                ready = (len(history) >= 8 and history[-1][0]-history[0][0] >= 9
                         and _routing_midspan_is_settled([v for _, v in history]))
            else:
                ready = previous_midspan is not None and 0 < tick-previous_midspan[0] and (
                    abs(midspan-previous_midspan[1]) <= .0015*(tick-previous_midspan[0]))
            if not ready:
                self.reason = 'suspension_sag_unsettled'
                return None
        excess_arc = float(np.hypot(length/16., np.diff(fitted_arc)).sum()-length)
        force = total * (1. - (chord[2]/length)**2)
        if self.wire_length_m is not None:
            force *= min(1., (length+excess_arc)/self.wire_length_m)
        measurement.update(span_load_n=force, optical_points=int(mid.sum()), optical_arc_excess_m=excess_arc)
        return length, clamped, force

    def _cantilever_sample(self, fit, right_index, load_n):
        if fit is None or right_index is None or load_n is None or not 0 <= right_index < len(fit.nodes_m)-4:
            return None
        distal = fit.nodes_m[right_index:]
        free_length = (len(distal)-1)*self.spacing
        visible = fit.observed_mask[right_index:]
        if (not .060 <= free_length <= .32 or distal[:, 2].min() <= self.table_z+.015
                or np.count_nonzero(visible) < 4 or not visible[-1]
                or np.linalg.norm(fit.velocities_m_s[right_index]) > .090):
            return None
        tangent = distal[2]-distal[0]
        length = np.linalg.norm(tangent)
        if length < .003 or abs(tangent[2]/length) > .60:
            return None
        sag = distal[0, 2]+(tangent[2]/length)*free_length-distal[-1, 2]
        if not .001 <= sag <= .39*free_length or not .025 <= load_n <= 3.:
            return None
        self.last_measurement = {'span_m':free_length,'sag_m':sag,'span_load_n':float(load_n)}
        return (free_length,sag,load_n)

    def observe(self, fit, right_index, load_n, *, tick, other_grasp=False, left_index=None,
                vertical_loads_n=None, optical_wire=None, anchors_m=None, fixture_loaded=False,
                end_tangents_xyz=None, peg_segment_m=None, grasp_settled=True, signed_support=False):
        from time import perf_counter
        from dh116.rl.cosserat_fgn import estimate_suspended_ei

        if self.locked is not None:
            return self.locked
        # Observe an already quiet grasp before the minimum lock age. Its
        # optical settling evidence is checked by the same stationary-span fit.
        sample_start = self.settle_windows - (18 if self.inline_temporal else 0)
        if tick < sample_start:
            self.reason = 'waiting_for_settled_suspension'
            return None
        if fixture_loaded or not grasp_settled:
            self.previous_anchors = None
            self.previous_midspan = None
            self.midspan_history.clear()
            self.span_frames.clear()
            self.samples.clear()
            self.sample_ticks.clear()
            self.reason = ('suspension_fixture_contact' if fixture_loaded
                           else 'suspension_grasp_not_settled')
            return None
        if left_index is not None and right_index is not None:
            mode = 'bimanual'
            sample = self._bimanual_sample(optical_wire, anchors_m, vertical_loads_n, tick,
                                            end_tangents_xyz, peg_segment_m, signed_support)
        else:
            mode = 'cantilever'
            sample = None if other_grasp else self._cantilever_sample(fit,right_index,load_n)
            if sample is None:
                self.reason = 'waiting_for_suspended_distal_span'
            self.previous_anchors = None
            self.previous_midspan = None
            self.midspan_history.clear()
            self.span_frames.clear()
        # Keep only recent, individually qualified samples. A transient
        # occlusion or loss of one tactile frame does not invalidate the
        # other views of the same quasi-static span.
        while self.sample_ticks and tick-self.sample_ticks[0] >= 20:
            self.sample_ticks.pop(0)
            self.samples.pop(0)
        if sample is None:
            if not self.samples:
                self.mode = mode
            return None
        if mode != self.mode or (self.samples and abs(sample[0]-self.samples[-1][0]) > .010):
            self.samples.clear()
            self.sample_ticks.clear()
        self.mode = mode
        self.samples.append(sample)
        self.sample_ticks.append(tick)
        self.reason = 'collecting_suspension'
        if len(self.samples) >= 12 and tick >= self.settle_windows:
            start = perf_counter()
            self.initial = estimate_suspended_ei(*np.asarray(self.samples).T,support=mode)
            if self.initial is not None:
                self.locked = self.initial
                self.lock_tick = tick
                self.lock_ms = (perf_counter()-start)*1000.
                self.reason = 'locked_measured_suspension'
            else:
                self.samples.clear()
                self.sample_ticks.clear()
                self.reason = 'suspension_ei_out_of_range'
        return self.locked
