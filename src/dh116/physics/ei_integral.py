"""Quasistatic Kirchhoff EI identification for an initially straight isotropic wire.

Coordinates and loads are in one metric frame. Forces are exerted ON the
free span, including any correction for wire outside the grips. This module
does not read simulator state or publish an EI value to the controller.
"""
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator


@dataclass
class Estimate:
    status: str
    ei_nm2: float | None = None
    force_residual_n: float | None = None
    moment_residual_nm: float | None = None
    identifiable_curvature_per_m: float | None = None
    raw_ei_nm2: float | None = None


# Integrate analytic polynomial speed on a fine, monotone parameter grid.
_ARC_NODES, _ARC_WEIGHTS = np.polynomial.legendre.leggauss(4)


def _smooth_centerline(stations, xyz, position_sigma_m, degree):
    """Fit the visible curve and return its metric arc grid and unit tangents."""
    fraction = (stations-stations[0]) / (stations[-1]-stations[0])
    u = 2.*fraction - 1.
    basis = np.polynomial.chebyshev.chebvander(u, degree)
    center = xyz.mean(axis=0)
    offsets = xyz - center
    coeffs, *_ = np.linalg.lstsq(basis, offsets, rcond=None)
    if position_sigma_m:
        for _ in range(2):
            residual = np.linalg.norm(offsets - basis@coeffs, axis=1)
            weights = np.sqrt(np.minimum(1., 2.5*position_sigma_m/np.maximum(residual, 1.e-12)))
            coeffs, *_ = np.linalg.lstsq(basis*weights[:, None], offsets*weights[:, None], rcond=None)
    derivative = np.polynomial.chebyshev.chebder(coeffs, axis=0)
    u_grid = np.linspace(-1., 1., 101)
    mid = .5*(u_grid[1:] + u_grid[:-1])
    half = .5*np.diff(u_grid)
    nodes = mid[:, None] + half[:, None]*_ARC_NODES
    speed = np.linalg.norm(np.polynomial.chebyshev.chebval(nodes, derivative), axis=0)
    arc = np.r_[0., np.cumsum(half*(speed@_ARC_WEIGHTS))]
    if not np.all(np.diff(arc) > 1.e-8):
        return None
    uniform_arc = np.linspace(0., arc[-1], len(u_grid))
    on_arc = PchipInterpolator(arc, u_grid)(uniform_arc)
    dr = np.polynomial.chebyshev.chebval(on_arc, derivative).T
    speed = np.linalg.norm(dr, axis=1)
    if np.any(speed < 1.e-8):
        return None
    sample_arc = PchipInterpolator(u_grid, arc)(u)
    return uniform_arc, dr/speed[:, None], sample_arc


def _curve_degree(xyz):
    chord = xyz[-1]-xyz[0]
    transverse = np.cross(xyz-xyz[0], chord)/max(np.linalg.norm(chord), 1.e-8)
    return 5 if np.linalg.norm(transverse, axis=1).max() > .030 else 4


def estimate_ei(station_m, centerline_m, left_force_n, right_force_n, body_force_n_per_m,
                *, position_sigma_m, force_sigma_n, contact_free, span_length_m=None):
    """Fit EI and the unknown moment at the start of the visible span."""

    if not contact_free:
        return Estimate('external_contact_unaccounted')
    if left_force_n is None or right_force_n is None:
        return Estimate('span_force_vector_missing')
    s = np.asarray(station_m, dtype=float)
    xyz = np.asarray(centerline_m, dtype=float)
    fl, fr, q = (np.asarray(value, dtype=float) for value in
                 (left_force_n, right_force_n, body_force_n_per_m))
    if (s.ndim != 1 or len(s) < 12 or xyz.shape != (len(s), 3)
            or any(v.shape != (3,) or not np.isfinite(v).all() for v in (fl, fr, q))
            or not np.isfinite(s).all() or not np.isfinite(xyz).all()
            or np.any(np.diff(s) <= 0) or s[-1] <= s[0]
            or not np.isfinite([position_sigma_m, force_sigma_n]).all()
            or position_sigma_m < 0. or force_sigma_n < 0.):
        return Estimate('invalid_measurement')
    visible_length = float(s[-1]-s[0])
    if span_length_m is None:
        s = s-s[0]
        span_length_m = visible_length
    elif not np.isfinite(span_length_m) or s[0] < 0. or s[-1] > span_length_m:
        return Estimate('invalid_measurement')
    closure = float(np.linalg.norm(fl + fr + span_length_m*q))
    if closure > max(1.e-6, 4.9*force_sigma_n):
        return Estimate('force_imbalance', force_residual_n=closure)
    if visible_length < .35*span_length_m or np.max(np.diff(s)) > .12*span_length_m:
        return Estimate('span_observation_gap', force_residual_n=closure)

    # Estimate tangents from a low-order fit. Normalizing by the speed of
    # that curve gives d r / d s on its own smooth physical arc.
    if position_sigma_m:
        center = xyz.mean(axis=0)
        _, singular, basis = np.linalg.svd(xyz-center, full_matrices=False)
        normal = basis[-1]
        # Keep all three dimensions when shape or signed loads resolve them.
        if (singular[-1]/np.sqrt(len(s)) < 1.15*position_sigma_m
                and abs(fl@normal)+abs(fr@normal)+span_length_m*abs(q@normal) <= 3.*force_sigma_n):
            xyz = xyz - ((xyz-center)@normal)[:, None]*normal
    chord = float(np.linalg.norm(xyz[-1]-xyz[0]))
    degree = _curve_degree(xyz)
    fit = _estimate_on_smooth_arc(s, xyz, span_length_m, visible_length, fl, q,
                                  position_sigma_m, closure, chord, degree)
    if degree == 4 and fit.status == 'moment_balance_unresolved':
        finer = _estimate_on_smooth_arc(s, xyz, span_length_m, visible_length, fl, q,
                                        position_sigma_m, closure, chord, 5)
        if finer.status == 'estimated':
            return finer
    return fit


def _estimate_on_smooth_arc(s, xyz, span_length_m, visible_length, fl, q,
                            position_sigma_m, closure, chord, degree):
    smoothed = _smooth_centerline(s, xyz, position_sigma_m, degree)
    if smoothed is None:
        return Estimate('inconsistent_material_stations', force_residual_n=closure)
    grid, tangent, _ = smoothed
    smooth_length = float(grid[-1])
    if (smooth_length < .35*span_length_m or s[0]+smooth_length > span_length_m
            or smooth_length < chord-max(.002, 4.*position_sigma_m)
            or smooth_length < .75*visible_length or smooth_length > 1.25*visible_length):
        return Estimate('inconsistent_material_stations', force_residual_n=closure)
    grid += s[0]
    internal_force = -fl - grid[:, None]*q
    bend_fit, load_fit = _moment_sections(grid, tangent, internal_force)
    informative = float(np.linalg.norm(bend_fit)/np.sqrt(bend_fit.size//3))
    noise_floor = max(.02, 12.*position_sigma_m/smooth_length**2*np.sqrt(12./len(s)))
    load_energy = float(load_fit@load_fit)
    correlation = float(bend_fit@load_fit)
    # The differentiated stereo shape is noisier than the integrated load.
    # Estimate compliance with load as predictor to avoid EI attenuation.
    ei = (load_energy/correlation if load_energy > np.finfo(float).eps
          and abs(correlation) > np.finfo(float).eps else None)
    residual = float(np.linalg.norm(load_fit - (ei or 0.)*bend_fit)/np.sqrt(bend_fit.size//3))
    diagnostics = dict(force_residual_n=closure, moment_residual_nm=residual,
                       identifiable_curvature_per_m=informative, raw_ei_nm2=ei)
    if informative < noise_floor or ei is None:
        return Estimate('bending_unobservable', **diagnostics)
    signal = float(np.linalg.norm(load_fit)/np.sqrt(bend_fit.size//3))
    if ei <= 0. or residual > .15*signal:
        return Estimate('moment_balance_unresolved', **diagnostics)
    return Estimate('estimated', ei_nm2=ei, **diagnostics)


FORCE_CLOSURE_LIMIT_N = .10
_AVERAGING_WINDOWS = 8
_POSITION_SIGMA_M = .002 / np.sqrt(_AVERAGING_WINDOWS)
_FORCE_SIGMA_N = .012
_STATION_BINS = 49


def span_end_loads(net_forces_n, wire_length_m, stations_m, nominal_weight_n):
    """Remove the vertical load of both free tails from the gripper forces."""
    forces = np.asarray(net_forces_n, dtype=float)
    stations = np.asarray(stations_m, dtype=float)
    if (forces.shape != (2, 3) or not np.isfinite(forces).all() or stations.shape != (2,)
            or not 0. <= stations[0] < stations[1] <= wire_length_m
            or not np.isfinite(nominal_weight_n) or nominal_weight_n <= 0.):
        raise ValueError('signed hand loads and ordered wire stations required')
    total = forces.sum(axis=0)
    # The measured gravity fit cancels vertical closure by construction.
    # Qualify against the independent full-wire weight before fitting EI.
    closure = float(np.linalg.norm(total - [0., 0., nominal_weight_n]))
    q = np.array([0., 0., -total[2]/wire_length_m])
    ends = forces.copy()
    ends[:, 2] += q[2]*np.array([stations[0], wire_length_m-stations[1]])
    return q, ends, closure


def _visible_bins(points, anchors, registered_span_m):
    """Register actual optical points to chord bins without filling gaps."""
    if points is None or anchors is None:
        return None
    points = np.asarray(points, dtype=float)
    ends = np.asarray(anchors, dtype=float)
    if (ends.shape != (2, 3) or points.ndim != 2 or points.shape[1] != 3
            or not np.isfinite(ends).all()):
        return None
    delta = ends[1]-ends[0]
    chord = np.linalg.norm(delta)
    if not .18 <= chord <= .55 or chord > registered_span_m + .030:
        return None
    offset = points-ends[0]
    u = (offset @ delta)/chord**2
    transverse = offset-u[:, None]*delta
    keep = (np.isfinite(points).all(axis=1) & (.10 <= u) & (u <= .90)
            & (np.linalg.norm(transverse, axis=1) <= .080))
    u, points = u[keep], points[keep]
    bins = np.rint(u * (_STATION_BINS-1)).astype(int)
    result = np.full((_STATION_BINS, 3), np.nan)
    for index in np.unique(bins):
        group = points[bins == index]
        # Reject competing fragments in the same bin rather than placing a
        # synthetic midpoint between disconnected branches.
        if np.ptp(group, axis=0).max() <= .014:
            result[index] = np.median(group, axis=0)
    return result


def _visible_arc_stations(observed, grips, span):
    """Choose a continuous observed component and register its material origin."""
    points = observed[np.isfinite(observed).all(axis=1)]
    if len(points) < 12:
        return None, None
    gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    pieces = np.split(points, np.flatnonzero(gaps > .12*span)+1)
    candidates = []
    closest_mismatch = None
    for piece in pieces:
        if len(piece) < 12:
            continue
        steps = np.linalg.norm(np.diff(piece, axis=0), axis=1)
        if np.any(steps <= 0.):
            continue
        # Register the interior by the fitted arc, not the excess length
        # of the zigzag stereo polyline. Chord projection is a low-noise
        # parameter when the observations advance monotonically along it.
        chord = piece[-1]-piece[0]
        progress = (piece-piece[0])@chord
        parameter = progress if np.all(np.diff(progress) > 0.) else np.r_[0., np.cumsum(steps)]
        smooth = _smooth_centerline(parameter, piece, _POSITION_SIGMA_M, _curve_degree(piece))
        if smooth is None:
            continue
        _, _, arc = smooth
        visible = arc[-1]
        if not .35*span <= visible < span:
            continue
        hidden_chords = np.linalg.norm(piece[[0,-1]]-grips, axis=1)
        # Only the material offset is inferred from the FK anchors and
        # total span. The two occluded branches never enter the fit.
        hidden = span-visible
        chord_total = float(hidden_chords.sum())
        mismatch = abs(hidden-chord_total)
        if closest_mismatch is None or mismatch < closest_mismatch:
            closest_mismatch = mismatch
        if mismatch > .050 or chord_total < .010:
            continue
        left_hidden = hidden*hidden_chords[0]/chord_total
        candidates.append((visible, arc+left_hidden, piece, mismatch))
    if candidates:
        _, stations, xyz, mismatch = max(candidates, key=lambda item: item[0])
        return (stations, xyz), mismatch
    return None, closest_mismatch


def _moment_sections(grid, tangent, internal_force):
    moment_delta = cumulative_trapezoid(-np.cross(tangent, internal_force), grid, axis=0, initial=0.)
    known_integral = cumulative_trapezoid(np.cross(moment_delta, tangent), grid, axis=0, initial=0.)
    moment_integral = cumulative_trapezoid(
        np.cross(np.eye(3)[None, :, :], tangent[:, None, :]).transpose(0, 2, 1),
        grid, axis=0, initial=0.)
    # EI * (t_b - t_a) = integral of m × t. Twisting moments are parallel
    # to t and cancel. Use overlapping interior sections to fit both sides.
    # Longer windows reduce the leverage of residual point noise on the
    # angle difference while excluding the least supported fit endpoints.
    start = np.arange(4, 65, 4)
    end = start + 32
    dx = grid[end] - grid[start]
    moment_columns = ((moment_integral[end] - moment_integral[start]) / dx[:, None, None]).reshape(-1, 3)
    curvature = ((tangent[end] - tangent[start]) / dx[:, None]).reshape(-1)
    known = ((known_integral[end] - known_integral[start]) / dx[:, None]).reshape(-1)
    # Eliminate the unknown end moment before testing EI identifiability.
    moments, *_ = np.linalg.lstsq(moment_columns, np.column_stack((curvature, known)), rcond=1.e-5)
    projected = np.column_stack((curvature, known)) - moment_columns@moments
    return projected.T


# Camera-projected fit for stereo fragments with uncertain disparity. The
# grid resolves EI to about 5.6% between samples, independently of material.
_EI_GRID = np.geomspace(.0008, .045, 75)


def _chord_frame(anchors, camera):
    """Orient the second axis normal to the camera/chord plane."""
    if np.shape(anchors) != (2, 3) or np.shape(camera) != (3,):
        return None
    a, b = np.asarray(anchors, dtype=float)
    length = np.linalg.norm(b-a)
    if not .18 <= length <= .55:
        return None
    axis = (b-a)/length
    origin = (camera-a)@axis
    depth = camera-a-origin*axis
    distance = np.linalg.norm(depth)
    if not np.isfinite(distance) or distance < .25:
        return None
    depth /= distance
    return np.stack((axis, np.cross(depth, axis), depth)), length, origin/length, distance


def _ray_bins(points, anchors, camera, segments):
    """Register observations by their rays. Never connect different fragments."""
    basis = _chord_frame(anchors, camera)
    if basis is None or points is None:
        return None
    axes, length, origin, distance = basis
    xyz = np.asarray(points, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        return None
    x, y, z = ((xyz-anchors[0])@axes.T).T
    # Intersect each camera ray with the plane at chord depth. Disparity
    # errors translate along the ray without changing either coordinate.
    scale = 1./np.maximum(.1, 1.-z/distance)
    u, h = origin+(x/length-origin)*scale, y*scale
    keep = (u >= .15) & (u <= .85) & (abs(h) <= .080) & (abs(z) <= .19)
    if segments is not None:
        ids = np.asarray(segments)
        if ids.shape != u.shape:
            return None
        _, group, count = np.unique(ids[keep], return_inverse=True, return_counts=True)
        keep[keep] = count[group] >= 2
    cells = np.rint(u[keep]*(_STATION_BINS-1)).astype(int)
    observed = np.column_stack((u[keep], h[keep], z[keep]))
    bins = np.full((_STATION_BINS, 3), np.nan)
    for cell in np.unique(cells):
        matches = observed[cells == cell]
        if np.ptp(matches[:, 1]) <= .006:
            bins[cell] = np.median(matches, axis=0)
    return bins


def _beam_modes(u, k):
    """Solutions of y''-k*y = a + b*v + c*v² with v=u-1/2.

    k=T*L²/EI is signed. The three nuisance terms absorb the unknown
    moment, transverse position and slope, separately in each plane.
    """
    v = u-.5
    root = np.sqrt(abs(k))
    phase = root*v
    small = abs(k) < 1.e-4
    safe = np.where(small, 1., k)
    sine = np.where(k > 0., np.sinh(phase), np.sin(phase))/np.where(small, 1., root)
    cosine = np.where(k > 0., np.cosh(phase), np.cos(phase))
    quad = (cosine-1.)/safe
    cubic, quartic = (sine-v)/safe, (2.*quad-v*v)/safe
    # Taylor limits at zero axial force. Use decaying exponentials at
    # large tension to avoid subtracting nearly collinear hyperbolic modes.
    sine = np.where(small, v+k*v**3/6., sine)
    quad = np.where(small, v*v/2.+k*v**4/24., quad)
    cubic = np.where(small, v**3/6.+k*v**5/120., cubic)
    quartic = np.where(small, v**4/12.+k*v**6/360., quartic)
    tension = k > 36.
    terms = np.stack((np.ones_like(sine), np.where(tension, np.exp(-root*u), sine),
                      np.where(tension, np.exp(root*(u-1.)), quad)), axis=-1)
    loads = np.stack((np.where(tension, -v/safe, cubic),
                      np.where(tension, -v*v/safe, quartic)), axis=-1)
    return terms, loads


def _projected_fit(observed, anchors, camera, net_loads, wire_length, right_station, q, closure, *, trial=None):
    """Fit two transverse equilibrium equations to bearings and weak depth.

    The chord approximation is local to small slopes. Check the recovered
    shape against the full vector moment integral on its own arc afterwards.
    """
    axes, length, origin, distance = _chord_frame(anchors, camera)
    u, height, stereo_depth = observed.T
    # Estimate the midpoint load from both hands. Right terminal registration
    # anchors material position even when left grasp indices drift in occlusion.
    midpoint = right_station-.5*length
    force = (.5*(net_loads[0]-net_loads[1])+q*(midpoint-.5*wire_length))@axes.T
    gravity = q@axes.T
    stiffness = _EI_GRID if trial is None else np.array([trial])
    k = -force[0]*length**2/stiffness[:, None]
    if np.max(abs(k)) > 2500. or not np.isfinite(k).all():
        return Estimate('load_out_of_model'), {}
    forcing = np.stack((force[1:]*length**3, .5*gravity[1:]*length**4))/stiffness[:, None, None]
    # Optical anchors are occluded, so use soft FK constraints, never
    # interpolated stereo points. Allow much larger disparity uncertainty.
    u = np.r_[u, 0., 1.]
    height = np.r_[height, 0., 0.]
    stereo_depth = np.r_[stereo_depth, 0., 0.]
    sigma = np.tile([.0006, .035], (len(u), 1))
    sigma[-2:] = [[.0015, .003], [.0035, .004]]
    depth = np.zeros((len(k), len(u)))
    for iteration in range(3):
        x = u+(origin-u)*depth/distance
        basis, load_modes = _beam_modes(x, k)
        particular = load_modes@forcing
        target = np.stack((height*(1.-depth/distance), np.broadcast_to(stereo_depth, x.shape)), axis=-1)
        weights = 1./sigma[None, :, :]
        if iteration:
            residual = abs(fit-target)*weights
            weights = weights*np.sqrt(np.minimum(1., 1.5/np.maximum(residual, 1.e-9)))
        design = basis[:, None, :, :]*weights.swapaxes(1, 2)[..., None]
        rhs = ((target-particular)*weights).swapaxes(1, 2)[..., None]
        transpose = design.swapaxes(2, 3)
        try:
            params = np.linalg.solve(transpose@design, transpose@rhs)[..., 0].swapaxes(1, 2)
        except np.linalg.LinAlgError:
            return Estimate('bending_unobservable'), {}
        fit = basis@params+particular
        depth = np.clip(fit[:, :, 1], -.12, .12)
    cost = np.sum(((fit-target)*weights)**2, axis=(1, 2))
    if not np.isfinite(cost).all():
        return Estimate('bending_unobservable'), {}
    best = int(np.argmin(cost))
    ei = float(stiffness[best])
    support = stiffness[cost <= cost[best]+3.]
    profile = dict(profile_low_nm2=float(support[0]), profile_high_nm2=float(support[-1]),
                   projected_cost=float(cost[best]/len(observed)),
                   projected_residual_m=float(np.median(abs(fit[best, :-2, 0]-target[best, :-2, 0]))))
    # Recompute nonlinear Kirchhoff residual. This check alone cannot
    # establish identifiability: the optical cost must also resolve EI.
    grid = np.linspace(0., 1., 101)
    modes, load_modes = _beam_modes(grid, k[best])
    curve = np.column_stack((grid*length, modes@params[best]+load_modes@forcing[best]))
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    tangent = np.gradient(curve, axis=0, edge_order=2)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    internal = -force-(arc[:, None]-.5*arc[-1])*gravity
    bend, load = _moment_sections(arc, tangent, internal)
    curvature = float(np.linalg.norm(bend)/np.sqrt(bend.size//3))
    residual = float(np.linalg.norm(load-ei*bend)/np.sqrt(bend.size//3))
    if trial is not None:
        # Keep the trial-specific physical acceptance test below, but only
        # the median reference supplies the denominator of the objective.
        profile['moment_scale_nm'] = float(.15*np.linalg.norm(load)/np.sqrt(bend.size//3))
        if not np.isfinite([curvature, residual, profile['moment_scale_nm']]).all():
            return Estimate('bending_unobservable'), profile
    diagnostic = dict(raw_ei_nm2=ei, force_residual_n=closure, moment_residual_nm=residual,
                      identifiable_curvature_per_m=curvature)
    if (support[0] == _EI_GRID[0] or support[-1] == _EI_GRID[-1]
            or support[-1]/support[0] > 1.85 or curvature < .02):
        return Estimate('bending_unobservable', **diagnostic), profile
    if (profile['projected_cost'] > 3.5 or profile['projected_residual_m'] > .0015
            or np.max(abs(curve[:, 1:])) > .080 or arc[-1] > 1.10*length
            or residual > .15*np.linalg.norm(load)/np.sqrt(bend.size//3)):
        return Estimate('moment_balance_unresolved', **diagnostic), profile
    return Estimate('estimated', ei_nm2=ei, **diagnostic), profile


def _joint_ei(median, samples):
    """One bounded log-EI step across three independently fitted spatial curves."""
    # Each sample retains its own anchors, material registration and loads.
    # Never enlarge the optical support or bypass any per-window physics test.
    def evaluate(value):
        scores = []
        for args, best_cost in samples:
            estimate, info = _projected_fit(*args, trial=value)
            if (estimate.status != 'estimated' or info['moment_scale_nm'] <= 0.
                    or (info['projected_cost']-best_cost)*len(args[0]) > 3.):
                return None
            scores.append((info['projected_cost'], estimate.moment_residual_nm, info['moment_scale_nm']))
        return np.asarray(scores)

    original = evaluate(median)
    if original is None:
        return median, 'grid_incompatible_profiles'
    scale = original[:, 2]

    def terms(obs):
        return np.mean(obs[:, 0])/3.5, np.mean((obs[:, 1]/scale)**2)

    # Fit a local quadratic in log stiffness, then re-solve all curves at
    # its proposed minimum. An interpolated score alone cannot change EI.
    step = .5*np.log(_EI_GRID[1]/_EI_GRID[0])
    left, right = (evaluate(median*np.exp(sign*step)) for sign in (-1., 1.))
    if left is None or right is None:
        return median, 'grid_unbracketed'
    initial = terms(original)
    a, b, c = sum(terms(left)), sum(initial), sum(terms(right))
    curvature = a-2.*b+c
    if not np.isfinite(curvature) or curvature <= 1.e-12:
        return median, 'grid_flat'
    offset = np.clip(.5*(a-c)/curvature, -1., 1.)
    value = float(median*np.exp(step*offset))
    trial = left if offset == -1. else right if offset == 1. else evaluate(value)
    if trial is not None:
        refined = terms(trial)
        if (sum(refined) < b and refined[0] <= initial[0] and refined[1] <= initial[1]):
            return value, 'joint'
    return median, 'grid_no_joint_gain'


class IntegralEIProbe:
    """Track independent observations from the same settled grasp."""

    def __setstate__(self, state):
        self.__dict__.update(state)
        if 'refinement' not in state:
            # Legacy checkpoints have only votes, no per-window curves.
            self.refinement = 'joint'
            self._joint_samples = deque([None]*len(self.candidates), maxlen=3)
            self.lock_source = 'legacy_grid' if self.locked_nm2 is not None else None

    def __init__(self, *, refinement='joint'):
        if refinement not in ('grid', 'joint'):
            raise ValueError('EI refinement must be grid or joint')
        self.refinement = refinement
        if refinement == 'joint':
            self._joint_samples = deque(maxlen=3)
            self.lock_source = None
        self.frames = deque(maxlen=_AVERAGING_WINDOWS)
        self.station_pending = False
        self.candidates = deque(maxlen=3)
        self.last_estimate_tick = None
        self.candidate_ticks = deque(maxlen=3)
        self.quality = deque(maxlen=3)
        self.lock_guard = None
        self.candidate_origin = None
        self.locked_nm2 = None
        self.lock_tick = None

    def _discard_candidates(self):
        self.candidates.clear()
        self.candidate_ticks.clear()
        self.quality.clear()
        if self.refinement == 'joint':
            self._joint_samples.clear()
        self.lock_guard = None
        self.last_estimate_tick = self.candidate_origin = None

    def _check_candidates(self, tick, anchors, stations):
        # Bound cumulative motion across the whole sequence, not just
        # consecutive 8-frame windows. Never extend the oldest vote's TTL.
        if self.candidate_origin is not None:
            origin, material = self.candidate_origin
            if (np.linalg.norm(anchors-origin, axis=1).max() > .0018
                    or np.max(abs(stations-material)) > .003):
                self._discard_candidates()
        while self.candidate_ticks and tick-self.candidate_ticks[0] > 6*_AVERAGING_WINDOWS:
            self.candidate_ticks.popleft()
            self.quality.popleft()
            if self.refinement == 'joint':
                self._joint_samples.popleft()
            self.candidates.popleft()
        if not self.candidates:
            self._discard_candidates()

    def accept_candidate(self, tick, value, anchors, stations, *, ci_ratio=1., trim_stable=True,
                         forces=None, slip_m=0., sample=None):
        if self.locked_nm2 is not None:
            return
        self._check_candidates(tick, anchors, stations)
        if self.last_estimate_tick is not None and tick-self.last_estimate_tick < _AVERAGING_WINDOWS:
            return
        if self.candidate_origin is None:
            self.candidate_origin = np.array(anchors), np.array(stations)
        self.last_estimate_tick = tick
        self.candidate_ticks.append(tick)
        self.candidates.append(value)
        self.quality.append((ci_ratio, trim_stable, forces, slip_m))
        if self.refinement == 'joint':
            self._joint_samples.append(sample)
        self.lock_guard = None
        if len(self.candidates) == self.candidates.maxlen:
            median = float(np.median(self.candidates))
            widths, stable, loads, slips = zip(*self.quality)
            # Repeated point estimates can share the same poorly identified mode.
            # Require typical multiplicative half-width <=30% with unsettled trim.
            limit = 1.30**2 if not all(stable) else 1.35**2
            if not np.isfinite(slips).all() or max(slips)-min(slips) > .0015:
                self.lock_guard = 'slip_drift'
            elif all(f is not None for f in loads) and not (
                    np.linalg.norm(np.diff(loads, axis=0), axis=-1).max() <= .30):
                self.lock_guard = 'load_drift'
            elif not np.median(widths) <= limit:
                self.lock_guard = 'broad_profile'
            elif np.max(np.abs(np.asarray(self.candidates)/median-1.)) <= .12:
                self.locked_nm2, self.lock_tick = median, tick
                if self.refinement == 'joint':
                    self.lock_source = 'grid_missing_samples'
                    if len(self._joint_samples) == 3 and all(s is not None for s in self._joint_samples):
                        try:
                            with np.errstate(over='raise', invalid='raise', divide='raise'):
                                value, source = _joint_ei(median, self._joint_samples)
                                if np.max(np.abs(np.asarray(self.candidates)/value-1.)) <= .12:
                                    self.locked_nm2, self.lock_source = value, source
                                else:
                                    self.lock_source = 'grid_inconsistent_refinement'
                        except (FloatingPointError, np.linalg.LinAlgError):
                            self.lock_source = 'grid_numerical'
            else:
                self.lock_guard = 'inconsistent_votes'

    def observe(self, tick, loads, *, points, anchors, stations, length_m, nominal_weight_n, settled,
                camera_origin=None, segment_ids=None, terminal_station=None, station_pitch_m=None,
                slip_detected=False, trim_stable=True, slip_m=0.):
        def result(status, closure=None, **extra):
            data = asdict(Estimate(status, force_residual_n=closure))
            return dict(data | extra, tick=tick, averaged_frames=len(self.frames),
                        locked_nm2=self.locked_nm2, lock_tick=self.lock_tick)

        def reject(status, closure=None):
            self.station_pending = False
            self.frames.clear()
            self._discard_candidates()
            return result(status, closure)

        if loads is None:
            return reject('span_force_vector_missing')
        loads = np.asarray(loads, dtype=float)
        if loads.shape != (2, 3) or not np.isfinite(loads).all():
            return reject('span_force_vector_missing')
        closure = float(np.linalg.norm(loads.sum(axis=0) - [0., 0., nominal_weight_n]))
        if closure > FORCE_CLOSURE_LIMIT_N:
            return reject('force_imbalance', closure)
        if not settled:
            return reject('waiting_for_quasistatic_span', closure)
        try:
            span_end_loads(loads, length_m, stations, nominal_weight_n)
        except (ValueError, TypeError):
            return reject('station_or_force_unavailable', closure)
        if slip_detected:
            return reject('material_slip', closure)
        # Suppress one adjacent grid-bin flip only during steady support.
        # A second displaced frame must re-register, even with quiet wrists.
        pending = False
        if self.frames and not self.station_pending and station_pitch_m is not None:
            prev_tick, _, prev_loads, prior, prev_anchors = self.frames[-1]
            jump = np.abs(np.asarray(stations)-prior)
            if (tick == prev_tick+1 and .003 < station_pitch_m <= .030
                    and np.count_nonzero(jump > .003) == 1
                    and abs(jump.max()-station_pitch_m) <= .00025
                    and np.linalg.norm(np.asarray(anchors)-prev_anchors, axis=1).max() <= .0006
                    and np.linalg.norm(loads-prev_loads, axis=1).max() <= .10):
                stations = prior
                pending = True
        skipped = self.station_pending
        self.station_pending = pending
        if pending:
            self._check_candidates(tick, anchors, stations)
            return result('station_pending', closure)
        span = stations[1]-stations[0]
        registered_view = camera_origin is not None
        bins = (_ray_bins(points, anchors, camera_origin, segment_ids) if registered_view
                else _visible_bins(points, anchors, span))
        if bins is None:
            return reject('span_observation_gap', closure)
        self._check_candidates(tick, anchors, stations)
        frame = (tick, bins, loads, np.asarray(stations, dtype=float), np.asarray(anchors, dtype=float))
        if self.frames:
            _, _, _, ref_stations, ref_anchors = self.frames[0]
            if (tick != self.frames[-1][0]+1+int(skipped)
                    or np.linalg.norm(frame[4]-ref_anchors, axis=1).max() > .0018
                    or np.max(abs(frame[3]-ref_stations)) > .003):
                self.frames.clear()
                self._discard_candidates()
        self.frames.append(frame)
        if len(self.frames) < _AVERAGING_WINDOWS:
            return result('collecting_settled_frames', closure)

        frames = list(self.frames)
        samples = np.stack([entry[1] for entry in frames])
        valid = np.isfinite(samples).all(axis=2)
        # Include only bins independently seen in at least two windows.
        # Check repeat observations for drift before combining them.
        sizes = valid.sum(axis=0)
        both = valid[:4].any(axis=0) & valid[4:].any(axis=0)
        if both.sum() < 4:
            if not registered_view:
                self._discard_candidates()
            return result('span_observation_gap', closure, visible_bins=int(np.count_nonzero(sizes >= 2)))
        first = np.nanmedian(samples[:4, both], axis=0)
        second = np.nanmedian(samples[4:, both], axis=0)
        if registered_view:
            # u is dimensionless, and per-fragment depth may jump even
            # for a stationary span. Check motion normal to the chord ray.
            first, second = first[:, 1:2], second[:, 1:2]
        drift = np.linalg.norm(first-second, axis=1)
        centroid_drift = float(np.linalg.norm(first.mean(axis=0)-second.mean(axis=0)))
        median_bin_drift = float(np.median(drift))
        if centroid_drift > .0025 and median_bin_drift > .0045:
            self._discard_candidates()
            return result('span_geometry_not_settled', closure,
                          centroid_drift_m=centroid_drift, median_bin_drift_m=median_bin_drift)
        stable = sizes >= 2
        stable[both] &= drift <= .006
        mature = samples[:, stable]
        mean_path = np.nanmedian(mature, axis=0)
        mean_stations = np.mean([entry[3] for entry in frames], axis=0)
        mean_loads = np.mean([entry[2] for entry in frames], axis=0)
        mean_anchors = np.mean([entry[4] for entry in frames], axis=0)
        registered = float(np.diff(mean_stations)[0])
        profile = {}
        if registered_view:
            u = mean_path[:, 0]
            if (len(u) < 12 or u[0] > .35 or u[-1] < .65 or u[-1]-u[0] < .50
                    or np.max(np.diff(u)) > .30):
                return result('span_observation_gap', closure, visible_bins=len(u))
            q, _, mean_closure = span_end_loads(mean_loads, length_m, mean_stations, nominal_weight_n)
            if mean_closure > 4.9*_FORCE_SIGMA_N:
                self._discard_candidates()
                return result('force_imbalance', closure, averaged_force_residual_n=mean_closure)
            right = mean_stations[1]
            if (terminal_station is not None and 0. < terminal_station < length_m
                    and abs(right-terminal_station) > .018):
                right = terminal_station
            chord = float(np.linalg.norm(mean_anchors[1]-mean_anchors[0]))
            if right < chord or _chord_frame(mean_anchors, camera_origin) is None:
                return result('inconsistent_material_stations', closure)
            s_vis, hidden_mismatch = u*chord, None
            inputs = (mean_path, mean_anchors, np.asarray(camera_origin).copy(), mean_loads,
                      length_m, right, q, mean_closure)
            estimate, profile = _projected_fit(*inputs)
            profile.update(method='ray_equilibrium', right_station_m=float(right), chord_m=chord)
        else:
            geometry, hidden_mismatch = _visible_arc_stations(mean_path, mean_anchors, registered)
            if geometry is None:
                self._discard_candidates()
                return result('span_observation_gap', closure, visible_bins=int(stable.sum()),
                              hidden_mismatch_m=hidden_mismatch)
            s_vis, xyz_vis = geometry
            q, ends, mean_closure = span_end_loads(mean_loads, length_m, mean_stations, nominal_weight_n)
            estimate = estimate_ei(s_vis, xyz_vis, ends[0], ends[1], q, span_length_m=registered,
                                   position_sigma_m=_POSITION_SIGMA_M, force_sigma_n=_FORCE_SIGMA_N,
                                   contact_free=True)
        values = asdict(estimate)
        values.pop('status')
        values['span_force_residual_n'] = values.pop('force_residual_n')
        if estimate.status == 'estimated' and .0008 <= estimate.ei_nm2 <= .045:
            # A skipped quantization tick may extend the averaging interval.
            # Never count two accepted votes sharing a physical frame.
            if self.last_estimate_tick is None or frames[0][0] > self.last_estimate_tick:
                width = profile.get('profile_high_nm2', 1.) / profile.get('profile_low_nm2', 1.)
                sample = ((inputs, profile['projected_cost'])
                          if registered_view and self.refinement == 'joint' else None)
                self.accept_candidate(tick, estimate.ei_nm2, anchors, stations, ci_ratio=width, sample=sample,
                                      trim_stable=trim_stable, forces=mean_loads, slip_m=slip_m)
            values['lock_guard'] = self.lock_guard
            if self.refinement == 'joint':
                values['lock_source'] = self.lock_source
                if self.lock_tick == tick:
                    values['grid_lock_nm2'] = float(np.median(self.candidates))
            values['sequence_start'] = (self.last_estimate_tick == tick and len(self.candidate_ticks) == 1)
            status = 'locked_integral' if self.locked_nm2 is not None else 'estimated'
        else:
            if not registered_view:
                self._discard_candidates()
            if estimate.status == 'estimated':
                values['ei_nm2'] = None
            status = 'ei_out_of_supported_range' if estimate.status == 'estimated' else estimate.status
        return result(status, closure, **values, **profile, averaged_force_residual_n=mean_closure,
                      centerline_span_m=float(s_vis[-1]-s_vis[0]), material_span_m=registered,
                      visible_stations_m=[float(s_vis[0]), float(s_vis[-1])],
                      visible_bins=len(s_vis), hidden_mismatch_m=hidden_mismatch,
                      estimator_ran=True, estimate_status=estimate.status,
                      centroid_drift_m=centroid_drift, median_bin_drift_m=median_bin_drift)
