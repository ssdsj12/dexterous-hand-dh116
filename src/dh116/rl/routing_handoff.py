"""Causal tabletop pickup and staged bimanual handoff for Route 1."""

from collections import deque

import numpy as np


class TerminalRegraspLock:
    """Retain a settled, stereo-supported material target through hand occlusion."""

    def __init__(self):
        self.samples = deque(maxlen=3)
        self.locked = None

    def observe(self, now, anchor, point, tangent):
        length = np.linalg.norm(tangent)
        if length < .008 or not np.isfinite([anchor, point, tangent]).all():
            return
        direction = tangent/length
        if self.samples and now <= self.samples[-1][0]:
            return
        if any(now-t > 2.80 or np.linalg.norm(anchor-a) > .005
               or np.linalg.norm(point-p) > .012 or direction@d < .96
               for t,a,p,d in self.samples):
            self.samples.clear()
        self.samples.append((now,np.copy(anchor),np.copy(point),direction))
        if len(self.samples) == 3:
            stable_anchor, stable_point, stable_direction = (
                np.median([sample[i] for sample in self.samples],axis=0) for i in (1,2,3))
            self.locked = (now,stable_anchor,stable_point,stable_direction)

    def target(self, now, anchor):
        if self.locked is None:
            return None
        stamp, stationary_anchor, point, direction = self.locked
        if now-stamp > 5.95 or np.linalg.norm(anchor-stationary_anchor) > .012:
            self.locked = None
            self.samples.clear()
            return None
        return point,direction


    def contact_stations(self, now, anchor, center, pads, station, spacing):
        target = self.target(now,anchor)
        if target is None:
            return None
        point,direction = target
        if np.linalg.norm(center-point) > .014:
            return None
        offsets = np.asarray(pads)-point
        axial = offsets@direction
        radial = offsets-axial[:,None]*direction
        if (np.linalg.norm(radial,axis=1).max() > .028
                or abs(axial.mean()) > spacing or np.ptp(axial) > .035):
            return None
        return station+axial


class TabletopPickupLock:
    """Freeze the table-plane probes after three consistent stereo observations."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sites = self.tangent = self.tick = None
        self._samples = []
        self._last_tick = -1
        self.moved_windows = 0

    def observe(self, sites, *, tick, confidence):
        if confidence < .5 or tick <= self._last_tick:
            return self.sites is not None
        sites = np.asarray(sites, dtype=float)
        if sites.shape != (2, 3) or not np.isfinite(sites).all():
            return self.sites is not None
        self._last_tick = tick
        if self.sites is not None:
            moved = np.max(np.linalg.norm(sites[:, :2] - self.sites[:, :2], axis=1)) > .014
            self.moved_windows = self.moved_windows + 1 if moved else 0
            return True
        if self._samples and np.max(np.linalg.norm(sites[:, :2] - self._samples[-1][1][:, :2], axis=1)) > .008:
            self._samples.clear()
        self._samples.append((tick, sites.copy()))
        self._samples = [(t, pair) for t, pair in self._samples if tick - t <= 24]
        if len(self._samples) < 3:
            return False
        pair = np.median([item[1] for item in self._samples], axis=0)
        tangent = pair[0] - pair[1]
        if np.linalg.norm(tangent) < .05:
            return False
        self.sites = pair
        self.tangent = tangent / np.linalg.norm(tangent)
        self.tick = tick
        return True


def retry_pickup_view_step(wrist, start, view, wrist_cap):
    """Move above the verified viewpoint before descending back to its camera height."""
    goal = wrist.copy()
    view_z = min(view[2], wrist_cap)
    xy_error = view[:2] - wrist[:2]
    if np.linalg.norm(xy_error) > .008:
        traverse_z = min(wrist_cap, max(view_z, start[2]+.055))
        if start[2] < view_z and wrist[2] < traverse_z-.003:
            goal[2] += min(.003, traverse_z-wrist[2])
        else:
            goal[:2] += np.clip(xy_error, -.003, .003)
        return goal, False
    dz = view_z - wrist[2]
    if abs(dz) > .006:
        goal[2] += np.clip(dz, -.002, .003)
        return goal, False
    return goal, True


# Measured pad separation below which commands must not queue further closure.
AIRBORNE_PINCH_GAP_FLOOR_M = .0172
AIRBORNE_PINCH_DEADBAND_N = (1.15, 2.35)
AIRBORNE_LIFT_READY_N = (1.05, 2.35)


def carry_closure_frozen(gap, loads):
    """Hold the current flexion targets in the usable force band or at the gap floor."""
    low_n, high_n = AIRBORNE_PINCH_DEADBAND_N
    return gap <= AIRBORNE_PINCH_GAP_FLOOR_M or (min(loads) >= low_n and max(loads) <= high_n)


def handoff_pinch_feedback(previous, measured):
    """Smooth ordinary carry feedback while preserving immediate safety responses."""
    measured = np.asarray(measured, dtype=float)
    if previous is None or measured.min() < .35 or measured.max() > 2.55:
        return measured
    return np.asarray(previous) + .45 * (measured - previous)


def pinch_preload_relief(gap, shrink, loads, lead, *, after_palm_contact=False):
    """Reduce queued flexion only with enough force reserve before touch."""
    if after_palm_contact or min(loads) < 1.45 or max(loads) > 2.55:
        return np.zeros(2)
    creeping = gap < .0178 and (shrink >= .00001 or gap <= .01755)
    fast_creep = gap <= .0185 and shrink >= .000045
    if not (creeping or fast_creep):
        return np.zeros(2)
    return np.clip(np.asarray(lead) - .0055, 0., .00035)


class AdmittanceFingerController:
    """Filtered force feedback with independent jaw and power-wrap channels."""

    def __init__(self):
        self.filtered_n = None

    def _feedback(self, loads, cap):
        loads = np.asarray(loads, dtype=float)
        previous = loads if self.filtered_n is None else self.filtered_n
        filtered = previous + .40*(loads-previous)
        # Only the exceptional channel bypasses filtering.
        self.filtered_n = np.where((loads > cap) | (loads < .35), loads, filtered)
        return self.filtered_n, self.filtered_n-previous

    @staticmethod
    def _compliant_target(previous, measured, step, limits, close_rad, open_rad):
        target = np.clip(previous+step, measured-open_rad, measured+close_rad)
        target = np.minimum(target, limits)
        return previous+np.clip(target-previous, -.020, .020)

    def pinch(self, previous, measured, loads, *, bounds=None, target_n=1.55, cap_n=2.85,
              oppose_weak_thumb=True):
        force, rate = self._feedback(loads, cap_n)
        step = np.clip(.0016*(target_n-force)-.0010*rate, -.0014, .0024)
        overload = np.asarray(loads) > cap_n
        step[overload] = np.minimum(step[overload], -.0012)
        result = np.array(previous, dtype=float, copy=True)
        lo_arr, hi_arr = (np.array([.255, .802]), np.array([.305, .885])) if bounds is None else (
            np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float))
        lower = np.minimum(result[1:3], lo_arr)
        result[1:3] = np.maximum(lower, self._compliant_target(
            result[1:3], measured[1:3], step, hi_arr, .024, .006))
        if oppose_weak_thumb and loads[1] >= .30 and loads[0] < .45:
            result[0] -= min(.003*(1.-loads[0]/.45), max(0., result[0]-.260))
        return result

    def power_grasp(self, previous, measured, limits, palm_n, total_n, digits):
        digits = np.asarray(digits, dtype=float)
        force, rate = self._feedback(np.r_[palm_n, digits[1:5]], np.r_[9.8, np.full(4, 2.)])
        step = np.empty(5)
        gain0, cap0 = (.0018, .0055) if palm_n < 5.5 else (.0012, .0032)
        step[0] = np.clip(gain0*(7.6-force[0])-.0008*rate[0], -.004, cap0)
        step[1:] = np.clip(.006*(.55-force[1:])-.0010*rate[1:], -.002, .0028)
        unloaded = digits[1:5] < .15
        overload = max(palm_n-9.8, total_n-13.5)
        if overload > 0.:
            step[0] = -min(.008, .0015+.0020*overload)
            step[1:] = np.where(unloaded, 0., np.minimum(step[1:], 0.))
        elif total_n < 13.5:
            step[1:] = np.where(unloaded, np.maximum(.0018, step[1:]), step[1:])
        result = np.array(previous, dtype=float, copy=True)
        result[1:] = self._compliant_target(result[1:], measured[1:], step, limits[1:], .030, .016)
        result[2:] = np.where(unloaded, np.maximum(result[2:], np.minimum(previous[2:], measured[2:])),
                              result[2:])
        return result


def handoff_lift_inhibited(slip_or_falling, grip_unsafe):
    return slip_or_falling or grip_unsafe


def measured_distal_arc(wire, right_site, *, forward=None, tracked_span=None, points_m=None):
    """Measure the optical tip fragment, bridging only the short occlusion at the grip."""
    if wire is None or not getattr(wire, 'valid', True) or wire.tip_m is None:
        return None
    points = np.asarray(wire.points_m)
    if len(points) < 5:
        return None
    ids = np.asarray(wire.segment_ids)
    tip = np.asarray(wire.tip_m)
    terminal = int(np.argmin(np.linalg.norm(points-tip, axis=1)))
    if np.linalg.norm(points[terminal]-tip) > .012:
        return None
    distance = np.linalg.norm(points-right_site, axis=1)
    if forward is None:
        # An uncalibrated caller still needs optical contact at the grip.
        anchor = int(np.argmin(distance))
        if distance[anchor] > .014 or ids[anchor] != ids[terminal]:
            return None
    else:
        axis = np.asarray(forward, dtype=float)
        norm = np.linalg.norm(axis)
        if norm < 1.e-6:
            return None
        axis = axis / norm
        if points_m is not None:
            corrected = np.asarray(points_m)
            # Correct the grasp neighborhood only. Preserve independent stereo at the tip.
            use = (np.isfinite(corrected).all(axis=1)
                   & (np.linalg.norm(corrected-points, axis=1) <= .040)
                   & (np.linalg.norm(corrected-right_site, axis=1) < .038))
            points = np.where(use[:, None], corrected, points)
        relative = points-right_site
        distance = np.linalg.norm(relative, axis=1)
        forward_distance = relative @ axis
        candidates = np.flatnonzero((ids == ids[terminal]) & (forward_distance >= -.003)
                                    & (distance <= .038))
        if not len(candidates) or (tip-right_site) @ axis < .035:
            return None
        anchor = int(candidates[np.argmin(distance[candidates])])
    start, end = sorted((anchor, terminal))
    section = points[start:end+1]
    gap = np.linalg.norm(np.diff(section, axis=0), axis=1)
    if len(gap) < 4 or np.any(ids[start:end+1] != ids[terminal]) or np.any(gap > .025):
        return None
    span = float(gap.sum() + distance[anchor] + np.linalg.norm(points[terminal]-tip))
    if tracked_span is not None and abs(tracked_span-span) > .020:
        return None
    return span

def measured_distal_tip_chord(wire, right_site, forward, *, tracked_span=None):
    """Bound the span by a bilateral optical chord when the ribbon is occluded."""
    if (not wire.tip_valid or wire.fov_clipped or wire.tip_confidence < .84
            or wire.tip_source != 'bilateral_supported_tip_landmark'
            or wire.tip_m is None or wire.tip_tangent_xyz is None):
        return None
    chord = np.asarray(wire.tip_m) - right_site
    length = float(np.linalg.norm(chord))
    if not .078 <= length <= .126:
        return None
    tangent = np.asarray(wire.tip_tangent_xyz, dtype=float)
    axis = np.asarray(forward, dtype=float)
    tangent_norm, axis_norm = np.linalg.norm(tangent), np.linalg.norm(axis)
    if tangent_norm < 1.e-6 or axis_norm < 1.e-6:
        return None
    direction = chord/length
    if (not np.isfinite(direction).all() or not np.isfinite(tangent).all()
            or not np.isfinite(axis).all()):
        return None
    if (direction @ (axis/axis_norm) < .90
            or direction @ (tangent/tangent_norm) < .90
            or (tracked_span is not None and abs(tracked_span-length) > .024)):
        return None
    return length




class AirborneStubLock:
    """Retain a measured distal arc only within the same loaded grasp."""

    def __init__(self):
        self.samples = deque(maxlen=12)
        self.clear()

    def clear(self):
        self.samples.clear()
        self.length_m = None
        self.station_m = None
        self._slip_windows = 0
        self._last_slip_tick = -1
        self._release_windows = 0
        self._last_release_tick = -1

    def observe(self, tick, length_m, *, station_m):
        if self.samples and tick <= self.samples[-1][0]:
            return
        self.samples.append((tick, float(length_m)))
        recent = [length for t, length in self.samples if 0 <= tick-t <= 12]
        if self.length_m is None:
            if len(recent) >= 3 and np.ptp(recent[-3:]) <= .012:
                self.length_m = float(np.median(recent[-3:]))
                self.station_m = station_m
        elif len(recent) >= 4:
            latest = np.asarray(recent[-4:])
            difference = latest-self.length_m
            if np.ptp(latest) <= .012 and (np.all(difference > .022) or np.all(difference < -.022)):
                self.clear()

    def observe_release(self, tick, min_load):
        if tick <= self._last_release_tick:
            return
        consecutive = self._release_windows if tick == self._last_release_tick+1 else 0
        self._release_windows = consecutive+1 if min_load < .15 else 0
        self._last_release_tick = tick
        if self._release_windows >= 4:
            self.clear()

    def retained(self, tick, *, station_m, registered=False):
        # During a registered grasp the endpoints of the reconstructed arc
        # can re-index behind the peg even when the observed stub and grip persist.
        # Actual release and corroborated changes in stub length still clear it.
        if registered:
            self._slip_windows = 0
            return self.length_m
        if self.length_m is None or tick <= self._last_slip_tick:
            return self.length_m
        if self.station_m is None and station_m is not None:
            self.station_m = station_m
        if station_m is None or abs(station_m-self.station_m) <= .025:
            self._slip_windows = 0
        else:
            previous = self._slip_windows if tick == self._last_slip_tick+1 else 0
            self._slip_windows = previous+1
        self._last_slip_tick = tick
        if self._slip_windows >= 6:
            self.clear()
        return self.length_m


def sufficient_airborne_overhang(overhang, ei):
    return overhang is not None and overhang >= (.078 if ei is not None and ei < .008 else .086)


def compact_entry_underreach(envelope, pocket, observed_arc, table_z, wire_radius_m, *,
                             sweep_m=.125, raise_into_palm=False, audit=None, link_names=None):
    """Find a clear horizontal approach and certify the separate vertical seating sweep."""
    points = np.asarray(envelope)
    allowable = float(points[:, 2].min()-table_z-.004)
    if audit is not None:
        audit.update(required_drop_mm=0., table_margin_mm=1000.*allowable, near_raise_blocked=False)
    if observed_arc is None or len(observed_arc) < 3:
        return 0.

    arc = np.asarray(observed_arc)
    steps = arc[1:] - arc[:-1]
    short = np.linalg.norm(steps, axis=1) < .018
    arc = np.concatenate((arc, arc[:-1][short] + .5 * steps[short]), axis=0)
    ahead = (points[:, 0] <= pocket[0]-.012) & (points[:, 0] >= pocket[0]-.125)
    radius = wire_radius_m + .001
    # Exact XY broad phase for both the horizontal and vertical sweeps.
    # Keep original point indices for the contact receipt.
    xy_lo = arc[:, :2].min(axis=0) - [sweep_m+radius, radius]
    xy_hi = arc[:, :2].max(axis=0) + radius
    point_ids = np.flatnonzero(ahead & ((xy_lo <= points[:, :2]) & (points[:, :2] <= xy_hi)).all(axis=1))
    points = points[point_ids]
    dx = arc[None, :, 0] - points[:, None, 0]
    dy = arc[None, :, 1] - points[:, None, 1]
    x_distance = np.maximum(0., np.maximum(-dx, dx-sweep_m))
    planar_sq = x_distance**2 + dy**2
    rows, cols = np.nonzero(planar_sq < radius**2)
    half_height = np.sqrt(radius**2 - planar_sq[rows, cols])
    dz = points[rows, 2] - arc[cols, 2]
    # Each pair excludes a downward offset interval. Points already above
    # or below the wire can pass at their original height.
    starts, ends = dz-half_height, dz+half_height
    drop = 0.
    last_pair = None
    for index in np.argsort(starts):
        if starts[index] > drop:
            break
        if ends[index] >= drop:
            last_pair = (rows[index], cols[index])
            drop = max(.003, float(ends[index])+1.e-6)
            if drop > min(.006, allowable):
                break

    if drop <= .006 and (drop == 0. or drop <= allowable) and raise_into_palm:
        final_planar_sq = dx**2 + dy**2
        radial_z = np.sqrt(np.maximum(0., radius**2-final_planar_sq))
        z = points[:, None, 2]
        intersect = ((final_planar_sq < radius**2)
                     & (arc[None, :, 2]+radial_z > z-drop)
                     & (arc[None, :, 2]-radial_z < z+.013))
        if intersect.any():
            last_pair = np.unravel_index(np.argmax(intersect), intersect.shape)
            if audit is not None:
                audit['near_raise_blocked'] = True
        else:
            return drop
    elif drop <= .006 and (drop == 0. or drop <= allowable):
        return drop

    if audit is not None:
        audit['required_drop_mm'] = 1000.*drop
        if last_pair is not None:
            i, j = last_pair
            audit['blocking_pair'] = dict(
                phase='vertical' if audit['near_raise_blocked'] else 'horizontal',
                link=None if link_names is None else str(link_names[point_ids[i]]),
                hand_point_index=int(point_ids[i]), hand_point_m=points[i].tolist(),
                arc_point_index=int(j), arc_point_m=arc[j].tolist(),
            )
    return None


EMPTY_HANDOFF_OUTBOARD_M = .065
EMPTY_HANDOFF_RISE_M = .085
EMPTY_HANDOFF_MIN_WRIST_RISE_M = .076
CAUSAL_BORE_LIGHT_CONTACT_N = .45


def empty_handoff_lift(origin, elapsed_s):
    """Move the unloaded hand outboard before lifting the retained strand."""
    retreat = float(np.clip(elapsed_s/.85, 0., 1.))
    rise = float(np.clip((elapsed_s-.85)/1.45, 0., 1.))
    retreat = EMPTY_HANDOFF_OUTBOARD_M*retreat*retreat*(3.-2.*retreat)
    rise = EMPTY_HANDOFF_RISE_M*rise*rise*(3.-2.*rise)
    return rise, np.asarray(origin)+[retreat, 0., rise]


def airborne_left_hold_target(target, measured, limit, *, palm_n, total_n, seating=False, digit_loads=None):
    """Regulate the suspended grasp with a deadband and bounded target steps."""
    updated = np.array(target, dtype=float, copy=True)
    measured = np.asarray(measured)
    limit = np.asarray(limit)
    overload = max(palm_n - 9.0, total_n - 12.0)
    if overload > 0. and total_n >= 6.:
        relief = min(.0038, .0012 + .0026*overload)
        updated[1:] = np.maximum(updated[1:] - relief, np.minimum(updated[1:], measured[1:] - .004))
    elif (palm_n < 5.2 or total_n < 9.2) and palm_n <= 9.0 and total_n <= 12.0:
        step = .0028 if seating else .0018
        # Retain finite servo authority under load without accumulating a large lead.
        lead = .022 if seating else .021
        advance = np.minimum.reduce([limit, updated + step, measured + lead])
        updated = np.maximum(updated, advance)
    if digit_loads is not None and overload <= 0. and max(digit_loads[1:], default=0.) < .10:
        # Seat the four caging fingers without tightening the already loaded thumb.
        advance = np.minimum.reduce([limit[2:], np.asarray(target)[2:] + .0015, measured[2:] + .021])
        updated[2:] = np.maximum(updated[2:], advance)
    return updated


def handoff_wire_rise(observed_rise, fk_rise, *, retained, visible_fraction, empty_right_outboard=False):
    if retained and empty_right_outboard:
        # Global visibility can be high while the supported material station
        # is occluded. Reserve pocket seating travel in the tactile FK bound.
        return max(observed_rise, fk_rise-.018)
    if retained and visible_fraction <= .20:
        return max(observed_rise, fk_rise-.003)
    return observed_rise


def handoff_lift_preload(target, limits, total, palm, table_load, *, opposing):
    if limits is None or not (.20 <= total < .65 and table_load <= .75 and (opposing or palm >= .05)):
        return target
    result = np.asarray(target).copy()
    result[1:] += np.minimum(.004, np.maximum(0., limits-result[1:]))
    return result


def opposing_power_support(contacts, measured_q, *, minimum_total_n=.65):
    if contacts['left_loaded_digits'] >= 2:
        return True
    loads = contacts.get('left_digit_loads_n', ())
    return bool(contacts['left_palm_n'] >= .15 and contacts['left_loaded_digits'] >= 1
                and contacts['left_total_n'] >= minimum_total_n and len(loads) and loads[0] >= .03
                and np.all(measured_q[:2] >= [1.16,.88]) and np.all(measured_q[2:6] >= 1.))


def causal_bore_exit_ready(*, exposure, feed, measured_feed, rim_n, right_loads, clear, visual_conflict,
                           tabletop=False):
    held = (min(right_loads) >= .08 and sum(right_loads) >= .80-1.e-12 if tabletop else min(right_loads) >= .35)
    return bool(exposure is not None and exposure >= .026 and feed >= .030 and measured_feed >= .030
                and 0. <= rim_n <= CAUSAL_BORE_LIGHT_CONTACT_N and held and clear and not visual_conflict)


class PowerEntry:
    """Separate outboard parking, lowering, straight entry and palm confirmation."""

    def __init__(self):
        self.ready = False
        self.palm_hits = deque(maxlen=3)
        self.palm_arming = False
        self.palm_weak_windows = 0
        self.palm_latched = False
        self.palm_missing_windows = 0
        self.palm_supports_closing = False
        self.cradle_geometry_windows = 0
        self.cradle_air_windows = 0
        self.cradle_tactile_confirmed = False
        self.reopen_requested = False
        self.wrap_preload_ceiling = None
        self.wrap_force_recovery_windows = 0
        self.seat_x = None
        self.seat_z = None
        self.seat_extension_m = 0.
        self.vertical_entry = False
        self.scoop_active = False
        self.low_load_windows = 0
        self.low_load_travel_m = 0.
        self.distal_overload_windows = 0
        self.extra_drop_m = 0.
        self.standby_route = None
        self.standby_route_time_s = -np.inf
        self.steady_right_windows = 0
        self.steady_right_position = None

    @staticmethod
    def standby_target(target, outside_x, *, under_wire=False, extra_drop_m=0.):
        return np.array([outside_x, target[1], target[2] - (.010 + extra_drop_m if under_wire else 0.)])

    def standby_step(self, wrist, target, outside_x, *, under_wire=False, step_m=.003):
        goal = self.standby_target(target, outside_x, under_wire=under_wire, extra_drop_m=self.extra_drop_m)
        cmd = wrist.copy()
        self.ready = False
        if abs(wrist[0] - outside_x) > .003:
            cmd[0] += np.clip(outside_x - wrist[0], -step_m, step_m)
        elif step_m > .003:
            need_y = abs(wrist[1] - goal[1]) > .003
            need_z = abs(wrist[2] - goal[2]) > .0025
            if need_y or need_z:
                if need_y:
                    cmd[1] += np.clip(goal[1] - wrist[1], -step_m, step_m)
                if need_z:
                    cmd[2] += np.clip(goal[2] - wrist[2], -step_m, step_m)
            else:
                self.ready = True
        elif abs(wrist[1] - goal[1]) > .003:
            cmd[1] += np.clip(goal[1] - wrist[1], -.003, .003)
        elif abs(wrist[2] - goal[2]) > .0025:
            cmd[2] += np.clip(goal[2] - wrist[2], -.003, .003)
        else:
            self.ready = True
        return cmd

    def remember_standby_route(self, now, *, route=None, supported=False, conflict=False):
        """Retain an already certified entry briefly when the cable leaves stereo."""
        if conflict or (self.standby_route is not None and now-self.standby_route_time_s > .35):
            self.standby_route = None
        if route is not None and not conflict:
            self.standby_route = route
        if self.standby_route is not None and supported and not conflict:
            self.standby_route_time_s = now
        return self.standby_route

    def observe_palm(self, load, *, digits=0, valid=True):
        hit = valid and load >= .08
        self.palm_supports_closing = False
        if not valid:
            self.palm_hits.clear()
            self.palm_arming = False
            self.palm_weak_windows = 0
            self.palm_latched = False
            self.palm_missing_windows = 0
            self.seat_x = self.seat_z = None
            return False
        self.palm_hits.append(hit)
        self.palm_missing_windows = self.palm_missing_windows+1 if load < .020 and digits == 0 else 0
        if not self.palm_latched:
            if self.palm_arming and load >= .03:
                self.palm_weak_windows += 1
                self.palm_latched = self.palm_weak_windows >= 2
            else:
                self.palm_arming = hit
                self.palm_weak_windows = 0
        if self.palm_missing_windows >= 3:
            self.palm_latched = False
            self.palm_hits.clear()
            self.palm_arming = False
            self.palm_weak_windows = 0
            self.seat_x = self.seat_z = None
        self.palm_supports_closing = self.palm_latched and (load >= .025 or digits > 0)
        return self.palm_latched

    def observe_cradle(self, load, *, contact_aligned, arc_aligned, valid, close_fraction, palm_n=0., digits=0):
        # Allow provisional closure, with a tactile checkpoint before full closure.
        self.cradle_geometry_windows = self.cradle_geometry_windows+1 if valid and arc_aligned else 0
        touch = valid and (palm_n >= .05 or (contact_aligned and load > .010))
        self.palm_hits.append(touch)
        if not valid:
            self.palm_latched = self.palm_supports_closing = False
            self.cradle_air_windows = 0
            self.cradle_tactile_confirmed = False
            return False
        self.cradle_tactile_confirmed |= touch
        if not self.palm_latched:
            self.palm_latched = touch or self.cradle_geometry_windows >= 2
        tactile_support = self.cradle_tactile_confirmed and (palm_n >= .015 or digits > 0)
        evidence = tactile_support or touch or (arc_aligned and not self.cradle_tactile_confirmed)
        self.palm_missing_windows = 0 if evidence else self.palm_missing_windows+1
        if self.palm_missing_windows >= 3:
            self.palm_latched = False
            self.cradle_tactile_confirmed = False
        if self.palm_latched and close_fraction >= .50 and not self.cradle_tactile_confirmed and load <= .010:
            self.cradle_air_windows += 1
            if self.cradle_air_windows >= 2:
                self.reopen_requested = True
                self.palm_latched = False
        else:
            self.cradle_air_windows = 0
        self.palm_supports_closing = (self.palm_latched and evidence and self.cradle_air_windows == 0)
        return self.palm_latched

    def scoop_curl(self, *, aligned, unloaded, safe, behind_wire=False):
        """Curl the fingers after the certified under-wire crossing or alignment."""
        if (behind_wire or self.vertical_entry) and aligned and unloaded and safe:
            self.scoop_active = True
        return .62 if self.scoop_active else 0.

    def limit_wrap_preload(self, target, measured, total, *, opposing, palm=0., thumb_reseat=False,
                           loaded_digits=None, digit_loads=None):
        if self.wrap_force_limit(palm, total):
            self.wrap_force_recovery_windows = 0
            if self.wrap_preload_ceiling is None:
                self.wrap_preload_ceiling = np.asarray(measured).copy()
        elif digit_loads is None and self.wrap_preload_ceiling is not None and not opposing:
            self.wrap_force_recovery_windows = (
                self.wrap_force_recovery_windows + 1 if palm < 1.5 and total < 2.75 else 0)
            if self.wrap_force_recovery_windows >= 3:
                self.wrap_preload_ceiling = None
        if self.wrap_preload_ceiling is None:
            if palm < .05:
                return target
            # Keep soft unloaded-air finger closing brisk until a digit loads or palm >= 0.25 N;
            # tighten command lead immediately once digits or palm carry real wrap load.
            if loaded_digits == 0 and palm < .25:
                lead = .055
            else:
                lead = .024 if palm <= 1.5 else .010 * np.clip(2.5 - palm, 0., 1.)
            limited = target.copy()
            limited[1:] = np.minimum(target[1:], np.asarray(measured)[1:] + lead)
            return limited
        if digit_loads is not None:
            digits = np.asarray(digit_loads, dtype=float)
            measured = np.asarray(measured)
            ceiling = self.wrap_preload_ceiling
            flexion = ceiling[1:]
            loaded = digits >= .15
            if palm > 3.5 or total > 5.0 or np.any(digits > 2.5):
                flexion[loaded] = np.minimum(flexion[loaded], measured[1:][loaded] - .008)
            elif palm < 2.5 and total < 4.0:
                unloaded = ~loaded
                flexion[unloaded] = np.minimum(
                    target[1:][unloaded],
                    np.minimum(measured[1:][unloaded] + .020, flexion[unloaded] + .014))
                if unloaded[0]:
                    ceiling[0] = min(target[0], measured[0] + .025, ceiling[0] + .018)
                if palm < 1.5 and total < 2.75:
                    light = loaded & (digits < .60)
                    flexion[light] = np.minimum(
                        target[1:][light], np.minimum(measured[1:][light] + .008, flexion[light] + .002))
        elif palm > 3.5:
            self.wrap_preload_ceiling[1:] = np.minimum(
                self.wrap_preload_ceiling[1:], np.asarray(measured)[1:]-.008)
        elif thumb_reseat and opposing and .10 <= palm <= .75 and .40 <= total < .85:
            # Two supported fingers can retain the cable while the thumb
            # finishes seating after an earlier force-limit event.
            self.wrap_preload_ceiling[1] = min(target[1], measured[1] + .024,
                                               self.wrap_preload_ceiling[1] + .006)
        return np.minimum(target, self.wrap_preload_ceiling)

    @staticmethod
    def wrap_force_limit(palm, total):
        return palm >= 2.5 or total >= 4.

    def wrap_motion_limited(self, palm, total):
        # Keep wrist seating paused until the flexion cap has recovered.
        return self.wrap_preload_ceiling is not None or self.wrap_force_limit(palm, total)

    def retain_caught_cable(self, contacts, *, right_lost_windows, cable_clear, opposing_support=False):
        if not cable_clear or contacts.get('table_n', 0.) > .75 or right_lost_windows <= 0:
            return False
        palm = contacts['left_palm_n']
        total = contacts['left_total_n']
        if opposing_support and total >= .35:
            return True
        physical_catch = ((palm >= .15 and contacts.get('left_loaded_digits', 0) >= 1)
                          or (total >= .35 and palm >= .10))
        retained = self.cradle_tactile_confirmed and self.palm_latched and (palm >= .05 or total >= .35)
        return bool(right_lost_windows <= 35 and (physical_catch or retained))

    @staticmethod
    def handoff_opposition_ready(total, table_load, *, opposing, cable_clear, paused, locked, caught=False):
        return bool(opposing and cable_clear and .40 <= total <= 30.
                    and table_load <= .75 and (not paused or locked or caught))

    @staticmethod
    def thumb_can_wrap(measured_q):
        return bool(np.all(np.asarray(measured_q)[2:6] >= .70))

    @property
    def close_ramp_s(self):
        return .20 if self.cradle_tactile_confirmed else .24

    @property
    def seat_limit_z(self):
        return None if self.seat_z is None else self.seat_z + .006 + self.seat_extension_m

    def handoff_dwell(self, elapsed_windows, *, supported, fingers_loaded):
        if supported:
            return elapsed_windows + 1
        if self.palm_latched and self.palm_missing_windows < 3 and fingers_loaded:
            return elapsed_windows
        return 0

    def low_load_step(self, wrist, candidate):
        """Limit one near-palm low-load continuation per approach attempt."""
        step = candidate-wrist
        distance = float(np.linalg.norm(step))
        if self.low_load_windows >= 8 or distance <= 1.e-9:
            return wrist.copy()
        self.low_load_windows += 1
        allowed = min(distance, .00075, max(0., .0028-self.low_load_travel_m))
        self.low_load_travel_m += allowed
        return wrist + step*(allowed/distance)

    def approach_step(self, wrist, target, *, digits, palm_n, under_wire=False, seating_enabled=True,
                      compact_cradle=False, fast_transit=False, diagonal_clear=False, under_drop_m=0.):
        cmd = wrist.copy()
        if palm_n >= (.05 if under_wire else .08) and seating_enabled and self.seat_x is None:
            self.seat_x = float(wrist[0])
            self.seat_z = float(wrist[2])
        if self.seat_x is not None:
            if under_wire:
                if seating_enabled and palm_n < .25 and digits < 2:
                    cmd[2] += np.clip(self.seat_limit_z - wrist[2], 0., .0012)
            elif palm_n < .27:
                stop = max(self.seat_x-.0018, target[0]-.010)
                cmd[0] += np.clip(stop-wrist[0], -.0008, 0.)
            return cmd
        gap = target-wrist
        speed = .00096 if digits else .00175 if abs(gap[0]) < .020 else .00320
        if not under_wire:
            cmd[0] += np.clip(gap[0]-.010, -speed, speed)
            cmd[1:] += np.clip(gap[1:], -.0006, .0006)
            return cmd
        low_z = target[2]-.010-self.extra_drop_m-under_drop_m
        empty_air = fast_transit and digits == 0 and palm_n < .02
        if empty_air:
            progress = np.clip((abs(gap[0])-.006)/.019, 0., 1.)
            speed = .0022 + (.011-.0022)*progress
        align_tolerance = .006 if empty_air else .0045 if compact_cradle else .002
        if self.vertical_entry or np.linalg.norm(gap[:2]) <= align_tolerance:
            self.vertical_entry = True
            if empty_air:
                cmd[:2] += np.clip(gap[:2], -.0012, .0012)
            elif compact_cradle and digits == 0:
                cmd[:2] += np.clip(gap[:2], -.0004, .0004)
            if fast_transit:
                rise_max = .0015 if digits or gap[2] <= .005 else .0030
            else:
                rise_max = .0008 if digits or gap[2] <= .004 else .002
            if seating_enabled:
                cmd[2] += np.clip(gap[2]+.003, 0., rise_max)
        elif wrist[2] > low_z + .0025 or (not empty_air and wrist[2] < low_z - .0025):
            cmd[2] += np.clip(low_z-wrist[2], -.0025, .0015)
            if empty_air and diagonal_clear and abs(gap[0]) > .030:
                cmd[0] += np.clip(gap[0], -speed, speed)
        else:
            cmd[0] += np.clip(gap[0], -speed, speed)
            lateral = .0025 if empty_air else .0006
            cmd[1] += np.clip(gap[1], -lateral, lateral)
        return cmd



def finger_scoop_clearance(points, links, wire, shift, radius_m):
    """Certify a single slow curl step while all distal noses are beyond the wire."""
    palm_side = np.asarray(wire)[0]
    wire_z = np.asarray(wire)[2]
    swept = np.asarray(points) + np.asarray(shift)
    links = np.asarray(links)
    for digit in (2, 3, 4, 5):
        distal = swept[links == f'finger{digit}3_link']
        if not len(distal) or distal[:,0].min() >= palm_side-radius_m-.002:
            return False
        crossing = abs(distal[:,0]-palm_side) <= radius_m+.004
        if crossing.any() and distal[crossing,2].max() >= wire_z-radius_m-.0025:
            return False
    return True


def peg_handoff_clearance(points, shift, pegs, *, axis=(1., 0., 0.)):
    """Return start, swept and end clearances from optical peg envelopes."""
    points = np.asarray(points, dtype=np.float64)
    shift = np.asarray(shift, dtype=np.float64)
    if not points.size or not pegs:
        return np.full((3, len(points)), np.inf)
    limits = []
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    axial_shift = float(shift @ axis)
    radial_shift = shift - axial_shift*axis
    radial_rate_sq = float(radial_shift @ radial_shift)
    total_rate_sq = float(shift @ shift)
    for peg in pegs:
        offset = points - np.asarray(peg.center_m)
        length = peg.half_length_m
        axial = np.einsum('ij,j->i',offset,axis)
        radial_sq = np.einsum('ij,ij->i',offset,offset) - axial**2
        radial_rate = np.einsum('ij,j->i',offset,radial_shift)
        def distance_sq(t):
            cap_gap = np.maximum(np.abs(axial + t*axial_shift)-length,0.)
            return radial_sq + t*(2.*radial_rate + t*radial_rate_sq) + cap_gap**2
        start = distance_sq(0.)
        finish = distance_sq(1.)
        swept = np.minimum(start,finish)
        # Check stationary points on the interior cylinder and both cap pieces.
        # Scalar quadratics avoid allocating a Cartesian cloud per candidate.
        if radial_rate_sq:
            np.minimum(swept,distance_sq(np.clip(-radial_rate/radial_rate_sq,0.,1.)),out=swept)
        if total_rate_sq:
            for cap in (-length,length):
                stationary = -(radial_rate+(axial-cap)*axial_shift)/total_rate_sq
                np.minimum(swept,distance_sq(np.clip(stationary,0.,1.)),out=swept)
                if axial_shift:
                    boundary = (cap-axial)/axial_shift
                    np.minimum(swept,distance_sq(np.clip(boundary,0.,1.)),out=swept)
        limits.append(np.sqrt(np.maximum(np.stack((start,swept,finish)),0.))-peg.radius_m)
    return np.min(limits, axis=0)


def empty_handoff_outboard(origin, wrist, points, pegs, *, axis, other_points=None,
                           table_z=.30, front_x=None, hand_bounds=None):
    """Find a measured-envelope escape that also permits the full vertical lift."""
    if not pegs:
        return None
    lift = np.array([0., 0., max(0., origin[2]+EMPTY_HANDOFF_RISE_M-wrist[2])])
    peg_y = np.mean([peg.center_m[1] for peg in pegs])
    direction = 1. if wrist[1] >= peg_y else -1.
    lateral_options = (0., .020, .035, .050)
    if other_points is not None:
        direction = 1. if wrist[1] >= np.mean(other_points,axis=0)[1] else -1.
        lateral_options = (0., .025, .035, .045)
    for outboard in (.075, .090, .105, .125):
        for lateral in lateral_options:
            for sign in (direction, -direction) if lateral else (direction,):
                goal = np.array([origin[0]+outboard, origin[1]+lateral*sign, wrist[2]])
                shift = goal-wrist
                if other_points is not None:
                    advance = np.array([shift[0],0.,0.])
                    side = shift-advance
                    constraints = dict(table_z=table_z,front_x=front_x,pegs=pegs,peg_axis=axis,
                                       separating_hands=True,separating_pegs=True)
                    if hand_bounds is None:
                        horizontal_clear = (handoff_clearance(points,other_points,advance,**constraints)
                            and handoff_clearance(points+advance,other_points,side,**constraints))
                        final_bounds = None
                    else:
                        moving, receiving = hand_bounds
                        horizontal_clear = handoff_clearance(
                            points, other_points, shift, hand_bounds=hand_bounds, **constraints,
                        ) or (
                            handoff_clearance(points, other_points, advance, hand_bounds=hand_bounds, **constraints)
                            and handoff_clearance(points + advance, other_points, side,
                                                  hand_bounds=(moving + advance, receiving), **constraints)
                        )
                        final_bounds = (moving+shift,receiving)
                    if not horizontal_clear or not handoff_clearance(
                            points+shift,other_points,np.zeros(3),table_z=table_z,front_x=front_x,
                            hand_bounds=final_bounds):
                        continue
                else:
                    start, swept, finish = peg_handoff_clearance(points,shift,pegs,axis=axis)
                    separating = ((start >= 0.) & (swept >= start-1.e-9) & (finish > start))
                    if not np.all((swept >= .025) | separating):
                        continue
                if peg_handoff_clearance(points+shift,lift,pegs,axis=axis).min() >= .045:
                    return goal
    return None


def empty_handoff_waypoint(wrist, goal):
    """Separate first in X; a diagonal pass can enter the receiving hand envelope."""
    waypoint = np.asarray(goal).copy()
    if wrist[0] < waypoint[0]-.002:
        waypoint[1] = wrist[1]
    return waypoint


def handoff_clearance(left_points, right_points, shift, *, table_z, front_x, pegs=(),
                      peg_margin_m=.025, separating_pegs=False, peg_axis=(1., 0., 0.), separating_hands=False,
                      hand_bounds=None):
    """Check a translated left link envelope against the registered workspace and right hand."""
    left_points = np.asarray(left_points)
    right_points = np.asarray(right_points)
    if not left_points.size or not right_points.size or front_x is None:
        return False
    if pegs:
        start, swept, finish = peg_handoff_clearance(left_points, shift, pegs, axis=peg_axis)
        clear = swept >= peg_margin_m
        if separating_pegs:
            clear = ((swept >= peg_margin_m)
                     | ((start >= 0.) & (swept >= start-1.e-9) & (finish > start+1.e-8)))
        if not np.all(clear):
            return False
    before = left_points.min(axis=0)
    after = before + shift
    if after[0] < front_x + .005 and after[0] <= before[0]:
        return False
    if after[2] < table_z + .003 and after[2] <= before[2]:
        return False
    if hand_bounds is None:
        moving = np.array([[before, left_points.max(axis=0)]])
        receiving = np.array([[right_points.min(axis=0), right_points.max(axis=0)]])
    else:
        moving, receiving = (np.asarray(bounds) for bounds in hand_bounds)
        if not all(bounds.size and np.isfinite(bounds).all() for bounds in (moving, receiving)):
            return False
    start_faces = hand_separation_faces(moving,receiving)
    end_faces = start_faces + np.r_[-np.asarray(shift), np.asarray(shift)]
    starts_at = start_faces.max(axis=-1)
    ends_at = end_faces.max(axis=-1)
    if separating_hands:
        # A separating plane that survives both endpoints bounds the entire
        # sweep. Maintain the closest initial pair or the ordinary margin.
        threshold = min(.008,float(starts_at.min()))
        swept_gap = np.minimum(start_faces,end_faces).max(axis=-1)
        return bool((swept_gap >= threshold-1.e-9).all())
    if hand_bounds is not None:
        return bool((np.minimum(start_faces,end_faces).max(axis=-1) >= .008).all())
    return bool(ends_at.min() >= .008 or ends_at.min() > starts_at.min()+.0001)


def hand_separation_faces(moving, receiving):
    # Signed distances along the six AABB separating faces per link pair.
    return np.concatenate((receiving[None,:,0]-moving[:,None,1],
                           moving[:,None,0]-receiving[None,:,1]),axis=-1)
