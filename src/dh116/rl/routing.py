"""Closed-loop bimanual routing expert, route planner, anchor ledger and native session runner."""

from collections import deque
from contextlib import ExitStack
from copy import copy
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache, partial
import hashlib
from itertools import permutations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
import uuid
import numpy as np
from scipy.spatial.transform import Rotation

from dh116.env.contracts import (
    JOINTS,
    PROJECT_ROOT,
    ProjectPaths,
    active_limits,
    expand,
    linea_coupl__ACTIVE as ACTIVE_JOINTS,
    runti_io__digest as digest,
    runti_io__file_sha256 as file_sha256,
    validate_runtime_execution,
    write_new,
)
from dh116.env.routing import (
    ROUTING_SCENE_VERSION,
    BoreSlotSpec,
    PegSpec,
    RoutingBoardSpec,
    build_routing_task_bundle,
    routing_board_sdf,
    measure_routing_reachability,
    ROUTING_NODE_COUNT,
    preset_routing_boards,
    verify_unused_fixture_slots_absent,
)
from dh116.hand.kinematics import (
    ANGULAR_JOINT_NAMES,
    JOINT_NAMES as WRIST_LINEAR_NAMES,
    ROTATION_CONTRACT,
    ROUTING_MOUNT_CONTRACT,
)
from dh116.physics.bore import (
    BoreSpec,
    certify_bore_sweep,
    measure_bore_threading,
    sweep_segments_against_bore,
    sweep_spatiotemporal_against_bore,
    trilinear_sdf_sample,
)


from dh116.rl.routing_bypass import BypassReleaseController, NON_PINCH_LINK_PREFIXES, new_contact_station
from dh116.rl.routing_state import ContactState
from dh116.rl.routing_mpc import Route1RimRecovery
from dh116.rl.routing_handoff import (
    AIRBORNE_LIFT_READY_N, AirborneStubLock, PowerEntry, TabletopPickupLock, carry_closure_frozen,
    compact_entry_underreach, handoff_clearance, handoff_lift_inhibited,
    finger_scoop_clearance, measured_distal_arc, measured_distal_tip_chord, retry_pickup_view_step, sufficient_airborne_overhang,
    CAUSAL_BORE_LIGHT_CONTACT_N, causal_bore_exit_ready,
    empty_handoff_lift, empty_handoff_outboard, empty_handoff_waypoint,
    hand_separation_faces, handoff_lift_preload, handoff_wire_rise, opposing_power_support, peg_handoff_clearance,
)


ROUTING_RECEIPT_SCHEMA = 'dh116-native-routing-receipt-v1'
ROUTING_PLAN_SCHEMA = 'dh116-routing-route-plan-v1'
DT_PHYSX = 1.0 / 480.0
DT_CTRL = 1.0 / 60.0
SUBSTEPS_PER_CTRL = 8
ROD_SUBSTEPS = 12
STRICT_BORE_LIMIT_M = 0.00015
PRACTICAL_BORE_LIMIT_M = 0.00125
ROUTING_PULL_EXTENSION_M = 0.026
ROUTING_FGN_DIFFUSION_POLICIES = ('diffusion', 'physics_guided_diffusion')
ROUTING_DIFFUSION_POLICIES = ('unguided_diffusion', *ROUTING_FGN_DIFFUSION_POLICIES)
ROUTING_SKILL_POLICIES = ('bc', 'dagger', 'chunk', *ROUTING_DIFFUSION_POLICIES, 'stereo')


@lru_cache(maxsize=1)
def _left_anchor_slip_limit_m() -> float:
    recipe = json.loads((PROJECT_ROOT / 'configs/tasks/routing.json').read_text())
    limit = float(recipe['acceptance_criteria']['max_left_anchor_slip_m'])
    if not 0.0 < limit <= 0.008:
        raise ValueError('invalid routing left-anchor slip limit')
    return limit

# Exact manufacturer link-frame pad offsets and live-PhysX calibrated 10mm-wire grasp pockets
LEFT_POWER_POCKET_LOCAL_M = np.array([-0.024712, -0.003116, 0.108955], dtype=np.float64)
RIGHT_PINCH_POCKET_LOCAL_M = np.array([0.030407, -0.034845, 0.124293], dtype=np.float64)
R_SEND_Y_QUAT_WXYZ = np.array([-0.4023786, -0.4238935, 0.7417301, 0.3290018], dtype=np.float64)
R_ENTRY_Y_QUAT_WXYZ = np.array([-0.0152443, -0.2893735, 0.8169597, 0.4986055], dtype=np.float64)
# Right-local wire station and tangent from the verified r22 airborne pinch.
TERMINAL_AIR_PINCH_LOCAL_M = np.array([
    [0.0286749, -0.0419239, 0.1198017],
    [0.0327739613, -0.0515401766, 0.1175050900],
])
TERMINAL_AIR_AXIS_LOCAL = np.array([
    [-0.565750, 0.395422, 0.723581],
    [-0.5331790357, 0.5114712275, 0.6738822593],
])

LINK_PAD_OFFSETS_M = {
    'left': {
        'palm': ('base_link', np.array([0.0, -0.012, 0.103], dtype=np.float64)),
        'pocket': ('base_link', LEFT_POWER_POCKET_LOCAL_M),
        'palm_surface': ('base_link', np.array([0.0, -0.015, 0.088], dtype=np.float64)),
        'thumb': ('finger14_link', np.array([0.0, -0.010, -0.032], dtype=np.float64)),
        'index': ('finger23_link', np.array([0.0, -0.010, 0.040], dtype=np.float64)),
    },
    'right': {
        'palm': ('base_link', np.array([0.0, -0.012, 0.103], dtype=np.float64)),
        'pocket': ('base_link', RIGHT_PINCH_POCKET_LOCAL_M),
        'thumb': ('finger14_link', np.array([0.0, 0.030, -0.012], dtype=np.float64)),
        'index': ('finger23_link', np.array([0.0, -0.010, 0.040], dtype=np.float64)),
    },
}

PRE_POWER_RAD = np.array([0.22, 0.18, 0.22, 0.22, 0.22, 0.22], dtype=np.float64)
TABLETOP_PRE_POWER_RAD = np.array([0.18, 0.060, 0.0296, 0.055, 0.060, 0.0296], dtype=np.float64)
TABLETOP_POWER_ENTRY_RAD = np.array([0.72, 0.48, 0.0296, 0.055, 0.060, 0.0296], dtype=np.float64)
TABLETOP_FINE_POWER_ENTRY_RAD = np.array([0.816, 0.544, 0.0296, 0.055, 0.060, 0.0296], dtype=np.float64)
# Rows correspond to the fine and coarse node spacing of the routing probes.
TABLETOP_PINCH_QUAT_WXYZ = np.array([
    [0.27009197, 0.70423326, -0.43741684, -0.48966555],
    [0.40399352, 0.70115677, -0.40327148, -0.42724763],
])
TABLETOP_PINCH_OFFSET_M = np.array([
    [0.08862310, -0.00445264, 0.11203910],
    [0.09321520, 0.02141920, 0.10450610],
])
TABLETOP_PINCH_CLOSED_RAD = np.array([
    [0.39708154, 0.02937113, 0.72271918, 0.026, 0.026, 0.026],
    [0.44546940, 0.03943490, 0.72175590, 0.026, 0.026, 0.026],
])
TABLETOP_PINCH_OPEN_RAD = TABLETOP_PINCH_CLOSED_RAD - np.array([
    [0.105, 0.006, 0.045, 0.0, 0.0, 0.0],
    [0.068, 0.013, 0.044, 0.0, 0.0, 0.0],
])
CLOSED_POWER_RAD = np.array([1.35, 1.01, 1.215, 1.215, 1.215, 1.215], dtype=np.float64)
WIDE_RELEASE_PINCH_RAD = np.array([0.850, 0.015, 0.450, 1.150, 1.150, 1.150], dtype=np.float64)
COMPACT_EXIT_HOVER_OFFSET_M = np.array([0.018, 0.0, 0.0], dtype=np.float64)
OPEN_PINCH_RAD = np.array([0.450, 0.015, 0.450, 1.150, 1.150, 1.150], dtype=np.float64)
RECV_SYM_PINCH_RAD = np.array([0.450, 0.025, 0.600, 1.150, 1.150, 1.150], dtype=np.float64)
PRE_PINCH_RAD = np.array([0.450, 0.045, 0.560, 1.150, 1.150, 1.150], dtype=np.float64)
JUST_TOUCH_PINCH_RAD = np.array([0.450, 0.115, 0.700, 1.150, 1.150, 1.150], dtype=np.float64)
CLOSED_PINCH_BASE_RAD = np.array([0.450, 0.214, 0.791, 1.150, 1.150, 1.150], dtype=np.float64)
CLOSED_PINCH_PULL_RAD = np.array([0.450, 0.228, 0.804, 1.150, 1.150, 1.150], dtype=np.float64)


def _rot_between(u_from: np.ndarray, u_to: np.ndarray, max_rad: float = 0.45) -> np.ndarray:
    u0 = np.asarray(u_from, dtype=np.float64)
    u1 = np.asarray(u_to, dtype=np.float64)
    n0, n1 = float(np.linalg.norm(u0)), float(np.linalg.norm(u1))
    if n0 < 1e-8 or n1 < 1e-8:
        return np.eye(3, dtype=np.float64)
    u0, u1 = u0 / n0, u1 / n1
    ax = np.cross(u0, u1)
    sa = float(np.linalg.norm(ax))
    ca = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    if sa < 1e-8:
        return np.eye(3, dtype=np.float64)
    ang = min(float(max_rad), math.atan2(sa, ca))
    return Rotation.from_rotvec((ax / sa) * ang).as_matrix()


def _bore_crossing_err_radial(nodes: np.ndarray, bore: BoreSpec) -> np.ndarray:
    center = np.asarray(bore.center_m, dtype=np.float64)
    frame = bore.frame
    y_rel = (nodes - center[None, :]) @ frame[:, 1]
    idx = np.flatnonzero((y_rel[:-1] <= 0.0) & (y_rel[1:] >= 0.0))
    if len(idx) == 0:
        return np.zeros(2, dtype=np.float64)
    i = int(idx[-1])
    dy = float(y_rel[i + 1] - y_rel[i])
    t = float(-y_rel[i] / dy) if abs(dy) > 1e-9 else 0.0
    p = nodes[i] + t * (nodes[i + 1] - nodes[i])
    rel = (p - center) @ frame
    return np.array([float(rel[0]), float(rel[2])], dtype=np.float64)


def _bypass_wire_clearance(nodes, radius, meshes, poses, offsets, *, separating=False):
    fractions = np.linspace(0.0, 1.0, 9, endpoint=False)
    wire = (nodes[:-1, None, :] + fractions[None, :, None] * np.diff(nodes, axis=0)[:, None, :]).reshape(-1, 3)
    wire = np.vstack((wire, nodes[-1]))
    displacements = np.linspace(0.0, 1.0, 33)[None, :, None] * offsets[:, None, :]
    fixed_link_points = wire[None, None, :, :] - displacements[:, :, None, :]
    clearance = np.full(len(offsets), np.inf)
    for mesh, pose in zip(meshes, poses, strict=True):
        rotation = _quat_wxyz_to_rotmat(pose[3:])
        points = (fixed_link_points - pose[:3]) @ rotation
        samples = trilinear_sdf_sample(mesh['values'], mesh['origin'], mesh['spacing'], points.reshape(-1, 3))
        trace = samples.reshape(len(offsets), 33, -1).min(axis=2) - radius
        if separating:
            # Before retreat, allow separation from an existing cable contact only
            # if no hand link is pushed deeper or newly intersects along the stroke.
            separating_path = np.all(trace >= np.minimum(trace[:, :1], 0.0) - 1e-9, axis=1)
            link_clearance = np.where(separating_path, trace[:, -1], -np.inf)
        else:
            link_clearance = trace.min(axis=1)
        clearance = np.minimum(clearance, link_clearance)
        if (clearance < 0.0).all():
            break
    return clearance


def _select_bypass_offset(nodes, frame, radius, meshes, poses, *, extra_offset=None, fixture_clearance=None):
    # Screen wrist translation using measured right-hand meshes and swept wire segments.
    candidates = np.array([[64., -10.], [-64., -10.], [64., 18.], [-64., 18.],
                           [64., -35.], [-64., -35.], [-45., 45.], [-32., 55.]]) * 0.001
    offsets = candidates @ frame[:, [0, 2]].T
    if extra_offset is not None:
        offsets = np.vstack((offsets, extra_offset))
    clearance = _bypass_wire_clearance(nodes, radius, meshes, poses, offsets)
    # Cap distant clearance so candidate order prefers the smaller changes.
    for i in np.argsort(-np.minimum(clearance, 0.003), kind='stable'):
        if clearance[i] < 0.0:
            break
        if fixture_clearance is None or fixture_clearance(offsets[i]) > 0.0:
            return offsets[i]
    return None


def _bypass_release_clearance(
    meshes, poses, fixtures, offset, table_z, *, trajectory=(), samples_per_leg=17,
) -> float:
    """Sample the shortest fixture clearance during one translation of the open hand."""
    minimum = math.inf
    fractions = np.linspace(0.0, 1.0, samples_per_leg)[:, None, None]
    for mesh, pose in zip(meshes, poses, strict=True):
        spacing = float(mesh['spacing'])
        grid = mesh['values']
        surface = mesh['origin'] + spacing * np.argwhere((grid <= 0.0) & (grid >= -spacing))
        if len(surface) == 0:
            return -math.inf
        world = surface @ _quat_wxyz_to_rotmat(pose[3:]).T + pose[:3]
        travel = (offset, *trajectory)
        start = np.zeros(3)
        for waypoint in travel:
            if isinstance(waypoint, tuple):
                end, pivot, rotvec = waypoint
                angles = fractions[:, 0] * rotvec
                rotations = Rotation.from_rotvec(angles).as_matrix()
                orbit = np.linalg.norm(world - pivot, axis=1).max() * np.linalg.norm(rotvec)
                cloud = (world - pivot) @ np.swapaxes(rotations, -1, -2) + pivot
            else:
                end, orbit, cloud = waypoint, 0.0, world
            moved = (cloud + start + fractions * (end - start)).reshape(-1, 3)
            hand_error = 1.75 * spacing + (np.linalg.norm(end - start) + orbit) / (2 * (samples_per_leg - 1))
            minimum = min(minimum, float(moved[:, 2].min() - table_z - hand_error))
            if minimum <= 0.0:
                return minimum
            for fixture in fixtures:
                pos, quat = fixture['static_pose']
                local = (moved - pos) @ Rotation.from_quat(quat).as_matrix()
                grid = fixture['values']
                step = float(fixture['spacing'])
                lo = np.asarray(fixture['origin'])
                hi = lo + (np.asarray(grid.shape) - 1.000002) * step
                clamped = np.clip(local, lo, hi)
                outside = np.linalg.norm(local - clamped, axis=1)
                distance = trilinear_sdf_sample(grid, lo, step, clamped)
                lower = np.where(outside > 0.0, np.maximum(outside, distance - outside), distance)
                minimum = min(minimum, float(lower.min() - hand_error - math.sqrt(3.0) * step))
                if minimum <= 0.0:
                    return minimum
            start = end
    return minimum


def _compact_peg_depth(board_front_m, peg, desired_x, wire_radius_m):
    """Reserve wire clearance at the plate and at the free peg tip."""
    base = max(board_front_m, peg.center_m[0] - peg.half_length_m)
    end = peg.center_m[0] + peg.half_length_m
    low, high = base + .018, end - max(.015, 2. * wire_radius_m)
    return float(np.clip(desired_x, min(low, high), high))


def _compact_seat_depth(board_front_m, peg, wire_radius_m):
    rootward = np.clip(.33 * peg.half_length_m, .012, .020)
    desired_x = peg.center_m[0] + .18 * peg.half_length_m - rootward
    return _compact_peg_depth(board_front_m, peg, desired_x, wire_radius_m)


def _compact_plate_floor(board_front_m, left_pads):
    # Translate the measured link envelope with the proposed wrist target.
    minimum_link_x = left_pads.get('collision_min_x_env_m')
    minimum_wrist_x = board_front_m + .025
    if minimum_link_x is not None:
        minimum_wrist_x = max(minimum_wrist_x, left_pads['base_pos'][0] +
                              board_front_m + .006 - minimum_link_x)
    return minimum_wrist_x


@dataclass(frozen=True)
class _SinglePegWaypoints:
    terminal_lift: np.ndarray
    outboard_lift: np.ndarray
    peg_over: np.ndarray
    left_seat: np.ndarray
    front_x_m: float
    short_peg: bool


def _single_peg_waypoints(board: RoutingBoardSpec, peg: PegSpec, bore: BoreSpec, radius_m: float, *,
                          board_front_m=None) -> _SinglePegWaypoints:
    """Plan the pre-thread pockets in the plate, peg and bore geometry."""
    peg_x, peg_y, peg_z = peg.center_m
    front_x = (board.board_center_m[0] + .5 * board.board_size_m[0]
               if board_front_m is None else board_front_m)
    peg_tip_x = peg_x + peg.half_length_m  # Native peg cylinders are mounted along plate +X.
    outside_x = max(front_x, peg_tip_x) + .040
    # The pocket clearances of the calibrated nominal paths, expressed from the fixtures.
    terminal_x = max(.455 + board.tabletop_x_shift_m, outside_x)
    terminal = np.array([terminal_x, peg_y - .2375, max(peg_z + .182, bore.center_m[2] + .150)])
    near_y, far_y = peg_y - .205, peg_y + .210
    if len(board.bores) > 1:
        # Keep the held section on the upstream side of the next throat.
        far_y = min(far_y, max(peg_y + .045, bore.center_m[1] - .040))
    over_z = max(peg_z + .132, bore.center_m[2] + .100, peg_z + peg.radius_m + radius_m + .095)
    outboard = np.array([[outside_x, near_y, over_z], [outside_x, far_y, over_z]])
    # Material follows the actual channel at this upstream station; keep the
    # right pocket over the usable portion of the peg rather than off its tip.
    axis = np.asarray(bore.axis_xyz)
    approach_x = bore.center_m[0] - (bore.center_m[1] - far_y) * axis[0] / max(float(axis[1]), .5)
    short = 2. * peg.half_length_m <= .15
    if short:
        left_x = _compact_seat_depth(front_x, peg, radius_m)
        right_x = _compact_peg_depth(front_x, peg, approach_x - .006, radius_m)
    else:
        left_x = _compact_peg_depth(front_x, peg, peg_x + .067379, radius_m)
        right_x = _compact_peg_depth(front_x, peg, approach_x - .009, radius_m)
    over = np.array([[left_x, near_y, over_z], [right_x, far_y, over_z]])
    seat = np.array([left_x, peg_y - .130, peg_z + peg.radius_m - .079])
    return _SinglePegWaypoints(terminal, outboard, over, seat, front_x, short)


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _rgb_terminal_station(length_m, spacing_m, observed_ei, arc_clear):
    """Plan one lattice-aligned tabletop regrasp using the causal EI estimate."""
    if observed_ei is not None and observed_ei >= .008:
        span_m = .100
    else:
        span_m = .0875 if arc_clear and observed_ei is not None else .075
    return round((length_m-span_m)/spacing_m)*spacing_m


def _route1_air_regrasp_station(length_m, spacing_m, observed_ei, arc_clear):
    """The stiffness estimate cannot authorize a long visually unsupported tail."""
    if not arc_clear or observed_ei is None:
        return round((length_m-.075)/spacing_m)*spacing_m
    return _rgb_terminal_station(length_m, spacing_m, observed_ei, arc_clear)


def _terminal_tail_station(peg, bore, wire_length_m, node_spacing_m, soft_lift_m, *, short_overhang=False):
    if short_overhang:
        # Use the rest-material grid to keep roughly 65 mm free at the gripper.
        tail_nodes = max(2, round(.065 / node_spacing_m))
        return wire_length_m - tail_nodes * node_spacing_m
    # Preserve the calibrated straight approach and add reserve for oblique or raised bores.
    displacement = np.asarray(bore.center_m) - peg.center_m
    axis = bore.frame[:, 1]
    tilt_rad = math.atan2(float(np.linalg.norm(axis[[0, 2]])), float(axis[1]))
    lateral_m = max(0., abs(float(displacement[0])) - .100)
    elevation_m = max(0., abs(float(displacement[2])) - .003)
    run_m = max(0., abs(float(displacement[1])) - .305)
    bend_m = .065 * max(0., tilt_rad - .065)
    sleeve_extra_m = max(0., bore.axial_thickness_m - .004)
    extra_m = (.18 * lateral_m + .28 * elevation_m + .14 * run_m + sleeve_extra_m
               + bend_m + .48 * soft_lift_m * _smoothstep(bend_m / .016))
    tail_m = .072 + min(.055, extra_m)
    return round((wire_length_m - tail_m) / node_spacing_m) * node_spacing_m


def _tabletop_capture_targets(wire_length_m, node_spacing_m):
    # Preserve the upstream Power station and the remaining material for the fixtures.
    # Move only the initial lifting pinch, reducing sag over the unheld tabletop span.
    return .1375 - np.clip(.15 * (wire_length_m - 1.), 0., 2. * node_spacing_m), -.0625


def _low_tabletop_capture_ready(wire_height, supported_height, palm_distance, opposing_force):
    return (wire_height >= supported_height + .017 and palm_distance <= .125 and opposing_force >= .10)


def _power_seat_phase_offset_m(previous, age, node_spacing_m, palm_n, loaded_digits):
    if palm_n < .10 or loaded_digits >= 2:
        return previous
    # Cross one solver contact cell while the palm supports the cable.
    sweep = -.5 * _smoothstep((age - .20) / .32) + _smoothstep((age - .55) / .50)
    return node_spacing_m * sweep


def _left_feed_follow_gain(slip_m, fixture_gap_m):
    slip_pressure = _smoothstep((slip_m - .0045) / .0025)
    short_span_pressure = .45 * _smoothstep((.245 - fixture_gap_m) / .105)
    return 1.0 - .40 * max(slip_pressure, short_span_pressure)


def _soft_pull_lift_target(soft_lift_m, work_clearance_m):
    if soft_lift_m <= 0.0:
        return 0.0
    return min(.025, .015 + soft_lift_m, max(0.0, .034 - work_clearance_m))


def _quat_wxyz_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(rot).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def _coaxial_send_rot(forward: np.ndarray) -> np.ndarray:
    """Right-hand base_link world rotation aligning local [-1, 0, 0] wire axis with bore forward."""
    r_y = _quat_wxyz_to_rotmat(R_SEND_Y_QUAT_WXYZ)
    u0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u1 = np.asarray(forward, dtype=np.float64)
    u1 = u1 / max(float(np.linalg.norm(u1)), 1e-12)
    axis = np.cross(u0, u1)
    sin_a = float(np.linalg.norm(axis))
    cos_a = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    if sin_a < 1e-8:
        if cos_a > 0.0:
            return r_y
        return Rotation.from_rotvec(np.array([0.0, 0.0, math.pi])).as_matrix() @ r_y
    rotvec = (axis / sin_a) * math.atan2(sin_a, cos_a)
    return Rotation.from_rotvec(rotvec).as_matrix() @ r_y


def _coaxial_entry_rot(forward: np.ndarray) -> np.ndarray:
    """Collision-free bore-entry rotation (-62 deg spin around pinch squeezing normal, ulnar side upstream)."""
    r_e = _quat_wxyz_to_rotmat(R_ENTRY_Y_QUAT_WXYZ)
    u0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u1 = np.asarray(forward, dtype=np.float64)
    u1 = u1 / max(float(np.linalg.norm(u1)), 1e-12)
    axis = np.cross(u0, u1)
    sin_a = float(np.linalg.norm(axis))
    cos_a = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    if sin_a < 1e-8:
        if cos_a > 0.0:
            return r_e
        return Rotation.from_rotvec(np.array([0.0, 0.0, math.pi])).as_matrix() @ r_e
    rotvec = (axis / sin_a) * math.atan2(sin_a, cos_a)
    return Rotation.from_rotvec(rotvec).as_matrix() @ r_e


def _intrinsic_xyz_from_world_rot(r_anchor: np.ndarray, r_world: np.ndarray) -> np.ndarray:
    """Exact intrinsic XYZ Euler angles (roll, pitch, yaw) s.t. r_world = r_anchor @ Rx @ Ry @ Rz."""
    r_rel = r_anchor.T @ r_world
    angles = Rotation.from_matrix(r_rel).as_euler('XYZ', degrees=False)
    lim = min(1.42, float(ROTATION_CONTRACT['angle_limit_rad']) - 0.05)
    return np.clip(angles, -lim, lim)


@dataclass(frozen=True)
class RoutingSubgoal:
    """Explicit routing subgoal contract per Spec Section IV."""

    fixture_id: str
    fixture_kind: str
    board_pose: tuple[float, ...]
    center_xyz_m: tuple[float, float, float]
    peg_pass_side: str | None
    bore_axis_xyz: tuple[float, float, float] | None
    exit_dir_xyz: tuple[float, float, float] | None
    entry_region: dict
    receive_region: dict | None
    required_material_length_m: float
    allowed_regrasp: bool
    tolerances: dict
    deadline: float


def plan_board_route(
    board_spec: RoutingBoardSpec,
    *,
    anchor_xyz_m: tuple[float, float, float] = (0.542, -0.0625, 0.5745),
    wire_length_m: float = 1.0,
    wire_radius_m: float = 0.005,
    anchor_station_m: float = 0.434,
) -> dict:
    """Generate optimal fixture route via geometry graph + subset DP, cross-validated by enumeration."""
    anchor = np.asarray(anchor_xyz_m, dtype=np.float64)
    board_pose = (
        (*board_spec.board_center_m, 1.0, 0.0, 0.0, 0.0)
        if board_spec.board_center_m is not None
        else (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    )

    nodes_meta = []
    for peg in board_spec.pegs:
        c = np.asarray(peg.center_m, dtype=np.float64)
        s_sign = 1.0 if peg.pass_side == 'above' else -1.0
        offset_z = s_sign * (peg.radius_m + wire_radius_m + 0.004)
        entry_pt = c + np.array([0.045, -0.025, offset_z])
        exit_pt = c + np.array([0.045, +0.025, offset_z])
        arc_allowance = 0.35 * math.pi * (peg.radius_m + wire_radius_m) + 0.050
        nodes_meta.append({
            'id': peg.slot,
            'kind': 'peg',
            'spec': peg,
            'center': c,
            'entry_pt': entry_pt,
            'exit_pt': exit_pt,
            'internal_length_m': arc_allowance,
            'peg_pass_side': peg.pass_side,
            'bore_axis_xyz': None,
            'exit_dir_xyz': None,
        })

    for b_slot in board_spec.bores:
        bore = b_slot.bore
        c = np.asarray(bore.center_m, dtype=np.float64)
        axis = bore.frame[:, 1].copy()
        entry_pt = c - 0.015 * axis
        exit_pt = c + 0.032 * axis
        internal_len = float(bore.axial_thickness_m + 0.047)
        nodes_meta.append({
            'id': b_slot.slot,
            'kind': 'bore',
            'spec': bore,
            'center': c,
            'entry_pt': entry_pt,
            'exit_pt': exit_pt,
            'internal_length_m': internal_len,
            'inner_radius_m': bore.inner_radius_m,
            'peg_pass_side': None,
            'bore_axis_xyz': tuple(float(v) for v in axis),
            'exit_dir_xyz': tuple(float(v) for v in axis),
        })

    m = len(nodes_meta)
    if m == 0:
        return {
            'schema': ROUTING_PLAN_SCHEMA,
            'board': board_spec.name,
            'visited_order': [],
            'dp_cost': 0.0,
            'enumeration_cost': 0.0,
            'dp_matches_enumeration': True,
            'required_total_material_m': 0.0,
            'available_span_m': round(wire_length_m - anchor_station_m, 6),
            'feasible': True,
            'subgoals': [],
        }

    def transition_cost(prev_exit: np.ndarray, prev_dir: np.ndarray | None, item: dict) -> tuple[float, np.ndarray]:
        span_vec = item['entry_pt'] - prev_exit
        dist = float(np.linalg.norm(span_vec))
        backtrack_y = max(0.0, float(prev_exit[1] - item['entry_pt'][1]))
        turn_pen = 0.0
        cur_dir = (item['exit_pt'] - prev_exit)
        cur_norm = float(np.linalg.norm(cur_dir))
        cur_unit = cur_dir / max(cur_norm, 1e-9)
        if prev_dir is not None:
            cos_th = float(np.clip(np.dot(prev_dir, cur_unit), -1.0, 1.0))
            turn_pen = 0.025 * (1.0 - cos_th)
        # Terminal bore naturally prefers being visited after intermediate pegs if Y is larger
        cost = dist + item['internal_length_m'] + 0.45 * backtrack_y + turn_pen
        return cost, cur_unit

    # 1. Subset DP (Held-Karp with state (mask, last_idx))
    # Note: to ensure DP and permutation enumeration optimize the EXACT Markovian pairwise cost,
    # define pairwise edge cost depending solely on (u, v) and start->v!
    start_cost = np.zeros(m, dtype=np.float64)
    for i in range(m):
        c_val, _ = transition_cost(anchor, None, nodes_meta[i])
        start_cost[i] = c_val

    pair_cost = np.zeros((m, m), dtype=np.float64)
    for u in range(m):
        u_dir = nodes_meta[u]['exit_pt'] - nodes_meta[u]['entry_pt']
        u_dir = u_dir / max(float(np.linalg.norm(u_dir)), 1e-9)
        for v in range(m):
            if u == v:
                continue
            c_val, _ = transition_cost(nodes_meta[u]['exit_pt'], u_dir, nodes_meta[v])
            pair_cost[u, v] = c_val

    dp = {}
    parent = {}
    for i in range(m):
        mask = 1 << i
        dp[(mask, i)] = float(start_cost[i])
        parent[(mask, i)] = -1

    for mask in range(1, 1 << m):
        for u in range(m):
            if not (mask & (1 << u)) or (mask, u) not in dp:
                continue
            base_c = dp[(mask, u)]
            for v in range(m):
                if mask & (1 << v):
                    continue
                nmask = mask | (1 << v)
                cand = base_c + float(pair_cost[u, v])
                if (nmask, v) not in dp or cand < dp[(nmask, v)] - 1e-12:
                    dp[(nmask, v)] = cand
                    parent[(nmask, v)] = u

    full_mask = (1 << m) - 1
    best_last = min(range(m), key=lambda u: dp[(full_mask, u)])
    dp_best_cost = dp[(full_mask, best_last)]
    dp_order_idx = []
    cur_mask, cur_u = full_mask, best_last
    while cur_u != -1:
        dp_order_idx.append(cur_u)
        prev_u = parent[(cur_mask, cur_u)]
        cur_mask ^= (1 << cur_u)
        cur_u = prev_u
    dp_order_idx.reverse()

    # 2. Exact Enumeration cross-validation for small fixture counts (m <= 7)
    enum_best_cost = None
    enum_order_idx = None
    if m <= 7:
        for perm in permutations(range(m)):
            total_c = float(start_cost[perm[0]])
            for k in range(len(perm) - 1):
                total_c += float(pair_cost[perm[k], perm[k + 1]])
            if enum_best_cost is None or total_c < enum_best_cost - 1e-12:
                enum_best_cost = total_c
                enum_order_idx = list(perm)

    matches_enum = True if enum_best_cost is None else (
        dp_order_idx == enum_order_idx and abs(dp_best_cost - enum_best_cost) <= 1e-9
    )

    subgoals = []
    cum_material = 0.0
    prev_pt = anchor.copy()
    elapsed_deadline = 12.0
    for idx in dp_order_idx:
        item = nodes_meta[idx]
        span_len = float(np.linalg.norm(item['entry_pt'] - prev_pt))
        cum_material += span_len + item['internal_length_m']
        prev_pt = item['exit_pt'].copy()
        is_bore = item['kind'] == 'bore'
        elapsed_deadline += 12.0 if is_bore else 6.0
        subgoals.append(RoutingSubgoal(
            fixture_id=item['id'],
            fixture_kind=item['kind'],
            board_pose=tuple(round(float(x), 6) for x in board_pose),
            center_xyz_m=tuple(round(float(x), 6) for x in item['center']),
            peg_pass_side=item['peg_pass_side'],
            bore_axis_xyz=None if item['bore_axis_xyz'] is None else tuple(round(x, 6) for x in item['bore_axis_xyz']),
            exit_dir_xyz=None if item['exit_dir_xyz'] is None else tuple(round(x, 6) for x in item['exit_dir_xyz']),
            entry_region={
                'center_xyz_m': [round(float(x), 6) for x in item['entry_pt']],
                'radius_m': 0.012 if is_bore else 0.025,
            },
            receive_region=None if not is_bore else {
                'center_xyz_m': [round(float(x), 6) for x in item['exit_pt']],
                'radius_m': 0.018,
            },
            required_material_length_m=round(cum_material, 6),
            allowed_regrasp=bool(is_bore),
            tolerances={
                'max_penetration_m': 0.00015,
                'min_pulled_extension_m': 0.026 if is_bore else 0.0,
                'min_hold_s': 0.5 if is_bore else 0.2,
                'radial_clearance_m': round(item['inner_radius_m'] - wire_radius_m, 6) if is_bore else 0.004,
            },
            deadline=round(elapsed_deadline, 3),
        ))

    avail_span = float(wire_length_m - anchor_station_m)
    return {
        'schema': ROUTING_PLAN_SCHEMA,
        'board': board_spec.name,
        'visited_order': [nodes_meta[i]['id'] for i in dp_order_idx],
        'dp_cost': round(dp_best_cost, 6),
        'enumeration_cost': None if enum_best_cost is None else round(enum_best_cost, 6),
        'enumeration_order': None if enum_order_idx is None else [nodes_meta[i]['id'] for i in enum_order_idx],
        'dp_matches_enumeration': bool(matches_enum),
        'required_total_material_m': round(cum_material, 6),
        'available_span_m': round(avail_span, 6),
        'slack_margin_m': round(avail_span - cum_material, 6),
        'feasible': bool(cum_material <= avail_span + 0.05),
        'subgoals': [asdict(sg) for sg in subgoals],
    }


@dataclass
class RoutingAnchorLedger:
    """Explicit staged anchor & handoff ledger preserving left-load proof and station history."""

    env_id: int
    left_station_m: float | None = None
    right_station_m: float | None = None
    planned_release_active: bool = False
    pending_release_kind: str | None = None
    pending_release_time_s: float | None = None
    pending_pre_right_station_m: float | None = None
    pending_exposed_at_release_m: float | None = None
    min_left_force_during_release_n: float = float('inf')
    handoff_events: list[dict] = field(default_factory=list)
    rollback_or_slip_events: list[dict] = field(default_factory=list)
    unplanned_anchor_losses: int = 0
    left_reference_s_m: float | None = None
    left_hand_reference_point_m: np.ndarray | None = None
    current_left_anchor_slip_m: float = 0.0
    max_left_anchor_slip_m: float = 0.0
    left_anchor_slip_sum_m: float = 0.0
    left_anchor_slip_samples: int = 0
    left_anchor_slip_exceeded: bool = False
    max_right_regrasp_station_error_m: float | None = None
    max_tip_rollback_m: float = 0.0

    def observe_left_material(self, nodes, rest_material_s, base_pos, base_rot, *, load_n: float) -> float | None:
        """Track and return the material station crossing the original hand-fixed anchor."""
        if self.left_station_m is None or load_n < 0.15:
            return None
        if self.left_reference_s_m is None:
            station = float(np.clip(self.left_station_m, 0.0, rest_material_s[-1]))
            reference = np.array([np.interp(station, rest_material_s, coord) for coord in nodes.T])
            self.left_reference_s_m = station
            self.left_hand_reference_point_m = base_rot.T @ (reference - base_pos)
        reference = base_pos + base_rot @ self.left_hand_reference_point_m
        station, _, _ = polyline_nearest_station(
            nodes, reference, rest_material_s=rest_material_s,
            s_min=self.left_reference_s_m - 0.075, s_max=self.left_reference_s_m + 0.075,
        )
        slip = abs(station - self.left_reference_s_m)
        self.current_left_anchor_slip_m = slip
        self.max_left_anchor_slip_m = max(self.max_left_anchor_slip_m, slip)
        self.left_anchor_slip_sum_m += slip
        self.left_anchor_slip_samples += 1
        self.left_anchor_slip_exceeded |= slip > _left_anchor_slip_limit_m()
        return station

    def set_initial_anchors(self, left_station_m: float, right_station_m: float):
        self.left_station_m = float(left_station_m)
        self.right_station_m = float(right_station_m)
        self.current_left_anchor_slip_m = 0.0
        self.left_reference_s_m = None
        self.left_hand_reference_point_m = None

    def begin_planned_release(
        self,
        *,
        kind: str,
        sim_time_s: float,
        left_force_n: float,
        exposed_m: float | None = None,
    ):
        if left_force_n < 0.15:
            self.unplanned_anchor_losses += 1
            raise ValueError(f'cannot begin planned right release without left Power load ({left_force_n:.3f} N)')
        self.planned_release_active = True
        self.pending_release_kind = str(kind)
        self.pending_release_time_s = round(float(sim_time_s), 5)
        self.pending_pre_right_station_m = None if self.right_station_m is None else round(float(self.right_station_m), 5)
        self.pending_exposed_at_release_m = None if exposed_m is None else round(float(exposed_m), 5)
        self.min_left_force_during_release_n = float(left_force_n)
        self.right_station_m = None

    def update_during_release(self, *, sim_time_s: float, left_force_n: float, current_exposed_m: float | None = None):
        if not self.planned_release_active:
            return
        self.min_left_force_during_release_n = min(self.min_left_force_during_release_n, float(left_force_n))
        if self.pending_exposed_at_release_m is not None and current_exposed_m is not None:
            self.max_tip_rollback_m = max(self.max_tip_rollback_m,
                                          self.pending_exposed_at_release_m - current_exposed_m)
        if (
            self.pending_exposed_at_release_m is not None
            and current_exposed_m is not None
            and self.pending_exposed_at_release_m - current_exposed_m > 0.0025
        ):
            # Log first significant rollback event during bypass/receive
            if not self.rollback_or_slip_events or (sim_time_s - self.rollback_or_slip_events[-1]['sim_time_s'] > 0.25):
                self.rollback_or_slip_events.append({
                    'event': 'tip_rollback_during_handoff',
                    'sim_time_s': round(float(sim_time_s), 5),
                    'rollback_m': round(float(self.pending_exposed_at_release_m - current_exposed_m), 5),
                })

    def commit_new_right_anchor(
        self,
        *,
        sim_time_s: float,
        new_right_station_m: float,
        left_station_m: float,
        left_force_n: float,
        bilateral_contact: bool,
        exposed_m: float | None = None,
        require_non_retracted: bool = False,
        target_station_m: float | None = None,
    ) -> dict:
        if not self.planned_release_active:
            raise ValueError('commit_new_right_anchor requires an active planned release')
        self.min_left_force_during_release_n = min(self.min_left_force_during_release_n, float(left_force_n))
        if self.min_left_force_during_release_n < 0.10:
            raise ValueError('left hand lost load during right-hand handoff')
        if not bilateral_contact:
            raise ValueError('bilateral thumb+index contact required to commit new right anchor')
        if require_non_retracted and (exposed_m is None or exposed_m <= 0.0):
            raise ValueError('wire retracted out of bore before exit anchor commit')

        rollback = 0.0
        if self.pending_exposed_at_release_m is not None and exposed_m is not None:
            rollback = max(0.0, float(self.pending_exposed_at_release_m - exposed_m))

        error = None if target_station_m is None else abs(new_right_station_m - target_station_m)
        if error is not None:
            self.max_right_regrasp_station_error_m = max(self.max_right_regrasp_station_error_m or 0.0, error)
        record = {
            'target_right_station_m': target_station_m, 'right_station_error_m': error,
            'kind': self.pending_release_kind,
            'release_time_s': self.pending_release_time_s,
            'reacquire_time_s': round(float(sim_time_s), 5),
            'pre_right_station_m': self.pending_pre_right_station_m,
            'post_right_station_m': round(float(new_right_station_m), 5),
            'left_station_m': round(float(left_station_m), 5),
            'min_left_power_force_n': round(float(self.min_left_force_during_release_n), 4),
            'exposed_at_release_m': self.pending_exposed_at_release_m,
            'exposed_at_reacquire_m': None if exposed_m is None else round(float(exposed_m), 5),
            'tip_rollback_m': round(rollback, 5),
            'bilateral_contact_verified': True,
        }
        self.handoff_events.append(record)
        self.left_station_m = float(left_station_m)
        self.right_station_m = float(new_right_station_m)
        self.planned_release_active = False
        self.pending_release_kind = None
        return record


def polyline_material_xyz(nodes: np.ndarray, s_query: float, wire_length_m: float = 1.0) -> np.ndarray:
    v = len(nodes)
    s_grid = np.linspace(0.0, wire_length_m, v)
    sq = float(np.clip(s_query, 0.0, wire_length_m))
    return np.array([np.interp(sq, s_grid, nodes[:, d]) for d in range(3)], dtype=np.float64)


def polyline_nearest_station(
    nodes: np.ndarray,
    point_xyz: np.ndarray,
    *,
    wire_length_m: float = 1.0,
    s_min: float = 0.0,
    s_max: float | None = None,
    rest_material_s: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray]:
    s_grid = np.linspace(0.0, wire_length_m, len(nodes)) if rest_material_s is None else rest_material_s
    if s_max is None:
        s_max = float(s_grid[-1])
    p0 = nodes[:-1]
    p1 = nodes[1:]
    seg = p1 - p0
    seg_len2 = np.maximum(np.sum(seg * seg, axis=1), 1e-12)
    t = np.clip(np.sum((point_xyz[None, :] - p0) * seg, axis=1) / seg_len2, 0.0, 1.0)
    s_cand = s_grid[:-1] + t * (s_grid[1:] - s_grid[:-1])
    proj = p0 + t[:, None] * seg
    dists = np.linalg.norm(proj - point_xyz[None, :], axis=1)
    valid = (s_cand >= s_min - 1e-6) & (s_cand <= s_max + 1e-6)
    if valid.any():
        dists = np.where(valid, dists, np.inf)
    idx = int(np.argmin(dists))
    return float(s_cand[idx]), float(dists[idx]), proj[idx].copy()


def _route1_optical_peg_side(wire, peg, radius_m):
    """Observe the peg-plane crossing only within a connected stereo fragment."""
    if not wire.valid or wire.confidence < .55:
        return None
    points = np.asarray(wire.points_m)
    if len(points) < 2:
        return None
    tags = np.asarray(wire.segment_ids)
    center = np.asarray(peg.center_m)
    rel = points-center
    edge = np.diff(rel, axis=0)
    crossing = (np.signbit(rel[:-1,1]) != np.signbit(rel[1:,1])) & (tags[:-1] == tags[1:])
    ids = np.flatnonzero(crossing & (np.linalg.norm(edge, axis=1) <= .035))
    if not len(ids):
        return None
    plane = rel[ids] - edge[ids]*(rel[ids,1]/edge[ids,1])[:,None]
    axial = abs(plane[:,0]) <= peg.half_length_m-.8*radius_m
    if not axial.any():
        return None
    direction = 1. if peg.pass_side == 'above' else -1.
    height = direction*plane[axial,2]
    if np.all(height >= peg.radius_m+.65*radius_m-.0015):
        return True
    if np.all(height < -.008):
        return False
    return None


def check_peg_compliance(nodes: np.ndarray, peg: PegSpec, wire_radius_m: float = 0.005) -> dict:
    """Evaluate whether the wire crosses peg Y within its axial length and on the required Z side."""
    c = np.asarray(peg.center_m, dtype=np.float64)
    y_rel = nodes[:, 1] - c[1]
    crossings = np.flatnonzero((y_rel[:-1] < 0.0) & (y_rel[1:] >= 0.0))
    if len(crossings) == 0:
        return {
            'slot': peg.slot,
            'passed': False,
            'reason': 'no_y_crossing',
            'crossing_xyz_m': None,
            'wrap_deflection_deg': 0.0,
        }
    # Take the primary active-span crossing
    i = int(crossings[-1])
    denom = float(y_rel[i + 1] - y_rel[i])
    frac = float(-y_rel[i] / denom) if abs(denom) > 1e-12 else 0.0
    p_cross = nodes[i] + frac * (nodes[i + 1] - nodes[i])

    depth_margin = (peg.half_length_m - 0.8 * wire_radius_m) - abs(float(p_cross[0] - c[0]))
    side_sign = 1.0 if peg.pass_side == 'above' else -1.0
    side_clearance = side_sign * float(p_cross[2] - c[2]) - (peg.radius_m + 0.65 * wire_radius_m)

    # Measure local wrap deflection angle across +/- 75 mm around the peg crossing
    i_pre = max(0, i - 3)
    i_post = min(len(nodes) - 1, i + 4)
    v_in = p_cross - nodes[i_pre]
    v_out = nodes[i_post] - p_cross
    n_in = float(np.linalg.norm(v_in))
    n_out = float(np.linalg.norm(v_out))
    wrap_deg = 0.0
    if n_in > 1e-6 and n_out > 1e-6:
        cos_a = float(np.clip(np.dot(v_in / n_in, v_out / n_out), -1.0, 1.0))
        wrap_deg = math.degrees(math.acos(cos_a))

    passed = bool(depth_margin >= 0.0 and side_clearance >= -0.0015)
    return {
        'slot': peg.slot,
        'required_side': peg.pass_side,
        'passed': passed,
        'depth_margin_m': round(float(depth_margin), 5),
        'side_margin_m': round(float(side_clearance), 5),
        'crossing_xyz_m': [round(float(v), 5) for v in p_cross],
        'wrap_deflection_deg': round(float(wrap_deg), 2),
    }


def compute_hand_pad_sites_world(link_pose_wxyz_lane: np.ndarray, body_names: tuple[str, ...]) -> dict:
    """Compute exact world positions of palm, thumb, index and pinch midpoint from live PhysX links."""
    out = {}
    for s_idx, side in enumerate(('left', 'right')):
        side_dict = {}
        for pad_key, (b_name, local_off) in LINK_PAD_OFFSETS_M[side].items():
            b_idx = body_names.index(b_name)
            pose = link_pose_wxyz_lane[s_idx, b_idx]
            rot = _quat_wxyz_to_rotmat(pose[3:7])
            side_dict[pad_key] = pose[:3] + rot @ local_off
        side_dict['pinch_mid'] = 0.5 * (side_dict['thumb'] + side_dict['index'])
        b0 = body_names.index('base_link')
        side_dict['base_pos'] = link_pose_wxyz_lane[s_idx, b0, :3].copy()
        side_dict['base_quat_wxyz'] = link_pose_wxyz_lane[s_idx, b0, 3:7].copy()
        side_dict['base_rot'] = _quat_wxyz_to_rotmat(side_dict['base_quat_wxyz'])
        out[side] = side_dict
    return out


def summarize_lane_contacts(
    capture: dict,
    mesh_names: tuple[str, ...],
    num_envs: int,
    node_count: int,
    wire_length_m: float,
    *,
    include_release_normal: bool = False,
    include_contact_details: bool = False,
    rest_material_s: np.ndarray | None = None,
) -> list[dict]:
    """Extract exact per-lane finger pad loads, contact material stations, and fixture loads from DeformX."""
    s_grid = np.linspace(0.0, wire_length_m, node_count)
    env_ids = capture['env_ids'].detach().cpu().numpy()
    indices = capture['indices'].detach().cpu().numpy()
    nf = (capture['normal_force'].detach().cpu().numpy() / float(ROD_SUBSTEPS))
    normals = capture['vectors'][:, 3:6].detach().cpu().numpy() if include_release_normal or include_contact_details else None

    mesh_to_idx = {name: i for i, name in enumerate(mesh_names)}
    out = []
    for lane in range(num_envs):
        mask = env_ids == lane
        lane_nodes = indices[mask, 1]
        lane_meshes = indices[mask, 2]
        lane_nf = np.maximum(nf[mask], 0.0)
        material = s_grid if rest_material_s is None else rest_material_s[lane]

        def group_force_and_station(names_sub: tuple[str, ...]) -> tuple[float, float | None]:
            slots = [mesh_to_idx[n] for n in names_sub if n in mesh_to_idx]
            if not slots or len(lane_nf) == 0:
                return 0.0, None
            m_sel = np.isin(lane_meshes, slots)
            total = float(lane_nf[m_sel].sum())
            if total <= 1e-6:
                return 0.0, None
            st = float(np.average(material[lane_nodes[m_sel]], weights=lane_nf[m_sel]))
            return total, st

        right_thumb = ('right.finger14_link', 'right.finger13_link', 'right.finger12_link')
        right_index = ('right.finger23_link', 'right.finger22_link', 'right.finger21_link')
        r_thumb_n, r_thumb_s = group_force_and_station(right_thumb)
        r_index_n, r_index_s = group_force_and_station(right_index)
        right_other = tuple(n for n in mesh_names if n.startswith('right.') and n not in right_thumb + right_index)
        r_other_n, _ = group_force_and_station(right_other)
        thumb_normal = None
        if normals is not None and r_thumb_n > 1e-6:
            rows = np.isin(lane_meshes, [mesh_to_idx[name] for name in right_thumb if name in mesh_to_idx])
            weighted_normal = lane_nf[rows] @ normals[mask][rows]
            magnitude = float(np.linalg.norm(weighted_normal))
            if magnitude > 1e-6:
                thumb_normal = (weighted_normal / magnitude).tolist()
        residual_contact = None
        if normals is not None and r_other_n > 1e-6:
            other_rows = np.isin(lane_meshes, [mesh_to_idx[name] for name in right_other])
            loads_by_mesh = np.bincount(lane_meshes[other_rows], weights=lane_nf[other_rows], minlength=len(mesh_names))
            slot = int(loads_by_mesh.argmax())
            rows = lane_meshes == slot
            weighted_normal = lane_nf[rows] @ normals[mask][rows]
            magnitude = float(np.linalg.norm(weighted_normal))
            if magnitude > 1e-6:
                residual_contact = {
                    'mesh': mesh_names[slot],
                    'node': int(lane_nodes[rows][lane_nf[rows].argmax()]),
                    'mesh_load_n': float(loads_by_mesh[slot]),
                    'normal_on_wire_world': (weighted_normal / magnitude).tolist(),
                }

        left_digit_groups = (
            ('left.finger14_link', 'left.finger13_link', 'left.finger12_link'),
            ('left.finger23_link', 'left.finger22_link', 'left.finger21_link'),
            ('left.finger33_link', 'left.finger32_link', 'left.finger31_link'),
            ('left.finger43_link', 'left.finger42_link', 'left.finger41_link'),
            ('left.finger53_link', 'left.finger52_link', 'left.finger51_link'),
        )
        left_digit_loads = [group_force_and_station(g)[0] for g in left_digit_groups]
        right_digit_groups = tuple(tuple(name.replace('left.', 'right.') for name in group)
                                   for group in left_digit_groups)
        right_digit_loads = (r_thumb_n, r_index_n, *(group_force_and_station(group)[0]
                                                   for group in right_digit_groups[2:]))
        right_palm_n, _ = group_force_and_station(('right.base_link',))
        contact_details = {}
        if include_contact_details:
            for side, groups in (('left', left_digit_groups), ('right', right_digit_groups)):
                pad_groups = (*groups, (side + '.base_link',))
                for pad, group in zip(('thumb', 'index', 'middle', 'ring', 'little', 'palm'), pad_groups, strict=True):
                    rows = np.isin(lane_meshes, [mesh_to_idx[name] for name in group if name in mesh_to_idx])
                    if not rows.any() or lane_nf[rows].sum() <= 1e-6:
                        continue
                    weighted = lane_nf[rows] @ normals[mask][rows]
                    magnitude = float(np.linalg.norm(weighted))
                    slot = int(lane_meshes[rows][lane_nf[rows].argmax()])
                    contact_details[f'{side}.{pad}'] = {
                        'link': mesh_names[slot],
                        'normal': (weighted / magnitude).tolist() if magnitude > 1e-6 else None,
                    }
        left_palm_n, left_palm_s = group_force_and_station(('left.base_link',))
        all_left_names = tuple(n for n in mesh_names if n.startswith('left.'))
        left_total_n, left_mean_s = group_force_and_station(all_left_names)
        left_loaded_digits = sum(1 for v in left_digit_loads if v >= 0.03)

        table_n, _ = group_force_and_station(('table',))
        table_rows = (lane_meshes == mesh_to_idx.get('table', -1)) & (lane_nf > 0.0)
        table_material_loads = tuple(zip(material[lane_nodes[table_rows]], lane_nf[table_rows], strict=True))
        fixture_loads = {}
        for f_slot in ('pegboard', 'peg_0', 'peg_1', 'peg_2', 'bore_0', 'bore_1'):
            if f_slot in mesh_to_idx:
                fn, _ = group_force_and_station((f_slot,))
                fixture_loads[f_slot] = fn

        out.append({
            'right_thumb_n': r_thumb_n,
            'right_thumb_station_m': r_thumb_s,
            'right_thumb_normal_on_wire_world': thumb_normal,
            'right_index_n': r_index_n,
            'right_index_station_m': r_index_s,
            'right_other_n': r_other_n,
            'right_digit_loads_n': right_digit_loads,
            'right_palm_n': right_palm_n,
            'contact_details': contact_details,
            'right_residual_contact': residual_contact,
            'left_total_n': left_total_n,
            'left_palm_n': left_palm_n,
            'left_station_m': left_mean_s if left_mean_s is not None else left_palm_s,
            'left_loaded_digits': left_loaded_digits,
            'left_digit_loads_n': tuple(left_digit_loads),
            'table_n': table_n,
            'table_material_loads': table_material_loads,
            'fixture_loads_n': fixture_loads,
        })
    return out


def _sdk_pull_table_loads(capture, table_mesh_id, rest_material_s, lanes):
    """Bind each table reaction to its own lane and material node."""
    rows = capture['indices'][:, 2] == table_mesh_id
    owners = capture['env_ids'][rows].cpu().numpy()
    nodes = capture['indices'][rows, 1].cpu().numpy()
    forces = np.maximum(capture['normal_force'][rows].cpu().numpy(), 0.0) / ROD_SUBSTEPS
    stations = rest_material_s[owners, nodes]
    return {
        lane: tuple(zip(stations[owners == lane], forces[owners == lane], strict=True))
        for lane in lanes
    }


def _tabletop_pull_clearances(
    heights: np.ndarray, material_s: np.ndarray, anchor_s: float, surface_z: float,
) -> tuple[float, float | None]:
    """Minimum cable surface height above the table on either side of the material anchor."""
    split = int(np.searchsorted(material_s, anchor_s))
    anchor_z = float(np.interp(anchor_s, material_s, heights))
    work_z = min(anchor_z, float(heights[split:].min()))
    tail_z = min(anchor_z, float(heights[:split].min())) if split else None
    return work_z - surface_z, None if tail_z is None else tail_z - surface_z


def _routing_path_length(pockets: np.ndarray, waypoint: np.ndarray | None) -> float:
    if waypoint is None:
        return float(np.linalg.norm(pockets[1] - pockets[0]))
    return float(np.linalg.norm(pockets - waypoint, axis=1).sum())


def _fit_routing_material_span(
    pockets: np.ndarray, span_m: float, waypoint: np.ndarray | None = None, *,
    move_right_first: bool = False, reserve_m: float = .012,
) -> np.ndarray:
    """Preserve at least 12 mm for bending and support between held stations."""
    limit_m = max(0.05, span_m) - np.clip(reserve_m, .012, .038)
    fitted = pockets.copy()
    distance_m = _routing_path_length(fitted, waypoint)
    if distance_m <= limit_m:
        return fitted
    order = (1, 0) if move_right_first else (0, 1)
    if waypoint is None:
        moving, fixed = (fitted[i] for i in order)
        delta = moving - fixed
        transverse_sq = delta[0] ** 2 + delta[2] ** 2
        if transverse_sq <= limit_m ** 2:
            moving[1] = fixed[1] + math.copysign(math.sqrt(limit_m ** 2 - transverse_sq), delta[1])
        else:
            moving[:] = fixed + delta * (limit_m / distance_m)
        return fitted

    # Spend upstream or downstream travel first without crossing the peg plane.
    for index in order:
        delta = fitted[index] - waypoint
        leg_budget = max(0.0, limit_m - np.linalg.norm(fitted[1 - index] - waypoint))
        transverse_sq = delta[0] ** 2 + delta[2] ** 2
        setback_m = min(0.065 if index == 0 else 0.030, limit_m / 4.0)
        axial_m = math.sqrt(max(setback_m ** 2, leg_budget ** 2 - transverse_sq))
        fitted[index, 1] = waypoint[1] + math.copysign(min(abs(delta[1]), axial_m), delta[1])
    remaining_m = _routing_path_length(fitted, waypoint)
    if remaining_m > limit_m + 1e-12:
        fitted = waypoint + (fitted - waypoint) * (limit_m / remaining_m)
    return fitted


def _peg_span_waypoint(
    pockets: np.ndarray, peg: PegSpec, wire_radius_m: float, *, engagement: float,
) -> np.ndarray | None:
    """Bring the peg surface into the held path as the observed cable seats."""
    left, right = pockets
    x, y, z = peg.center_m
    if engagement <= 0.0 or not left[1] < y < right[1]:
        return None
    cross = left + (right - left) * ((y - left[1]) / (right[1] - left[1]))
    outside_m = max(0.0, abs(cross[0] - x) - peg.half_length_m)
    if outside_m >= 0.040:
        return None
    surface_z = z + (peg.radius_m + wire_radius_m) * (1.0 if peg.pass_side == 'above' else -1.0)
    cross[2] += engagement * _smoothstep(1.0 - outside_m / 0.040) * (surface_z - cross[2])
    return cross


def classify_routing_completion(
    *, task_completed, physical_failure, required_pegs, required_bores, peg_retained, peg_contact_windows,
    bore_threaded, bore_held_extension_m, left_slip_samples, left_slip_exceeded, peak_bore_m,
    work_table_n, work_clearance_mm,
):
    """Record fixture completion and the legacy audit as separate qualifications."""
    failures = []
    if not task_completed or physical_failure is not None:
        failures.append(physical_failure or 'route_incomplete')
    if any(not peg_retained.get(slot, False) for slot in required_pegs):
        failures.append('peg_not_routed_or_retained')
    if any(not bore_threaded.get(slot, False)
           or bore_held_extension_m.get(slot, 0.) < ROUTING_PULL_EXTENSION_M for slot in required_bores):
        failures.append('bore_not_threaded_or_pulled')
    if not math.isfinite(peak_bore_m) or not 0. <= peak_bore_m <= PRACTICAL_BORE_LIMIT_M:
        failures.append('practical_bore_interference')
    strict_failures = failures.copy()
    if any(not peg_contact_windows.get(slot, 0) for slot in required_pegs):
        strict_failures.append('peg_contact_unverified')
    if not left_slip_samples:
        strict_failures.append('left_anchor_slip_unverified')
    elif left_slip_exceeded:
        strict_failures.append('left_anchor_slip_exceeded')
    if peak_bore_m > STRICT_BORE_LIMIT_M:
        strict_failures.append('bore_penetration_exceeded_0p15mm')
    if work_table_n is not None and (work_table_n > 0. or work_clearance_mm is None or work_clearance_mm <= 0.):
        strict_failures.append('working_wire_not_clear_of_table_during_pull')
    return {
        'practical_pass': not failures, 'practical_failures': failures,
        'diagnostic_strict_pass': not strict_failures, 'diagnostic_strict_failures': strict_failures,
    }


class SingleLaneRoutingExpert:
    """Closed-loop state machine for one environment lane (tabletop or airborne start)."""

    def __init__(
        self,
        env_id: int,
        board_spec: RoutingBoardSpec,
        route_plan: dict,
        *,
        start_mode: str,
        wire_length_m: float,
        wire_radius_m: float,
        anchor_poses_wxyz: np.ndarray,
        initial_q_active: np.ndarray,
        origin_xyz: np.ndarray,
        right_meshes: tuple[dict, ...] = (),
        segment_contact: bool = False,
        bypass_fixtures: tuple[dict, ...] = (),
        anchor_squeeze: bool = False,
        soft_wire_lift_m: float = 0.0,
        handoff_reserve_m: float = 0.0,
        routing_gate_mode: str = 'strict',
    ):
        self.env_id = int(env_id)
        self.board_spec = board_spec
        self.route_plan = route_plan
        self.start_mode = start_mode
        self.wire_length_m = float(wire_length_m)
        self.wire_radius_m = float(wire_radius_m)
        self.origin_xyz = np.asarray(origin_xyz, dtype=np.float64)
        self.native_table_top_z = 0.300
        self.table_top_z = self.native_table_top_z
        self.right_meshes = right_meshes
        self.bypass_fixtures = bypass_fixtures
        self.segment_contact = segment_contact
        self.anchor_squeeze = anchor_squeeze
        self.soft_wire_lift_m = float(soft_wire_lift_m)
        self.handoff_reserve_m = float(handoff_reserve_m)
        if routing_gate_mode not in ('strict', 'practical'):
            raise ValueError('unknown routing gate mode')
        self.routing_gate_mode = routing_gate_mode
        self.practical = routing_gate_mode == 'practical'
        self.bore_limit_m = PRACTICAL_BORE_LIMIT_M if self.practical else STRICT_BORE_LIMIT_M
        self.held_extension_by_bore_m = {}
        self.send_handoff_gate_failures = {}
        self.send_approach_by_bore = {}
        self.left_feed_direction = None
        self.cooperative_motion = {}
        self.last_cooperative_window = None
        self.guided_best_tip_axial_m = -math.inf
        self.guided_no_progress_windows = 0
        self.guided_owned_stage = None

        self.pegs_by_id = {p.slot: p for p in board_spec.pegs}
        self.bores_by_id = {b.slot: b.bore for b in board_spec.bores}
        self.subgoals = route_plan['subgoals']
        self.subgoal_idx = 0
        self.multibore_relay = len(self.bores_by_id) > 1 and board_spec.name != 'slalom_three_guided'

        self.anchor_pos = anchor_poses_wxyz[:, :3].copy()
        self.anchor_rot = np.stack([_quat_wxyz_to_rotmat(anchor_poses_wxyz[s, 3:7]) for s in range(2)], axis=0)

        self.cmd_pos = self.anchor_pos.copy()
        self.cmd_rot = self.anchor_rot.copy()
        self.cmd_q = initial_q_active.copy()

        self.ledger = RoutingAnchorLedger(env_id=self.env_id)
        self.rgb_control = False
        self.rgb_route1 = False
        self.rgb_guide_enabled = True
        self.rgb_pre_release_s = 0.
        self.rgb_pre_release_active = False
        self.rgb_last_send_sweep_certified = False
        self.rgb_handoff_peg_axis = (1., 0., 0.)
        self.rgb_empty_handoff_goal = None
        self.rgb_send_start_axial_m = None
        self.rgb_send_contact_pivot = None
        self.rgb_bore_continuation_m = None
        self.rgb_causal_exit_m = None
        self.rgb_causal_release = False
        self.rgb_guide_evidence = None
        self.rgb_left_guide = _RgbGuidePush()
        self.rgb_rim_recovery = Route1RimRecovery()
        self.rgb_requires_ei = False
        self.rgb_ei_probe_only = False
        self.rgb_ei_nm2 = None
        self.rgb_ei_audit = {'status': 'waiting_for_suspended_distal_span', 'ei_nm2': None}
        self.rgb_table_pickup = None
        self.rgb_pickup_lock = TabletopPickupLock()
        self.rgb_power_entry = PowerEntry()
        self.rgb_handoff_backoff_m = .160
        self.rgb_airborne_grip_blend = 0.
        self.rgb_airborne_grip_windows = 0
        self.rgb_grip_low_windows = 0
        self.rgb_grip_recent_loads = deque(maxlen=6)
        self.rgb_grip_recent_gaps = deque(maxlen=7)
        self.rgb_grip_pause = False
        self.rgb_grip_material_stations = (None, None)
        self.rgb_grip_motion_inhibit = False
        self.rgb_grip_load_dropping = False
        self.rgb_grip_closure_frozen = False
        self.rgb_thumb_opposition_delta_rad = 0.
        self.rgb_grip_pause_windows = 0
        self.rgb_grip_station = None
        self.rgb_grip_slip_windows = 0
        self.rgb_pickup_clear_pose = None
        self.rgb_retry_arrived_s = None
        self.rgb_retry_audit = {}
        self.rgb_wrap_arc = None
        self.rgb_terminal_station_m = None
        self.rgb_terminal_arc_clear = False
        self.rgb_air_arc_evidence = None
        self.rgb_air_peg_observation = None
        self.rgb_air_regrasp_plan = None
        self.rgb_air_regrasp_pivot = None
        self.rgb_initial_air_pivot = None
        self.rgb_air_stub_observation = None
        self.rgb_air_regrasp_close_q = None
        self.rgb_retry_camera_clear = False
        self.rgb_hold_probe = False
        self.rgb_hold_probe_windows = 0
        self.rgb_hold_probe_station_m = None
        self.rgb_lift_cap_m = .100
        self.rgb_lift_cap_windows = 0
        self.rgb_handoff_gates = {}
        self.rgb_table_pickup_time_s = -math.inf
        self.rgb_pickup_view = None
        self.rgb_pickup_wrist_goal = None
        self.rgb_aperture_scale = 1.
        self.rgb_descend_s = None
        self.rgb_unilateral_windows = 0
        self.rgb_micro_before = (None, None)
        self.rgb_pickup_audit = dict(
            retries=0, recenters=0, micro_lift_attempts=0, micro_lift_passes=0, micro_lift_recoveries=0,
            visual_uncertain=0, max_pre_grasp_gap_mm=0., descent_gap_mm=[], left_wrap_retries=0, rejections={},
        )
        self.rgb_pinch_correction = np.zeros(3)
        self.rgb_pickup_pad_z = None
        self.rgb_lift_m = 0.
        self.rgb_lift_load_n = 0.
        self.rgb_verified_carry = None
        self.rgb_carry_origin = None
        self.rgb_carry_started_s = None
        self.rgb_wrap_position = None
        self.rgb_wrap_first_contact = None
        self.rgb_wrap_wire_target = None
        self.rgb_wrap_visual_point = None
        self.rgb_wrap_registered_offset = None
        self.rgb_wrap_visual_s = None
        self.rgb_wrap_right_trim = np.zeros(3)
        self.rgb_wrap_phase = 0
        self.rgb_wrap_lower_s = None
        self.rgb_direct_send = False
        self.rgb_visual_control_stage = None
        self.rgb_send_rebase_pending = False
        self.rgb_send_hold_q = None
        self.rgb_air_peg_hold_q = None
        self.rgb_board_front_x = None
        self.rgb_wrap_cradle_arc = None
        self.rgb_wrap_retry_z_m = 0.
        self.rgb_air_stub_lock = AirborneStubLock()
        self.rgb_air_stub_station_m = None
        self.rgb_air_stub_inconsistent_windows = 0
        self.rgb_air_anchor_epoch = 0
        self.rgb_world_alignment = None
        self.rgb_world_contacts = {}
        self.rgb_peg_negative_evidence = {}
        self.rgb_audit_anchor = RoutingAnchorLedger(env_id=self.env_id)
        self.rgb_pull_reference = None
        self.rgb_pull_count = 0
        self.rgb_true_extension = 0.
        self.rgb_held_extension_by_bore = {}
        self.control_peg_compliance = {}
        self.control_bore_metrics = {}
        self.rest_material_s: np.ndarray | None = None
        self.physical_bore_metrics: dict[str, dict] = {}
        self.crossing_events: list[dict] = []
        self.peg_retention_windows = self.peg_compliant_windows = 0
        self.receive_station_target_m: float | None = None
        self.completed_pegs: list[str] = []
        self.completed_bores: list[str] = []

        self.stage = 'airborne_stabilize' if start_mode == 'airborne' else 'pickup_descend'
        self.stage_enter_s = 0.0
        self.events: dict[str, float] = {self.stage: 0.0}
        self.dwell = 0
        self.done = False
        self.success = False
        self.failure_reason: str | None = None

        # Cached stage reference geometry
        self.stage_origin_pos = self.anchor_pos.copy()
        self.stage_origin_rot = self.anchor_rot.copy()
        self.frozen_pad_offset: np.ndarray | None = None
        self.right_pinch_close_rad = CLOSED_PINCH_BASE_RAD.copy()
        self.left_anchor_hold_pos: np.ndarray | None = None
        self.table_pickup_wire_point: np.ndarray | None = None
        self.table_pickup_left_probe: np.ndarray | None = None
        self.table_pickup_anchor: tuple[float, np.ndarray] | None = None
        self.table_pickup_peak_lift_m = 0.0
        self.table_pickup_left_station = 0.0
        self.table_power_close_s = 0.0
        self.table_power_seat_offset_m = 0.0
        self.table_power_locked = False
        self.left_hold_rad = CLOSED_POWER_RAD.copy()
        self.left_hold_digits: np.ndarray | None = None
        self.left_hold_limit_rad: np.ndarray | None = None
        self.left_anchor_squeeze_updates = 0
        self.left_whole_lift_squeeze_updates = 0
        self.compact_peg_stage = {}
        self.left_anchor_squeeze_first_update: dict | None = None
        self.left_anchor_squeeze_max_force_n: float | None = None
        self.left_anchor_first_slip_exceedance: dict | None = None
        self.left_anchor_slip_by_stage_mm: dict[str, float] = {}
        self.material_span_by_stage: dict[str, dict] = {}
        self.terminal_close_s = 0.0
        self.terminal_airborne_pinch: bool | None = None
        self.terminal_approach_s = 0.0
        self.terminal_airborne_clearance_peak_m: float | None = None
        self.terminal_airborne_seat_z_m: float | None = None
        self.terminal_airborne_angle_error_rad: float | None = None
        self.tabletop_right_pivot: np.ndarray | None = None
        self.air_regrasp_pivots: np.ndarray | None = None
        self.send_base_rot: np.ndarray | None = None
        self.send_staged = False
        self.send_tip_aligned_s: float | None = None
        self.receive_seat_s = 0.0
        self.receive_contact_trim_s = 0.0
        self.table_wrap_right_point: np.ndarray | None = None
        self.table_handoff_origin_z: float | None = None
        self.table_handoff_right_origin: np.ndarray | None = None
        self.table_handoff_lift_m = 0.0
        self.table_handoff_physical_lift_m = None
        self.table_handoff_score_origin_z = None
        self.rgb_handoff_anchor_live = False
        self.rgb_handoff_pocket_origin_z = None
        self.rgb_handoff_visible_fraction = 1.0

        # Bore threading state
        self.feed_origin_local: np.ndarray | None = None
        self.feed_insertion_m = 0.0
        self.send_retreating = False
        self.send_peg_lower_s: float | None = None
        self.send_peg_tangent_ref: np.ndarray | None = None
        self.peg_transfer_pause: dict | None = None
        self.peg_send_best: dict | None = None
        self.send_rim_target_m: float | None = None
        self.send_rim_backing_off = False
        self.send_rim_bind_windows = 0
        self.send_rim_pose: tuple[np.ndarray, np.ndarray, float] | None = None
        self.send_rim_resume_s: float | None = None
        self.peg_send_thumb_trim_rad = 0.0
        self.radial_integral = np.zeros(2, dtype=np.float64)
        self.send_rot_vec = np.zeros(3, dtype=np.float64)
        self.send_l_trim_radial = np.zeros(2, dtype=np.float64)
        self.send_r_pocket_cmd: np.ndarray | None = None
        self.send_l_pocket_cmd: np.ndarray | None = None
        self.send_rot_cmd: np.ndarray | None = None
        self.bypass_start_pocket: np.ndarray | None = None
        self.bypass_start_rot: np.ndarray | None = None
        self.bypass_release = BypassReleaseController()
        self.bypass_guided_ready = False
        self.bypass_unclamped_s: float | None = None
        self.bypass_thumb_opening = False
        self.bypass_palm_relief_s: float | None = None
        self.bypass_min_residual: dict | None = None
        self.bypass_normal_stroke: dict | None = None
        self.bypass_first_full_unload: dict | None = None
        self.bypass_contact_state: dict | None = None
        self.bypass_thumb_relief_start_s: float | None = None
        self.bypass_separation_motion: dict | None = None
        self.bypass_feed_recovery_m = 0.0
        self.bypass_last_clearance_check_s = -math.inf
        self.terminal_departure_clearance_m: float | None = None
        self.bypass_extra_index_opening = False
        self.bypass_backoff_start_s: float | None = None
        self.bypass_from_guided_compact = False
        self.bypass_escape_start: np.ndarray | None = None
        self.bypass_escape_offset: np.ndarray | None = None
        self.bypass_escape_lift_offset: np.ndarray | None = None
        self.locked_recv_pkt: np.ndarray | None = None
        self.pull_trim_radial = np.zeros(2, dtype=np.float64)
        self.pull_trim_left = np.zeros(2, dtype=np.float64)
        self.pull_work_lift_m = 0.0
        self.peg_tail_pitch_rad = 0.0
        self.exposed_at_release_m: float | None = None
        self.exposed_before_pull_m: float | None = None
        self.material_before_pull_m: float | None = None
        self.pull_station_m: float | None = None
        self.pull_pad_offset_w: np.ndarray | None = None
        self.pull_axis_w: np.ndarray | None = None

        # Diagnostic accumulators
        self.peak_exposed_m = 0.0
        self.pulled_extension_m = 0.0
        self.max_held_pull_s = 0.0
        self.pull_table_window_violation = False
        self.pull_table_audit = {
            'sdk_samples': 0, 'control_samples': 0,
            'peak_full_table_n': 0.0, 'peak_working_table_n': 0.0, 'peak_free_tail_table_n': 0.0,
            'min_working_clearance_mm': None, 'min_free_tail_clearance_mm': None,
        }
        self.min_bypass_clearance_m = float('inf')
        self.peak_bore_penetration_m = 0.0
        self.peak_bore_node_penetration_m = 0.0
        self.peak_bore_sdk_penetration_m = 0.0
        self.sdk_bore_samples = 0
        self.previous_sdk_nodes: np.ndarray | None = None
        self.peak_bore_conservative_upper_m = 0.0
        self.peak_bore_spatiotemporal_m = 0.0
        self.bore_sdk_first_exceedance: dict | None = None
        self.bore_sdk_worst_exceedance: dict | None = None
        self.airborne_table_support_seen = False
        self.peg_seat_start_s: float | None = None
        self.peg_span_right_station_m: float | None = None
        self.peg_seat_trim_m = 0.0
        self.peg_tail_lift_m = 0.0
        self.peg_seat_grip: dict | None = None
        self.peg_seat_scan_s = 0.0
        self.peg_left_pivot: np.ndarray | None = None
        self.peg_contact_windows: dict[str, int] = {p.slot: 0 for p in board_spec.pegs}
        self.peg_compliance_latest: dict[str, dict] = {}
        self.recovery_attempts: list[dict] = []
        self.bypass_recovery_events: list[dict] = []
        self.max_recoveries = 2
        self.pinch_lost_windows = 0

    def _retry_rgb_pickup(self, now, pads, reason):
        self.rgb_pickup_audit['rejections'][reason] = self.rgb_pickup_audit['rejections'].get(reason, 0) + 1
        if self.rgb_pickup_audit['retries'] >= 2:
            self.failure_reason, self.done = reason, True
            return
        self.rgb_pickup_audit['retries'] += 1
        if self.rgb_route1:
            self.rgb_pickup_lock.reset()
            self.rgb_retry_camera_clear = False
            self.rgb_retry_arrived_s = None
            self.rgb_retry_audit = {}
            self.rgb_table_pickup = None
            self.rgb_table_pickup_time_s = -math.inf
        self._enter('pickup_retry', now, pads)
        self.rgb_retry_view_s = now + (.45 if self.rgb_route1 and self.rgb_pickup_clear_pose is not None else .30)

    def _route1_hold_for_handoff(self, now, contacts, right):
        age = now - self.rgb_carry_started_s
        loads = (contacts['right_thumb_n'], contacts['right_index_n'])
        gap = float(np.linalg.norm(right['thumb'] - right['index']))
        history = self.rgb_grip_recent_gaps
        history.append(gap)
        shrinking = len(history) == history.maxlen and history[0] - gap > .00022
        recent_loads = self.rgb_grip_recent_loads
        recent_loads.append(min(loads))
        dropping = len(recent_loads) == recent_loads.maxlen and recent_loads[0]-recent_loads[-1] > .12
        minimum = 1.80 if self.rgb_grip_low_windows >= 4 else 1.55
        underloaded = min(loads) < minimum and max(loads) < 2.20
        self.rgb_grip_low_windows = self.rgb_grip_low_windows + 1 if underloaded and not shrinking else 0
        stations = (contacts.get('right_thumb_station_m'), contacts.get('right_index_station_m'))
        self.rgb_grip_material_stations = stations
        if all(station is not None for station in stations) and abs(stations[0]-stations[1]) <= .026:
            station = .5 * (stations[0]+stations[1])
            if self.rgb_grip_station is None:
                self.rgb_grip_station = station
            unsettled = min(loads) < 1.15 and abs(station-self.rgb_grip_station) > .013
            self.rgb_grip_slip_windows = self.rgb_grip_slip_windows + 1 if unsettled else 0
            if min(loads) >= 1.55:
                self.rgb_grip_station = station
        else:
            self.rgb_grip_slip_windows = 0
        self.rgb_grip_motion_inhibit = (self.rgb_grip_slip_windows >= 3
                                        or min(loads) < .35 or max(loads) > 2.55)
        self.rgb_grip_load_dropping = dropping
        # A weak single sample while the pads are still closing is not a
        # reason to queue more travel ahead of the measured 17.20 mm floor.
        near_floor_closing = (gap <= .0180 and len(history) == history.maxlen
                              and history[0] - gap >= .00005)
        self.rgb_grip_closure_frozen = (carry_closure_frozen(gap, loads) or (shrinking and dropping)
                                        or near_floor_closing)
        self.rgb_grip_pause = (shrinking and dropping) or self.rgb_grip_slip_windows >= 3
        before = self.right_pinch_close_rad
        self.right_pinch_close_rad = _rgb_verified_carry_q(
            before, self.rgb_verified_carry, loads, age, handoff=True, overforce_n=2.55,
            freeze_closing=self.rgb_grip_closure_frozen,
        )
        # Static PD tracking error can keep squeezing even a frozen target.
        # Unwind queued PD lead slowly under bilateral load. Small gaps
        # need less residual preload, even when the command was already frozen.
        palm_contact = (self.stage == 'airborne_power_wrap' and
                        (self.rgb_power_entry.cradle_tactile_confirmed or contacts.get('left_palm_n', 0.) >= .05))
        if (not palm_contact and self.rgb_grip_closure_frozen and min(loads) >= 1.30 and max(loads) <= 2.55
                and len(history) == history.maxlen and history[0] - gap >= .000045):
            measured_q = right['active_q_rad'][1:3]
            pressure = np.clip((.0182-gap)/.0004, 0., 1.)
            excess = np.maximum(0., before[1:3] - measured_q - (.004-.002*pressure))
            relief = (.00030+.00020*pressure) * np.clip((min(loads)-1.10)/.15, 0., 1.)
            self.right_pinch_close_rad[1:3] -= np.minimum(excess, relief)
        self.rgb_thumb_opposition_delta_rad = float(self.right_pinch_close_rad[0]-before[0])
        self.rgb_grip_pause_windows = self.rgb_grip_pause_windows + 1 if self.rgb_grip_pause else 0
        self.cmd_q[1] = self.right_pinch_close_rad.copy()

    def _route1_left_entry(self, pads, target):
        left = pads['left']
        wrist = left['base_pos']
        shift = target - wrist
        if np.linalg.norm(shift) > 1.e-7:
            if not handoff_clearance(
                left['entry_points'], pads['right']['entry_points'], shift,
                table_z=self.table_top_z, front_x=self.rgb_board_front_x,
            ):
                key = 'left_entry_clearance_holds'
                self.rgb_pickup_audit[key] = self.rgb_pickup_audit.get(key, 0) + 1
                return wrist.copy()
        return target

    def _rgb_pickup_step(self, now, pads, pads_env, contacts, profile):
        age = now - self.stage_enter_s
        right = pads_env['right']
        right_start = self.stage_origin_pos[1] - self.origin_xyz
        loads = (contacts['right_thumb_n'], contacts['right_index_n'])
        gap = np.linalg.norm(right['thumb'] - right['index'])
        opened = _rgb_pickup_open_q(profile, self.rgb_aperture_scale)
        closed = TABLETOP_PINCH_CLOSED_RAD[profile]
        self.cmd_q[0] = TABLETOP_PRE_POWER_RAD.copy()
        self.cmd_pos[0] = self.stage_origin_pos[0] - self.origin_xyz

        if self.stage == 'pickup_retry':
            self.cmd_q[1] = opened
            self.cmd_pos[1] = right_start + (np.array([.035, 0., .055]) if self.rgb_route1
                                             else np.array([0., 0., .040])) * _smoothstep((age - .04) / .26)
            at_view = age >= .32
            retry_limit = .85
            if self.rgb_route1 and self.rgb_pickup_clear_pose is not None:
                wrist_cap = self.table_top_z + .115 + right['base_pos'][2] - right['pinch_mid'][2]
                self.cmd_pos[1], at_view = retry_pickup_view_step(
                    right['base_pos'], right_start, self.rgb_pickup_clear_pose, wrist_cap)
                retry_limit = 1.15
            self.rgb_retry_camera_clear = at_view
            if at_view and self.rgb_retry_arrived_s is None:
                self.rgb_retry_arrived_s = now
            arrival = self.rgb_retry_arrived_s
            settle_age = None if arrival is None else now-arrival
            self.rgb_retry_audit = dict(
                at_clear_view=at_view, transit_elapsed_s=age if arrival is None else arrival-self.stage_enter_s,
                acquisition_elapsed_s=settle_age, acquisition_budget_s=.55,
                view_transit_budget_s=retry_limit, right_pad_height_m=float(right['pinch_mid'][2]-self.table_top_z),
            )
            if at_view and self.rgb_table_pickup_time_s >= self.rgb_retry_view_s:
                self._enter('pickup_descend', now, pads)
            elif (arrival is None and age >= retry_limit) or (settle_age is not None and settle_age >= .55):
                self.failure_reason, self.done = 'pickup_retry_no_fresh_wire', True
            return

        if self.stage == 'pickup_tactile_recenter':
            self.cmd_q[1] = _rgb_pickup_open_q(profile, .78)
            self.cmd_pos[1] = right_start + [0., 0., .009*_smoothstep(age/.17)]
            if (self.rgb_recenter_open_s is None and age >= .17 and gap >= .021
                    and max(loads) < .15):
                self.rgb_recenter_open_s = now
            if self.rgb_recenter_open_s is not None:
                moving_s = now - self.rgb_recenter_open_s
                self.cmd_pos[1] += _smoothstep(moving_s / .22) * self.rgb_recenter_delta
                if moving_s >= .24:
                    self.rgb_pickup_wrist_goal = self.cmd_pos[1].copy()
                    self._enter('pickup_tactile_close', now, pads)
            elif age >= .70:
                self._retry_rgb_pickup(now, pads, 'pickup_recenter_aperture_not_clear')
            return

        if self.stage == 'pickup_micro_lift_verify':
            self.cmd_pos[1] = right_start + [0., 0., .025 * _smoothstep(age / .45)]
            self.right_pinch_close_rad = _rgb_verified_carry_q(
                self.right_pinch_close_rad, self.right_pinch_close_rad, loads, age,
            )
            self.cmd_q[1] = self.right_pinch_close_rad.copy()
            clear = min(right['thumb'][2], right['index'][2]) >= self.table_top_z + .020
            self.dwell = self.dwell + 1 if clear and min(loads) >= .35 else 0
            observation = self.rgb_pickup_view
            after = observation[2] if observation is not None and observation[0] >= self.stage_enter_s + .30 else (None, None)
            verdict = _rgb_micro_lift_gate(
                right, self.table_top_z, self.dwell, self.rgb_micro_before, after,
                low_force_capture=.35 <= min(loads) and max(loads) <= 2.65,
            )
            if verdict == 'empty_pad_gap' or (age >= .88 and verdict not in ('verified', 'visual_uncertain')):
                self._retry_rgb_pickup(now, pads, verdict)
            elif age >= .45 and verdict in ('verified', 'visual_uncertain'):
                self.rgb_pickup_audit['micro_lift_passes'] += 1
                self.rgb_pickup_audit['micro_lift_recoveries'] += int(self.rgb_pickup_audit['retries'] > 0)
                self.rgb_pickup_audit['visual_uncertain'] += int(verdict == 'visual_uncertain')
                self.rgb_lift_load_n = min(loads)
                self.rgb_lift_m = 0.
                self.rgb_verified_carry = self.cmd_q[1].copy()
                self.rgb_airborne_grip_blend = 0.
                self.rgb_airborne_grip_windows = 0
                self.rgb_grip_low_windows = 0
                self.rgb_grip_recent_gaps.clear()
                self.rgb_grip_recent_loads.clear()
                self.rgb_grip_pause = False
                self.rgb_grip_pause_windows = 0
                self.rgb_grip_station = None
                self.rgb_grip_slip_windows = 0
                self.rgb_hold_probe_windows = 0
                self.rgb_hold_probe_station_m = None
                self.rgb_lift_cap_m = .100
                self.rgb_lift_cap_windows = 0
                self.rgb_handoff_gates = {}
                self.rgb_power_entry = PowerEntry()
                self.right_pinch_close_rad = self.rgb_verified_carry.copy()
                self.rgb_carry_origin = self.cmd_pos[1].copy()
                self.rgb_carry_started_s = now
                self._enter('pickup_raise_for_power', now, pads)
            return

        if self.stage == 'pickup_tactile_close':
            self.cmd_pos[1] = self.rgb_pickup_wrist_goal.copy()
            # Opening and opposition change the pad drop relative to the
            # wrist. Lower unloaded jaws to the measured support-plane height.
            peak = max(*loads, contacts.get('right_palm_n', 0.), *contacts.get('right_digit_loads_n', ()))
            self.cmd_pos[1, 2] = _rgb_closure_height(
                self.rgb_pickup_wrist_goal[2], right['base_pos'][2],
                min(right['thumb'][2], right['index'][2]), self.table_top_z, peak,
            )
            if peak > 3.5:
                self._retry_rgb_pickup(now, pads, 'pickup_contact_overload')
                self.cmd_q[1] = opened
                self.cmd_pos[1, 2] = max(self.cmd_pos[1, 2], right['base_pos'][2]+.004)
                return
            pad_height = float(min(right['thumb'][2], right['index'][2]))
            if not _rgb_tactile_close_ready(pad_height, self.table_top_z, loads) and max(loads) < .15:
                self.right_pinch_close_rad = opened.copy()
                self.cmd_q[1] = opened
                if age >= 1.40:
                    self._retry_rgb_pickup(now, pads, 'pickup_open_pad_height')
                return
            self.right_pinch_close_rad = _rgb_pickup_closing_q(self.right_pinch_close_rad, closed, loads)
            self.cmd_q[1] = self.right_pinch_close_rad.copy()
            unilateral = _rgb_unilateral_step(right, loads)
            self.rgb_unilateral_windows = self.rgb_unilateral_windows + 1 if unilateral is not None else 0
            opposed = abs(self.cmd_q[1, 0] - closed[0]) <= .009
            if self.rgb_unilateral_windows >= 3 and self.rgb_pickup_audit['recenters'] < 2:
                self.rgb_pickup_audit['recenters'] += 1
                self.rgb_recenter_delta = unilateral
                self.rgb_recenter_open_s = None
                self._enter('pickup_tactile_recenter', now, pads)
                return
            self.dwell = self.dwell + 1 if min(loads) >= .45 else 0
            if opposed and age >= .32 and self.dwell >= 8:
                self.rgb_pickup_pad_z = float((right['thumb'][2] + right['index'][2]) * .5)
                self.rgb_micro_before = self.rgb_pickup_view[2] if self.rgb_pickup_view is not None else (None, None)
                self.rgb_pickup_audit['micro_lift_attempts'] += 1
                self._enter('pickup_micro_lift_verify', now, pads)
            elif age >= 1.40:
                self._retry_rgb_pickup(now, pads, 'pickup_no_bilateral_contact')
            return

        # Approach with open jaws. Require a measured opening before descending.
        pose = _quat_wxyz_to_rotmat(TABLETOP_PINCH_QUAT_WXYZ[profile])
        origin_rot = self.stage_origin_rot[1]
        orientation = _smoothstep(age / .65)
        self.cmd_rot[1] = origin_rot @ Rotation.from_rotvec(
            orientation * Rotation.from_matrix(origin_rot.T @ pose).as_rotvec()).as_matrix()
        self.cmd_q[1] = opened
        self.cmd_pos[1] = right_start
        if self.rgb_table_pickup is not None and (self.rgb_descend_s is None or (
            not self.rgb_route1 and now - self.rgb_descend_s < .30
        )):
            point, left_point = self.rgb_table_pickup
            point = np.array([point[0], point[1], self.table_top_z + self.wire_radius_m])
            self.table_pickup_wire_point = point
            self.table_pickup_left_probe = left_point + np.array([.010, .0005, .075])
            self.rgb_pickup_wrist_goal = point + TABLETOP_PINCH_OFFSET_M[profile]
            self.rgb_pickup_wrist_goal[2] = max(
                self.rgb_pickup_wrist_goal[2], self.table_top_z + TABLETOP_PINCH_OFFSET_M[profile, 2] + .004,
            )
        if self.rgb_pickup_wrist_goal is None:
            if age >= 1.3:
                self._retry_rgb_pickup(now, pads, 'pickup_no_fresh_wire')
            return
        hover = self.rgb_pickup_wrist_goal + [0., 0., .057]
        self.cmd_pos[1] = right_start + _smoothstep(age / .77) * (hover - right_start)
        if self.rgb_descend_s is None:
            if age >= .45:
                self.rgb_aperture_scale = float(np.clip(self.rgb_aperture_scale + 1.8 * (.028 - gap), .38, 1.45))
                self.rgb_pickup_audit['max_pre_grasp_gap_mm'] = max(
                    self.rgb_pickup_audit['max_pre_grasp_gap_mm'], 1000. * float(gap))
            if age >= .77 and .026 <= gap <= .030:
                self.rgb_descend_s = now
                self.rgb_pickup_audit['descent_gap_mm'].append(1000. * float(gap))
            elif age >= 1.85:
                self._retry_rgb_pickup(now, pads, 'pickup_wide_aperture_not_reached')
        if self.rgb_descend_s is not None:
            descent_s = now - self.rgb_descend_s
            self.cmd_pos[1] = hover + _smoothstep(descent_s / .85) * (self.rgb_pickup_wrist_goal - hover)
            wrist_z = float(right['base_pos'][2])
            pad_z = min(right['thumb'][2], right['index'][2])
            peak = max(*loads, contacts.get('right_palm_n', 0.), *contacts.get('right_digit_loads_n', ()))
            if self.rgb_route1 and self.rgb_pickup_lock.moved_windows >= 2 and min(loads) < .08:
                self._retry_rgb_pickup(now, pads, 'pickup_lock_displaced')
                return
            if descent_s >= .64:
                self.cmd_pos[1, 2] = _rgb_closure_height(
                    self.cmd_pos[1, 2], wrist_z, pad_z, self.table_top_z, peak,
                )
            else:
                self.cmd_pos[1, 2], _ = _rgb_pickup_descent_z(
                    self.cmd_pos[1, 2], wrist_z, pad_z, self.table_top_z, peak,
                )
            brake = peak >= .45
            ready = descent_s >= .60 and _rgb_tactile_close_ready(pad_z, self.table_top_z, loads)
            if brake or ready:
                if brake:
                    self.rgb_pickup_audit['descent_contact_brakes'] = self.rgb_pickup_audit.get('descent_contact_brakes', 0) + 1
                if brake and self.rgb_world_alignment is not None and self.rgb_world_alignment.observe_table(
                        pad_z, peak, wire_radius=self.wire_radius_m):
                    self.table_top_z = self.rgb_world_alignment.table_z
                self.rgb_pickup_wrist_goal = self.cmd_pos[1].copy()
                unilateral = _rgb_unilateral_step(right, loads)
                if unilateral is not None and self.rgb_pickup_audit['recenters'] < 2:
                    self.rgb_pickup_audit['recenters'] += 1
                    self.rgb_recenter_delta = unilateral
                    self.rgb_recenter_open_s = None
                    self._enter('pickup_tactile_recenter', now, pads)
                elif ready:
                    self._enter('pickup_tactile_close', now, pads)
                else:
                    self._retry_rgb_pickup(now, pads, 'pickup_open_jaw_contact')
            elif descent_s >= 1.70:
                self._retry_rgb_pickup(now, pads, 'pickup_open_pad_height')

    def _enter(self, next_stage: str, sim_time_s: float, pads: dict):
        if self.multibore_relay and self.stage == 'thread_pull' and next_stage in ('route_peg', 'thread_send'):
            self.relay_resume_stage = next_stage
            self.relay_release_s = None
            self.relay_open_origin = None
            next_stage = 'fixture_relay'
        if next_stage == 'thread_bypass':
            self.bypass_from_guided_compact = (
                self.guided_owned_stage == 'thread_send' and self.board_spec.name == 'one_peg_one_bore_compact'
            )
        self.guided_owned_stage = None
        previous_stage = self.stage
        if next_stage == 'thread_send':
            self.rgb_left_guide = _RgbGuidePush()
            self.rgb_rim_recovery = Route1RimRecovery()
            self.rgb_send_hold_q = None
            self.rgb_send_start_axial_m = None
            self.rgb_send_contact_pivot = None
            self.rgb_pre_release_active = False
            self.rgb_last_send_sweep_certified = False
            self.rgb_causal_release = False
        if next_stage == 'dual_handoff_lift':
            self.rgb_empty_handoff_goal = None
        self.stage = next_stage
        self.stage_enter_s = float(sim_time_s)
        self.events.setdefault(next_stage, round(float(sim_time_s), 5))
        self.dwell = 0
        self.pinch_lost_windows = 0
        self.frozen_pad_offset = None
        if next_stage in ('pickup_descend', 'terminal_regrasp'):
            self.rgb_pinch_correction = np.zeros(3)
        if next_stage == 'pickup_tactile_close':
            self.right_pinch_close_rad = self.cmd_q[1].copy()
            self.rgb_unilateral_windows = 0
        if next_stage == 'pickup_descend':
            if self.rgb_route1:
                self.rgb_wrap_registered_offset = self.rgb_wrap_visual_point = self.rgb_wrap_visual_s = None
                self.rgb_wrap_arc = None
                self.rgb_wrap_cradle_arc = None
                self.rgb_wrap_retry_z_m = 0.
            self.rgb_descend_s = None
            self.rgb_pickup_wrist_goal = None
            self.rgb_pickup_pad_z = None
            self.rgb_lift_m = 0.
            self.rgb_lift_load_n = 0.
            self.table_pickup_wire_point = None
            self.table_pickup_left_probe = None
            self.table_pickup_anchor = None
            self.table_pickup_peak_lift_m = 0.0
        elif next_stage == 'airborne_power_wrap':
            if self.rgb_control:
                self.rgb_wrap_position = self.cmd_pos[1].copy()
                self.rgb_wrap_first_contact = None
                self.rgb_wrap_wire_target = None
                self.rgb_wrap_right_trim.fill(0.)
                self.rgb_wrap_phase = 0
                self.rgb_wrap_lower_s = None
            self.table_power_close_s = 0.0
            self.table_power_seat_offset_m = 0.0
            self.table_power_locked = False
            self.table_wrap_right_point = None
            self.table_wrap_palm_x = None
        elif next_stage == 'terminal_regrasp':
            self.rgb_terminal_station_m = None
            self.rgb_terminal_arc_clear = False
            self.terminal_close_s = 0.0
            self.terminal_airborne_pinch = None
            self.terminal_departure_clearance_m = None
        elif next_stage == 'thread_pull':
            self.pull_work_lift_m = 0.0
            self.pull_table_window_violation = False
        elif next_stage == 'route_peg':
            self.peg_tail_lift_m = 0.0
            self.peg_span_right_station_m = None
            self.peg_seat_start_s = None
            self.peg_seat_trim_m = 0.0
            self.peg_seat_grip = None
            self.peg_seat_scan_s = 0.0
            self.peg_send_thumb_trim_rad = 0.0
        elif next_stage == 'thread_send':
            self.rgb_direct_send = False
            self.rgb_pre_release_s = 0.
            self.guided_best_tip_axial_m = -math.inf
            self.guided_no_progress_windows = 0
            self.send_base_rot = None
            self.send_staged = False
            self.send_tip_aligned_s = None
            self.send_r_pocket_cmd = None
            self.send_l_pocket_cmd = None
            self.send_rot_cmd = None
            self.feed_insertion_m = 0.0
            self.send_retreating = False
            self.send_rim_target_m = None
            self.send_rim_backing_off = False
            self.send_rim_bind_windows = 0
            self.send_rim_pose = None
            self.send_rim_resume_s = None
            self.send_peg_lower_s = None
            self.send_peg_tangent_ref = None
            if previous_stage != 'route_peg':
                self.peg_send_thumb_trim_rad = 0.0
            self.radial_integral[:] = 0.0
            self.send_rot_vec[:] = 0.0
            self.send_l_trim_radial[:] = 0.0
        elif next_stage == 'thread_bypass':
            self.bypass_release.reset(exposed_m=self.ledger.pending_exposed_at_release_m)
            self.bypass_guided_ready = False
            self.bypass_unclamped_s = None
            self.bypass_thumb_opening = False
            self.bypass_palm_relief_s = None
            self.bypass_min_residual = None
            self.bypass_normal_stroke = None
            self.bypass_first_full_unload = None
            self.bypass_contact_state = None
            self.bypass_thumb_relief_start_s = None
            self.bypass_separation_motion = None
            self.bypass_feed_recovery_m = 0.0
            self.bypass_last_clearance_check_s = -math.inf
            self.bypass_extra_index_opening = False
            self.bypass_backoff_start_s = None
            self.bypass_escape_start = None
            self.bypass_escape_offset = None
            self.bypass_escape_lift_offset = None
        elif next_stage == 'thread_receive':
            self.receive_station_target_m = None
            self.receive_seat_s = 0.0
            self.receive_contact_trim_s = 0.0
        elif next_stage == 'thread_pull':
            self.peg_tail_pitch_rad = 0.0
        self.stage_origin_pos = np.stack([pads['left']['base_pos'], pads['right']['base_pos']], axis=0)
        self.stage_origin_rot = np.stack([pads['left']['base_rot'], pads['right']['base_rot']], axis=0)

    def _current_subgoal(self) -> dict | None:
        if self.subgoal_idx < len(self.subgoals):
            return self.subgoals[self.subgoal_idx]
        return None

    def _current_peg_and_next_bore(self, pegs, bores):
        sg = self._current_subgoal()
        if sg is None or sg['fixture_kind'] != 'peg':
            return None, None
        peg = pegs[sg['fixture_id']]
        for subgoal in self.subgoals[self.subgoal_idx + 1:]:
            if subgoal['fixture_kind'] == 'bore':
                return peg, bores[subgoal['fixture_id']]
        return peg, None

    def _capture_relay_grasp(self, nodes, pads_env, left_station, right_station):
        self.air_regrasp_pivots = np.stack([
            pads_env[side]['base_rot'].T @ (
                polyline_material_xyz(nodes, station, self.wire_length_m) - pads_env[side]['base_pos']
            )
            for side, station in (('left', left_station), ('right', right_station))
        ])

    def _step_fixture_relay(
        self, sim_time_s, age, nodes, pads, pads_env, contacts, physical_bores, *, right_mesh_poses,
    ):
        """Draw material through the previous bore and reacquire a fresh leading span when needed."""
        if (any(not physical_bores[slot]['threaded'] for slot in self.completed_bores)
                or any(not self.peg_compliance_latest[slot]['passed'] for slot in self.completed_pegs)):
            self.failure_reason, self.done = 'prior_fixture_lost_during_relay', True
            return
        left_force = contacts['left_total_n']
        if left_force < .15 or self.air_regrasp_pivots is None:
            self.failure_reason, self.done = 'relay_support_unavailable', True
            return
        past_slot = self.completed_bores[-1]
        past_bore = self.bores_by_id[past_slot]
        peg, goal_bore = self._current_peg_and_next_bore(self.pegs_by_id, self.bores_by_id)
        if goal_bore is None:
            goal_bore = self.bores_by_id[self._current_subgoal()['fixture_id']]
        prior_exposure = physical_bores[past_slot]['exposed_past_exit_face_m']
        left, right = pads_env['left'], pads_env['right']
        l_pivot, r_pivot = self.air_regrasp_pivots
        stage_l, stage_r = self.stage_origin_pos - self.origin_xyz
        self.cmd_q[0] = self.left_hold_rad.copy()
        self.cmd_pos[0] = stage_l.copy()
        self.cmd_rot = self.stage_origin_rot.copy()
        if self.relay_release_s is None:
            self._regulate_right_pinch(contacts, target_load_n=4.0)
            forward = past_bore.frame[:, 1]
            pocket0 = stage_r + self.cmd_rot[1] @ r_pivot
            span_target = np.asarray(goal_bore.center_m) - .034 * goal_bore.frame[:, 1]
            distance = max(0.0, float((span_target - pocket0) @ forward))
            draw = _smoothstep(age / 1.70)
            pocket = pocket0 + draw * distance * forward
            if peg is not None:
                # Raise the cable above the next crest while material is still supported by the first bore.
                height = peg.center_m[2] + peg.radius_m + self.wire_radius_m + .024
                pocket[2] += _smoothstep(age / .75) * max(0.0, height - pocket0[2])
            self.cmd_pos[1] = pocket - self.cmd_rot[1] @ r_pivot
            self._cooperative_feed(nodes, pads_env, contacts, past_bore, l_pivot)
            station = new_contact_station(
                thumb_force_n=contacts['right_thumb_n'], index_force_n=contacts['right_index_n'],
                thumb_station_m=contacts['right_thumb_station_m'], index_station_m=contacts['right_index_station_m'],
            )
            if age >= 1.70 and np.linalg.norm(right['base_pos'] - self.cmd_pos[1]) <= .014 and station is not None:
                if self.wire_length_m - station >= .052:
                    self.ledger.right_station_m = station
                    self._capture_relay_grasp(nodes, pads_env, self.ledger.left_station_m, station)
                    self._enter(self.relay_resume_stage, sim_time_s, pads)
                    return
                self.ledger.begin_planned_release(kind=f'fixture_relay:{past_slot}', sim_time_s=sim_time_s,
                                                  left_force_n=left_force, exposed_m=prior_exposure)
                self.relay_release_s = sim_time_s
                self.relay_open_origin = right['base_pos'].copy()
        else:
            dt = sim_time_s - self.relay_release_s
            self.ledger.update_during_release(sim_time_s=sim_time_s, left_force_n=left_force,
                                              current_exposed_m=prior_exposure)
            station_target = self.wire_length_m - .072
            target = polyline_material_xyz(nodes, station_target, self.wire_length_m)
            gap = float((target - np.asarray(past_bore.center_m)) @ past_bore.frame[:, 1])
            if gap < .042:
                self.failure_reason, self.done = 'relay_regrasp_material_not_exposed', True
                return
            r_goal = target - self.cmd_rot[1] @ RIGHT_PINCH_POCKET_LOCAL_M
            relief = np.array([.047, 0., .045])
            if dt < .68:
                self.cmd_pos[1] = self.relay_open_origin + _smoothstep((dt - .25) / .43) * relief
            else:
                hover = r_goal + relief
                self.cmd_pos[1] = (
                    self.relay_open_origin + relief + _smoothstep((dt - .68) / .66)
                    * (hover - self.relay_open_origin - relief)
                    - _smoothstep((dt - 1.34) / .58) * relief
                )
            close = _smoothstep((dt - 1.92) / .40)
            self.cmd_q[1] = WIDE_RELEASE_PINCH_RAD + close * (CLOSED_PINCH_PULL_RAD - WIDE_RELEASE_PINCH_RAD)
            self.right_pinch_close_rad = self.cmd_q[1].copy()
            station = new_contact_station(
                thumb_force_n=contacts['right_thumb_n'], index_force_n=contacts['right_index_n'],
                thumb_station_m=contacts['right_thumb_station_m'], index_station_m=contacts['right_index_station_m'],
            )
            ready = (dt >= 2.27 and station is not None and abs(station - station_target) <= .020
                     and np.linalg.norm(right['base_pos'] - r_goal) <= .012)
            self.dwell = self.dwell + 1 if ready else 0
            if self.dwell >= 6:
                left_station = contacts.get('left_station_m')
                if left_station is None:
                    left_station = self.ledger.left_station_m
                self.ledger.commit_new_right_anchor(
                    sim_time_s=sim_time_s, new_right_station_m=station, left_station_m=left_station,
                    left_force_n=left_force, bilateral_contact=True, exposed_m=prior_exposure,
                    require_non_retracted=True, target_station_m=station_target,
                )
                self._capture_relay_grasp(nodes, pads_env, left_station, station)
                self._enter(self.relay_resume_stage, sim_time_s, pads)
                return

        if right_mesh_poses is not None and self.bypass_fixtures and self.right_meshes:
            shift = self.cmd_pos[1] - right['base_pos']
            step = shift * min(1.0, .005 / max(float(np.linalg.norm(shift)), 1e-12))
            if _bypass_release_clearance(self.right_meshes, right_mesh_poses, self.bypass_fixtures,
                                         step, self.table_top_z, samples_per_leg=3) <= 0.0:
                self.cmd_pos[1] = right['base_pos'].copy()
        if age >= 5.40:
            self.failure_reason, self.done = 'fixture_relay_timed_out', True

    def _limit_material_span(
        self, pads_env: dict, pivots: np.ndarray, nodes_env: np.ndarray, *, peg: PegSpec | None = None,
        contacts: dict | None = None,
    ):
        left_station = self.ledger.left_station_m
        right_station = self.ledger.right_station_m
        if left_station is None or right_station is None:
            return
        measured = np.stack([
            pads_env[side]['base_pos'] + pads_env[side]['base_rot'] @ pivot
            for side, pivot in zip(('left', 'right'), pivots, strict=True)
        ])
        effective_right = right_station
        if peg is not None and self.stage == 'route_peg' and contacts is not None:
            thumb_s = contacts['right_thumb_station_m']
            index_s = contacts['right_index_station_m']
            if (self.peg_span_right_station_m is None and thumb_s is not None and index_s is not None
                    and abs(thumb_s - index_s) <= 0.045
                    and min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.15):
                paired_station = 0.5 * (thumb_s + index_s)
                reached_station, pocket_gap_m, _ = polyline_nearest_station(
                    nodes_env, measured[1], wire_length_m=self.wire_length_m, rest_material_s=self.rest_material_s,
                    s_min=right_station - 0.120, s_max=right_station + 0.060,
                )
                if (pocket_gap_m <= self.wire_radius_m + 0.004
                        and abs(paired_station - reached_station) <= 0.025
                        and right_station - 0.110 < reached_station < right_station + 0.050):
                    # Freeze the measured span once both jaws corroborate it. A moving
                    # pocket can otherwise follow material that is already slipping.
                    self.peg_span_right_station_m = min(right_station, reached_station)
            if self.peg_span_right_station_m is not None:
                effective_right = min(effective_right, self.peg_span_right_station_m)
        span_m = max(0.05, effective_right - left_station)
        offsets = (self.cmd_rot @ pivots[..., None])[..., 0]
        requested = self.cmd_pos + offsets

        engagement = 0.0
        if peg is not None:
            crossing = check_peg_compliance(nodes_env, peg, self.wire_radius_m)['crossing_xyz_m']
            if crossing is not None:
                side = 1.0 if peg.pass_side == 'above' else -1.0
                clearance_m = side * (crossing[2] - peg.center_m[2]) - peg.radius_m - self.wire_radius_m
                engagement = _smoothstep(1.0 - clearance_m / 0.020)
            if contacts is not None and contacts['fixture_loads_n'].get(peg.slot, 0.0) > 0.02:
                engagement = 1.0
        waypoint = (
            None if peg is None else _peg_span_waypoint(requested, peg, self.wire_radius_m, engagement=engagement)
        )
        if (self.board_spec.name == 'one_peg_one_bore_compact' and self.stage == 'thread_send'
                and peg is not None and crossing is not None
                and requested[0, 1] < peg.center_m[1] < requested[1, 1]):
            # Draw back the upstream pocket when excess span bows toward the peg tip.
            tip_x = peg.center_m[0] + peg.half_length_m
            trim = _smoothstep((crossing[0] - (tip_x - .035)) / .017)
            if trim > 0.0:
                seat = _peg_span_waypoint(requested, peg, self.wire_radius_m, engagement=1.0)
                if seat is not None:
                    left_span = max(0.0, span_m - .018 - np.linalg.norm(requested[1] - seat))
                    radial = requested[0, [0, 2]] - seat[[0, 2]]
                    y_at_span = seat[1] - math.sqrt(max(0.0, left_span**2 - float(radial @ radial)))
                    requested[0, 1] -= trim * np.clip(requested[0, 1] - y_at_span, 0.0, .038)
        reserve = .012
        if self.stage in ('whole_wire_lift', 'route_peg') and len(self.pegs_by_id) == 1:
            # Release commanded tension before it can drag the fixed material anchor.
            slip_risk = _smoothstep((self.ledger.current_left_anchor_slip_m - .00650) / .00120)
            soft_support = min(1., self.soft_wire_lift_m / .018)
            if contacts is not None and self.stage == 'whole_wire_lift':
                soft_support *= _smoothstep((1.2 - contacts['left_total_n']) / .85)
            else:
                soft_support = 0.
            reserve += .020 * max(slip_risk, soft_support)
        fitted = _fit_routing_material_span(
            requested, span_m, waypoint,
            move_right_first=self.stage == 'route_peg' or reserve > .012, reserve_m=reserve,
        )
        self.cmd_pos = fitted - offsets

        measured_waypoint = (
            None if peg is None else _peg_span_waypoint(measured, peg, self.wire_radius_m, engagement=engagement)
        )
        measured_slack_mm = 1000.0 * (span_m - _routing_path_length(measured, measured_waypoint))
        commanded_slack_mm = 1000.0 * (span_m - _routing_path_length(fitted, waypoint))
        correction_mm = 1000.0 * float(np.linalg.norm(fitted - requested, axis=1).max())
        recession_mm = 1000.0 * (right_station - effective_right)
        stats = self.material_span_by_stage.setdefault(self.stage, {
            'min_measured_slack_mm': measured_slack_mm,
            'min_commanded_slack_mm': commanded_slack_mm,
            'max_correction_mm': 0.0,
            'max_right_station_recession_mm': 0.0,
            'limited_windows': 0,
        })
        stats['min_measured_slack_mm'] = min(stats['min_measured_slack_mm'], measured_slack_mm)
        stats['min_commanded_slack_mm'] = min(stats['min_commanded_slack_mm'], commanded_slack_mm)
        stats['max_correction_mm'] = max(stats['max_correction_mm'], correction_mm)
        stats['max_right_station_recession_mm'] = max(stats['max_right_station_recession_mm'], recession_mm)
        stats['limited_windows'] += int(correction_mm > 1e-6)

    def _rim_retry_target(
        self, tip_local: np.ndarray, *, threaded: bool, load_n: float, jaws_loaded: bool,
    ) -> float | None:
        if self.send_rim_target_m is None:
            bound = (not threaded and jaws_loaded and load_n >= 0.55 and -0.015 <= tip_local[1] <= -0.002
                     and math.hypot(tip_local[0], tip_local[2]) >= 0.0055)
            self.send_rim_bind_windows = self.send_rim_bind_windows + 1 if bound else 0
            if self.send_rim_bind_windows >= 4:
                self.send_rim_target_m = max(-0.065, self.feed_insertion_m - 0.010)
                self.send_rim_backing_off = True
                self.send_rim_pose = (self.cmd_pos.copy(), self.cmd_rot.copy(), self.feed_insertion_m)
        if self.send_rim_backing_off and self.feed_insertion_m <= self.send_rim_target_m + 1e-12:
            self.send_rim_backing_off = False
        return self.send_rim_target_m if self.send_rim_backing_off else None

    def _blend_rim_retry_pose(self, forward: np.ndarray, *, blend: float):
        """Preserve the last composed wrist targets while withdrawing along the bore axis."""
        position, rotation, feed_m = self.send_rim_pose
        held_position = position + (self.feed_insertion_m - feed_m) * forward
        if blend == 0.0:
            self.cmd_pos = held_position
            self.cmd_rot = rotation.copy()
            return
        self.cmd_pos = held_position + blend * (self.cmd_pos - held_position)
        relative = Rotation.from_matrix(rotation.transpose(0, 2, 1) @ self.cmd_rot).as_rotvec()
        self.cmd_rot = rotation @ Rotation.from_rotvec(blend * relative).as_matrix()

    def _regulate_right_pinch(
        self, contacts: dict, target_load_n: float = 5.0, *, tabletop=False, retain=False, same_node=False,
        late_hold=False,
    ):
        """Maintain the pinch in the calibrated joint bands for its current posture."""
        if self.rgb_route1 and self.stage == 'thread_send' and not tabletop:
            loads = (contacts['right_thumb_n'], contacts['right_index_n'])
            self.right_pinch_close_rad = _rgb_route1_send_pinch(self.right_pinch_close_rad, loads)
            self.cmd_q[1] = self.right_pinch_close_rad.copy()
            return
        if self.rgb_control and self.stage == 'thread_send' and not tabletop:
            forces = np.asarray((contacts['right_thumb_n'],contacts['right_index_n']))
            delta = .0013*np.clip((1.65-forces)/1.2,0.,1.) if forces.max() <= 3.1 else (
                -.0022*np.clip((forces-3.1)/2.,0.,1.))
            self.right_pinch_close_rad[1:3] = np.clip(
                self.right_pinch_close_rad[1:3]+delta,[.210,.788],[.268,.842],
            )
            self.cmd_q[1] = self.right_pinch_close_rad.copy()
            return
        if tabletop:
            loads = np.array([contacts['right_thumb_n'], contacts['right_index_n']])
            min_adjustment = 0.0 if retain else -1.0
            transport = retain and self.stage in ('whole_wire_lift', 'thread_send')
            if transport:
                # A seated pinch can eject the cable when one jaw keeps advancing.
                target_load_n = min(target_load_n, 1.25)
            error = np.clip(target_load_n - loads, min_adjustment, 1.0)
            # Flexion preserves the thumb's lateral placement during a suspended pinch.
            if same_node:
                thumb, thumb_limits = 1, (0.018, 0.075)
                thumb_gain = 0.0018 if retain else 0.0012
            elif retain:
                thumb, thumb_limits, thumb_gain = 1, (0.018, 0.045), 0.0006
            else:
                thumb, thumb_limits, thumb_gain = 0, (0.355, 0.455), 0.0015
            self.right_pinch_close_rad[thumb] = np.clip(
                self.right_pinch_close_rad[thumb] + thumb_gain * error[0], *thumb_limits,
            )
            index_limit = 0.790 if same_node else 0.780
            index_step = 0.0013 * error[1]
            if retain and late_hold and self.right_pinch_close_rad[2] >= index_limit:
                index_limit = 0.813 if same_node else 0.805
                hold_load_n = target_load_n if transport else 1.6
                index_step = 0.0026 * np.clip(hold_load_n - loads[1], 0.0, 1.0)
            self.right_pinch_close_rad[2] = np.clip(
                self.right_pinch_close_rad[2] + index_step, 0.692, index_limit,
            )
            self.cmd_q[1] = self.right_pinch_close_rad.copy()
            return

        loads = min(contacts['right_thumb_n'], contacts['right_index_n'])
        if loads < target_load_n - 0.25:
            err = float(np.clip(target_load_n - loads, 0.0, 2.8))
            self.right_pinch_close_rad[0] = 0.450
            self.right_pinch_close_rad[1] = float(np.clip(self.right_pinch_close_rad[1] + 0.0018 * err, 0.210, 0.268))
            self.right_pinch_close_rad[2] = float(np.clip(self.right_pinch_close_rad[2] + 0.0022 * err, 0.788, 0.842))
        self.right_pinch_close_rad[3:] = 1.150
        self.cmd_q[1] = self.right_pinch_close_rad.copy()

    def _trim_loaded_index_opposition(self, contacts):
        # Recover thumb contact while the loaded index still supports the cable.
        if contacts['right_index_n'] >= .40:
            deficit = max(0., .45 - contacts['right_thumb_n'])
            self.peg_send_thumb_trim_rad = min(.170, self.peg_send_thumb_trim_rad + .003 * deficit / .45)
        self.cmd_q[1, 0] -= self.peg_send_thumb_trim_rad

    def _left_follow_gain(self, bore, pegs=None):
        if not self.completed_pegs:
            return 1.0
        peg = (self.pegs_by_id if pegs is None else pegs)[self.completed_pegs[-1]]
        fixture_gap = np.linalg.norm(np.asarray(bore.center_m) - peg.center_m)
        return _left_feed_follow_gain(self.ledger.current_left_anchor_slip_m, fixture_gap)

    def _cooperative_feed(self, nodes, pads_env, contacts, bore, left_pivot, *, pegs=None):
        """Advance the upstream hand along measured material and leave a supported guide under load."""
        self.left_feed_direction = None
        if not self.practical or contacts['left_total_n'] < .18:
            return
        at = contacts.get('left_station_m')
        if at is None:
            at = self.ledger.left_station_m
        if at is None or not math.isfinite(at):
            return
        before = polyline_material_xyz(nodes, at, self.wire_length_m)
        ahead = polyline_material_xyz(nodes, at + .065, self.wire_length_m)
        direction = ahead - before
        distance = np.linalg.norm(direction)
        if distance < .010:
            return
        direction /= distance
        fixtures = self.pegs_by_id if pegs is None else pegs
        peg = fixtures.get(self.completed_pegs[0]) if self.completed_pegs else None
        left = pads_env['left']
        left_pocket = left['base_pos'] + left['base_rot'] @ left_pivot
        if peg is not None and left_pocket[1] >= peg.center_m[1] - .055:
            # Keep the sending grip upstream of the first retained fixture.
            return
        if peg is not None and peg.half_length_m <= .07 and direction[0] > 0.:
            # Feeding towards a short peg must not push its crossing towards the tip.
            direction[0] = 0.
            direction /= max(np.linalg.norm(direction), 1.e-9)
        self.left_feed_direction = direction
        if self.stage == 'thread_send' and (not self.send_staged or self.guided_owned_stage == self.stage):
            return
        right_motion = float((self.cmd_pos[1] - pads_env['right']['base_pos']) @ bore.frame[:, 1])
        demand_m = np.clip(.8 * right_motion, 0., .006)
        if demand_m > 0. and (self.stage != 'thread_pull' or contacts['left_total_n'] >= 4.5):
            advance_m = float((self.cmd_pos[0] - left['base_pos']) @ direction)
            self.cmd_pos[0] += np.clip(demand_m - advance_m, 0., .004) * direction
        if (self.stage == 'thread_pull' and contacts.get('left_palm_n', 0.) >= .10
                and contacts['left_total_n'] >= 4.5 and contacts.get('left_loaded_digits', 0) >= 2):
            # Back off the distal Power fingers only while palm and several pads
            # corroborate that the wire is still supported in the loop.
            relief = .035 * _smoothstep((contacts['left_total_n'] - 4.5) / 2.5)
            self.cmd_q[0, 2:] = np.maximum(0., self.cmd_q[0, 2:] - relief)

    def _registered_send_station(self):
        if (self.rgb_air_regrasp_pivot is not None or self.rgb_initial_air_pivot is not None
                or self.air_regrasp_pivots is not None
                or self.tabletop_right_pivot is not None):
            return self.ledger.right_station_m
        if self.rgb_route1 and self.start_mode == 'airborne':
            return None
        return .928*self.wire_length_m

    def _airborne_planned_regrasp_target(self, now):
        arc_clear = bool(self.rgb_air_arc_evidence is not None and
                         now-self.rgb_air_arc_evidence[0] <= 4*DT_CTRL and self.rgb_air_arc_evidence[1])
        return _route1_air_regrasp_station(
            self.wire_length_m, self.wire_length_m/(len(self.rest_material_s)-1),
            self.rgb_ei_nm2, arc_clear,
        )

    def _bore_staging_pockets(
        self,
        bore: BoreSpec,
        init_r_pkt: np.ndarray,
        init_l_pkt: np.ndarray,
        *,
        right_station_m: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute zero-belly coaxial elastica staging pockets 80 mm upstream of bore center (s=0.928)."""
        center = np.asarray(bore.center_m, dtype=np.float64)
        forward = bore.frame[:, 1]
        approach_m = 0.080 if right_station_m is None else max(
            0.080, self.wire_length_m - right_station_m + 0.015,
        )
        up30_tabletop = self.board_spec.name == 'up30_single_bore' and right_station_m is not None
        if up30_tabletop:
            # Keep the slipped terminal tail upstream until the measured tip is aligned.
            approach_m += 0.062
        if self.rgb_route1 and self.start_mode == 'airborne' and right_station_m is not None:
            # Keep the long held stub near the bore and keep slack on the left.
            approach_m = float(np.clip(approach_m, .086, .095))
            return center - approach_m * forward, init_l_pkt.copy()
        r_stage_pkt = center - approach_m * forward
        if self.completed_pegs:
            upstream = init_l_pkt.copy()
            upstream[2] += self.soft_wire_lift_m
            return r_stage_pkt, upstream
        chord_m = 0.454
        l_raw = r_stage_pkt - chord_m * forward + np.array([0.0, 0.0, 0.052], dtype=np.float64)
        lz = 0.550 if up30_tabletop else 0.430
        if l_raw[2] < lz:
            dx = -chord_m * float(forward[0])
            dz = lz - float(r_stage_pkt[2])
            dy = math.sqrt(max(0.04, chord_m * chord_m - dx * dx - dz * dz))
            l_raw = np.array([r_stage_pkt[0] + dx, r_stage_pkt[1] - dy, lz], dtype=np.float64)
        l_raw[0] = max(float(l_raw[0]), 0.365)
        if right_station_m is not None:
            delta = r_stage_pkt - l_raw
            axial = float(delta @ forward)
            radial = delta - axial * forward
            span = max(0.0, right_station_m - self.ledger.left_station_m - 0.010)
            axial_limit = math.sqrt(max(0.0, span * span - float(radial @ radial)))
            l_raw += max(0.0, axial - axial_limit) * forward
        return r_stage_pkt, l_raw

    def _trigger_recovery(self, cause: str, sim_time_s: float, pads: dict) -> bool:
        if self.guided_owned_stage == self.stage:
            self.failure_reason = 'guided_skill_failed:' + cause
            self.done = True
            return False
        if len(self.recovery_attempts) >= self.max_recoveries:
            self.failure_reason = cause
            self.done = True
            return False
        self.recovery_attempts.append({
            'attempt': len(self.recovery_attempts) + 1,
            'cause': cause,
            'from_stage': self.stage,
            'sim_time_s': round(float(sim_time_s), 5),
        })
        self.frozen_pad_offset = None
        self._enter('regrasp_and_recover', sim_time_s, pads)
        return True

    def note_sdk_pull_table_sample(
        self, nodes: np.ndarray, *, table_material_loads, sdk_sample: bool = True,
    ) -> None:
        """Audit the physically measured work segment for each SDK step in a pull window."""
        material_s = self.rest_material_s
        if material_s is None:
            material_s = np.linspace(0.0, self.wire_length_m, len(nodes))
        anchor = self.ledger.left_station_m
        # A missing or invalid anchor supplies no evidence that any contact belongs to a free tail.
        boundary = anchor if anchor is not None and material_s[0] <= anchor <= material_s[-1] else material_s[0]
        work_clear, tail_clear = _tabletop_pull_clearances(
            nodes[:, 2], material_s, boundary, self.native_table_top_z + self.wire_radius_m,
        )
        work_n = 0.0
        tail_n = 0.0
        for station, force_n in table_material_loads:
            if station < boundary:
                tail_n += float(force_n)
            else:
                work_n += float(force_n)
        self.pull_table_window_violation |= work_n > 0.0 or not work_clear > 0.0
        audit = self.pull_table_audit
        audit['sdk_samples' if sdk_sample else 'control_samples'] += 1
        audit['peak_full_table_n'] = max(audit['peak_full_table_n'], work_n + tail_n)
        audit['peak_working_table_n'] = max(audit['peak_working_table_n'], work_n)
        audit['peak_free_tail_table_n'] = max(audit['peak_free_tail_table_n'], tail_n)
        for name, value in (('min_working_clearance_mm', work_clear), ('min_free_tail_clearance_mm', tail_clear)):
            if value is not None:
                prior = audit[name]
                audit[name] = 1000.0 * value if prior is None else min(prior, 1000.0 * value)

    def note_sdk_bore_sample(
        self, nodes_local_env: np.ndarray, *, sdk_step: int | None = None, sim_time_s: float | None = None,
    ) -> None:
        """Include the SDK-step sweep even when the next policy frame is clean."""
        penetration_limit = 0.00015
        for bore_id, bore in self.bores_by_id.items():
            sampled = certify_bore_sweep(
                nodes_local_env, bore, wire_radius_m=self.wire_radius_m, penetration_limit_m=penetration_limit,
            )
            swept = sampled if self.previous_sdk_nodes is None else sweep_spatiotemporal_against_bore(
                self.previous_sdk_nodes, nodes_local_env, bore,
                wire_radius_m=self.wire_radius_m, penetration_limit_m=penetration_limit,
            )
            peak = sampled['sampled_max_penetration_m']
            self.peak_bore_sdk_penetration_m = max(self.peak_bore_sdk_penetration_m, peak)
            self.peak_bore_penetration_m = max(self.peak_bore_penetration_m, peak)
            upper = max(swept['max_penetration_upper_bound_m'], sampled['max_penetration_upper_bound_m'])
            self.peak_bore_conservative_upper_m = max(self.peak_bore_conservative_upper_m, upper)
            self.peak_bore_spatiotemporal_m = max(
                self.peak_bore_spatiotemporal_m, swept['sampled_max_penetration_m'],
            )
            if upper > penetration_limit and (
                self.bore_sdk_worst_exceedance is None
                or 1000.0 * upper > self.bore_sdk_worst_exceedance['conservative_upper_bound_mm']
            ):
                event = {
                    'fixture': bore_id,
                    'stage': self.stage,
                    'sdk_step': sdk_step,
                    'sim_time_s': sim_time_s,
                    'sampled_penetration_mm': 1000.0 * peak,
                    'spatiotemporal_sampled_penetration_mm': 1000.0 * swept['sampled_max_penetration_m'],
                    'conservative_upper_bound_mm': 1000.0 * upper,
                    'nodes_m': nodes_local_env.tolist(),
                    'previous_nodes_m': None if self.previous_sdk_nodes is None else self.previous_sdk_nodes.tolist(),
                }
                if self.bore_sdk_first_exceedance is None:
                    self.bore_sdk_first_exceedance = event
                self.bore_sdk_worst_exceedance = event
        self.previous_sdk_nodes = nodes_local_env.copy()
        self.sdk_bore_samples += 1

    def _audit_compact_peg(self, **conditions):
        for key, value in conditions.items():
            totals = self.compact_peg_stage.setdefault(key, {'satisfied': 0, 'blocked': 0})
            totals['satisfied' if value else 'blocked'] += 1

    def _advance_left_anchor_squeeze(self, sim_time_s: float, contacts: dict) -> bool:
        force_n = float(contacts['left_total_n'])
        if (
            self.left_hold_limit_rad is None
            or self.ledger.left_reference_s_m is None
            or self.ledger.left_anchor_slip_exceeded
            or contacts['table_n'] != 0.0
            or contacts.get('left_palm_n', 0.0) < 0.05
            or not 0.15 <= force_n < 5.0
            or max(self.peak_bore_penetration_m, self.peak_bore_conservative_upper_m) > 0.00015
        ):
            return False

        # Keep the thumb bracket fixed and bring the four fingers toward the seated Power limit.
        # Scale the existing per-window compensation by the remaining force margin.
        increment_rad = 0.003 * min(1.0, (5.0 - force_n) / (5.0 - 0.45))
        finger_q = self.left_hold_rad[2:]
        next_q = np.minimum(finger_q + increment_rad, self.left_hold_limit_rad[1:])
        if np.array_equal(next_q, finger_q):
            return False
        if self.left_anchor_squeeze_first_update is None:
            self.left_anchor_squeeze_first_update = {
                'sim_time_s': round(sim_time_s, 5),
                'stage': self.stage,
                'force_n': force_n,
                'left_hold_rad_before': self.left_hold_rad.tolist(),
            }
        self.left_anchor_squeeze_updates += 1
        self.left_anchor_squeeze_max_force_n = max(self.left_anchor_squeeze_max_force_n or 0.0, force_n)
        self.left_hold_rad[2:] = next_q
        return True

    def step(
        self,
        sim_time_s: float,
        nodes_local_env: np.ndarray,
        pads: dict,
        contacts: dict,
        right_mesh_poses: np.ndarray | None = None,
        *,
        observed_nodes: np.ndarray | None = None,
        observed_bores: dict[str, BoreSpec] | None = None,
        observed_tip: np.ndarray | None = None,
        observed_pegs: dict[str, PegSpec] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute desired (cmd_pos[2,3], cmd_rot[2,3,3], cmd_q[2,6]) from live measurements."""
        if self.done:
            return self.cmd_pos, self.cmd_rot, self.cmd_q

        if self.rgb_control and observed_nodes is None:
            if not _rgb_pickup_tactile_only(
                self.stage, self.rgb_pickup_wrist_goal, descending=self.rgb_descend_s is not None,
                route1=self.rgb_route1,
            ):
                raise ValueError('RGB routing requires an independent optical wire observation')
            pads_env = {
                side: {key: value-self.origin_xyz if isinstance(value,np.ndarray) and value.shape==(3,) else value
                       for key, value in sites.items()}
                for side, sites in pads.items()
            }
            coarse = self.wire_length_m/(len(nodes_local_env)-1) > .020
            self._rgb_pickup_step(sim_time_s,pads,pads_env,contacts,int(coarse))
            return self.cmd_pos,self.cmd_rot,self.cmd_q
        physics_nodes = nodes_local_env
        if observed_nodes is not None:
            nodes_local_env = observed_nodes
        control_bores = (observed_bores or {}) if self.rgb_control else (
            self.bores_by_id if observed_bores is None else observed_bores)
        control_pegs = (observed_pegs or {}) if self.rgb_control else (
            self.pegs_by_id if observed_pegs is None else observed_pegs)
        if (not self.rgb_control and observed_pegs is None and observed_bores is not None and self.pegs_by_id
                and self.board_spec.name != 'one_peg_one_bore_compact'):
            # Fixture relationships are known from the rigid mounting recipe.
            reference = self.bores_by_id['bore_0']
            observed = observed_bores['bore_0']
            rotation = observed.frame @ reference.frame.T
            control_pegs = {
                slot: replace(peg, center_m=tuple(
                    observed.center_m + rotation @ (np.asarray(peg.center_m) - reference.center_m)
                ))
                for slot, peg in self.pegs_by_id.items()
            }
        peg_waypoints = None
        if (
            self.stage in ('terminal_regrasp', 'whole_wire_lift', 'route_peg')
            and self.board_spec.board_center_m is not None
            and len(control_pegs) == len(control_bores) == 1
        ):
            peg_fixture = next(iter(control_pegs.values()))
            if peg_fixture.pass_side == 'above':
                peg_waypoints = _single_peg_waypoints(
                    self.board_spec, peg_fixture, next(iter(control_bores.values())), self.wire_radius_m,
                    board_front_m=self.rgb_board_front_x if self.rgb_control else None,
                )
        if self.multibore_relay and self.stage in ('terminal_regrasp', 'whole_wire_lift', 'route_peg'):
            active_peg, next_bore = self._current_peg_and_next_bore(control_pegs, control_bores)
            if active_peg is not None and next_bore is not None and active_peg.pass_side == 'above':
                peg_waypoints = _single_peg_waypoints(self.board_spec, active_peg, next_bore, self.wire_radius_m)
        age = float(sim_time_s - self.stage_enter_s)
        node_spacing_m = self.wire_length_m / (len(nodes_local_env) - 1)
        # The faster capture is for the longer inter-hand span on multi-fixture jobs.
        # Keep the measured single-board left-palm approach for flexible cables.
        adaptive_pickup = self.practical and self.multibore_relay
        low_capture = adaptive_pickup and self.start_mode == 'tabletop' and self.board_spec.name == 'two_peg_two_bore'
        coarse_nodes = node_spacing_m > 0.020
        material_pickup = len(nodes_local_env) == 81 and (
            self.multibore_relay or self.board_spec.name in ('one_peg_one_bore', 'one_peg_one_bore_compact')
        )
        pinch_profile = int(coarse_nodes)
        min_wire_clear_m = float(np.min(nodes_local_env[:, 2]) - self.wire_radius_m - self.table_top_z)
        if self.start_mode == 'airborne' and contacts.get('table_n', 0.0) > 0.0:
            self.airborne_table_support_seen = True

        # Always audit peg side compliance and bore sweep penetration on active fixtures
        for p_slot, peg in self.pegs_by_id.items():
            comp = check_peg_compliance(physics_nodes, peg, self.wire_radius_m)
            self.peg_compliance_latest[p_slot] = comp
            if p_slot in self.completed_pegs:
                self.peg_retention_windows += 1
                self.peg_compliant_windows += int(comp['passed'])
            if contacts['fixture_loads_n'].get(p_slot, 0.0) > 0.02:
                self.peg_contact_windows[p_slot] += 1

        bore_metrics_by_id = {}
        for b_slot, bore in self.bores_by_id.items():
            bm = measure_bore_threading(physics_nodes, bore, wire_radius_m=self.wire_radius_m)
            sw = sweep_segments_against_bore(physics_nodes, bore, wire_radius_m=self.wire_radius_m)
            bm['exposed_past_exit_face_m'] = bm.get('exposed_past_exit_face_m')
            bm['material_past_center_m'] = bm.get('exposed_length_m')
            bm['segment_sweep'] = {
                'max_penetration_m': sw['segment_sweep_max_penetration_m'],
                'node_only_max_penetration_m': sw['node_only_max_penetration_m'],
                'min_surface_clearance_m': sw['min_surface_clearance_m'],
                'max_penetration_upper_bound_m': sw['segment_sweep_max_penetration_upper_bound_m'],
            }
            self.peak_bore_conservative_upper_m = max(
                self.peak_bore_conservative_upper_m, sw['segment_sweep_max_penetration_upper_bound_m'],
            )
            if bm['threaded'] and not self.physical_bore_metrics.get(b_slot, {}).get('threaded', False):
                self.crossing_events.append({'slot': b_slot, 'sim_time_s': round(sim_time_s, 5)})
            bore_metrics_by_id[b_slot] = bm
            self.peak_bore_penetration_m = max(self.peak_bore_penetration_m, sw['segment_sweep_max_penetration_m'])
            self.peak_bore_node_penetration_m = max(
                self.peak_bore_node_penetration_m, sw['node_only_max_penetration_m']
            )
            if bm['exposed_past_exit_face_m'] is not None:
                self.peak_exposed_m = max(self.peak_exposed_m, float(bm['exposed_past_exit_face_m']))

        physical_bore_metrics = self.physical_bore_metrics = bore_metrics_by_id
        self.control_peg_compliance = self.peg_compliance_latest
        if self.rgb_control:
            self.control_peg_compliance = {
                name: check_peg_compliance(nodes_local_env, peg, self.wire_radius_m)
                for name, peg in control_pegs.items()
            }
            if self.stage == 'thread_pull':
                slot = self._current_subgoal()['fixture_id']
                exposure = self.physical_bore_metrics[slot].get('exposed_past_exit_face_m')
                if exposure is not None:
                    if self.rgb_pull_reference is None:
                        self.rgb_pull_reference = exposure
                    extension = exposure - self.rgb_pull_reference
                    self.rgb_true_extension = max(self.rgb_true_extension, extension)
                    held = extension >= ROUTING_PULL_EXTENSION_M and all(
                        self.peg_compliance_latest[name]['passed'] for name in self.completed_pegs)
                    self.rgb_pull_count = self.rgb_pull_count + 1 if held else 0
                    if self.rgb_pull_count >= 30:
                        self.rgb_held_extension_by_bore[slot] = max(
                            extension, self.rgb_held_extension_by_bore.get(slot, 0.))
                else:
                    self.rgb_pull_count = 0
        if observed_bores is not None or self.rgb_control:
            bore_metrics_by_id = {}
            for slot, bore in control_bores.items():
                measured = measure_bore_threading(nodes_local_env, bore, wire_radius_m=self.wire_radius_m)
                measured.setdefault('exposed_past_exit_face_m', None)
                if self.rgb_route1 and self.stage in ('thread_bypass', 'thread_receive'):
                    exposure = self.rgb_bore_continuation_m
                    if exposure is not None:
                        measured['threaded'] = exposure > 0.
                        measured['exposed_past_exit_face_m'] = exposure
                if self.rgb_control:
                    sw = sweep_segments_against_bore(nodes_local_env, bore, wire_radius_m=self.wire_radius_m)
                    measurement_base = {'segment_sweep': {
                        'max_penetration_m': sw['segment_sweep_max_penetration_m'],
                        'node_only_max_penetration_m': sw['node_only_max_penetration_m'],
                        'min_surface_clearance_m': sw['min_surface_clearance_m'],
                        'max_penetration_upper_bound_m': sw['segment_sweep_max_penetration_upper_bound_m'],
                    }}
                else:
                    measurement_base = physical_bore_metrics[slot]
                bore_metrics_by_id[slot] = {
                    **measurement_base, **measured,
                    'material_past_center_m': measured.get('exposed_length_m'),
                }
        self.control_bore_metrics = bore_metrics_by_id

        # Convert pads to env-local coordinates for clean geometry math
        pads_env = {
            side: {
                k: (v - self.origin_xyz if isinstance(v, np.ndarray) and v.shape == (3,) else v)
                for k, v in pads[side].items()
            }
            for side in ('left', 'right')
        }

        audit_true_nodes = physics_nodes
        if self.rgb_control:
            # Geometry below this boundary drives actions. Simulator topology is
            # retained above for independent acceptance and the safety stop.
            physics_nodes = nodes_local_env
            physical_bore_metrics = bore_metrics_by_id
            true_contacts = contacts
            contacts = _rgb_material_contacts(contacts, pads_env, nodes_local_env, self.rest_material_s)
            if (self.rgb_route1 and self.start_mode == 'airborne'
                    and self.stage in ('airborne_stabilize', 'route_peg')):
                thumb_s = contacts.get('right_thumb_station_m')
                index_s = contacts.get('right_index_station_m')
                tick = round(sim_time_s/DT_CTRL)
                self.rgb_air_stub_lock.observe_release(
                    tick, min(contacts['right_thumb_n'], contacts['right_index_n']))
                self.rgb_air_stub_station_m = None
                if thumb_s is None or index_s is None:
                    self.rgb_air_stub_inconsistent_windows = 0
                elif abs(thumb_s-index_s) <= .018:
                    self.rgb_air_stub_station_m = .5*(thumb_s+index_s)
                    self.rgb_air_stub_inconsistent_windows = 0
                else:
                    # Discordant inferred stations give no common material coordinate.
                    self.rgb_air_stub_inconsistent_windows += 1
                self.rgb_air_stub_lock.retained(tick, station_m=self.rgb_air_stub_station_m)
        else:
            true_contacts = contacts
        if self.rest_material_s is not None:
            left = pads_env['left']
            station = self.ledger.observe_left_material(
                physics_nodes, self.rest_material_s, left['base_pos'], left['base_rot'],
                load_n=contacts['left_total_n'],
            )
            if self.rgb_control and self.ledger.left_station_m is not None:
                if self.rgb_audit_anchor.left_station_m is None:
                    self.rgb_audit_anchor.left_station_m = true_contacts.get('left_station_m')
                self.rgb_audit_anchor.observe_left_material(
                    audit_true_nodes, self.rest_material_s, left['base_pos'], left['base_rot'],
                    load_n=true_contacts['left_total_n'])
            if station is not None:
                slip_mm = 1000.0 * abs(station - self.ledger.left_reference_s_m)
                self.left_anchor_slip_by_stage_mm[self.stage] = max(
                    self.left_anchor_slip_by_stage_mm.get(self.stage, 0.0), slip_mm,
                )
            if (
                station is not None and self.ledger.left_anchor_slip_exceeded
                and self.left_anchor_first_slip_exceedance is None
            ):
                self.left_anchor_first_slip_exceedance = {
                    'sim_time_s': round(sim_time_s, 5),
                    'stage': self.stage,
                    'slip_mm': 1000.0 * self.ledger.max_left_anchor_slip_m,
                    'reference_station_m': self.ledger.left_reference_s_m,
                    'projected_material_station_m': station,
                    'contact_centroid_station_m': contacts.get('left_station_m'),
                    'force_n': contacts['left_total_n'],
                    'palm_n': contacts.get('left_palm_n'),
                    'digit_loads_n': list(contacts.get('left_digit_loads_n', ())),
                    'left_target_rad': self.cmd_q[0].tolist(),
                }
        squeezed_left_fingers = self.anchor_squeeze and self._advance_left_anchor_squeeze(sim_time_s, contacts)

        if self.practical and self.peak_bore_conservative_upper_m > self.bore_limit_m:
            self.failure_reason = 'practical_bore_interference'
            self.done = True
            return self.cmd_pos, self.cmd_rot, self.cmd_q

        # ---------------- STAGE 0: AIRBORNE STABILIZE ----------------
        if self.stage == 'airborne_stabilize':
            if self.rgb_ei_probe_only and self.rgb_ei_nm2 is not None:
                return self.cmd_pos, self.cmd_rot, self.cmd_q
            u_sq = _smoothstep(age / 0.28)
            l_init = np.array([1.25, 0.94, 1.15, 1.15, 1.15, 1.15], dtype=np.float64)
            self.cmd_q[0] = l_init + u_sq * (CLOSED_POWER_RAD - l_init)
            if age < 0.28:
                self.cmd_q[1] = JUST_TOUCH_PINCH_RAD + u_sq * (CLOSED_PINCH_BASE_RAD - JUST_TOUCH_PINCH_RAD)
                self.right_pinch_close_rad = self.cmd_q[1].copy()
            elif self.rgb_route1:
                # Independent jaw regulation avoids closing a loaded finger
                # while its opposing pad is still establishing contact.
                loads = np.array([contacts['right_thumb_n'], contacts['right_index_n']])
                delta = .0015*np.clip((1.35-loads)/.8, 0., 1.)
                if loads.max() > 2.55:
                    delta = -.0018*np.clip((loads-2.55)/1.2, 0., 1.)
                thumb_cap = .268
                if not self.rgb_ei_probe_only and self.rgb_ei_nm2 is not None and loads[1] >= .60:
                    thumb_cap = .278
                self.right_pinch_close_rad[1:3] = np.clip(
                    self.right_pinch_close_rad[1:3]+delta, [.210,.788], [thumb_cap,.842])
                self.cmd_q[1] = self.right_pinch_close_rad.copy()
            else:
                self._regulate_right_pinch(contacts, target_load_n=4.0)
            self.cmd_pos = self.stage_origin_pos - self.origin_xyz[None, :]
            self.cmd_rot = self.stage_origin_rot.copy()
            if self.rgb_requires_ei and not self.rgb_route1:
                # After the initial settling window, slowly unload tensile
                # preload without lifting the span out of the stereo view.
                axis = self.cmd_pos[1]-self.cmd_pos[0]
                axis[2] = 0.
                axis /= max(np.linalg.norm(axis),1.e-8)
                shorten = _smoothstep((age-.58)/.52)
                if self.rgb_ei_nm2 is not None:
                    shorten *= 1.-_smoothstep((age-self.rgb_ei_audit['lock_tick']*DT_CTRL)/.48)
                self.cmd_pos[1] -= .012*shorten*axis
            both_loaded = (
                age >= 0.25
                and contacts['left_total_n'] >= 0.25
                and contacts['right_thumb_n'] >= 0.20
                and contacts['right_index_n'] >= 0.20
            )
            if self.rgb_route1:
                both_loaded = both_loaded and contacts['left_palm_n'] >= .50 and min(
                    contacts['right_thumb_n'], contacts['right_index_n']) >= .55
            self.dwell = self.dwell + 1 if both_loaded else 0
            ei_ready = not self.rgb_requires_ei or self.rgb_ei_nm2 is not None
            recovered = not self.rgb_requires_ei or (
                ei_ready and sim_time_s >= self.rgb_ei_audit['lock_tick']*DT_CTRL+.48)
            stabilize_timeout = 3.4 if self.rgb_requires_ei else 1.20
            if self.rgb_route1 and self.rgb_requires_ei and both_loaded:
                stabilize_timeout = 3.85
                if ei_ready:
                    stabilize_timeout = max(stabilize_timeout, self.rgb_ei_audit['lock_tick']*DT_CTRL+.53)
            if recovered and (self.dwell >= 10 or (not self.rgb_route1 and age >= .55
                         and min(contacts['right_thumb_n'], contacts['right_index_n']) >= .12)):
                l_st = contacts['left_station_m'] or 0.425
                r_st = contacts['right_thumb_station_m'] or 0.928
                if self.rgb_route1:
                    stub = self.rgb_air_stub_lock.retained(
                        round(sim_time_s/DT_CTRL), station_m=self.rgb_air_stub_station_m)
                    if stub is not None and min(
                            contacts['right_thumb_n'], contacts['right_index_n']) >= .35:
                        r_st = self.wire_length_m-stub
                        self.rgb_initial_air_pivot = RIGHT_PINCH_POCKET_LOCAL_M.copy()
                        self.rgb_air_anchor_epoch += 1
                        self.events['rgb_airborne_station_registered'] = round(sim_time_s,5)
                    else:
                        thumb_st = contacts.get('right_thumb_station_m')
                        index_st = contacts.get('right_index_station_m')
                        if thumb_st is None or index_st is None or abs(thumb_st-index_st) > .018:
                            if age >= 3.4:
                                self.failure_reason, self.done = 'airborne_right_station_unobserved', True
                            return self.cmd_pos, self.cmd_rot, self.cmd_q
                        r_st = .5*(thumb_st+index_st)
                self.ledger.set_initial_anchors(l_st, r_st)
                self.left_anchor_hold_pos = self.cmd_pos[0].copy()
                sg = self._current_subgoal()
                if sg is None:
                    self.success = True
                    self.done = True
                elif sg['fixture_kind'] == 'peg':
                    self._enter('route_peg', sim_time_s, pads)
                else:
                    self._enter('thread_send', sim_time_s, pads)
            elif age >= stabilize_timeout:
                self.failure_reason = ('routing_ei_unobservable' if not ei_ready
                                       else 'airborne_initial_grasp_not_loaded')
                self.done = True

        elif self.rgb_control and self.stage in (
            'pickup_descend', 'pickup_tactile_close', 'pickup_tactile_recenter', 'pickup_micro_lift_verify',
            'pickup_retry',
        ):
            self._rgb_pickup_step(sim_time_s, pads, pads_env, contacts, pinch_profile)

        # ---------------- STAGE 1A: TABLETOP PICKUP DESCEND & PINCH ----------------
        elif self.stage == 'pickup_descend':
            self.cmd_q[0] = TABLETOP_PRE_POWER_RAD.copy()
            self.cmd_pos[0] = self.stage_origin_pos[0] - self.origin_xyz
            r_start = self.stage_origin_pos[1] - self.origin_xyz
            # Fit the native pads against opposite sides of the cable with table clearance.
            r_pick = _quat_wxyz_to_rotmat(TABLETOP_PINCH_QUAT_WXYZ[pinch_profile])
            pickup_offset = TABLETOP_PINCH_OFFSET_M[pinch_profile]
            close_q = TABLETOP_PINCH_CLOSED_RAD[pinch_profile]
            open_q = TABLETOP_PINCH_OPEN_RAD[pinch_profile]
            r_start_rot = self.stage_origin_rot[1]
            u_turn = _smoothstep(age / 1.2)
            self.cmd_rot[1] = r_start_rot @ Rotation.from_rotvec(
                u_turn * Rotation.from_matrix(r_start_rot.T @ r_pick).as_rotvec()
            ).as_matrix()

            if age <= 1.9 or self.table_pickup_wire_point is None:
                if material_pickup:
                    # The fine-node tabletop pinch closes around this solver contact sample.
                    if self.multibore_relay:
                        right_y, left_y = _tabletop_capture_targets(self.wire_length_m, node_spacing_m)
                        right_index = int(np.argmin(np.abs(nodes_local_env[:, 1] - right_y)))
                        left_index = int(np.argmin(np.abs(nodes_local_env[:, 1] - left_y)))
                    else:
                        right_index, left_index = 51, 35
                    wire_point = nodes_local_env[right_index]
                    # Register the palm probe before the pinch bends the cable.
                    left_point = nodes_local_env[left_index]
                    self.table_pickup_left_probe = np.array([left_point[0] + .010, left_point[1] + .0005, .38])
                else:
                    _, _, wire_point = polyline_nearest_station(
                        nodes_local_env, np.array([0.430 + self.board_spec.tabletop_x_shift_m, 0.1375, 0.305]),
                        wire_length_m=self.wire_length_m, s_min=0.55, s_max=0.85,
                    )
                    if coarse_nodes:
                        contact_node = np.argmin(np.linalg.norm(nodes_local_env - wire_point, axis=1))
                        wire_point = nodes_local_env[contact_node]
                self.table_pickup_wire_point = wire_point.copy()
            wrist_closed = self.table_pickup_wire_point + pickup_offset
            wrist_open = wrist_closed + np.array([0.0, 0.0, 0.006])
            overhead = wrist_open + np.array([0.0, 0.0, 0.060])
            u_close = _smoothstep((age - 1.9) / 0.85)
            if age < 1.2:
                self.cmd_pos[1] = r_start + u_turn * (overhead - r_start)
            elif age < 1.9:
                self.cmd_pos[1] = overhead + _smoothstep((age - 1.2) / 0.7) * (wrist_open - overhead)
            else:
                self.cmd_pos[1] = wrist_open + u_close * (wrist_closed - wrist_open)

            if age <= 2.75:
                self.cmd_q[1] = open_q + u_close * (close_q - open_q)
                self.right_pinch_close_rad = self.cmd_q[1].copy()
            else:
                preload_n = 2.8 if coarse_nodes and contacts['table_n'] < 0.85 else 1.6
                self._regulate_right_pinch(contacts, target_load_n=preload_n, tabletop=True, same_node=coarse_nodes)
            pickup_load = min(contacts['right_thumb_n'], contacts['right_index_n'])
            pinched = pickup_load >= .55 and age >= 2.75
            self.dwell = self.dwell + 1 if pinched else 0
            if self.dwell >= 10:
                self._enter('pickup_raise_for_power', sim_time_s, pads)
            elif age >= 4.2:
                self.failure_reason = 'tabletop_right_pickup_failed'
                self.done = True

        # ---------------- STAGE 1B: RAISE RIGHT & LEFT PALM ENTRY ----------------
        elif self.stage == 'pickup_raise_for_power':
            # Let the compliant pinch settle before ramping the vertical wrist velocity.
            settle_s, ramp_s = (.16, .48) if self.rgb_control else (.15, .32)
            move_s = max(0.0, age - settle_s)
            ramp_fraction = min(move_s / ramp_s, 1.0)
            rise_m = 0.048 * (
                ramp_s * ramp_fraction ** 3 * (1.0 - 0.5 * ramp_fraction)
                + max(0.0, move_s - ramp_s)
            )
            r_start = (self.rgb_carry_origin if self.rgb_control
                       else self.stage_origin_pos[1] - self.origin_xyz)
            if self.table_pickup_anchor is None:
                stations = tuple(contacts.get(key) for key in ('right_thumb_station_m', 'right_index_station_m'))
                if all(s is not None for s in stations):
                    station = float(np.mean(stations))
                else:
                    station, _, _ = polyline_nearest_station(
                        nodes_local_env, self.table_pickup_wire_point, wire_length_m=self.wire_length_m,
                    )
                self.table_pickup_anchor = (
                    station, polyline_material_xyz(nodes_local_env, station, self.wire_length_m).copy()
                )
            station, initial_grasp_point = self.table_pickup_anchor
            motion = polyline_material_xyz(nodes_local_env, station, self.wire_length_m) - initial_grasp_point
            self.table_pickup_peak_lift_m = max(self.table_pickup_peak_lift_m, float(motion[2]))
            rgb_wrap_ready = not self.rgb_control
            retain = coarse_nodes or self.multibore_relay
            if self.rgb_control and self.rgb_pickup_pad_z is not None:
                thumb_n, index_n = contacts['right_thumb_n'], contacts['right_index_n']
                pad_z = .5 * (pads_env['right']['thumb'][2] + pads_env['right']['index'][2])
                if min(thumb_n, index_n) >= .12:
                    self.table_pickup_peak_lift_m = max(
                        self.table_pickup_peak_lift_m, float(pad_z - self.rgb_pickup_pad_z))
                self.rgb_lift_m, self.rgb_lift_load_n = _rgb_tactile_lift_step(
                    self.rgb_lift_m, self.rgb_lift_load_n, rise_m, (thumb_n, index_n),
                )
                rise_m = self.rgb_lift_m
                # A reconstructed upstream segment can sit above the desk before
                # the verified pinch has carried it there. Keep the left hand
                # at standby until the right pads corroborate an actual lift.
                lift_height = .074 if self.rgb_route1 else .093
                carried = (pad_z >= self.table_top_z+lift_height and pad_z-self.rgb_pickup_pad_z >= .055
                           and min(thumb_n, index_n) >= (
                               AIRBORNE_LIFT_READY_N[0] if self.rgb_route1 else 1.40))
                if self.rgb_route1:
                    held_clear = (min(pads_env['right']['thumb'][2], pads_env['right']['index'][2])
                                  >= self.table_top_z + .025 and min(thumb_n,index_n) >= 1.1)
                    self.rgb_airborne_grip_windows = self.rgb_airborne_grip_windows + 1 if held_clear else 0
                    if self.rgb_airborne_grip_windows >= 6:
                        self.rgb_airborne_grip_blend = min(1., self.rgb_airborne_grip_blend + DT_CTRL / .38)
                if carried:
                    self.dwell += 1
                elif not (self.rgb_route1 and self.rgb_power_entry.steady_right_position is not None
                          and min(thumb_n,index_n) >= .90 and not self.rgb_grip_motion_inhibit
                          and pad_z >= self.table_top_z + lift_height):
                    self.dwell = 0
                rgb_wrap_ready = self.dwell >= 8
                self.pinch_lost_windows = self.pinch_lost_windows + 1 if max(thumb_n, index_n) < .10 else 0
                if self.pinch_lost_windows >= 14:
                    self._retry_rgb_pickup(sim_time_s, pads, 'pickup_lost_after_micro_lift')
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
            if coarse_nodes:
                rise_m = min(rise_m, self.table_pickup_peak_lift_m + 0.0015)
            if self.rgb_route1:
                self._route1_hold_for_handoff(sim_time_s, contacts, pads_env['right'])
            elif self.rgb_control:
                self.right_pinch_close_rad = _rgb_verified_carry_q(
                    self.right_pinch_close_rad, self.rgb_verified_carry,
                    (contacts['right_thumb_n'], contacts['right_index_n']), age,
                    handoff=self.rgb_lift_m >= .012, overforce_n=2.55 if self.rgb_route1 else 2.60,
                )
                self.cmd_q[1] = self.right_pinch_close_rad.copy()
            elif age <= settle_s:
                self.cmd_q[1] = self.right_pinch_close_rad.copy()
            else:
                self._regulate_right_pinch(
                    contacts, target_load_n=3.0 if retain else 2.0, tabletop=True, retain=retain or self.rgb_control,
                    same_node=coarse_nodes,
                )
                if not retain and not self.rgb_control and age >= 0.45:
                    # Stay within the opposition band that sustained the fine-node pickup.
                    thumb_ceiling = 0.423 - 0.024 * _smoothstep((age - 0.50) / 1.26)
                    self.right_pinch_close_rad[0] = min(self.right_pinch_close_rad[0], thumb_ceiling)
                    self.cmd_q[1, 0] = self.right_pinch_close_rad[0]
            lift_limit = .140 if self.rgb_route1 else .104 if self.rgb_control else .055 if low_capture else .175
            self.cmd_pos[1] = r_start + np.array([0., 0., min(lift_limit, rise_m)])

            # Project the registered probe onto the bending span, then retain its
            # measured material station when the palm starts the wrap.
            left_probe = self.table_pickup_left_probe
            if left_probe is None:
                left_probe = np.array([0.44 + self.board_spec.tabletop_x_shift_m, -0.062, 0.38])
            span_shift = .50 * (self.wire_length_m - 1.) if self.multibore_relay else 0.
            left_station, _, left_wire_pt = polyline_nearest_station(
                nodes_local_env, left_probe, wire_length_m=self.wire_length_m,
                s_min=.32 + span_shift, s_max=.55 + span_shift,
            )
            if self.rgb_control and self.rgb_table_pickup is not None:
                # During lift the original palm station is identified by the
                # registered tabletop probe, not by nearest height to the raised wrist.
                target_y = self.rgb_table_pickup[1, 1]
                # Match the observed cable at the original palm's longitudinal position.
                offset = int(np.argmin(np.abs(nodes_local_env[:, 1] - target_y)))
                left_station = offset * node_spacing_m
                left_wire_pt = nodes_local_env[offset].copy()
            l_pocket_vec = self.cmd_rot[0] @ LEFT_POWER_POCKET_LOCAL_M
            thumb_ready = _smoothstep((self.table_pickup_peak_lift_m - 0.018) / 0.035)
            entry_q = TABLETOP_POWER_ENTRY_RAD if coarse_nodes else TABLETOP_FINE_POWER_ENTRY_RAD
            self.cmd_q[0] = TABLETOP_PRE_POWER_RAD + thumb_ready * (entry_q - TABLETOP_PRE_POWER_RAD)
            capture_height = .331 if adaptive_pickup else .337
            if self.rgb_control and not low_capture:
                start = self.stage_origin_pos[0]-self.origin_xyz
                self.cmd_pos[0] = start
                if self.rgb_route1 and self.rgb_table_pickup is not None:
                    desk_right, desk_left = self.rgb_table_pickup
                    right = pads_env['right']
                    left = pads_env['left']
                    left_wire_pt = _rgb_fk_handoff_point(
                        right['pinch_mid'], desk_right, desk_left, self.rgb_wrap_visual_point,
                        material_backoff=True, registered_offset=self.rgb_wrap_registered_offset,
                        backoff_m=self.rgb_handoff_backoff_m,
                    )
                    capture = left_wire_pt - l_pocket_vec
                    capture[2] = max(.362, capture[2] - .002)
                    reach_x = left['pocket'][0] - left['entry_points'][:, 0].min()
                    # Standby must clear the finger envelope before any descent.
                    outside_x = capture[0] + max(.110, reach_x + self.wire_radius_m + .013)
                    registered = self.rgb_wrap_registered_offset is not None
                    pad_above_table = float(right['pinch_mid'][2] - self.table_top_z)
                    height_ready = left_wire_pt[2] >= self.table_top_z + .058
                    threshold = self.table_top_z + .050
                    if not height_ready and registered and pad_above_table >= .095 and left_wire_pt[2] >= threshold:
                        low_standby = self.rgb_power_entry.standby_target(capture, outside_x, under_wire=True)
                        height_ready = handoff_clearance(
                            left['entry_points'], right['entry_points'], low_standby-left['base_pos'],
                            table_z=self.table_top_z, front_x=self.rgb_board_front_x,
                        )
                    at_cap = pad_above_table >= self.rgb_lift_cap_m - .003
                    if at_cap and registered and not height_ready and not self.rgb_hold_probe:
                        self.rgb_lift_cap_windows += 1
                        if self.rgb_lift_cap_windows >= 8:
                            lift_cap = .100 if self.board_spec.name == 'one_peg_one_bore_compact' else .105
                            self.rgb_lift_cap_m = min(lift_cap, self.rgb_lift_cap_m + .005)
                            self.rgb_lift_cap_windows = 0
                    else:
                        self.rgb_lift_cap_windows = 0
                    stop_here = height_ready and registered and pad_above_table >= .090
                    entry = self.rgb_power_entry
                    compact_clearance = 'not_required'
                    compact_audit = []
                    compact_candidate = None
                    if self.board_spec.name == 'one_peg_one_bore_compact':
                        compact_clearance = 'unseen_arc'
                        if self.rgb_wrap_arc is not None and registered:
                            compact_clearance = 'limited'
                            entry.extra_drop_m = 0.
                            direction = np.asarray(desk_left)-desk_right
                            direction[2] = 0.
                            direction /= max(np.linalg.norm(direction), 1.e-9)
                            distances = np.dot(self.rgb_wrap_arc-right['pinch_mid'], direction)
                            choices = []
                            for backoff in (.145, .150, .155, .160):
                                band = abs(distances-backoff) <= .006
                                if not np.any(band):
                                    compact_audit.append(dict(backoff_mm=1000.*backoff, arc_supported=False))
                                    continue
                                point = np.median(self.rgb_wrap_arc[band], axis=0)
                                goal = point-l_pocket_vec
                                goal[2] = max(.362, goal[2]-.002)
                                outer = goal[0]+max(.110, reach_x+self.wire_radius_m+.013)
                                # Translate the link envelope to the deepest horizontal
                                # search point and sweep it back to the outboard start.
                                final = goal - [0., 0., .010]
                                translation = final-left['base_pos']
                                front_margin = (None if self.rgb_board_front_x is None else
                                                float(np.min(left['entry_points'][:, 0]+translation[0])
                                                      - self.rgb_board_front_x - .005))
                                detail = dict(backoff_mm=1000.*backoff, arc_supported=True,
                                              front_margin_mm=None if front_margin is None else 1000.*front_margin)
                                drop = compact_entry_underreach(
                                    left['entry_points']+translation, left['pocket']+translation,
                                    self.rgb_wrap_arc, self.table_top_z, self.wire_radius_m,
                                    sweep_m=outer-final[0], raise_into_palm=True, audit=detail,
                                    link_names=left['entry_link_names'],
                                )
                                if drop is not None:
                                    final[2] -= drop
                                safe = (drop is not None and front_margin is not None and front_margin >= 0.
                                        and handoff_clearance(
                                            left['entry_points'], right['entry_points'], final-left['base_pos'],
                                            table_z=self.table_top_z, front_x=self.rgb_board_front_x))
                                detail['admissible'] = safe
                                compact_audit.append(detail)
                                if safe and point[2] >= self.table_top_z+.055:
                                    margin = min(detail['table_margin_mm']-1000.*drop, 1000.*front_margin)
                                    choices.append((margin, backoff, point, goal, outer, drop))
                            if choices:
                                best = max(choices, key=lambda choice: choice[0])
                                stable = next((item for item in choices
                                               if item[1] == self.rgb_handoff_backoff_m
                                               and item[0] >= best[0]-2.), best)
                                if np.linalg.norm(left['base_pos']-entry.standby_target(
                                        stable[3], stable[4], under_wire=True, extra_drop_m=stable[5])) <= .065:
                                    compact_candidate = (*stable, self.rgb_wrap_arc.copy())
                                if entry.standby_route is None:
                                    _, self.rgb_handoff_backoff_m, left_wire_pt, capture, outside_x, entry.extra_drop_m = stable
                                    compact_clearance = 'checked'
                                    stop_here = pad_above_table >= .090
                    if self.board_spec.name == 'one_peg_one_bore_compact':
                        locked = entry.standby_route or compact_candidate
                        if locked is not None:
                            _, _, _, goal, outer, drop, cached_arc = locked
                            final = goal - [0., 0., .010+drop]
                            shift = final-left['base_pos']
                            horizontal_shift = shift + [0., 0., drop]
                            have_new_arc = self.rgb_wrap_arc is not None and self.rgb_wrap_visual_s is not None and (
                                sim_time_s-self.rgb_wrap_visual_s <= 3*DT_CTRL+1.e-6)
                            arc = self.rgb_wrap_arc if have_new_arc else cached_arc
                            required = compact_entry_underreach(
                                left['entry_points']+horizontal_shift, left['pocket']+horizontal_shift,
                                arc, self.table_top_z, self.wire_radius_m,
                                sweep_m=outer-final[0], raise_into_palm=True,
                            )
                            conflict = (not handoff_clearance(
                                left['entry_points'], right['entry_points'], shift,
                                table_z=self.table_top_z, front_x=self.rgb_board_front_x,
                            ) or required is None or required > drop+1.e-6)
                            new_route = (*locked[:-1], arc.copy()) if have_new_arc else compact_candidate
                            locked = entry.remember_standby_route(
                                sim_time_s, route=new_route, supported=have_new_arc, conflict=conflict,
                            )
                            if locked is not None:
                                _, self.rgb_handoff_backoff_m, left_wire_pt, capture, outside_x, entry.extra_drop_m, _ = locked
                                compact_clearance = 'checked'
                                stop_here = pad_above_table >= .090
                            else:
                                compact_clearance = 'limited'
                    hold_height_reached = self.rgb_hold_probe and .090 <= pad_above_table <= .106
                    hold_min_n, hold_max_n = AIRBORNE_LIFT_READY_N
                    steady = ((stop_here or hold_height_reached) and hold_min_n <= min(thumb_n,index_n)
                              and max(thumb_n,index_n) <= hold_max_n and not self.rgb_grip_motion_inhibit)
                    entry.steady_right_windows = entry.steady_right_windows+1 if steady else 0
                    if entry.steady_right_windows >= 4 and entry.steady_right_position is None:
                        entry.steady_right_position = right['base_pos'].copy()
                        self.events.setdefault('rgb_steady_right_hold', round(sim_time_s, 5))
                    right_step = np.clip(self.rgb_lift_cap_m - pad_above_table, 0., .0012)
                    if entry.steady_right_position is not None:
                        self.cmd_pos[1] = entry.steady_right_position.copy()
                    else:
                        self.cmd_pos[1, 2] = min(self.cmd_pos[1, 2], right['base_pos'][2]+(
                            0. if self.rgb_grip_pause or stop_here and not self.rgb_hold_probe else right_step))
                    standby_goal = entry.standby_target(capture, outside_x, under_wire=True,
                                                         extra_drop_m=entry.extra_drop_m)
                    if not (registered and left_wire_pt[2] >= self.table_top_z + .045):
                        # Wait outboard until stereo supports a clear approach beneath the arc.
                        capture[2] = left['base_pos'][2]+.010+entry.extra_drop_m
                    standby_safe = (not self.rgb_grip_motion_inhibit
                                    and (entry.steady_right_position is not None or
                                         np.linalg.norm(left['base_pos'][:2]-standby_goal[:2]) > .005))
                    early_standby = (not self.rgb_hold_probe and not registered
                                     and self.board_spec.name == 'one_peg_one_bore'
                                     and not self.rgb_grip_motion_inhibit)
                    if early_standby:
                        measured = left['base_pos']
                        tabletop_goal = desk_left-l_pocket_vec
                        wire_x = max(desk_left[0], left_wire_pt[0])
                        safe_x = max(outside_x, tabletop_goal[0]+.110,
                                     measured[0]+wire_x-left['entry_points'][:,0].min()+.018)
                        shift = np.array([np.clip(safe_x-measured[0], 0., .004),0.,0.])
                        if left['entry_points'][:,0].min() >= wire_x+.016:
                            shift[1] = np.clip(tabletop_goal[1]-measured[1],-.003,.003)
                        self.cmd_pos[0] = self._route1_left_entry(pads_env, measured+shift)
                    elif not standby_safe:
                        self.cmd_pos[0] = left['base_pos'].copy()
                    elif not self.rgb_hold_probe:
                        standby = self.rgb_power_entry.standby_step(
                            left['base_pos'], capture, outside_x, under_wire=True)
                        self.cmd_pos[0] = self._route1_left_entry(pads_env, standby)
                    else:
                        holding = (hold_height_reached and entry.steady_right_position is not None
                                   and min(thumb_n,index_n) >= 1.1 and max(thumb_n,index_n) <= 3.5
                                   and contacts['left_loaded_digits'] == 0
                                   and contacts['left_palm_n'] < .05)
                        self.rgb_hold_probe_windows = self.rgb_hold_probe_windows+1 if holding else 0
                        if not holding:
                            self.rgb_hold_probe_station_m = None
                        elif self.rgb_hold_probe_station_m is None and all(
                            station is not None for station in self.rgb_grip_material_stations
                        ):
                            self.rgb_hold_probe_station_m = .5*sum(self.rgb_grip_material_stations)
                    self.rgb_handoff_gates = dict(
                        right_height_m=pad_above_table, right_height_limit_m=self.rgb_lift_cap_m,
                        upstream_height_m=float(left_wire_pt[2]-self.table_top_z), registered=registered,
                        right_dwell_windows=self.dwell, left_outboard_ready=self.rgb_power_entry.ready,
                        left_standby_target_m=standby_goal.tolist(),
                        left_standby_error_m=float(np.linalg.norm(left['base_pos']-standby_goal)),
                        grip_probe_windows=self.rgb_hold_probe_windows, grip_pause=self.rgb_grip_pause,
                        compact_underreach_mm=1000.*entry.extra_drop_m, compact_clearance=compact_clearance,
                        compact_candidates=compact_audit, compact_route_locked=entry.standby_route is not None,
                        steady_right_hold=entry.steady_right_position is not None,
                    )
                    left_station, _, _ = polyline_nearest_station(
                        nodes_local_env, left_wire_pt, wire_length_m=self.wire_length_m,
                        s_max=max(.35, station - .075),
                    )
                    if contacts['left_loaded_digits'] and contacts['left_palm_n'] < .08:
                        self.cmd_pos[0] = self._route1_left_entry(pads_env, left['base_pos'] + [.002, 0., 0.])
                        self.rgb_pickup_audit['standby_precontact_windows'] = (
                            self.rgb_pickup_audit.get('standby_precontact_windows', 0) + 1)
                    rgb_wrap_ready = (rgb_wrap_ready and stop_here and not self.rgb_hold_probe and not self.rgb_grip_pause
                                      and compact_clearance in ('checked', 'not_required')
                                      and entry.steady_right_position is not None
                                      and self.rgb_power_entry.ready and contacts['left_loaded_digits'] == 0
                                      and np.linalg.norm(left['base_pos']-standby_goal) <= .005)
                else:
                    self.cmd_q[0] = TABLETOP_PRE_POWER_RAD.copy()
                if rgb_wrap_ready:
                    self.table_pickup_left_station = left_station
                    self._enter('airborne_power_wrap', sim_time_s, pads)
                    if self.rgb_route1:
                        self.rgb_wrap_wire_target = left_wire_pt.copy()
            elif low_capture:
                supported_height = self.table_top_z + self.wire_radius_m
                # Align longitudinally and vertically first, with the open
                # fingers outside the cable until the low entry gate is met.
                pocket = left_wire_pt + np.array([.105, 0., 0.])
                target = pocket - l_pocket_vec
                target[2] = max(target[2], self.table_top_z + .068)
                start = self.stage_origin_pos[0] - self.origin_xyz
                self.cmd_pos[0] = start + _smoothstep(age / .80) * (target - start)
                palm_distance = float(np.linalg.norm(pads_env['left']['pocket'] - left_wire_pt))
                if contacts['left_total_n'] > 30.:
                    self.failure_reason = 'tabletop_low_capture_overload'
                    self.done = True
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
                if _low_tabletop_capture_ready(left_wire_pt[2], supported_height, palm_distance,
                                                min(contacts['right_thumb_n'], contacts['right_index_n'])):
                    self.table_pickup_left_station = left_station
                    self.events['tabletop_low_dual_capture'] = round(sim_time_s, 5)
                    self._enter('airborne_power_wrap', sim_time_s, pads)
            elif left_wire_pt[2] < capture_height or not rgb_wrap_ready:
                # Descend outside the fingers' reach before closing the lateral gap.
                lower = _smoothstep((self.table_pickup_peak_lift_m - 0.015) / 0.024)
                near = _smoothstep((left_wire_pt[2] - capture_height + .004) / .004)
                standby = left_wire_pt - l_pocket_vec + np.array([0.105 - 0.050 * near, 0.0, -0.002])
                standby[2] = max(standby[2], 0.410 - 0.048 * lower)
                start = self.stage_origin_pos[0] - self.origin_xyz
                self.cmd_pos[0] = start + _smoothstep(age / 0.8) * (standby - start)
            else:
                self.table_pickup_left_station = left_station
                self._enter('airborne_power_wrap', sim_time_s, pads)

            raise_budget_s = 4.35 + (500 * DT_CTRL if self.rgb_hold_probe else 0.)
            if age >= raise_budget_s and self.stage == 'pickup_raise_for_power':
                if self.rgb_control:
                    self._retry_rgb_pickup(sim_time_s, pads, 'insufficient_wire_height_for_power')
                else:
                    self.failure_reason = 'insufficient_wire_height_for_power'
                    self.done = True

        # ---------------- STAGE 1C: AIRBORNE LEFT POWER WRAP ----------------
        elif self.stage == 'airborne_power_wrap':
            if self.rgb_route1 and self.rgb_verified_carry is not None:
                self._route1_hold_for_handoff(sim_time_s, contacts, pads_env['right'])
            elif self.rgb_control and self.rgb_verified_carry is not None:
                self.right_pinch_close_rad = _rgb_verified_carry_q(
                    self.right_pinch_close_rad, self.rgb_verified_carry,
                    (contacts['right_thumb_n'], contacts['right_index_n']), sim_time_s-self.rgb_carry_started_s,
                    handoff=True, handoff_min_n=1.78, overforce_n=2.55 if self.rgb_route1 else 2.60,
                )
                self.cmd_q[1] = self.right_pinch_close_rad.copy()
            else:
                self._regulate_right_pinch(
                    contacts, target_load_n=3.0, tabletop=True, retain=True, same_node=coarse_nodes,
                    late_hold=age >= 0.70,
                )
            right_start = self.stage_origin_pos[1] - self.origin_xyz
            entry_lift = np.array([0., 0., .020 * _smoothstep(age / .34) if low_capture else 0.])
            self.cmd_pos[1] = right_start + entry_lift
            if self.rgb_control:
                left_pad = pads_env['left']['pocket']
                touched = (self.rgb_power_entry.palm_latched if self.rgb_route1 else
                           contacts['left_loaded_digits'] >= 1 or contacts['left_palm_n'] >= .05)
                if touched and self.rgb_wrap_first_contact is None:
                    self.rgb_wrap_first_contact = left_pad.copy()
                if self.rgb_wrap_first_contact is not None:
                    delta = left_pad-self.rgb_wrap_first_contact
                    target = np.clip(.45*delta, [-.006,-.006,-.003], [.006,.006,.003])
                    if self.rgb_route1:
                        toward_palm = left_pad-pads_env['right']['pinch_mid']
                        toward_palm[2] = 0.
                        toward_palm /= max(np.linalg.norm(toward_palm), 1.e-9)
                        if self.rgb_power_entry.palm_latched:
                            target += .002*_smoothstep(contacts['left_palm_n']/.15)*toward_palm
                            target *= min(1.,.002/max(np.linalg.norm(target),1.e-9))
                        else:
                            target = np.zeros(3)
                    cap = .00025 if self.rgb_route1 else .00065
                    self.rgb_wrap_right_trim += np.clip(target-self.rgb_wrap_right_trim, -cap, cap)
                self.cmd_pos[1] = self.rgb_wrap_position+self.rgb_wrap_right_trim
            if self.table_pickup_anchor is not None and not self.rgb_control:
                station, _ = self.table_pickup_anchor
                right_wire_pt = polyline_material_xyz(nodes_local_env, station, self.wire_length_m)
                if self.table_wrap_right_point is None:
                    self.table_wrap_right_point = right_wire_pt.copy()
                drift = right_wire_pt - self.table_wrap_right_point - entry_lift
                if coarse_nodes:
                    thumb_load = contacts['right_thumb_n']
                    index_load = contacts['right_index_n']
                    drift[0] += np.clip((thumb_load - index_load) * 0.0015, -0.002, 0.002)
                    drift[2] -= min(0.0015, max(0.0, 1.6 - min(thumb_load, index_load)) * 0.001)
                    drift = np.clip(drift, [-0.006, -0.005, -0.015], [0.006, 0.005, 0.004])
                elif low_capture:
                    thumb, index = contacts['right_thumb_n'], contacts['right_index_n']
                    drift[0] += .0015 * (thumb - index)
                    drift = np.clip(drift, [-.010, -.008, -.010], [.010, .008, .008])
                elif adaptive_pickup and self.multibore_relay:
                    # The longer free span can rotate against the pinch as the palm
                    # takes load. Follow the actual material point before it slips.
                    drift = np.clip(drift, [-.014, -.012, -.015], [.014, .012, .010])
                else:
                    drift = np.clip(drift, [-0.004, -0.004, -0.008], [0.004, 0.004, 0.004])
                self.cmd_pos[1] = right_start + drift + entry_lift

            left_wire_pt = polyline_material_xyz(
                nodes_local_env, self.table_pickup_left_station, self.wire_length_m,
            )
            if self.rgb_control:
                if self.rgb_table_pickup is not None:
                    desk_right, desk_left = self.rgb_table_pickup
                    right_fk = pads_env['right']['pinch_mid']
                    left_wire_pt = _rgb_fk_handoff_point(
                        right_fk, desk_right, desk_left, self.rgb_wrap_visual_point,
                        material_backoff=self.rgb_route1, registered_offset=self.rgb_wrap_registered_offset,
                        backoff_m=self.rgb_handoff_backoff_m if self.rgb_route1 else None)
                if self.rgb_wrap_wire_target is None:
                    self.rgb_wrap_wire_target = left_wire_pt.copy()
                if not self.rgb_route1:
                    self.rgb_wrap_wire_target += np.clip(
                        left_wire_pt-self.rgb_wrap_wire_target, -.0008, .0008)
                left_wire_pt = self.rgb_wrap_wire_target.copy()
            left_station = self.table_pickup_left_station
            tangent = polyline_material_xyz(nodes_local_env, left_station + 0.045, self.wire_length_m)
            tangent -= polyline_material_xyz(nodes_local_env, left_station - 0.045, self.wire_length_m)
            left_ref = self.stage_origin_rot[0]
            tilt = _rot_between(left_ref[:, 0], tangent, max_rad=0.18)
            tilt_blend = _smoothstep((age - 0.32) / 0.30)
            if self.rgb_route1:
                # The palm is the contact reference for Route 1. Tilting the
                # fixed wrist here would sweep the hand pocket away from it.
                tilt_blend = 0.
            tilt_vec = Rotation.from_matrix(tilt).as_rotvec() * tilt_blend
            self.cmd_rot[0] = (left_ref.copy() if self.rgb_control and not self.rgb_route1 else
                               Rotation.from_rotvec(tilt_vec).as_matrix() @ left_ref)
            if low_capture:
                # Tip the extended fingers off the support surface before
                # bringing them across the cable, then settle the palm on load.
                outward_roll = .20 * (1. - _smoothstep(self.table_power_close_s / .24))
                self.cmd_rot[0] = Rotation.from_rotvec([0., outward_roll, 0.]).as_matrix() @ self.cmd_rot[0]
            seating = clearance_bow = 0.0
            if not coarse_nodes and not self.rgb_route1 and self.table_power_close_s > 0.0:
                pocket_distance = np.linalg.norm(pads_env['left']['pocket'] - left_wire_pt)
                seating = _smoothstep((age - 0.25) / 0.34) * _smoothstep((0.025 - pocket_distance) / 0.010)
                adjust = Rotation.from_rotvec(seating * np.array([-0.329451, -0.123792, 0.217587]))
                self.cmd_rot[0] = adjust.as_matrix() @ self.cmd_rot[0]
                clearance_bow = 0.005 * _smoothstep((age - 0.24) / 0.09) * (1.0 - _smoothstep((age - 0.48) / 0.12))
            l_pocket_vec = self.cmd_rot[0] @ LEFT_POWER_POCKET_LOCAL_M
            left_start = self.stage_origin_pos[0] - self.origin_xyz
            desired_l = left_wire_pt - l_pocket_vec
            # Keep the open knuckles above the tabletop while turning along the wire.
            clearance_z = 0.362 + 0.005 * tilt_blend + clearance_bow
            desired_l += seating * np.array([0.001707, 0.001178, 0.002031])
            if adaptive_pickup and self.multibore_relay:
                self.table_power_seat_offset_m = _power_seat_phase_offset_m(
                    self.table_power_seat_offset_m, age, node_spacing_m,
                    contacts['left_palm_n'], contacts['left_loaded_digits'],
                )
                direction = tangent / max(1.e-9, np.linalg.norm(tangent))
                desired_l += self.table_power_seat_offset_m * direction
            desired_l[2] = max(desired_l[2] - 0.002 * (1.0 - tilt_blend), clearance_z)
            if not coarse_nodes and self.table_power_close_s > 0.0:
                transition = _smoothstep((age - 0.28) / 0.105) * (1.0 - _smoothstep((age - 0.51) / 0.09))
                desired_l += transition * np.array([0.00187, 0.00082, -0.00251])
            entry_s = (.26 if self.rgb_route1 else .55 if self.rgb_control else
                       .31 if low_capture else .44 if coarse_nodes else .20 if adaptive_pickup else .26)
            open_first = self.rgb_control and self.rgb_pickup_audit['left_wrap_retries'] > 0
            entry_age = age - (.20 if open_first else .16 if low_capture else 0.)
            self.cmd_pos[0] = left_start + _smoothstep(entry_age / entry_s) * (desired_l - left_start)
            if self.rgb_control and not self.rgb_route1:
                left_pocket = pads_env['left']['pocket']
                target, self.rgb_wrap_phase = _rgb_underhand_approach(
                    left_pocket, left_wire_pt, self.table_top_z+self.wire_radius_m,
                    self.rgb_wrap_phase, contacts['left_palm_n'],
                )
                self.cmd_pos[0] = target - l_pocket_vec
                if self.rgb_wrap_phase >= 1 and self.rgb_wrap_lower_s is None:
                    self.rgb_wrap_lower_s = sim_time_s
            floor = self.table_top_z+.052 if self.rgb_control and not self.rgb_route1 else .362+.005*tilt_blend
            self.cmd_pos[0, 2] = max(self.cmd_pos[0, 2], floor)
            if low_capture:
                if self.table_wrap_palm_x is None and contacts['left_palm_n'] >= .10:
                    self.table_wrap_palm_x = pads_env['left']['base_pos'][0]
                if self.table_wrap_palm_x is not None:
                    self.cmd_pos[0, 0] = np.clip(
                        self.cmd_pos[0, 0], self.table_wrap_palm_x - .004, self.table_wrap_palm_x + .012,
                    )

            right_held = min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.10
            self.pinch_lost_windows = 0 if right_held else self.pinch_lost_windows + 1
            cable_clear = left_wire_pt[2] >= self.table_top_z + self.wire_radius_m + (.010 if low_capture else .015)
            if self.rgb_control:
                tactile_touch = (contacts['left_palm_n'] >= .05 or contacts['left_loaded_digits'] >= 2)
                grasp_plane = pads_env['left']['pocket'][2]
                cable_clear = cable_clear or (
                    tactile_touch and grasp_plane >= self.table_top_z + self.wire_radius_m + .010)
            pocket_distance = np.linalg.norm(pads_env['left']['pocket'] - left_wire_pt)
            at_palm = pocket_distance <= 0.020
            close_start_s, close_distance_m, close_ramp_s = (
                (0.20, 0.020, 0.50) if coarse_nodes else
                (0.06, 0.030, 0.23) if adaptive_pickup else (0.08, 0.030, 0.32)
            )
            if self.rgb_route1:
                desired_l[2] += self.rgb_wrap_retry_z_m
            tactile_seated = False
            grip_paused = self.rgb_route1 and self.rgb_grip_pause and not self.table_power_locked
            if grip_paused:
                self.cmd_pos[1] = pads_env['right']['base_pos'].copy()
            near_continue = (grip_paused and not self.rgb_grip_motion_inhibit and cable_clear
                             and pocket_distance <= .006 and .0 <= contacts['left_palm_n'] < .27
                             and (contacts['left_loaded_digits'] == 0 or contacts['left_palm_n'] >= .05
                                  or self.rgb_power_entry.cradle_tactile_confirmed))
            handoff_paused = grip_paused and not near_continue
            if self.rgb_control and not coarse_nodes and contacts['left_palm_n'] >= .05:
                close_start_s, close_ramp_s = .06, .24
                tactile_seated = contacts['left_loaded_digits'] >= 2 and pocket_distance <= .035 and cable_clear
            if self.rgb_control:
                if self.rgb_route1:
                    entry = self.rgb_power_entry
                    load = contacts['left_palm_n']
                    right_support = min(contacts['right_thumb_n'], contacts['right_index_n'])
                    caught_cable = entry.retain_caught_cable(
                        contacts, right_lost_windows=self.pinch_lost_windows, cable_clear=cable_clear,
                        opposing_support=opposing_power_support(
                            contacts, pads_env['left']['active_q_rad'],
                            minimum_total_n=.40 if self.table_power_locked else .65))
                    still_supported = (right_held or self.table_power_locked or caught_cable) and cable_clear
                    physical_palm = load >= .05 and cable_clear
                    was_latched = entry.palm_latched
                    cradle_supported = (was_latched and entry.cradle_tactile_confirmed
                                        and (load >= .015 or contacts['left_loaded_digits'] > 0))
                    valid = still_supported and (physical_palm or cradle_supported
                                                 or pocket_distance <= .035)
                    armed = valid and (right_support >= (.35 if physical_palm else .85) or was_latched or caught_cable)
                    pocket = pads_env['left']['pocket']
                    rotation = pads_env['left']['base_rot']
                    contact_local = (left_wire_pt-pocket) @ rotation
                    contact_aligned = (abs(contact_local[0]) <= .018 and abs(contact_local[1]) <= .014
                                       and abs(contact_local[2]) <= .016)
                    arc_aligned = False
                    cradle = self.rgb_wrap_cradle_arc
                    if cradle is not None and 0. <= sim_time_s-cradle[0] <= .12 and right_support >= 1.05:
                        shift = pads_env['right']['pinch_mid']-cradle[1]
                        if np.linalg.norm(shift) <= .010:
                            local = (cradle[2]+shift-pocket) @ rotation
                            arc_aligned = bool(np.any((abs(local[:,0]) <= .012) & (abs(local[:,1]) <= .009)
                                                      & (abs(local[:,2]) <= .009)))
                    # Optical-only closure starts at the seating waypoint.
                    # Cable contact can arm immediately during the approach.
                    arc_aligned = arc_aligned and (was_latched or (
                        entry.vertical_entry and abs(desired_l[2]-pads_env['left']['base_pos'][2]) <= .004))
                    if cradle_supported:
                        armed = still_supported and (right_support >= .35 or self.table_power_locked or caught_cable)
                    tactile = max(load, max(contacts['left_digit_loads_n'], default=0.))
                    previous_ramp_s = entry.close_ramp_s
                    progress = _smoothstep(self.table_power_close_s/previous_ramp_s)
                    if entry.observe_cradle(tactile, palm_n=load, digits=contacts['left_loaded_digits'],
                                            contact_aligned=contact_aligned or self.table_power_locked,
                                            arc_aligned=arc_aligned, close_fraction=progress,
                                            valid=armed and entry.distal_overload_windows < 3):
                        self.rgb_wrap_phase = 2
                        close_ramp_s = entry.close_ramp_s
                        self.table_power_close_s *= close_ramp_s / previous_ramp_s
                        self.events.setdefault('rgb_power_close_started', round(sim_time_s, 5))
                        if not was_latched:
                            self.rgb_wrap_lower_s = sim_time_s
                        if entry.palm_supports_closing and (
                                caught_cable or self.table_power_locked or not handoff_paused and not self.rgb_grip_motion_inhibit):
                            self.table_power_close_s += DT_CTRL
                    else:
                        self.rgb_wrap_phase = 1
                        self.table_power_close_s = 0.
                        if was_latched:
                            self.table_power_locked = False
                    if armed and physical_palm:
                        self.events.setdefault('rgb_palm_contact', round(sim_time_s, 5))
                    if entry.reopen_requested:
                        self.rgb_pickup_audit['cradle_air_reopens'] = self.rgb_pickup_audit.get('cradle_air_reopens',0)+1
                        if self.rgb_pickup_audit['left_wrap_retries'] >= 1:
                            self.failure_reason = 'tabletop_cradle_air_grasp'
                            self.done = True
                        else:
                            self.rgb_pickup_audit['left_wrap_retries'] += 1
                            self.rgb_wrap_retry_z_m = float(np.clip(
                                left_wire_pt[2]-pocket[2], -.004, .004))
                            self.rgb_power_entry = PowerEntry()
                            self.rgb_power_entry.extra_drop_m = entry.extra_drop_m
                            self._enter('airborne_power_wrap', sim_time_s, pads)
                        self.cmd_q[0] = TABLETOP_FINE_POWER_ENTRY_RAD.copy()
                        self.cmd_pos[0] = pads_env['left']['base_pos'].copy()
                        return self.cmd_pos, self.cmd_rot, self.cmd_q
                    if (pocket_distance <= .035 or age >= 2.20) and self.rgb_wrap_lower_s is None:
                        self.rgb_wrap_lower_s = sim_time_s
                elif not grip_paused and self.rgb_wrap_phase == 2 and right_held and cable_clear:
                    self.table_power_close_s += DT_CTRL
                elif not grip_paused and not self.table_power_locked:
                    self.table_power_close_s = max(0., self.table_power_close_s-DT_CTRL)
            elif entry_age >= close_start_s and cable_clear and pocket_distance <= close_distance_m:
                self.table_power_close_s += DT_CTRL
            if self.rgb_route1:
                left = pads_env['left']
                entry = self.rgb_power_entry
                measured_left = left['active_q_rad']
                seated_curl = (entry.palm_latched and entry.cradle_tactile_confirmed
                               and np.all(measured_left[2:6] >= .65))
                if seated_curl and contacts['left_total_n'] < 5. and not handoff_paused:
                    entry.seat_extension_m = .0035
                fingers_only = contacts['left_loaded_digits'] > 0 and contacts['left_palm_n'] < .05
                entry.distal_overload_windows = (
                    entry.distal_overload_windows + 1 if fingers_only and contacts['left_total_n'] > .75 else 0)
                if handoff_paused or (not self.table_power_locked and self.rgb_grip_motion_inhibit):
                    target = left['base_pos'].copy()
                elif open_first and not entry.ready:
                    reach_x = left['pocket'][0] - left['entry_points'][:, 0].min()
                    outside_x = desired_l[0] + max(.110, reach_x + self.wire_radius_m + .013)
                    target = entry.standby_step(left['base_pos'], desired_l, outside_x, under_wire=True)
                elif entry.distal_overload_windows >= 3 or (fingers_only and not entry.palm_latched and min(
                    contacts['right_thumb_n'], contacts['right_index_n']
                ) < 1.1):
                    target = left['base_pos'] + [.0015, 0., 0.]
                    self.rgb_wrap_lower_s = min(self.rgb_wrap_lower_s or sim_time_s, sim_time_s - 1.1)
                elif self.table_power_locked:
                    target = left['base_pos'].copy()
                elif contacts['left_palm_n'] >= .08 and not armed:
                    target = left['base_pos'].copy()
                else:
                    # Only combine lowering and approach while even the proposed
                    # step leaves the open distal pads outside the guarded wire.
                    diagonal_clear = (left['entry_points'][:, 0].min() - .010
                                      > left_wire_pt[0] + self.wire_radius_m + .013)
                    under_drop = (.003 if (not entry.vertical_entry and
                        abs(left['base_pos'][0]-desired_l[0]) <= .060 and
                        np.min(left['entry_points'][:,2]) >= self.table_top_z+.009) else 0.)
                    target = entry.approach_step(
                        left['base_pos'], desired_l, digits=contacts['left_loaded_digits'],
                        palm_n=contacts['left_palm_n'], under_wire=True, fast_transit=True,
                        compact_cradle=self.board_spec.name == 'one_peg_one_bore_compact',
                        diagonal_clear=diagonal_clear, under_drop_m=under_drop,
                        seating_enabled=(not self.rgb_grip_load_dropping and self.rgb_grip_slip_windows == 0
                                         and (not fingers_only or cradle_supported) and min(
                                             contacts['right_thumb_n'],contacts['right_index_n'])
                                             >= (.35 if physical_palm or cradle_supported else .85)),
                    )
                    if near_continue:
                        target = entry.low_load_step(left['base_pos'], target)
                self.cmd_pos[0] = self._route1_left_entry(pads_env, target)
                self.cmd_rot[0] = left['base_rot'].copy()
                if seated_curl and not handoff_paused and not self.rgb_grip_motion_inhibit:
                    progress = _smoothstep(max(0., self.table_power_close_s-.05)/.26)
                    rotation = Rotation.from_rotvec(progress*np.array([-.329451,-.123792,.217587])).as_matrix()
                    goal = rotation @ left_ref
                    increment = Rotation.from_matrix(goal @ left['base_rot'].T).as_rotvec()
                    increment *= min(1., .012/max(np.linalg.norm(increment),1.e-9))
                    rotation = Rotation.from_rotvec(increment).as_matrix()
                    pocket = left['pocket']
                    translation = self.cmd_pos[0]-left['base_pos']
                    if all(handoff_clearance(
                            pocket+(left['entry_points']-pocket)
                            @ Rotation.from_rotvec(fraction*increment).as_matrix().T,
                            pads_env['right']['entry_points'], fraction*translation,
                            table_z=self.table_top_z, front_x=self.rgb_board_front_x,
                    ) for fraction in (.5,1.)):
                        self.cmd_pos[0] += (rotation-np.eye(3)) @ (left['base_pos']-pocket)
                        self.cmd_rot[0] = rotation @ left['base_rot']
                shift = self.cmd_pos[0]-left['base_pos']
                xy_gap = desired_l[:2]-left['base_pos'][:2]
                behind_wire = (entry.ready and not entry.vertical_entry
                               and -.055 <= xy_gap[0] <= 0. and abs(xy_gap[1]) <= .008
                               and finger_scoop_clearance(
                                   left['entry_points'], left['entry_link_names'], left_wire_pt,
                                   shift, self.wire_radius_m))
                curl = entry.scoop_curl(
                    aligned=(cable_clear and (behind_wire or np.linalg.norm(xy_gap) <= .006)),
                    unloaded=(contacts['left_loaded_digits'] == 0 and contacts['left_palm_n'] < .02),
                    safe=(not handoff_paused and not self.rgb_grip_motion_inhibit
                          and (behind_wire or shift[2] > .0001)
                          and np.linalg.norm(self.cmd_pos[0]-target) < 1.e-7),
                    behind_wire=behind_wire,
                )
                thumb_enabled = entry.palm_latched and entry.thumb_can_wrap(measured_left)
                thumb_seated = bool(thumb_enabled and np.all(measured_left[:2] >= [1.16,.88]))
                opposing_support = opposing_power_support(
                    contacts, measured_left, minimum_total_n=.40 if self.table_power_locked else .65)
                seat_cap_z = entry.seat_limit_z
                self.rgb_handoff_gates.update(
                    left_seat_z_wrist_m=entry.seat_z,
                    left_seat_target_z_wrist_m=float(desired_l[2]),
                    left_seat_limit_z_wrist_m=None if seat_cap_z is None else float(seat_cap_z),
                    left_seat_remaining_mm=None if seat_cap_z is None else
                    float(1000.*max(0., seat_cap_z-left['base_pos'][2])),
                    left_seat_motion_inhibited=bool(handoff_paused or self.rgb_grip_motion_inhibit),
                    left_confirmed_tactile=bool(entry.cradle_tactile_confirmed),
                    left_scoop_curl_rad=curl,
                    left_scoop_behind_wire=bool(behind_wire),
                    left_thumb_enabled=thumb_enabled,
                    left_thumb_seated=thumb_seated, left_caught_cable=bool(caught_cable),
                    left_opposing_support=bool(opposing_support),
                    left_seating_curl_rad=float(Rotation.from_matrix(self.cmd_rot[0] @ left_ref.T).magnitude()),
                )

            u_sq = _smoothstep(self.table_power_close_s / close_ramp_s)
            thumb_ready = _smoothstep((self.table_pickup_peak_lift_m - 0.018) / 0.035)
            entry_q = TABLETOP_POWER_ENTRY_RAD if coarse_nodes else TABLETOP_FINE_POWER_ENTRY_RAD
            opening = TABLETOP_PRE_POWER_RAD + thumb_ready * (entry_q - TABLETOP_PRE_POWER_RAD)
            if self.rgb_control and not self.rgb_route1:
                opening = TABLETOP_PRE_POWER_RAD
            if self.rgb_route1 and curl > 0.:
                scoop_target = (curl if behind_wire or entry.vertical_entry or entry.palm_latched
                                else np.minimum(curl, measured_left[2:]))
                opening[2:] = np.maximum(opening[2:], scoop_target)
            close_target = CLOSED_POWER_RAD
            if self.rgb_route1 and seated_curl:
                close_target = CLOSED_POWER_RAD.copy()
                # Stop increasing preload after the tactile latch verifies the grasp.
                close_target[2:6] = 1.32
            self.cmd_q[0] = opening + u_sq * (close_target - opening)
            if not coarse_nodes:
                self.cmd_q[0, :2] = np.minimum(self.cmd_q[0, :2], [1.24, 0.96])
            if self.rgb_route1 and not thumb_enabled:
                self.cmd_q[0, :2] = TABLETOP_FINE_POWER_ENTRY_RAD[:2]

            if self.rgb_route1:
                self.cmd_q[0] = entry.limit_wrap_preload(
                    self.cmd_q[0], measured_left, contacts['left_total_n'], opposing=opposing_support)

            # Confirm a real left grasp while that span is still suspended during the release grace.
            takeover_available = right_held or self.table_power_locked or (
                self.table_pickup_anchor is not None and self.pinch_lost_windows <= 6
            ) or (self.rgb_route1 and caught_cable)
            power_ok = (
                takeover_available and cable_clear and (at_palm or tactile_seated)
                and u_sq >= (0.98 if coarse_nodes else 0.65)
                and contacts['table_n'] <= 0.75
                and 0.45 <= contacts['left_total_n'] <= 30.0 and contacts['left_palm_n'] >= 0.05
                and contacts['left_loaded_digits'] >= 2
            )
            if self.rgb_control:
                if self.rgb_route1:
                    supported = entry.handoff_opposition_ready(
                        contacts['left_total_n'], contacts['table_n'], opposing=opposing_support,
                        cable_clear=cable_clear, paused=handoff_paused, locked=self.table_power_locked,
                        caught=caught_cable)
                    power_ok = (supported and takeover_available and self.rgb_wrap_phase == 2
                                and (self.table_power_locked or (u_sq >= .65 and thumb_seated
                                     and (physical_palm or contact_aligned or arc_aligned))))
                else:
                    power_ok = (not handoff_paused and takeover_available and cable_clear
                                and self.rgb_wrap_phase == 2 and u_sq >= .65 and contacts['table_n'] <= .75
                                and .55 <= contacts['left_total_n'] <= 30.
                                and contacts['left_palm_n'] >= .08 and contacts['left_loaded_digits'] >= 2)
                retry_due = self.rgb_wrap_lower_s is not None and sim_time_s-self.rgb_wrap_lower_s >= 1.10
                if (not grip_paused and not power_ok and not self.table_power_locked and retry_due and right_held
                        and self.rgb_pickup_audit['left_wrap_retries'] == 0):
                    self.rgb_pickup_audit['left_wrap_retries'] += 1
                    if self.rgb_route1:
                        extra_drop = self.rgb_power_entry.extra_drop_m
                        self.rgb_power_entry = PowerEntry()
                        self.rgb_power_entry.extra_drop_m = extra_drop
                    self.cmd_q[0] = opening.copy()
                    self._enter('airborne_power_wrap', sim_time_s, pads)
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
            if power_ok and not self.table_power_locked:
                measured_q = pads['left']['active_q_rad']
                self.left_hold_rad = np.clip(
                    measured_q + [0.0, 0.004, 0.008, 0.008, 0.008, 0.008],
                    opening, close_target,
                )
                if not coarse_nodes:
                    self.left_hold_digits = np.asarray(contacts['left_digit_loads_n']) >= 0.03
                if not coarse_nodes or self.anchor_squeeze:
                    self.left_hold_limit_rad = np.minimum(self.left_hold_rad[1:] + 0.12, close_target[1:])
                if self.rgb_route1 and entry.wrap_preload_ceiling is not None:
                    self.left_hold_rad = np.minimum(self.left_hold_rad, entry.wrap_preload_ceiling)
                self.table_power_locked = True
            if self.table_power_locked:
                if (self.rgb_route1 and opposing_support and cable_clear and contacts['table_n'] <= .75
                        and .25 <= contacts['left_total_n'] < .55 and self.left_hold_limit_rad is not None):
                    self.left_hold_rad[1:] = np.minimum(self.left_hold_rad[1:] + .004, self.left_hold_limit_rad)
                self.cmd_q[0] = self.left_hold_rad.copy()
            elif self.pinch_lost_windows >= 6 and not (self.rgb_route1 and caught_cable):
                self.failure_reason = 'tabletop_right_pinch_lost_during_power_entry'
                self.done = True
                return self.cmd_pos, self.cmd_rot, self.cmd_q
            if low_capture:
                power_ok = power_ok and right_held
            if self.rgb_route1:
                self.dwell = self.rgb_power_entry.handoff_dwell(
                    self.dwell, supported=power_ok,
                    fingers_loaded=opposing_support
                    and .40 <= contacts['left_total_n'] <= 30.
                    and contacts['table_n'] <= .75 and cable_clear and pocket_distance <= .035
                    and self.rgb_power_entry.distal_overload_windows < 3,
                )
            else:
                self.dwell = self.dwell + 1 if power_ok else 0
            if self.dwell >= 10:
                l_st = contacts['left_station_m']
                if l_st is None:
                    l_st = self.table_pickup_left_station if self.rgb_route1 else .435
                r_st = contacts['right_thumb_station_m']
                if r_st is None:
                    r_st = self.table_pickup_anchor[0] if self.table_pickup_anchor is not None else 0.715
                self.ledger.set_initial_anchors(l_st, r_st)
                self.table_handoff_origin_z = float(polyline_material_xyz(nodes_local_env, l_st, self.wire_length_m)[2])
                self.table_handoff_right_origin = polyline_material_xyz(nodes_local_env, r_st, self.wire_length_m).copy()
                if self.rgb_route1:
                    self.rgb_handoff_anchor_live = bool(opposing_support)
                    self.rgb_handoff_pocket_origin_z = float(pads_env['left']['pocket'][2])
                    self.table_handoff_score_origin_z = float(
                        polyline_material_xyz(audit_true_nodes,l_st,self.wire_length_m)[2])
                self._enter('dual_handoff_lift', sim_time_s, pads)
            elif age >= (4.2 if self.rgb_control else 3.4):
                self.failure_reason = 'left_airborne_power_wrap_failed'
                self.done = True

        elif self.stage == 'dual_handoff_lift':
            # Recover a previously loaded digit without squeezing the rest of the grasp.
            if (
                self.left_hold_digits is not None and self.left_hold_limit_rad is not None
                and contacts['left_loaded_digits'] < 2 and contacts['left_palm_n'] >= 0.05
                and contacts['left_total_n'] < 5.0 and contacts['table_n'] <= 0.75
            ):
                lost_digits = self.left_hold_digits & (np.asarray(contacts['left_digit_loads_n']) < 0.03)
                if squeezed_left_fingers:
                    lost_digits[1:] = False
                self.left_hold_rad[1:] = np.minimum(
                    self.left_hold_rad[1:] + 0.003 * lost_digits, self.left_hold_limit_rad,
                )
            if self.rgb_route1:
                opposing = opposing_power_support(contacts,pads_env['left']['active_q_rad'],minimum_total_n=.30)
                self.left_hold_rad = handoff_lift_preload(
                    self.left_hold_rad,self.left_hold_limit_rad,contacts['left_total_n'],
                    contacts['left_palm_n'],contacts['table_n'],opposing=opposing)
            self.cmd_q[0] = self.left_hold_rad.copy()
            if self.rgb_route1 and self.rgb_verified_carry is not None:
                self._route1_hold_for_handoff(sim_time_s, contacts, pads_env['right'])
            else:
                self._regulate_right_pinch(
                    contacts, target_load_n=3.0, tabletop=True, retain=True, same_node=coarse_nodes, late_hold=True,
                )
            left_support = self.rgb_route1 and opposing_power_support(
                contacts, pads_env['left']['active_q_rad'], minimum_total_n=.30)
            origin = self.stage_origin_pos-self.origin_xyz
            right_empty = self.rgb_route1 and ('rgb_empty_right_handoff_clearance' in self.events
                or max(contacts['right_thumb_n'],contacts['right_index_n']) < .10)
            if right_empty:
                rise_m, right_goal = empty_handoff_lift(origin[1], age)
                measured = np.stack([pads_env[side]['base_pos'] for side in ('left','right')])
                before_left, before_right = (pads_env[side]['entry_points'] for side in ('left','right'))
                left_bounds, right_bounds = (pads_env[side]['entry_bounds'] for side in ('left','right'))
                hand_gap = float(hand_separation_faces(right_bounds,left_bounds).max(axis=-1).min())
                pegs = tuple(control_pegs.values())
                axis = self.rgb_handoff_peg_axis
                peg_gap = float(peg_handoff_clearance(before_right, np.zeros(3), pegs, axis=axis).min())
                planned = self.rgb_empty_handoff_goal
                lift_check = np.array([0.,0.,max(0., origin[1,2]+.070-measured[1,2])])
                if planned is None or (
                        np.linalg.norm(planned[:2]-measured[1,:2]) <= .002
                        and peg_handoff_clearance(before_right,lift_check,pegs,axis=axis).min() < .040):
                    planned = empty_handoff_outboard(
                        origin[1],measured[1],before_right,pegs,axis=axis,other_points=before_left,
                        table_z=self.table_top_z,front_x=self.rgb_board_front_x,
                        hand_bounds=(right_bounds,left_bounds))
                    self.rgb_empty_handoff_goal = planned
                if planned is not None:
                    right_goal[:2] = planned[:2]
                else:
                    # The 50 mm legacy lateral leg can clear the peg where
                    # a single diagonal cannot. Certify each commanded step
                    # against both hands before reconsidering the lift.
                    peg_route = empty_handoff_outboard(
                        origin[1],measured[1],before_right,pegs,axis=axis)
                    right_goal[:2] = (measured[1,:2] if peg_route is None else
                                     empty_handoff_waypoint(measured[1],peg_route)[:2])
                    if (peg_route is not None
                            and np.linalg.norm(peg_route[:2]-measured[1,:2]) <= .002
                            and hand_gap >= .008
                            and peg_handoff_clearance(before_right,lift_check,pegs,axis=axis).min() >= .040):
                        planned = peg_route
                        self.rgb_empty_handoff_goal = planned
                outboard = (planned is not None and np.linalg.norm(planned[:2]-measured[1,:2]) <= .002
                            and peg_gap >= .040 and hand_gap >= .008)
                if not outboard:
                    rise_m = 0.
                    # Keep the loaded hand at its measured height while the
                    # unloaded one searches for a new clear rise corridor.
                    right_goal[2] = measured[1,2]
                left_goal = origin[0]+[0.,0.,rise_m] if outboard else measured[0].copy()
                motion = np.stack((left_goal,right_goal))-measured
                motion *= np.minimum(1., .0016/np.linalg.norm(motion,axis=1).clip(1.e-9))[:,None]
                left_ok = bool(pegs) and all(handoff_clearance(
                    before_left,before_right+f*motion[1],f*motion[0], pegs=pegs, peg_axis=self.rgb_handoff_peg_axis,
                    table_z=self.table_top_z,front_x=self.rgb_board_front_x,
                    hand_bounds=(left_bounds,right_bounds+f*motion[1])) for f in (.5,1.))
                if not left_ok or not left_support:
                    motion[0] = 0.
                right_ok = bool(pegs) and all(handoff_clearance(
                    before_right,before_left+f*motion[0],f*motion[1], pegs=pegs, peg_axis=self.rgb_handoff_peg_axis,
                    peg_margin_m=.040 if outboard else .025, separating_pegs=not outboard,
                    separating_hands=not outboard,
                    table_z=self.table_top_z,front_x=self.rgb_board_front_x,
                    hand_bounds=(right_bounds,left_bounds+f*motion[0])) for f in (.5,1.))
                if not right_ok:
                    motion[:] = 0.
                self.cmd_pos = measured+motion
                self.cmd_q[1] = (_rgb_pickup_open_q(pinch_profile,self.rgb_aperture_scale)
                                 if outboard else pads_env['right']['active_q_rad'].copy())
                self.rgb_handoff_gates.update(empty_right_outboard=bool(outboard),
                    empty_right_peg_clearance_mm=1000.*peg_gap if np.isfinite(peg_gap) else None,
                    empty_right_motion_certified=bool(right_ok),
                    empty_right_commanded_clearance_step_mm=1000.*float(np.linalg.norm(motion[1,:2])),
                    empty_right_hand_clearance_mm=1000.*hand_gap,
                    empty_right_clearance_goal_m=None if planned is None else planned.tolist())
                self.events.setdefault('rgb_empty_right_handoff_clearance',round(sim_time_s,5))
            else:
                rise_m = .070*_smoothstep(age/1.30)
                lift = np.array([0.,0.,rise_m])
                self.cmd_pos = origin+lift
                right_wire_pt = polyline_material_xyz(nodes_local_env,self.ledger.right_station_m,self.wire_length_m)
                right_error = right_wire_pt-self.table_handoff_right_origin-lift
                self.cmd_pos[1] += np.clip(right_error,[-.004,-.004,-.008],[.004,.004,.008])
            if self.rgb_route1 and not left_support and handoff_lift_inhibited(
                    self.rgb_grip_pause, self.rgb_grip_motion_inhibit):
                self.cmd_pos[:, 2] = np.minimum(self.cmd_pos[:, 2], [pads_env[side]['base_pos'][2]
                                                                  for side in ('left', 'right')])
            left_wire_pt = polyline_material_xyz(nodes_local_env, self.ledger.left_station_m, self.wire_length_m)
            self.table_handoff_lift_m = float(left_wire_pt[2]) - self.table_handoff_origin_z
            if self.rgb_route1 and self.rgb_handoff_pocket_origin_z is not None:
                self.rgb_handoff_anchor_live &= bool(
                    left_support and contacts['table_n'] <= .75 and .30 <= contacts['left_total_n'] <= 30.)
                fk_rise = float(pads_env['left']['pocket'][2])-self.rgb_handoff_pocket_origin_z
                self.table_handoff_lift_m = handoff_wire_rise(
                    self.table_handoff_lift_m,fk_rise,retained=self.rgb_handoff_anchor_live,
                    visible_fraction=self.rgb_handoff_visible_fraction)
            if self.table_handoff_score_origin_z is not None:
                # Record independent actual wire travel for scoring. This value
                # is excluded from every controller transition and motion command.
                score_wire = polyline_material_xyz(audit_true_nodes, self.ledger.left_station_m, self.wire_length_m)
                self.table_handoff_physical_lift_m = float(score_wire[2])-self.table_handoff_score_origin_z
            measured_rise = pads['left']['base_pos'][2] - self.stage_origin_pos[0, 2]
            left_supports_wire = (
                (0.30 if self.rgb_route1 else .45) <= contacts['left_total_n'] <= 30.0
                and (self.rgb_route1 or contacts['left_palm_n'] >= .05)
                and (left_support if self.rgb_route1 else contacts['left_loaded_digits'] >= 2)
                and contacts['table_n'] <= 0.75
            )
            lifted = measured_rise >= 0.060 and self.table_handoff_lift_m >= 0.060
            if self.rgb_route1:
                lifted = lifted and pads['right']['base_pos'][2]-self.stage_origin_pos[1,2] >= .060
            if low_capture:
                left_supports_wire = left_supports_wire and min(
                    contacts['right_thumb_n'], contacts['right_index_n'],
                ) >= .10
            self.dwell = self.dwell + 1 if left_supports_wire and lifted else 0
            if self.dwell >= 10:
                self.ledger.begin_planned_release(
                    kind='terminal_regrasp',
                    sim_time_s=sim_time_s,
                    left_force_n=contacts['left_total_n'],
                )
                self._enter('terminal_regrasp', sim_time_s, pads)
            elif age >= (4.3 if right_empty else 3.3):
                self.failure_reason = 'tabletop_dual_handoff_lift_failed'
                self.done = True

        # ---------------- STAGE 1D: RIGHT TERMINAL REGRASP ----------------
        elif self.stage == 'terminal_regrasp':
            self.cmd_q[0] = self.left_hold_rad.copy()
            self.ledger.update_during_release(sim_time_s=sim_time_s, left_force_n=contacts['left_total_n'])
            if contacts['left_total_n'] < 0.12 and age > 0.25:
                self.failure_reason = 'left_power_lost_during_terminal_regrasp'
                self.done = True
                return self.cmd_pos, self.cmd_rot, self.cmd_q

            l_orig = self.stage_origin_pos[0] - self.origin_xyz
            l_pocket_vec = self.cmd_rot[0] @ LEFT_POWER_POCKET_LOCAL_M
            terminal_pocket = (
                np.array([0.4550 + self.board_spec.tabletop_x_shift_m, -0.0625, 0.7600])
                if peg_waypoints is None else peg_waypoints.terminal_lift
            )
            l_lift_goal = terminal_pocket - l_pocket_vec
            self.cmd_pos[0] = l_orig + _smoothstep(age / 2.35) * (l_lift_goal - l_orig)

            r_orig = self.stage_origin_pos[1] - self.origin_xyz
            if self.rgb_route1 and self.start_mode == 'tabletop' and not self.multibore_relay:
                if self.rgb_terminal_station_m is None or age < 1.60:
                    self.rgb_terminal_station_m = _rgb_terminal_station(
                        self.wire_length_m, node_spacing_m, self.rgb_ei_nm2, self.rgb_terminal_arc_clear,
                    )
                s_term = self.rgb_terminal_station_m
            else:
                s_term = round((self.wire_length_m - 0.072) / node_spacing_m) * node_spacing_m
                if self.practical and peg_waypoints is not None:
                    peg, next_bore = self._current_peg_and_next_bore(control_pegs, control_bores)
                    if peg is not None and next_bore is not None:
                        shortened = self.soft_wire_lift_m >= .008 or next_bore.frame[1, 1] < math.cos(.09)
                        required_station = _terminal_tail_station(
                            peg, next_bore, self.wire_length_m, node_spacing_m, self.soft_wire_lift_m,
                            short_overhang=shortened,
                        )
                        # Keep the first measured regrasp near its stable capture site.
                        # The seated contact can shift further as the fixture takes load.
                        s_term = max(s_term - node_spacing_m, required_station)
            term_pt = polyline_material_xyz(nodes_local_env, s_term, self.wire_length_m)
            tangent = polyline_material_xyz(nodes_local_env, s_term + node_spacing_m, self.wire_length_m)
            tangent -= polyline_material_xyz(nodes_local_env, s_term - node_spacing_m, self.wire_length_m)
            forward_y = np.array([0.0, 1.0, 0.0])
            air_base_rot = _quat_wxyz_to_rotmat(R_SEND_Y_QUAT_WXYZ)
            air_axis = TERMINAL_AIR_AXIS_LOCAL[pinch_profile]
            air_rot = _rot_between(air_base_rot @ air_axis, tangent, max_rad=math.pi) @ air_base_rot
            air_goal = term_pt - air_rot @ TERMINAL_AIR_PINCH_LOCAL_M[pinch_profile]
            right = pads_env['right']
            depart = r_orig + np.array([0.085, 0.015, 0.055])
            depart[2] = max(depart[2], 0.620 if peg_waypoints is None else terminal_pocket[2] - .140)
            collision_points = pads['right'].get('collision_points_w')
            candidate_clearance = -math.inf
            actual_clearance = -math.inf
            if collision_points is not None:
                relative = collision_points - pads['right']['base_pos']
                projected_z = (relative @ right['base_rot'] @ air_rot.T)[:, 2]
                candidate_clearance = float(projected_z.min() + air_goal[2] - self.table_top_z)
                actual_clearance = float(collision_points[:, 2].min() - self.origin_xyz[2] - self.table_top_z)

            slalom_departure = self.board_spec.name == 'slalom_three_guided'
            if slalom_departure:
                rise = np.array([0.0, 0.0, 0.085])
                translate = np.array([0.080, 0.0, 0.0])
                depart = r_orig + rise + translate
            if self.terminal_airborne_pinch is None:
                if slalom_departure:
                    if age >= 0.60 and self.terminal_departure_clearance_m is None:
                        if right_mesh_poses is None:
                            raise ValueError('slalom departure requires measured right-hand mesh poses')
                        self.terminal_departure_clearance_m = _bypass_release_clearance(
                            self.right_meshes, right_mesh_poses, self.bypass_fixtures,
                            r_orig + translate - right['base_pos'], self.table_top_z,
                            trajectory=(depart - right['base_pos'],),
                        )
                        if self.terminal_departure_clearance_m <= 0.0:
                            self.failure_reason = 'slalom_terminal_departure_fixture_clearance'
                            self.done = True
                            return self.cmd_pos, self.cmd_rot, self.cmd_q
                    self.cmd_pos[1] = (r_orig + _smoothstep((age - 0.60) / 0.85) * translate
                                       + _smoothstep((age - 1.45) / 0.85) * rise)
                    open_q = WIDE_RELEASE_PINCH_RAD
                else:
                    self.cmd_pos[1] = r_orig + _smoothstep(age / 0.95) * (depart - r_orig)
                    open_q = WIDE_RELEASE_PINCH_RAD if age >= 0.95 else OPEN_PINCH_RAD
                self.cmd_q[1] = open_q.copy()
                if actual_clearance >= 0.080 and (not slalom_departure or age >= 2.30):
                    self.cmd_rot[1] = air_rot
                angle_error = Rotation.from_matrix(right['base_rot'].T @ air_rot).magnitude()
                measured_q = pads['right'].get('active_q_rad')
                open_reached = measured_q is not None and np.max(np.abs(measured_q - WIDE_RELEASE_PINCH_RAD)) <= 0.075
                if age >= 2.65:
                    self.terminal_airborne_angle_error_rad = float(angle_error)
                    if math.isfinite(candidate_clearance):
                        peak = self.terminal_airborne_clearance_peak_m
                        self.terminal_airborne_clearance_peak_m = candidate_clearance if peak is None else max(
                            peak, candidate_clearance,
                        )
                    if (
                        term_pt[2] >= self.table_top_z + 0.055 and candidate_clearance >= 0.013
                        and actual_clearance >= 0.080 and angle_error <= 0.075 and open_reached
                        and np.linalg.norm(right['base_pos'] - depart) <= 0.012
                    ):
                        self.terminal_airborne_pinch = True
                        self.terminal_approach_s = age
                        self.terminal_airborne_seat_z_m = float(term_pt[2])
                    elif age >= 4.60:
                        self.failure_reason = 'terminal_airborne_clearance_unavailable'
                        self.done = True
                return self.cmd_pos, self.cmd_rot, self.cmd_q

            if self.terminal_airborne_pinch:
                r_nom_rot, wrist_goal = air_rot, air_goal
                open_q, close_q = WIDE_RELEASE_PINCH_RAD, CLOSED_PINCH_PULL_RAD
            else:
                align = _rot_between(forward_y, tangent, max_rad=0.65)
                r_nom_rot = align @ _quat_wxyz_to_rotmat(TABLETOP_PINCH_QUAT_WXYZ[pinch_profile])
                wrist_goal = term_pt + align @ TABLETOP_PINCH_OFFSET_M[pinch_profile]
                open_q = TABLETOP_PINCH_OPEN_RAD[pinch_profile]
                close_q = TABLETOP_PINCH_CLOSED_RAD[pinch_profile]
            approach_age = age - self.terminal_approach_s
            if approach_age >= 0.0:
                self.cmd_rot[1] = r_nom_rot
                u_close = _smoothstep(self.terminal_close_s / 0.48)
                geometry_ok = True
                close_age = 1.90
                if self.terminal_airborne_pinch:
                    close_age = 2.35
                    geometry_ok = candidate_clearance >= 0.008 and actual_clearance >= 0.008
                    wrist_goal[2] += max(0.0, 0.013 - candidate_clearance)
                    if not math.isfinite(wrist_goal[2]) or actual_clearance < 0.008:
                        self.failure_reason = 'terminal_airborne_right_table_clearance'
                        self.done = True
                        return self.cmd_pos, self.cmd_rot, self.cmd_q
                    # Approach the open jaws from the clearance-checked side of the cable.
                    waypoint = wrist_goal + np.array([0.0172, 0.0735, 0.0656])
                    if approach_age < 1.35:
                        hover = depart + _smoothstep(approach_age / 1.35) * (waypoint - depart)
                    else:
                        ingress = _smoothstep((approach_age - 1.35) / (close_age - 1.35))
                        hover = waypoint + ingress * (wrist_goal - waypoint)
                    if self.rgb_control and approach_age >= close_age:
                        self.rgb_pinch_correction = _rgb_pinch_local_correction(
                            self.rgb_pinch_correction, right,
                            [contacts['right_thumb_n'], contacts['right_index_n']], approach_age - close_age,
                            tabletop=False)
                        # Preserve the clearance checked before the local contact stroke.
                        correction = self.rgb_pinch_correction.copy()
                        correction[2] = max(correction[2], .013 - candidate_clearance)
                        hover += correction
                    self.cmd_pos[1] = hover
                else:
                    clearance_m = 0.070 * (1.0 - _smoothstep((approach_age - 1.35) / 0.60))
                    hover = wrist_goal + np.array([0.0, 0.0, clearance_m + 0.006 * (1.0 - u_close)])
                    self.cmd_pos[1] = depart + _smoothstep(approach_age / 1.35) * (hover - depart)
                right_error = np.linalg.norm(right['base_pos'] - hover)
                ready_to_close = (
                    approach_age >= close_age and right_error <= 0.008 and geometry_ok
                    and term_pt[2] > self.table_top_z + 0.010
                )
                if ready_to_close:
                    self.terminal_close_s += DT_CTRL
                right_loaded = min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.20
                if self.terminal_airborne_pinch and not ready_to_close:
                    if self.terminal_close_s == 0.0:
                        self.cmd_q[1] = open_q.copy()
                elif right_loaded and (not self.terminal_airborne_pinch or self.terminal_close_s >= 0.36):
                    self._regulate_right_pinch(
                        contacts, target_load_n=2.8, tabletop=not self.terminal_airborne_pinch,
                        retain=True, same_node=coarse_nodes,
                    )
                elif coarse_nodes and not self.terminal_airborne_pinch and ready_to_close and u_close >= 0.99:
                    loads = np.array([contacts['right_thumb_n'], contacts['right_index_n']])
                    if loads.min() < 0.14 <= loads.max():
                        jaw = int(np.argmin(loads)) + 1
                        limit = close_q[jaw] + (0.010 if jaw == 1 else 0.020)
                        self.right_pinch_close_rad[jaw] += min(
                            0.0006, max(0.0, limit - self.right_pinch_close_rad[jaw]),
                        )
                    self.cmd_q[1] = self.right_pinch_close_rad.copy()
                else:
                    self.cmd_q[1] = open_q + u_close * (close_q - open_q)
                    self.right_pinch_close_rad = self.cmd_q[1].copy()

            r_st_t = contacts['right_thumb_station_m']
            r_st_i = contacts['right_index_station_m']
            term_ok = (
                approach_age >= 1.90
                and (not self.terminal_airborne_pinch or (ready_to_close and self.terminal_close_s >= 0.36))
                and contacts['right_thumb_n'] >= 0.14
                and contacts['right_index_n'] >= 0.14
                and r_st_t is not None
                and r_st_i is not None
                and min(r_st_t, r_st_i) >= self.wire_length_m - 0.115
                and abs(r_st_t - r_st_i) <= 0.035
                and (self.rgb_terminal_station_m is None
                     or abs(.5*(r_st_t+r_st_i)-s_term) <= node_spacing_m)
            )
            self.dwell = self.dwell + 1 if term_ok else 0
            if self.dwell >= 9:
                new_r_st = 0.5 * (float(r_st_t) + float(r_st_i))
                l_st = contacts['left_station_m'] or self.ledger.left_station_m or 0.425
                self.ledger.commit_new_right_anchor(
                    sim_time_s=sim_time_s,
                    new_right_station_m=new_r_st,
                    left_station_m=l_st,
                    left_force_n=contacts['left_total_n'],
                    bilateral_contact=True,
                    target_station_m=s_term,
                )
                self.frozen_pad_offset = None
                right_point = polyline_material_xyz(nodes_local_env, new_r_st, self.wire_length_m)
                right_pivot = right['base_rot'].T @ (right_point - right['base_pos'])
                if self.terminal_airborne_pinch:
                    left = pads_env['left']
                    left_point = polyline_material_xyz(nodes_local_env, l_st, self.wire_length_m)
                    left_pivot = left['base_rot'].T @ (left_point - left['base_pos'])
                    self.air_regrasp_pivots = np.stack((left_pivot, right_pivot))
                else:
                    self.tabletop_right_pivot = right_pivot
                self._enter('whole_wire_lift', sim_time_s, pads)
            elif approach_age >= 4.75:
                self.failure_reason = 'right_terminal_regrasp_failed'
                self.done = True

        # ---------------- STAGE 1E: WHOLE-WIRE LIFT TO AIRBORNE READY ----------------
        elif self.stage == 'whole_wire_lift':
            if (
                peg_waypoints is not None and peg_waypoints.short_peg and self.soft_wire_lift_m > 0.
                and contacts['left_total_n'] < .65 and contacts['left_loaded_digits'] < 2
            ):
                # Reinforce the weak Power contact while the two held pockets
                # retract together. The normal force and sweep guards still apply.
                if self._advance_left_anchor_squeeze(sim_time_s, contacts):
                    self.left_whole_lift_squeeze_updates += 1
            self.cmd_q[0] = self.left_hold_rad.copy()
            lift_s = 3.20 if self.air_regrasp_pivots is not None and self.board_spec.name == 'up30_single_bore' else 2.45
            if self.tabletop_right_pivot is not None:
                self._regulate_right_pinch(contacts, target_load_n=3.0, tabletop=True, retain=True,
                                           same_node=coarse_nodes, late_hold=True)
                lift_m = 0.070 * _smoothstep(age / 1.10)
                self.cmd_pos = self.stage_origin_pos - self.origin_xyz + np.array([0.0, 0.0, lift_m])
                self.cmd_rot = self.stage_origin_rot.copy()
            else:
                if self.air_regrasp_pivots is None:
                    self._regulate_right_pinch(contacts, target_load_n=4.6)
                else:
                    self.cmd_q[1] = self.right_pinch_close_rad.copy()
                sg_next = self._current_subgoal()
                l_orig = self.stage_origin_pos[0] - self.origin_xyz
                r_orig = self.stage_origin_pos[1] - self.origin_xyz
                use_measured_grip = self.air_regrasp_pivots is not None
                l_pivot, r_pivot = (
                    self.air_regrasp_pivots if use_measured_grip
                    else (LEFT_POWER_POCKET_LOCAL_M, RIGHT_PINCH_POCKET_LOCAL_M)
                )
                l_pocket_vec = self.cmd_rot[0] @ l_pivot
                r_orig_pocket_vec = self.stage_origin_rot[1] @ r_pivot
                if sg_next is not None and sg_next['fixture_kind'] == 'bore':
                    bore_next = control_bores[sg_next['fixture_id']]
                    r_goal_rot = _coaxial_entry_rot(bore_next.frame[:, 1])
                    r_pocket_vec = r_goal_rot @ r_pivot
                    r_stage_pkt, l_stage_pkt = self._bore_staging_pockets(
                        bore_next, r_orig + r_orig_pocket_vec, l_orig + l_pocket_vec,
                        right_station_m=self.ledger.right_station_m if use_measured_grip else None,
                    )
                    l_goal = l_stage_pkt - l_pocket_vec
                    r_goal = r_stage_pkt - r_pocket_vec
                else:
                    r_goal_rot = _coaxial_entry_rot(np.array([0.0, 1.0, 0.0]))
                    r_pocket_vec = r_goal_rot @ r_pivot
                    if sg_next is not None and use_measured_grip and self.board_spec.tabletop_x_shift_m:
                        peg = control_pegs[sg_next['fixture_id']]
                        x_outboard = peg.center_m[0] + peg.half_length_m + 0.040
                        if peg_waypoints is not None:
                            l_outboard, r_outboard = peg_waypoints.outboard_lift
                        elif self.board_spec.name == 'slalom_three_guided':
                            # Lift outside the fixture row with both grasps straddling the first peg.
                            l_outboard = np.array([x_outboard, peg.center_m[1] - .075, .710])
                            r_outboard = np.array([x_outboard, peg.center_m[1] + .335, .710])
                        else:
                            l_outboard = np.array([x_outboard, -.030, .710])
                            r_outboard = np.array([x_outboard, .385, .710])
                        l_goal = l_outboard - l_pocket_vec
                        r_goal = r_outboard - r_pocket_vec
                    else:
                        l_goal = np.array([0.465, -0.0625, 0.580], dtype=np.float64) - l_pocket_vec
                        r_goal = np.array([0.505, 0.395, 0.610], dtype=np.float64) - r_pocket_vec

                u = _smoothstep(age / (lift_s if use_measured_grip else 1.40))
                self.cmd_pos[0] = l_orig + u * (l_goal - l_orig)
                rel_rv = Rotation.from_matrix(self.stage_origin_rot[1].T @ r_goal_rot).as_rotvec()
                self.cmd_rot[1] = self.stage_origin_rot[1] @ Rotation.from_rotvec(u * rel_rv).as_matrix()
                if use_measured_grip:
                    start_pivot = r_orig + r_orig_pocket_vec
                    goal_pivot = r_goal + r_pocket_vec
                    self.cmd_pos[1] = start_pivot + u * (goal_pivot - start_pivot) - self.cmd_rot[1] @ r_pivot
                else:
                    self.cmd_pos[1] = r_orig + u * (r_goal - r_orig)

            if peg_waypoints is not None and self.air_regrasp_pivots is not None:
                self._limit_material_span(pads_env, self.air_regrasp_pivots, nodes_local_env, contacts=contacts)

            airborne_ok = (
                age >= (lift_s if self.air_regrasp_pivots is not None else 1.25)
                and min_wire_clear_m > 0.004
                and contacts['table_n'] == 0.0
                and contacts['left_total_n'] >= 0.25
                and min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.15
            )
            self.dwell = self.dwell + 1 if airborne_ok else 0
            if self.dwell >= 12:
                self.left_anchor_hold_pos = self.cmd_pos[0].copy()
                sg = self._current_subgoal()
                if sg is None:
                    self.success = True
                    self.done = True
                elif sg['fixture_kind'] == 'peg':
                    self._enter('route_peg', sim_time_s, pads)
                else:
                    self._enter('thread_send', sim_time_s, pads)
            elif age >= lift_s + 1.05:
                self.failure_reason = 'whole_wire_lift_failed'
                self.done = True

        # ---------------- STAGE 2: PEG ROUTING ----------------
        elif self.stage == 'fixture_relay':
            self._step_fixture_relay(sim_time_s, age, physics_nodes, pads, pads_env, contacts, physical_bore_metrics,
                                     right_mesh_poses=right_mesh_poses)
        elif self.stage == 'route_peg':
            sg = self._current_subgoal()
            peg = control_pegs[sg['fixture_id']]
            self.cmd_q[0] = self.left_hold_rad.copy()
            airborne_route1 = self.rgb_route1 and self.start_mode == 'airborne'
            loads = (contacts['right_thumb_n'], contacts['right_index_n'])
            measured_grip = self.air_regrasp_pivots is not None
            top_route = measured_grip and peg_waypoints is not None
            slalom_ingress = measured_grip and self.board_spec.name == 'slalom_three_guided' and not self.completed_pegs
            if measured_grip:
                if not airborne_route1 and (not top_route or age >= 0.20):
                    self._regulate_right_pinch(contacts, target_load_n=3.6)
                else:
                    self.cmd_q[1] = self.right_pinch_close_rad.copy()
                l_pivot, r_pivot = self.air_regrasp_pivots
                right = pads_env['right']
                right_pocket = right['base_pos'] + right['base_rot'] @ r_pivot
            else:
                if not airborne_route1:
                    self._regulate_right_pinch(contacts, target_load_n=3.6)
                l_pivot, r_pivot = LEFT_POWER_POCKET_LOCAL_M, RIGHT_PINCH_POCKET_LOCAL_M
                right_pocket = pads_env['right']['pocket']
            if airborne_route1:
                if self.rgb_air_peg_hold_q is None:
                    self.rgb_air_peg_hold_q = self.right_pinch_close_rad.copy()
                self.right_pinch_close_rad = _rgb_verified_carry_q(
                    self.right_pinch_close_rad, self.rgb_air_peg_hold_q, loads, age,
                    handoff=True, airborne=True, handoff_min_n=1.55, overforce_n=2.75,
                    freeze_closing=min(loads) >= 1.10, relief_step_rad=.0024,
                )
                self.cmd_q[1] = self.right_pinch_close_rad.copy()

            _, pocket_wire_dist, _ = polyline_nearest_station(
                nodes_local_env, right_pocket, wire_length_m=self.wire_length_m
            )
            if (contacts['right_thumb_n'] + contacts['right_index_n'] < 0.10) and pocket_wire_dist > 0.018 and age > 0.30:
                self._trigger_recovery('right_pinch_lost_during_peg_route', sim_time_s, pads)
                return self.cmd_pos, self.cmd_rot, self.cmd_q

            c = np.asarray(peg.center_m, dtype=np.float64)
            s_sign = 1.0 if peg.pass_side == 'above' else -1.0
            l_orig = self.stage_origin_pos[0] - self.origin_xyz
            r_orig = self.stage_origin_pos[1] - self.origin_xyz
            coplanar_peg = top_route
            forward = np.array([0.0, 1.0, 0.0])
            r_rot = _coaxial_entry_rot(forward)
            thumb_s, index_s = contacts['right_thumb_station_m'], contacts['right_index_station_m']
            # During transport, allow three 81-node intervals without changing new-anchor validation.
            station_span_m = 0.045 if coplanar_peg else 0.035
            paired_stations = thumb_s is not None and index_s is not None and abs(thumb_s - index_s) <= station_span_m
            scan = 0.5 - 0.5 * math.cos(math.tau * self.peg_seat_scan_s / 2.2) if coplanar_peg else 0.0
            if coplanar_peg and self.peg_seat_start_s is not None and thumb_s is not None and index_s is not None:
                grasp_center = 0.5 * (thumb_s + index_s)
                tangent = (
                    polyline_material_xyz(nodes_local_env, grasp_center + 0.025, self.wire_length_m)
                    - polyline_material_xyz(nodes_local_env, grasp_center - 0.025, self.wire_length_m)
                )
                tangent[0] = 0.0
                r_rot = _rot_between(forward, tangent, max_rad=math.radians(18)) @ r_rot
                r_rot = Rotation.from_rotvec([-math.radians(8.0) * scan, 0.0, 0.0]).as_matrix() @ r_rot
            if airborne_route1:
                r_rot = _rgb_route1_peg_rotation(pads_env['right']['base_rot'], r_rot, loads)
            self.cmd_rot[1] = r_rot
            l_pocket_vec = self.cmd_rot[0] @ l_pivot
            r_pocket_vec = r_rot @ r_pivot
            comp = self.control_peg_compliance[peg.slot]

            # Keep the left grasp inboard and upstream of the free peg end.
            compact = peg_waypoints is not None and peg_waypoints.short_peg
            if top_route or compact:
                l_seat = peg_waypoints.left_seat - l_pocket_vec
            else:
                l_seat = np.array([0.455, -0.0625, c[2] - 0.012 * s_sign]) - l_pocket_vec
            r_seat = np.array([0.505, 0.398, c[2] + s_sign * 0.018]) - r_pocket_vec

            if slalom_ingress:
                # Set the wire on the planned side outside the free end before moving inboard.
                side_z = c[2] + s_sign * (peg.radius_m + self.wire_radius_m + 0.018)
                inboard_x = sg['entry_region']['center_xyz_m'][0]
                u_z = _smoothstep(age / 1.25)
                u_x = _smoothstep((age - 1.25) / 1.20)
                pocket_vectors = np.stack((l_pocket_vec, r_pocket_vec))
                self.cmd_pos = np.stack((l_orig, r_orig))
                starting_pockets = self.cmd_pos + pocket_vectors
                self.cmd_pos[:, 2] += u_z * (side_z - starting_pockets[:, 2])
                # Move only the left grasp inboard to keep the right hand clear of the next pegs.
                span_m = max(0.05, self.ledger.right_station_m - self.ledger.left_station_m) - 0.012
                delta_y = starting_pockets[1, 1] - starting_pockets[0, 1]
                max_dx = math.sqrt(max(0.0, span_m ** 2 - delta_y ** 2))
                inboard_x = max(inboard_x, starting_pockets[1, 0] - max_dx)
                self.cmd_pos[0, 0] += u_x * (inboard_x - starting_pockets[0, 0])
                seated = age >= 2.45 and min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.15
            elif top_route:
                l_over = peg_waypoints.peg_over[0] - l_pocket_vec
                l_over[2] += self.soft_wire_lift_m
                if self.multibore_relay and self.completed_bores:
                    # The upstream hold stays before the first guide throughout the relay.
                    l_over = l_seat = l_orig.copy()
                _, next_bore = self._current_peg_and_next_bore(control_pegs, control_bores)
                steep_approach = next_bore is not None and next_bore.frame[1, 1] < math.cos(.20)
                if (compact and self.peg_seat_start_s is not None) or (steep_approach and age >= .30):
                    self._trim_loaded_index_opposition(contacts)
                r_over = peg_waypoints.peg_over[1] - r_pocket_vec
                right_held = min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.15
                if self.peg_seat_start_s is None:
                    u = _smoothstep(age / 1.20)
                    self.cmd_pos[0] = l_orig + u * (l_over - l_orig)
                    self.cmd_pos[1] = r_orig + u * (r_over - r_orig)
                    self.cmd_pos[1, 2] += u * self.soft_wire_lift_m
                    a, b = nodes_local_env[:-1], nodes_local_env[1:]
                    near_peg = (np.minimum(a[:, 1], b[:, 1]) <= c[1] + 0.030) & (
                        np.maximum(a[:, 1], b[:, 1]) >= c[1] - 0.030
                    )
                    safe_z = c[2] + peg.radius_m + self.wire_radius_m + 0.010
                    cable_above = near_peg.any() and np.minimum(a[near_peg, 2], b[near_peg, 2]).min() >= safe_z
                    off_table = contacts['table_n'] == 0.0
                    if self.practical and near_peg.any() and age > 1.25 and u > .30 and right_held:
                        cable_low = np.minimum(a[near_peg, 2], b[near_peg, 2]).min()
                        lift = np.clip(.65 * (safe_z - cable_low), 0., .024)
                        self.cmd_pos[:, 2] += lift
                    if compact and age >= 1.20:
                        self._audit_compact_peg(side=comp['passed'], cable_above=cable_above,
                                                table_unloaded=off_table, right_held=right_held)
                    if age >= 1.20 and comp['passed'] and cable_above and (off_table or self.practical) and right_held:
                        self.peg_seat_start_s = sim_time_s
                    seated = False
                else:
                    if not right_held:
                        self.peg_seat_start_s += DT_CTRL
                    seat_age = sim_time_s - self.peg_seat_start_s
                    u = _smoothstep(seat_age / 1.95)
                    self.cmd_pos[0] = l_over + u * (l_seat - l_over)
                    # Hold the nominal right target during the calibrated left descent.
                    self.cmd_pos[1] = r_over
                    self.cmd_pos[1, 2] += (1.0 - u) * self.soft_wire_lift_m
                    peg_load = contacts['fixture_loads_n'].get(peg.slot, 0.0)
                    if (seat_age >= 1.95 and right_held and peg_load <= 0.02 and comp['passed']
                            and comp['side_margin_m'] > 0.004 and contacts['table_n'] == 0.0):
                        trim_limit_m = 0.030 if coplanar_peg else 0.020
                        self.peg_seat_trim_m = min(trim_limit_m, self.peg_seat_trim_m + 0.018 * DT_CTRL)
                    self.cmd_pos[0, 2] -= self.peg_seat_trim_m
                    seated = seat_age >= 1.95 and right_held and peg_load > 0.02
                    if compact and seat_age >= 1.95:
                        self._audit_compact_peg(seat_side=comp['passed'], seat_loaded=peg_load > 0.02,
                                                seat_table_unloaded=contacts['table_n'] == 0.0,
                                                seat_right_held=right_held, seat_paired=paired_stations)
                    if coplanar_peg:
                        if seated and not paired_stations and comp['passed'] and contacts['table_n'] == 0.0:
                            self.peg_seat_scan_s += DT_CTRL
                        # Freeze the adjustment as soon as the loaded jaws share an eligible material span.
                        # Move along Y and Z while keeping the grasp in the bore's X plane.
                        axial_offset = -0.003 * scan
                        # Pay out vertically only if the nominal descent has not loaded the peg.
                        vertical_offset = 0.008 * scan - min(0.035, 1.3 * self.peg_seat_trim_m)
                        self.cmd_pos[1, 1:] += (axial_offset, vertical_offset)
                        if peg_load > 0.02:
                            self.peg_seat_grip = {
                                'thumb_n': contacts['right_thumb_n'], 'index_n': contacts['right_index_n'],
                                'thumb_station_m': thumb_s, 'index_station_m': index_s,
                                'peg_load_n': peg_load, 'crossing_xyz_m': comp.get('crossing_xyz_m'),
                                'axial_offset_m': axial_offset, 'vertical_offset_m': vertical_offset,
                                'table_n': float(contacts['table_n']), 'seated_age_s': float(seat_age),
                                'side_margin_m': comp.get('side_margin_m'), 'side_ok': bool(comp['passed']),
                                'paired_stations': bool(paired_stations), 'dwell': int(self.dwell),
                            }
                        seated = seated and paired_stations
            else:
                r_over = np.array([0.475, max(c[1] + 0.21, 0.385), c[2] + s_sign * (peg.radius_m + 0.065)]) - r_pocket_vec
                self.cmd_pos[0] = l_orig + _smoothstep(age / 1.10) * (l_seat - l_orig)
                if age < 0.75:
                    self.cmd_pos[1] = r_orig + _smoothstep(age / 0.70) * (r_over - r_orig)
                else:
                    self.cmd_pos[1] = r_over + _smoothstep((age - 0.75) / 0.75) * (r_seat - r_over)
                seated = age >= 1.35

            if (top_route and self.peg_seat_start_s is not None
                    and (self.soft_wire_lift_m > 0. or self.peg_tail_lift_m > 0. or contacts['table_n'] > 0.)):
                # The upstream tail can settle onto the table after seating the peg.
                # Retain the lift needed for clearance so the tail cannot oscillate
                # across the unchanged zero-table-force transition.
                self.peg_tail_lift_m = min(
                    max(.030, 2. * self.soft_wire_lift_m),
                    self.peg_tail_lift_m + min(.035 * DT_CTRL, max(0., .016 - min_wire_clear_m)),
                )
                self.cmd_pos[0, 2] += self.peg_tail_lift_m
            if compact:
                self.cmd_pos[0, 0] = max(
                    self.cmd_pos[0, 0], _compact_plate_floor(peg_waypoints.front_x_m, pads_env['left']),
                )
            if coplanar_peg:
                self._limit_material_span(pads_env, self.air_regrasp_pivots, nodes_local_env, peg=peg, contacts=contacts)

            if airborne_route1 and max(loads) > 3.2:
                # Relieve the pinch before advancing a strained bimanual span.
                measured_positions = np.stack([pads_env[side]['base_pos'] for side in ('left', 'right')])
                delta = self.cmd_pos-measured_positions
                self.cmd_pos = measured_positions + delta*np.minimum(
                    1., .00035/np.linalg.norm(delta, axis=1, keepdims=True).clip(1.e-9))

            side_observed = comp['passed']
            if self.rgb_control and self.practical and not side_observed:
                # At contact, stereo surface and peg-center depth errors may hide
                # a few millimetres of positive clearance. Accept the transition
                # only with independently measured peg load and an optical
                # crossing on the expected side, inside the visible peg ends.
                side_observed = _rgb_peg_seat_contact(
                    comp, peg, self.wire_radius_m, contacts['fixture_loads_n'].get(peg.slot, 0.),
                )
            peg_ok = seated and side_observed and contacts['table_n'] == 0.0
            if self.practical and not peg_ok and age >= (4.75 if top_route else 2.35):
                crossed = right_pocket[1] >= c[1] + .025
                held = min(contacts['right_thumb_n'], contacts['right_index_n']) >= .08
                peg_ok = crossed and side_observed and held and contacts['left_total_n'] >= .15
            self.dwell = self.dwell + 1 if peg_ok else 0
            if self.dwell >= 12:
                if self.multibore_relay and (
                    any(not physical_bore_metrics[slot]['threaded'] for slot in self.completed_bores)
                    or any(not self.control_peg_compliance[slot]['passed'] for slot in self.completed_pegs)
                ):
                    self.failure_reason, self.done = 'prior_fixture_lost_during_peg_route', True
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
                if top_route and paired_stations:
                    station = 0.5 * (thumb_s + index_s)
                    point = polyline_material_xyz(nodes_local_env, station, self.wire_length_m)
                    self.air_regrasp_pivots[1] = right['base_rot'].T @ (point - right['base_pos'])
                    self.ledger.rollback_or_slip_events.append({
                        'event': 'right_grip_station_at_peg_seat',
                        'sim_time_s': round(sim_time_s, 5),
                        'previous_station_m': self.ledger.right_station_m,
                        'right_station_m': round(station, 5),
                    })
                    self.ledger.right_station_m = station
                if coplanar_peg:
                    self.peg_left_pivot = l_pivot.copy()
                if peg.slot not in self.completed_pegs:
                    self.completed_pegs.append(peg.slot)
                self.left_anchor_hold_pos = self.cmd_pos[0].copy()
                self.subgoal_idx += 1
                next_sg = self._current_subgoal()
                if next_sg is None:
                    self.success = True
                    self.done = True
                elif next_sg['fixture_kind'] == 'peg':
                    self._enter('route_peg', sim_time_s, pads)
                elif (self.rgb_route1 and self.start_mode == 'airborne' and not self.multibore_relay
                      and len(control_pegs) == len(control_bores) == 1 and self.rgb_air_regrasp_plan is None):
                    observed_stub = self.rgb_air_stub_lock.retained(
                        round(sim_time_s/DT_CTRL), station_m=self.rgb_air_stub_station_m)
                    if (sufficient_airborne_overhang(observed_stub,self.rgb_ei_nm2)
                            and min(contacts['right_thumb_n'],contacts['right_index_n']) >= .35):
                        self.rgb_initial_air_pivot = RIGHT_PINCH_POCKET_LOCAL_M.copy()
                        self.ledger.right_station_m = self.wire_length_m-observed_stub
                        self.rgb_air_anchor_epoch += 1
                        self.events['rgb_airborne_long_overhang_skip_regrasp'] = round(sim_time_s,5)
                        self._enter('thread_send',sim_time_s,pads)
                        return self.cmd_pos, self.cmd_rot, self.cmd_q
                    self.rgb_air_regrasp_plan = dict(
                        status='active', planned_time_s=round(sim_time_s, 5), tip_before_m=nodes_local_env[-1].copy(),
                        peg_support_s=sim_time_s, peg_negative_frames=0,
                    )
                    self.events['planned_air_upstream_regrasp'] = round(sim_time_s, 5)
                    self._enter('regrasp_and_recover', sim_time_s, pads)
                else:
                    self._enter('thread_send', sim_time_s, pads)
            elif age >= (6.50 if top_route else 3.6):
                self.failure_reason = f'peg_routing_failed:{peg.slot}'
                self.done = True

        # ---------------- STAGE 3: THREAD SEND ----------------
        elif self.stage == 'thread_send':
            sg = self._current_subgoal()
            bore_id = sg['fixture_id']
            bore = control_bores[bore_id]
            bm = bore_metrics_by_id[bore_id]
            center = np.asarray(bore.center_m, dtype=np.float64)
            frame = bore.frame
            e0, forward, e2 = frame[:, 0], frame[:, 1], frame[:, 2]
            radial_frame = frame[:, [0, 2]]

            self.cmd_q[0] = self.left_hold_rad.copy()
            carry_tabletop_pinch = self.tabletop_right_pivot is not None
            measured_air_grasp = self.air_regrasp_pivots is not None
            planned_air_grasp = self.rgb_air_regrasp_pivot is not None
            registered_air_grasp = planned_air_grasp or self.rgb_initial_air_pivot is not None
            registered_air_route1 = self.rgb_route1 and self.start_mode == 'airborne' and registered_air_grasp
            up30_transfer = measured_air_grasp and self.board_spec.name == 'up30_single_bore'
            routed_peg = control_pegs[self.completed_pegs[-1]] if self.completed_pegs else None
            oblique_transfer = self.practical and forward[1] < math.cos(.09)
            adapted_transfer = oblique_transfer or self.soft_wire_lift_m >= .008
            single_peg_layout = self.board_spec.name in ('one_peg_one_bore', 'one_peg_one_bore_compact')
            peg_transfer = measured_air_grasp and routed_peg is not None and (
                self.multibore_relay or single_peg_layout or adapted_transfer
            )
            coplanar_transfer = peg_transfer
            compact_transfer = peg_transfer and (
                self.board_spec.name == 'one_peg_one_bore_compact'
                or (self.practical and adapted_transfer and routed_peg.half_length_m <= .075)
            )
            if compact_transfer:
                mounted_peg = control_pegs[self.completed_pegs[-1]]
                board = self.board_spec
                front_x = self.rgb_board_front_x if self.rgb_control and self.rgb_board_front_x is not None else (
                    board.board_center_m[0] + .5 * board.board_size_m[0])
            bound_grasp = carry_tabletop_pinch or measured_air_grasp or registered_air_grasp
            left_pivot = self.air_regrasp_pivots[0] if measured_air_grasp else LEFT_POWER_POCKET_LOCAL_M
            if carry_tabletop_pinch:
                pivot = self.tabletop_right_pivot
                grasp_station = self.ledger.right_station_m
                self.cmd_q[1] = self.right_pinch_close_rad.copy()
            elif measured_air_grasp:
                pivot = self.air_regrasp_pivots[1]
                grasp_station = self.ledger.right_station_m
                if peg_transfer and not self.rgb_control:
                    self._regulate_right_pinch(contacts, target_load_n=4.0)
                    if compact_transfer or oblique_transfer:
                        self._trim_loaded_index_opposition(contacts)
                    elif coplanar_transfer and self.send_staged:
                        if contacts['right_index_n'] >= 0.40:
                            # Rotate the loaded thumb toward the cable as the wrist flattens.
                            deficit = max(0.0, 0.35 - contacts['right_thumb_n'])
                            self.peg_send_thumb_trim_rad = min(
                                0.170, self.peg_send_thumb_trim_rad + 0.002 * deficit / 0.35,
                            )
                        self.cmd_q[1, 0] -= self.peg_send_thumb_trim_rad
                else:
                    self.cmd_q[1] = self.right_pinch_close_rad.copy()
            else:
                pivot = (self.rgb_air_regrasp_pivot if planned_air_grasp else self.rgb_initial_air_pivot
                         if registered_air_grasp else RIGHT_PINCH_POCKET_LOCAL_M)
                grasp_station = self._registered_send_station()
                if grasp_station is None:
                    self.failure_reason, self.done = 'thread_send_right_station_unobserved', True
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
                if not self.rgb_control:
                    self._regulate_right_pinch(contacts, target_load_n=4.8)
            if self.rgb_route1:
                guide = self.rgb_left_guide
                guide.candidate_ready = False
                guide.candidate_gates = None
                guide.entry_support = None
                guide.admission_reason = None
            if self.rgb_control and not (self.rgb_route1 and self.rgb_left_guide.sliding):
                loads = (contacts['right_thumb_n'], contacts['right_index_n'])
                if self.rgb_route1:
                    self.right_pinch_close_rad = _rgb_route1_send_pinch(self.right_pinch_close_rad, loads)
                else:
                    if self.rgb_send_hold_q is None:
                        self.rgb_send_hold_q = self.right_pinch_close_rad.copy()
                    self.right_pinch_close_rad = _rgb_verified_carry_q(
                        self.right_pinch_close_rad, self.rgb_send_hold_q, loads, age,
                        handoff=True, airborne=True, overforce_n=2.60,
                    )
                self.cmd_q[1] = self.right_pinch_close_rad.copy()
            right = pads_env['right']
            if registered_air_route1 and not planned_air_grasp:
                # The suspended EI grip-frame reference is not the observed
                # contact pivot once the jaws and object rotate for insertion.
                if self.rgb_send_contact_pivot is None and min(
                        contacts['right_thumb_n'], contacts['right_index_n']) >= .35:
                    self.rgb_send_contact_pivot = right['base_rot'].T @ (right['pinch_mid']-right['base_pos'])
                if self.rgb_send_contact_pivot is not None:
                    pivot = self.rgb_send_contact_pivot
            right_pocket = right['base_pos'] + right['base_rot'] @ pivot

            if contacts['left_total_n'] < 0.12 and age > 0.20:
                self.failure_reason = 'thread_left_power_lost'
                self.done = True
                return self.cmd_pos, self.cmd_rot, self.cmd_q

            _, pocket_wire_dist, _ = polyline_nearest_station(
                nodes_local_env, right_pocket, wire_length_m=self.wire_length_m
            )
            if age >= 0.25:
                if (contacts['right_thumb_n'] + contacts['right_index_n'] < 0.08) and pocket_wire_dist > 0.020:
                    self.pinch_lost_windows += 1
                else:
                    self.pinch_lost_windows = 0
                if self.pinch_lost_windows >= 12:
                    self._trigger_recovery('right_pinch_lost_in_send', sim_time_s, pads)
                    return self.cmd_pos, self.cmd_rot, self.cmd_q

            idx_grasp = int(round(grasp_station / node_spacing_m))
            if peg_transfer and not self.send_staged:
                # Use the tangent of the same material span even when contacts move between nodes.
                grip_tangent = (
                    polyline_material_xyz(nodes_local_env, grasp_station + 0.025, self.wire_length_m)
                    - polyline_material_xyz(nodes_local_env, grasp_station - 0.025, self.wire_length_m)
                )
                if self.send_peg_tangent_ref is None:
                    self.send_peg_tangent_ref = grip_tangent.copy()

            if self.send_r_pocket_cmd is None:
                tip = nodes_local_env[-1]
                tip_local = (tip - center) @ frame
                tangent = tip - nodes_local_env[-3]
                self.send_approach_by_bore[bore_id] = {
                    'right_grasp_station_m': float(grasp_station),
                    'free_tail_m': self.wire_length_m - float(grasp_station),
                    'tip_entrance_distance_mm': float(1000. * np.linalg.norm(
                        tip_local + [0., .5 * bore.axial_thickness_m, 0.])),
                    'tip_radial_mm': float(1000. * np.linalg.norm(tip_local[[0, 2]])),
                    'tip_tangent_deg': math.degrees(math.acos(float(np.clip(
                        (tangent @ forward) / max(1.e-10, np.linalg.norm(tangent)), -1., 1.)))),
                }
                if carry_tabletop_pinch:
                    grip_point = polyline_material_xyz(nodes_local_env, grasp_station, self.wire_length_m)
                    right = pads_env['right']
                    pivot = right['base_rot'].T @ (grip_point - right['base_pos'])
                    self.tabletop_right_pivot = pivot
                    right_pocket = grip_point
                    self.send_r_pocket_cmd = grip_point.copy()
                    align = _rot_between(nodes_local_env[-1] - grip_point, forward, max_rad=1.10)
                    self.send_base_rot = align @ right['base_rot']
                else:
                    self.send_r_pocket_cmd = (self.cmd_pos[1] + self.cmd_rot[1] @ pivot).copy()
                self.send_l_pocket_cmd = (self.cmd_pos[0] + (self.cmd_rot[0] @ left_pivot)).copy()
                self.send_rot_cmd = (
                    pads_env['right']['base_rot'].copy() if carry_tabletop_pinch else self.cmd_rot[1].copy()
                )
                if registered_air_route1:
                    left = pads_env['left']
                    self.cmd_rot[0] = left['base_rot'].copy()
                    self.send_l_pocket_cmd = left['base_pos'] + self.cmd_rot[0] @ left_pivot
                    self.send_r_pocket_cmd = right_pocket.copy()
                    self.send_rot_cmd = pads_env['right']['base_rot'].copy()
                self.rgb_direct_send = (
                    self.rgb_control and self.start_mode == 'airborne' and not bound_grasp
                    and contacts['left_total_n'] >= .15 and _rgb_air_send_ready(
                        tip,center,forward,(contacts['right_thumb_n'],contacts['right_index_n']),
                    )
                )
                if self.rgb_direct_send:
                    self.send_base_rot = pads_env['right']['base_rot'].copy()
                    self.send_rot_cmd = self.send_base_rot.copy()
                    self.send_r_pocket_cmd = right_pocket.copy()
                self.feed_insertion_m = 0.0
                self.radial_integral[:] = 0.0
                self.send_rot_vec[:] = 0.0
                self.send_l_trim_radial[:] = 0.0

            # Smooth zero-tension coaxial alignment to 80 mm before bore center (s=0.928 -> tip 8 mm before bore)
            r_stage_target, l_stage_target = self._bore_staging_pockets(
                bore, self.send_r_pocket_cmd, self.send_l_pocket_cmd,
                right_station_m=grasp_station if measured_air_grasp or registered_air_grasp or (
                    carry_tabletop_pinch and self.rgb_terminal_station_m is not None) else None,
            )
            if self.rgb_send_rebase_pending:
                self.rgb_send_rebase_pending = False
                self.send_r_pocket_cmd = right_pocket.copy()
                self.send_l_pocket_cmd = pads_env['left']['base_pos'] + pads_env['left']['base_rot'] @ left_pivot
                self.send_base_rot = pads_env['right']['base_rot'].copy()
                self.send_rot_cmd = self.send_base_rot.copy()
                self.send_rot_vec[:] = 0.
                self.radial_integral[:] = 0.
                self.send_l_trim_radial[:] = 0.
                self.feed_insertion_m = 0.
            r_send_base = (self.send_base_rot if carry_tabletop_pinch or (
                self.rgb_visual_control_stage is not None and self.send_base_rot is not None
            ) else _coaxial_entry_rot(forward))
            if carry_tabletop_pinch:
                if self.rgb_terminal_station_m is None:
                    r_stage_target = r_stage_target - max(0.0, 0.928 * self.wire_length_m - grasp_station) * forward
                if not self.completed_pegs:
                    # Preserve slack between measured material stations during the off-table transfer.
                    delta = r_stage_target - l_stage_target
                    axial = float(delta @ forward)
                    radial = delta - axial * forward
                    span = max(0.0, grasp_station - self.ledger.left_station_m - 0.010)
                    axial_limit = math.sqrt(max(0.0, span * span - float(radial @ radial)))
                    l_stage_target += max(0.0, axial - axial_limit) * forward
                pre_stage_s = 3.15
                if age >= pre_stage_s and not self.rgb_control:
                    self._regulate_right_pinch(contacts, target_load_n=3.0, tabletop=True, retain=True,
                                               same_node=coarse_nodes, late_hold=True)
            elif peg_transfer:
                thumb_s, index_s = contacts['right_thumb_station_m'], contacts['right_index_station_m']
                station_span_m = 0.045 if coplanar_transfer else 0.035
                grip_held = (
                    min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.15
                    and thumb_s is not None and index_s is not None and abs(thumb_s - index_s) <= station_span_m
                )
                if forward[1] < math.cos(.09):
                    # Keep moving the staged palms while both pads still bear load.
                    # The stricter station agreement is applied at the learned takeover.
                    pinch = min(contacts['right_thumb_n'], contacts['right_index_n'])
                    grip_held |= pinch >= .06 and pocket_wire_dist <= .018
                if self.send_peg_lower_s is None:
                    self.send_peg_lower_s = age
                elif not grip_held and not self.send_staged:
                    self.send_peg_lower_s += DT_CTRL
                    self.peg_transfer_pause = {
                        'age_s': age,
                        'motion_s': age - self.send_peg_lower_s,
                        'thumb_station_m': thumb_s,
                        'index_station_m': index_s,
                        'thumb_n': contacts['right_thumb_n'],
                        'index_n': contacts['right_index_n'],
                    }
                peg_motion_s = age - self.send_peg_lower_s
                pre_stage_s = self.send_peg_lower_s + 3.25
                if not self.send_staged:
                    if compact_transfer:
                        l_stage_target[0] = min(l_stage_target[0], self.send_l_pocket_cmd[0])
                    if coplanar_transfer:
                        grip = polyline_material_xyz(nodes_local_env, grasp_station, self.wire_length_m)
                        # Keep the seated left grasp and align the hanging tip from the right.
                        r_stage_target[2] += np.clip(grip[2] - nodes_local_env[-1, 2], 0.0, 0.120)
                    else:
                        l_stage_target[2] += 0.075
            elif measured_air_grasp:
                pre_stage_s = 1.00
            elif self.rgb_direct_send:
                pre_stage_s = 0.
                r_stage_target = self.send_r_pocket_cmd
                l_stage_target = self.send_l_pocket_cmd
                r_send_base = self.send_base_rot
            else:
                stage_dist = float(np.linalg.norm(self.send_r_pocket_cmd - r_stage_target))
                if registered_air_route1:
                    pre_stage_s = .85
                else:
                    pre_stage_s = 0.45 if self.start_mode == 'airborne' else (0.25 if stage_dist < 0.008 else 0.60)
            if self.rgb_visual_control_stage is not None and self.send_staged:
                pre_stage_s = 0.
            exposed = bm['exposed_past_exit_face_m']
            causal_exit = False
            self.rgb_pre_release_active = False
            pad_s_now = float((right_pocket - center) @ forward)
            if self.rgb_route1:
                pad_s_now = float((pads_env['right']['pinch_mid']-center)@forward)
                if self.rgb_send_start_axial_m is None:
                    self.rgb_send_start_axial_m = pad_s_now
            receive_exposure_m = 0.030 if measured_air_grasp and not coarse_nodes else 0.025
            if self.rgb_route1:
                receive_exposure_m = .032
                evidence = self.rgb_guide_evidence
                exposed = (evidence.exposure_m if evidence is not None and evidence.crossing_ready
                           and not evidence.rollback else None)
                if exposed is None or exposed < receive_exposure_m:
                    causal_exit = causal_bore_exit_ready(
                        exposure=self.rgb_causal_exit_m, feed=self.feed_insertion_m,
                        measured_feed=pad_s_now-self.rgb_send_start_axial_m,
                        rim_n=contacts['fixture_loads_n'].get(bore_id,0.),
                        right_loads=(contacts['right_thumb_n'],contacts['right_index_n']),
                        clear=(bm['segment_sweep']['max_penetration_upper_bound_m'] <= STRICT_BORE_LIMIT_M
                               or self.rgb_last_send_sweep_certified),
                        visual_conflict=evidence is not None and evidence.rollback,
                    )
                    if causal_exit:
                        exposed, receive_exposure_m = self.rgb_causal_exit_m, .026
            elif self.rgb_visual_control_stage is None:
                receive_exposure_m += (min(.002, self.handoff_reserve_m)
                                       if self.practical and self.guided_no_progress_windows >= 72
                                       else self.handoff_reserve_m)
            exposure_ready = (
                age >= pre_stage_s and (self.rgb_route1 or bm['threaded']) and exposed is not None
                and exposed >= receive_exposure_m
                and pad_s_now <= (-.012-.5*bore.axial_thickness_m if self.rgb_route1 else -.008)
            )

            if age < pre_stage_s:
                u_pre = _smoothstep(age / max(pre_stage_s, 1e-3))
                if peg_transfer:
                    u_pre = _smoothstep((peg_motion_s - 2.40) / 0.85)
                rel_rv = Rotation.from_matrix(self.send_rot_cmd.T @ r_send_base).as_rotvec()
                r_rot_now = self.send_rot_cmd @ Rotation.from_rotvec(u_pre * rel_rv).as_matrix()
                r_start = self.send_r_pocket_cmd
                l_start = self.send_l_pocket_cmd
                r_pkt_now = r_start + u_pre * (r_stage_target - r_start)
                if peg_transfer:
                    # The post-peg cable turns about 20 degrees during lateral alignment.
                    tangent_rot = _rot_between(self.send_peg_tangent_ref, grip_tangent, max_rad=math.radians(24))
                    r_rot_now = tangent_rot @ self.send_rot_cmd
                    # Keep the wire span from the seated peg to the grasp while lowering.
                    peg_y, peg_z = control_pegs[self.completed_pegs[-1]].center_m[1:]
                    hover = r_start.copy()
                    hover_margin_m = 0.105 if coplanar_transfer else 0.050
                    hover[2] = min(hover[2], center[2] + hover_margin_m)
                    lower = r_start + _smoothstep(peg_motion_s / 0.95) * (hover - r_start)
                    axial_start = r_start[1] - peg_y
                    span_yz_sq = axial_start ** 2 + (r_start[2] - peg_z) ** 2
                    if axial_start > 0.0:
                        lower[1] = peg_y + math.sqrt(max(axial_start ** 2, span_yz_sq - (lower[2] - peg_z) ** 2))
                        hover[1] = peg_y + math.sqrt(max(axial_start ** 2, span_yz_sq - (hover[2] - peg_z) ** 2))
                    axial = ((r_stage_target - hover) @ forward) * forward
                    radial = r_stage_target - hover - axial
                    vertical = np.array([0.0, 0.0, radial[2]])
                    # Reach over the bore laterally at hover height before the final descent.
                    r_pkt_now = (
                        lower + _smoothstep((peg_motion_s - 0.95) / 0.75) * axial
                        + _smoothstep((peg_motion_s - 1.70) / 0.70) * (radial - vertical)
                        + u_pre * vertical
                    )
                if carry_tabletop_pinch and min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.15:
                    grip_point = polyline_material_xyz(nodes_local_env, grasp_station, self.wire_length_m)
                    correction = 0.85 * (grip_point - right_pocket)
                    r_pkt_now += correction * min(1.0, 0.002 / max(1e-12, np.linalg.norm(correction)))
                left_progress = _smoothstep((peg_motion_s - 0.95) / 2.30) if peg_transfer else u_pre
                l_pkt_now = l_start + left_progress * (l_stage_target - l_start)
                if peg_transfer and peg_motion_s > 0.95 and l_start[1] < peg_y < r_start[1]:
                    # Pay back the slack of the right-side axial motion on the left side of the peg.
                    peg_center = np.array(control_pegs[self.completed_pegs[-1]].center_m)
                    if coplanar_transfer:
                        if compact_transfer:
                            peg_center[0] = _compact_peg_depth(front_x, mounted_peg, center[0],
                                                              self.wire_radius_m)
                        else:
                            peg_center[0] = center[0]
                    span_at_seat = np.linalg.norm(l_start - peg_center) + np.linalg.norm(r_start - peg_center)
                    desired_left_span = max(0.0, span_at_seat - np.linalg.norm(r_pkt_now - peg_center))
                    left_radius_sq = (l_pkt_now[0] - peg_center[0]) ** 2 + (l_pkt_now[2] - peg_z) ** 2
                    y_at_span = peg_y - math.sqrt(max(0.0, desired_left_span ** 2 - left_radius_sq))
                    retained_span = 1.0 - (0.5 if coplanar_transfer else 1.0) * u_pre
                    l_pkt_now[1] -= retained_span * np.clip(l_pkt_now[1] - y_at_span, 0.0, 0.100)
                if registered_air_route1:
                    right = pads_env['right']
                    load_scale = float(np.clip(min(loads)/1.0, .20, 1.))
                    increment = Rotation.from_matrix(right['base_rot'].T @ r_rot_now).as_rotvec()
                    increment *= min(1., .012*load_scale/max(np.linalg.norm(increment),1.e-9))
                    r_rot_now = right['base_rot'] @ Rotation.from_rotvec(increment).as_matrix()
                    shift = r_pkt_now-right_pocket
                    r_pkt_now = right_pocket+shift*min(1., .0012*load_scale/max(np.linalg.norm(shift),1.e-9))
                self.cmd_rot[1] = r_rot_now
                self.cmd_pos[1] = r_pkt_now - (r_rot_now @ pivot)
                self.cmd_pos[0] = l_pkt_now - (self.cmd_rot[0] @ left_pivot)
                if not bound_grasp and age + DT_CTRL >= pre_stage_s:
                    self.send_r_pocket_cmd = r_stage_target.copy()
                    self.send_l_pocket_cmd = l_stage_target.copy()
                    self.send_rot_cmd = r_send_base.copy()
            else:
                if (bound_grasp or self.rgb_control) and not self.send_staged:
                    if peg_transfer:
                        # Start tip control from the final tangent-following command.
                        self.send_rot_cmd = self.cmd_rot[1].copy()
                        self.send_rot_vec = Rotation.from_matrix(self.send_rot_cmd @ r_send_base.T).as_rotvec()
                        self.send_r_pocket_cmd = self.cmd_pos[1] + self.send_rot_cmd @ pivot
                        self.send_l_pocket_cmd = self.cmd_pos[0] + self.cmd_rot[0] @ left_pivot
                    else:
                        self.send_r_pocket_cmd = r_stage_target.copy()
                        self.send_l_pocket_cmd = l_stage_target.copy()
                        self.send_rot_cmd = r_send_base.copy()
                    self.send_staged = True
                tip_w = nodes_local_env[-1] if observed_tip is None else observed_tip
                s_grasp_w = (
                    polyline_material_xyz(nodes_local_env, grasp_station, self.wire_length_m)
                    if bound_grasp else nodes_local_env[idx_grasp]
                )
                tan_w = tip_w - s_grasp_w
                tip_local = (tip_w - center) @ frame
                s_grasp_local = (s_grasp_w - center) @ frame
                tip_rad_err = -tip_local[[0, 2]]
                s_grasp_rad_err = -s_grasp_local[[0, 2]]
                rad_err = float(np.linalg.norm(tip_rad_err))
                tan_norm = max(float(np.linalg.norm(tan_w)), 1e-8)
                ang_deg = math.degrees(math.acos(float(np.clip(np.dot(tan_w / tan_norm, forward), -1.0, 1.0))))
                has_pegs = len(self.completed_pegs) > 0

                inclined_carry = (
                    measured_air_grasp and not has_pegs
                    and abs(float(forward[1])) < 1.0 - 1e-6 and 0.0 <= forward[2] <= 0.26
                )
                if inclined_carry:
                    if bm['threaded'] or tip_local[1] <= -0.015:
                        self.send_retreating = False
                    elif tip_local[1] > -0.002 and rad_err > 0.0055:
                        self.send_retreating = True
                retreat = self.send_retreating
                direct_tip = measured_air_grasp and coarse_nodes
                if (
                    direct_tip and self.send_tip_aligned_s is None and tip_local[1] < -0.002
                    and rad_err <= 0.0032 and ang_deg <= 13.5
                    and min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.15
                ):
                    self.send_tip_aligned_s = age
                    # Keep the full commanded pose continuous at the alignment transition.
                    self.send_rot_cmd = self.cmd_rot[1].copy()
                    self.send_rot_vec = Rotation.from_matrix(self.send_rot_cmd @ r_send_base.T).as_rotvec()
                    self.send_r_pocket_cmd = self.cmd_pos[1] + self.send_rot_cmd @ pivot
                    self.send_l_pocket_cmd = self.cmd_pos[0] + self.cmd_rot[0] @ left_pivot
                    self.radial_integral[:] = 0.0
                    self.send_l_trim_radial[:] = 0.0
                if (
                    direct_tip and self.send_tip_aligned_s is not None and not bm['threaded']
                    and contacts['right_thumb_n'] < 0.42 and contacts['right_index_n'] >= 0.25
                ):
                    self.right_pinch_close_rad[1] += min(
                        0.00035, max(0.0, 0.249 - self.right_pinch_close_rad[1]),
                    )
                    self.cmd_q[1] = self.right_pinch_close_rad.copy()
                # The hanging P3 tip rises as the wrist flattens; the bore axis still sets the target.
                integral_limit = np.array([0.026, 0.105]) if coplanar_transfer else 0.026
                radial_limit = np.array([0.030, 0.120]) if coplanar_transfer else 0.030
                rim_target = None
                rim_clear = True
                rim_blend = 1.0
                jaws_loaded = min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.08
                if coplanar_transfer:
                    load_n = contacts['fixture_loads_n'].get(bore_id, 0.0)
                    threaded = (bm['threaded'] if self.rgb_route1 else physical_bore_metrics[bore_id]['threaded'])
                    rim_target = self._rim_retry_target(
                        tip_local, threaded=threaded, load_n=load_n, jaws_loaded=jaws_loaded,
                    )
                    rim_clear = self.send_rim_target_m is None or threaded or load_n <= 0.05
                    if self.send_rim_pose is not None:
                        if rim_target is None and rim_clear and self.send_rim_resume_s is None:
                            self.send_rim_resume_s = age
                        rim_blend = 0.0 if self.send_rim_resume_s is None else _smoothstep(
                            (age - self.send_rim_resume_s) / 0.20,
                        )
                if rim_blend == 0.0:
                    r_rad_corr = np.zeros(2, dtype=np.float64)
                elif tip_local[1] < -0.002 and not retreat:
                    if self.send_tip_aligned_s is None:
                        rot_limit = np.array([0.45, 0.30, 0.30]) if direct_tip else 0.25
                        max_tip_turn_rad = 0.38 if direct_tip else 0.25
                        if up30_transfer:
                            # The upstream cable is steeper than the 15-degree correction can align.
                            rot_limit = np.array([0.65, 0.25, 0.25])
                            max_tip_turn_rad = 0.45
                        elif peg_transfer:
                            pitch_limit_rad = 0.55 if coplanar_transfer else 0.43
                            rot_limit = np.array([pitch_limit_rad, 0.25, 0.25])
                            max_tip_turn_rad = 0.38
                        rot_err_rv = Rotation.from_matrix(_rot_between(
                            tan_w, forward, max_rad=max_tip_turn_rad,
                        )).as_rotvec()
                        self.send_rot_vec = np.clip(self.send_rot_vec + 0.026 * rot_err_rv, -rot_limit, rot_limit)
                        rv_cmd = np.clip(0.18 * rot_err_rv + self.send_rot_vec, -rot_limit - 0.01, rot_limit + 0.01)
                        self.send_rot_cmd = Rotation.from_rotvec(rv_cmd).as_matrix() @ r_send_base
                    # A lateral bore can have the tip and grip on opposite sides of the axis.
                    align_tip = direct_tip or (
                        inclined_carry and abs(float(forward[0])) > 1e-6
                    ) or up30_transfer or peg_transfer
                    active_pre_err = tip_rad_err if align_tip else 0.65 * tip_rad_err + 0.35 * s_grasp_rad_err
                    self.radial_integral = np.clip(
                        self.radial_integral + 0.030 * active_pre_err, -integral_limit, integral_limit,
                    )
                    r_rad_corr = np.clip(0.32 * active_pre_err + self.radial_integral, -radial_limit, radial_limit)
                    if not has_pegs:
                        self.send_l_trim_radial = (0.80 if direct_tip else 0.45) * r_rad_corr
                else:
                    if bm['threaded']:
                        if self.send_tip_aligned_s is None and not (up30_transfer or peg_transfer):
                            self.send_rot_vec = 0.96 * self.send_rot_vec
                        cross_err_send = _bore_crossing_err_radial(nodes_local_env, bore)
                        active_rad_err = 0.75 * (-cross_err_send) + 0.25 * s_grasp_rad_err
                        if not has_pegs and exposed is not None and not up30_transfer:
                            # Center the held wire slightly above the axis before unloading.
                            active_rad_err[1] += 0.0022 * _smoothstep((exposed - 0.019) / 0.006)
                        if not has_pegs:
                            self.send_l_trim_radial = np.clip(
                                self.send_l_trim_radial - 0.045 * cross_err_send, -0.024, 0.024
                            )
                    else:
                        active_rad_err = 0.50 * tip_rad_err + 0.50 * s_grasp_rad_err
                    self.send_rot_cmd = Rotation.from_rotvec(self.send_rot_vec).as_matrix() @ r_send_base
                    self.radial_integral = np.clip(
                        self.radial_integral + 0.028 * active_rad_err, -integral_limit, integral_limit,
                    )
                    r_rad_corr = np.clip(0.28 * active_rad_err + self.radial_integral, -radial_limit, radial_limit)

                # Hold axial insertion at the handoff pose while the wire settles under load.
                pad_s_cmd = float((self.send_r_pocket_cmd + self.feed_insertion_m * forward - center) @ forward)
                pinch_held = (contacts['right_thumb_n'] + contacts['right_index_n'] >= 0.12) or (pocket_wire_dist <= 0.015)
                pad_s_for_feed = pad_s_now if self.rgb_route1 else pad_s_cmd
                if self.rgb_route1:
                    right = pads_env['right']
                    measured_pocket = right['base_pos'] + right['base_rot'] @ pivot
                    measured_feed = float((measured_pocket - self.send_r_pocket_cmd) @ forward)
                    if not retreat:
                        self.feed_insertion_m = float(np.clip(
                            self.feed_insertion_m, max(0., measured_feed-.003), max(0., measured_feed+.003),
                        ))
                    # A loaded rim freezes axial accumulation until the
                    # guarded recenter/retreat has actually moved the wrist.
                    rim_clear = rim_clear and contacts['fixture_loads_n'].get(bore_id, 0.) < .15
                if up30_transfer:
                    pinch_held = min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.08
                feed_gain = 1.0
                if direct_tip:
                    feed_gain = 0.0
                    if self.send_tip_aligned_s is not None:
                        tracked = Rotation.from_matrix(pads_env['right']['base_rot'].T @ self.send_rot_cmd).magnitude()
                        if tracked <= 0.025 and min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.10:
                            feed_gain = _smoothstep((age - self.send_tip_aligned_s - 0.18) / 0.30)
                if rim_target is not None:
                    if jaws_loaded:
                        self.feed_insertion_m = max(rim_target, self.feed_insertion_m - 0.050 * DT_CTRL)
                elif retreat:
                    self.feed_insertion_m = max(-0.065, self.feed_insertion_m - 0.050 * DT_CTRL)
                    self.radial_integral[:] = 0.0
                    self.send_l_trim_radial[:] = 0.0
                    r_rad_corr[:] = 0.0
                elif rim_clear and rim_blend == 1.0 and not exposure_ready and feed_gain > 0.0 and (
                    bm['threaded']
                    or (rad_err <= 0.0032 and ang_deg <= 16.0)
                    or (tip_local[1] >= -0.002 and rad_err <= 0.0035)
                ) and pinch_held and pad_s_for_feed < -0.0100:
                    feed_limit_m = 0.125 if coplanar_transfer else 0.110 if up30_transfer else 0.070
                    if self.rgb_route1:
                        # The SDF guard may have rejected the scheduled motion; use measured FK here as well.
                        feed_limit_m = _rgb_route1_feed_limit(self.feed_insertion_m, pad_s_for_feed, .5*bore.axial_thickness_m)
                    elif coplanar_transfer:
                        feed_limit_m = min(feed_limit_m, self.feed_insertion_m - pad_s_cmd - 0.010)
                    self.feed_insertion_m = min(feed_limit_m, self.feed_insertion_m + feed_gain * 0.042 * DT_CTRL)
                elif (rim_clear and rim_blend == 1.0 and not bm['threaded']
                      and tip_local[1] > -0.002 and rad_err > 0.0055 and not self.rgb_route1):
                    self.feed_insertion_m = max(0.0, self.feed_insertion_m - 0.050 * DT_CTRL)

                feed = self.feed_insertion_m
                r_feed = feed * forward
                left_follow = (0.65 if coplanar_transfer else 0.955) * self._left_follow_gain(bore, control_pegs)
                l_feed = left_follow * feed * forward
                if feed < 0.0:
                    # Back both grips away horizontally, preserving table clearance and their separation.
                    horizontal = np.array([forward[0], forward[1], 0.0])
                    r_feed = l_feed = feed * horizontal / float(horizontal @ horizontal)
                r_pkt_now = self.send_r_pocket_cmd + r_feed + radial_frame @ r_rad_corr
                l_pkt_now = self.send_l_pocket_cmd + l_feed + radial_frame @ self.send_l_trim_radial
                if self.send_tip_aligned_s is not None:
                    # Translate the measured grasp on both sides together after coaxial staging.
                    advance = self.feed_insertion_m * forward
                    r_pkt_now = self.send_r_pocket_cmd + advance
                    aligned_follow = (0.65 if coplanar_transfer else 1.0) * self._left_follow_gain(bore, control_pegs)
                    l_pkt_now = self.send_l_pocket_cmd + aligned_follow * advance
                    if self.rgb_route1:
                        r_pkt_now += radial_frame @ np.clip(.18*tip_rad_err, -.003, .003)
                if coplanar_transfer:
                    peg_y = control_pegs[self.completed_pegs[-1]].center_m[1]
                    l_pkt_now[1] = min(l_pkt_now[1], peg_y - 0.065)
                    if compact_transfer:
                        crossing = self.control_peg_compliance[mounted_peg.slot]['crossing_xyz_m']
                        if crossing is not None:
                            desired_x = _compact_peg_depth(front_x, mounted_peg, crossing[0], self.wire_radius_m)
                            l_pkt_now[0] += np.clip(1.5 * (desired_x - crossing[0]), -.012, .012)
                            # Raise the left pocket as the wire approaches the end so the crest
                            # remains above the peg during the final wrist flattening and release.
                            margin = mounted_peg.center_m[0] + mounted_peg.half_length_m - crossing[0]
                            l_pkt_now[2] += .022 * _smoothstep((.024 - margin) / .020)
                    else:
                        l_pkt_now[0] -= 0.012 * np.clip(feed / 0.125, 0.0, 1.0)
                self.cmd_rot[1] = self.send_rot_cmd.copy()
                self.cmd_pos[1] = r_pkt_now - (self.send_rot_cmd @ pivot)
                self.cmd_pos[0] = l_pkt_now - (self.cmd_rot[0] @ left_pivot)
                if rim_blend < 1.0:
                    self._blend_rim_retry_pose(forward, blend=rim_blend)

            if coplanar_transfer:
                if compact_transfer:
                    # Keep both wrist bases outboard while transferring the seated cable.
                    self.cmd_pos[0, 0] = max(self.cmd_pos[0, 0], _compact_plate_floor(front_x, pads_env['left']))
                    self.cmd_pos[1, 0] = max(self.cmd_pos[1, 0], front_x + .025)
                self._limit_material_span(
                    pads_env, self.air_regrasp_pivots, nodes_local_env,
                    peg=control_pegs[self.completed_pegs[-1]], contacts=contacts,
                )

            if planned_air_grasp and age < .30 and max(
                    contacts['right_thumb_n'], contacts['right_index_n']) > 3.10:
                self.cmd_pos[1] = pads_env['right']['base_pos'].copy()
                self.cmd_rot[1] = pads_env['right']['base_rot'].copy()
                return self.cmd_pos, self.cmd_rot, self.cmd_q

            if self.rgb_route1 and self.send_staged:
                loads = (contacts['right_thumb_n'], contacts['right_index_n'])
                bore_load = contacts['fixture_loads_n'].get(bore_id, 0.)
                tip = nodes_local_env[-1] if observed_tip is None else observed_tip
                right_fk = pads_env['right']['pinch_mid']
                rim_trim = self.rgb_rim_recovery.trim
                delta = _rgb_impedance_feed(right_fk, tip-rim_trim, bore, loads, bore_load, exposure_ready)
                # Keep the calibrated oriented insertion path and add a local, tactile-gated floor on forward speed.
                r_base = pads_env['right']['base_pos']
                r_step = self.cmd_pos[1] - r_base
                axial = float(delta@forward)
                radial = .65*(r_step-float(r_step@forward)*forward+rim_trim) + delta-axial*forward
                radial *= min(1., .0012/max(np.linalg.norm(radial), 1.e-9))
                if axial > 0.:
                    axial = max(axial, min(.00070, float(r_step@forward)))
                    right = pads_env['right']
                    turn = self.cmd_rot[1] @ right['base_rot'].T
                    turn_axial = float(((turn-np.eye(3))@(right_fk-r_base))@forward)
                    entrance_gap = -pad_s_now-.5*bore.axial_thickness_m-.012
                    remaining = min(entrance_gap, self.rgb_send_start_axial_m+.125-pad_s_now)
                    if turn_axial > max(0.,remaining):
                        self.cmd_rot[1] = right['base_rot'].copy()
                        turn_axial = 0.
                    axial = min(axial, max(0., remaining-max(0.,turn_axial)))
                self.cmd_pos[1] = r_base + radial + axial*forward
                self.cmd_pos[0] = pads_env['left']['base_pos'] + .68*max(0.,axial)*forward
                guide = self.rgb_left_guide
                if self.rgb_guide_evidence is not None and self.completed_pegs:
                    if exposure_ready and guide.sliding:
                        guide.phase = 'regrip'
                    guide.observe_right_feed(
                        guide.fixture_lookahead_m,
                        pad_s_now, axial, guide.last_right_fixture_rejection,
                    )
                    left = pads_env['left']
                    wrist = left['base_pos']
                    peg = control_pegs[self.completed_pegs[-1]]
                    left_station = self.ledger.left_station_m
                    if left_station is not None:
                        start = polyline_material_xyz(nodes_local_env, left_station, self.wire_length_m)
                        ahead = polyline_material_xyz(nodes_local_env, left_station+.060, self.wire_length_m)
                        direction = ahead-start
                        if peg.half_length_m <= .070:
                            direction[0] = min(0., direction[0])
                        direction /= max(np.linalg.norm(direction),1.e-9)
                        room = float(peg.center_m[1]-left['pocket'][1]-.055)
                        # A verified previous wrap remains supported by contact when its far
                        # arc is hidden. Any current contradictory visual evidence blocks.
                        peg_loaded = contacts['fixture_loads_n'].get(peg.slot, 0.) >= .05
                        peg_intact = (self.rgb_peg_negative_evidence.get(peg.slot, 0) == 0
                                      and (self.control_peg_compliance[peg.slot]['passed'] or peg_loaded))
                        guide.entry_support = dict(peg_intact=peg_intact, peg_loaded=peg_loaded,
                                                   left_supported=contacts['left_palm_n'] >= .15
                                                   and contacts['left_loaded_digits'] >= 2, room_m=room,
                                                   left_tangent_axial=float(direction@forward))
                        gates = dict(
                            left_supported=guide.entry_support['left_supported'],
                            rim_load=bore_load, peg_intact=peg_intact, pad_axial=pad_s_now,
                            evidence=self.rgb_guide_evidence,
                        )
                        guide.audit_candidate(direction, forward, room, loads, **gates)
                        if (self.rgb_guide_enabled and (guide.sliding or not exposure_ready)
                                and guide.step(wrist, direction, forward, room, loads,
                                               hold_q=self.cmd_q[1], **gates)):
                            self.cmd_pos[0] = wrist+guide.increment
                            self.cmd_pos[1] = r_base.copy()
                            self.cmd_rot[0] = left['base_rot'].copy()
                            self.cmd_rot[1] = pads_env['right']['base_rot'].copy()
                            if guide.phase in ('relax','push','settle'):
                                q = pads_env['right']['active_q_rad'].copy()
                                force = np.asarray(loads)
                                q[1:3] -= .0011*np.clip((force-.75)/.6, 0., 1.)
                                self.right_pinch_close_rad = q
                                self.cmd_q[1] = q.copy()
                            elif guide.phase == 'regrip' and guide.hold_q is not None:
                                q = pads_env['right']['active_q_rad'].copy()
                                delta = np.clip(guide.hold_q[1:3]-q[1:3], -.001, .001)
                                q[1:3] += np.where(np.asarray(loads) > 2.55, np.minimum(0.,delta), delta)
                                self.right_pinch_close_rad = q
                                self.cmd_q[1] = q.copy()
                if guide.recovery_required:
                    # A partially supported pinch must not resume positive feed after a guide timeout.
                    for side, name in enumerate(('left', 'right')):
                        self.cmd_pos[side] = pads_env[name]['base_pos']
                        self.cmd_rot[side] = pads_env[name]['base_rot']
                    self._trigger_recovery('route1_guide_right_regrip_timeout', sim_time_s, pads)
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
                self.rgb_pre_release_active = bool(
                    exposure_ready and not guide.sliding and min(loads) >= (.35 if causal_exit else .85)
                    and 0. <= bore_load < CAUSAL_BORE_LIGHT_CONTACT_N)
                if self.rgb_pre_release_active:
                    # Pay out slack while the right pinch remains closed at the registered pose.
                    if self.rgb_pre_release_s == 0.:
                        self.send_pre_release_left = pads_env['left']['base_pos'].copy()
                    self.cmd_pos[1] = r_base.copy()
                    self.cmd_rot[1] = pads_env['right']['base_rot'].copy()
                    if self.rgb_last_send_sweep_certified:
                        self.rgb_pre_release_s += DT_CTRL
                    slack = min(.0035, .020*self.rgb_pre_release_s)
                    self.cmd_pos[0] = self.send_pre_release_left+slack*forward
                else:
                    self.rgb_pre_release_s = 0.
                    self.send_pre_release_left = pads_env['left']['base_pos'].copy()
            else:
                self._cooperative_feed(nodes_local_env, pads_env, contacts, bore, left_pivot, pegs=control_pegs)
            bore_centered = float(np.linalg.norm(_bore_crossing_err_radial(nodes_local_env, bore))) <= 0.0016
            catenary_ready = (len(self.completed_pegs) > 0) or bore_centered or (age >= pre_stage_s + 1.65)
            pegs_retained = not self.practical or all(
                self.control_peg_compliance[pid]['passed'] for pid in self.completed_pegs
            )
            clear_sweep = bm['segment_sweep']['max_penetration_m'] <= self.bore_limit_m
            if self.rgb_visual_control_stage is not None:
                # An occluded segment keeps the last corroborated peg side.
                # Fresh contradictory evidence still blocks release.
                pegs_retained = all(self.rgb_peg_negative_evidence.get(pid, 0) < 5
                                    for pid in self.completed_pegs)
                if self.rgb_route1:
                    # The light-contact limit permits unloading only. The geometry
                    # check and native FP64 motion guard remain at 0.15 mm.
                    clear_sweep = (bm['segment_sweep']['max_penetration_upper_bound_m'] <= STRICT_BORE_LIMIT_M
                                   or self.rgb_pre_release_active and self.rgb_last_send_sweep_certified)
                else:
                    clear_sweep = clear_sweep or contacts['fixture_loads_n'].get(bore_id, 0.) <= .15
            left_loaded = contacts['left_total_n'] >= .15
            right_loaded = min(contacts['right_thumb_n'], contacts['right_index_n']) >= .08
            ready = exposure_ready and catenary_ready and pegs_retained and clear_sweep and left_loaded and right_loaded
            if self.rgb_route1:
                ready = ready and self.rgb_pre_release_s >= .16 and (
                    not self.rgb_left_guide.sliding or min(loads) >= .8)
            if age >= pre_stage_s and not ready:
                counts = self.send_handoff_gate_failures.setdefault(bore_id, {})
                for name, passed in (
                    ('threaded', bm['threaded']), ('exit_exposure', exposed is not None and exposed >= receive_exposure_m),
                    ('upstream_right_pocket', pad_s_now <= (-.012-.5*bore.axial_thickness_m if self.rgb_route1 else -.008)),
                    ('catenary_ready', catenary_ready),
                    ('peg_retention', pegs_retained), ('wire_sweep', clear_sweep),
                    ('left_load', left_loaded), ('bilateral_right_load', right_loaded),
                ):
                    if not passed:
                        counts[name] = counts.get(name, 0) + 1
            send_timeout_s = (min(11.5, pre_stage_s + (6.0 if coplanar_transfer else 5.2)) if peg_transfer
                              else 7.4 if carry_tabletop_pinch else 6.6 if up30_transfer else 5.8)
            if self.rgb_visual_control_stage is not None:
                send_timeout_s = max(send_timeout_s, 10.)
            if self.practical and self.guided_owned_stage == 'thread_send' and bm['threaded']:
                send_timeout_s += 1.50
            if coplanar_transfer and exposed is not None and (
                self.peg_send_best is None or exposed > self.peg_send_best['exposed_m']
            ):
                self.peg_send_best = {
                    'exposed_m': float(exposed), 'age_s': age, 'staged': bool(self.send_staged),
                    'feed_m': self.feed_insertion_m,
                    'thumb_n': contacts['right_thumb_n'], 'index_n': contacts['right_index_n'],
                    'left_n': contacts['left_total_n'], 'pad_axial_m': pad_s_now,
                    'bore_sweep_penetration_m': bm['segment_sweep']['max_penetration_m'],
                    'handoff_eligible': bool(ready),
                }
            self.dwell = self.dwell + 1 if ready else 0
            if self.dwell >= 6:
                self.exposed_at_release_m = float(exposed)
                if causal_exit:
                    self.rgb_causal_release = True
                    self.events['rgb_causal_bore_exit_release'] = round(sim_time_s,5)
                if self.handoff_reserve_m > 0.0:
                    # Start release from the last measured wrist poses.
                    for side, name in enumerate(('left', 'right')):
                        self.cmd_pos[side] = pads_env[name]['base_pos']
                        self.cmd_rot[side] = pads_env[name]['base_rot']
                self.bypass_start_pocket = (self.cmd_pos[1] + (self.cmd_rot[1] @ RIGHT_PINCH_POCKET_LOCAL_M)).copy()
                self.bypass_start_rot = self.cmd_rot[1].copy()
                self.ledger.begin_planned_release(
                    kind=f'bore_exit_handoff:{bore_id}',
                    sim_time_s=sim_time_s,
                    left_force_n=contacts['left_total_n'],
                    exposed_m=float(exposed),
                )
                hold_l_world = (self.cmd_pos[0] + self.origin_xyz).copy()
                self.pull_trim_left[:] = 0.0
                self.air_regrasp_pivots = None
                self._enter('thread_bypass', sim_time_s, pads)
                self.stage_origin_pos[0] = hold_l_world
            elif age >= send_timeout_s:
                if (up30_transfer or coplanar_transfer) and (
                    bm['threaded'] or self.peak_bore_sdk_penetration_m > self.bore_limit_m
                ):
                    self.failure_reason = 'thread_send_failed_while_threaded'
                    self.done = True
                elif not self._trigger_recovery('thread_tip_not_ready_for_handoff', sim_time_s, pads):
                    return self.cmd_pos, self.cmd_rot, self.cmd_q

        # ---------------- STAGE 4: THREAD BYPASS ----------------
        elif self.stage == 'thread_bypass':
            sg = self._current_subgoal()
            bore_id = sg['fixture_id']
            bore = control_bores[bore_id]
            bm = bore_metrics_by_id[bore_id]
            center = np.asarray(bore.center_m, dtype=np.float64)
            frame = bore.frame
            e0, forward, e2 = frame[:, 0], frame[:, 1], frame[:, 2]

            previous_right = (self.cmd_pos[1].copy(), self.cmd_rot[1].copy(), self.cmd_q[1].copy())
            self.cmd_q[0] = self.left_hold_rad.copy()
            self.cmd_pos[0] -= self.bypass_feed_recovery_m * forward
            steep_release = self.board_spec.name == 'up30_single_bore' and self.terminal_airborne_pinch
            compact_bypass = self.board_spec.name == 'one_peg_one_bore_compact'
            peg_release = (
                self.multibore_relay or self.board_spec.name == 'one_peg_one_bore' or compact_bypass
            ) and self.terminal_airborne_pinch
            # Preserve the last correction while unloading the palm or when the rim carries load.
            if (not self.completed_pegs and bm['threaded']
                    and (not steep_release or self.bypass_unclamped_s is not None)
                    and contacts['fixture_loads_n'].get(bore_id, 0.0) <= 1e-6):
                cross_byp = _bore_crossing_err_radial(nodes_local_env, bore)
                # Keep a small upward margin as the newly unsupported exit tip droops.
                cross_byp[1] -= 0.0015
                self.pull_trim_left = np.clip(self.pull_trim_left - 0.075 * cross_byp, -0.038, 0.038)
                l_byp_corr = np.clip(self.pull_trim_left - 0.30 * cross_byp, -0.042, 0.042)
                self.cmd_pos[0] = (self.stage_origin_pos[0] - self.origin_xyz) + (frame[:, [0, 2]] @ l_byp_corr)
            self.ledger.update_during_release(
                sim_time_s=sim_time_s,
                left_force_n=contacts['left_total_n'],
                current_exposed_m=bm.get('exposed_past_exit_face_m'),
            )

            contact_state = ContactState.from_contacts(contacts)
            release_load = contact_state.right_load_n
            residual = contacts.get('right_residual_contact')
            self.bypass_contact_state = {
                'mode': contact_state.mode.value, 'right_force_n': release_load,
                'right_digit_loads_n': contacts.get('right_digit_loads_n'),
                'right_palm_n': contacts.get('right_palm_n'),
                'residual_link': residual.get('mesh') if residual else None,
                'normal_on_wire_world': residual.get('normal_on_wire_world') if residual else None,
            }
            jaws_unloaded = contacts['right_thumb_n'] + contacts['right_index_n'] < 0.015
            index_unloaded = contacts['right_index_n'] < 0.015
            if ((steep_release or peg_release) and self.bypass_unclamped_s is None and residual is not None
                    and (jaws_unloaded or (peg_release and index_unloaded))
                    and (self.bypass_min_residual is None or release_load < self.bypass_min_residual['total_n'])):
                self.bypass_min_residual = dict(residual, total_n=release_load, age_s=age)
            if age >= 0.05 and release_load < 0.015:
                self.bypass_thumb_opening = True
                if (steep_release or peg_release) and self.bypass_first_full_unload is None:
                    self.bypass_first_full_unload = {'age_s': age, 'total_n': release_load}
            # Open the pinch first, then swivel the unloaded thumb away from the wire.
            self.cmd_q[1] = (WIDE_RELEASE_PINCH_RAD if self.bypass_thumb_opening else OPEN_PINCH_RAD).copy()
            if peg_release:
                if not self.bypass_thumb_opening:
                    self.cmd_q[1, 0] += 0.17 * _smoothstep(age / 0.30)
                self.cmd_q[1, 2] -= 0.33 * _smoothstep(age / 0.36)
            if self.tabletop_right_pivot is not None and (
                self.bypass_unclamped_s is None or age - self.bypass_unclamped_s < 0.30
            ):
                self.cmd_q[1] = TABLETOP_PINCH_OPEN_RAD[pinch_profile].copy()
            r_recv_rot = _coaxial_send_rot(forward)
            byp_p0 = self.bypass_start_pocket if self.bypass_start_pocket is not None else pads_env['right']['pocket']
            byp_r0 = self.bypass_start_rot if self.bypass_start_rot is not None else pads_env['right']['base_rot']
            open_pkt = byp_p0.copy()
            if steep_release:
                open_pkt += 0.003 * e2
                if self.bypass_palm_relief_s is None and age >= 0.26 and jaws_unloaded:
                    self.bypass_palm_relief_s = age
                if self.bypass_palm_relief_s is not None:
                    u_palm = _smoothstep((age - self.bypass_palm_relief_s) / 0.27)
                    open_pkt += u_palm * (0.003 * e0 + 0.004 * e2)
            elif not peg_release:
                open_pkt += 0.002 * e0 - 0.001 * e2
            actual_q = pads_env['right'].get('active_q_rad')
            normal_ready = (
                peg_release and age >= 0.35 and actual_q is not None and actual_q[2] <= 0.20
            ) or (
                steep_release and self.bypass_palm_relief_s is not None
                and age >= max(0.82, self.bypass_palm_relief_s + 0.50)
            )
            physical = physical_bore_metrics[bore_id]
            decision = self.bypass_release.advance(
                age_s=age, left_force_n=contacts['left_total_n'],
                exposed_m=physical.get('exposed_past_exit_face_m'), threaded=physical['threaded'],
                fingers_ready=normal_ready or release_load < 0.015,
            )
            if (decision.hold_motion and not decision.canceled and physical['threaded']
                    and self.bypass_unclamped_s is not None and release_load < 0.015
                    and contacts['left_total_n'] >= 0.45 and self.peak_bore_conservative_upper_m <= self.bore_limit_m
                    and all(self.control_peg_compliance[pid]['passed'] for pid in self.completed_pegs)):
                if self.bypass_feed_recovery_m == 0.0:
                    self.bypass_recovery_events.append({
                        'cause': 'wire_rollback', 'stage': self.stage, 'sim_time_s': round(sim_time_s, 5),
                        'slot': bore_id, 'correction': 'supporting_hand_axial_feed',
                    })
                self.bypass_feed_recovery_m = min(0.006, self.bypass_feed_recovery_m + DT_CTRL * 0.012)
            self.cmd_pos[0] += self.bypass_feed_recovery_m * forward
            if decision.canceled or decision.hold_motion:
                self.cmd_pos[1], self.cmd_rot[1], self.cmd_q[1] = previous_right
                if decision.canceled or age - decision.motion_age_s >= 0.80:
                    cause = self.bypass_release.snapshot()['cancel_reason'] or 'wire_rollback_during_bypass'
                    self.failure_reason, self.done = cause, True
                return self.cmd_pos, self.cmd_rot, self.cmd_q
            age = decision.motion_age_s
            stroke = self.bypass_normal_stroke
            followups = stroke.get('followups', ()) if stroke is not None else ()
            last_stroke = followups[-1] if followups else stroke
            followup_ready = (peg_release and last_stroke is not None and len(followups) < 4
                              and age >= last_stroke['started_s'] + 0.31 and release_load >= 0.015)
            if (normal_ready and (stroke is None or followup_ready) and self.bypass_unclamped_s is None
                    and (jaws_unloaded or (peg_release and index_unloaded))
                    and right_mesh_poses is not None and self.bypass_fixtures):
                fixture_clearance = partial(
                    _bypass_release_clearance, self.right_meshes, right_mesh_poses, self.bypass_fixtures,
                    table_z=self.table_top_z,
                )
                allow_non_pinch = (
                    peg_release and jaws_unloaded and residual is not None
                    and residual['mesh'].startswith(NON_PINCH_LINK_PREFIXES)
                    and contacts.get('right_palm_n', 0.0) < 0.015 and contacts['left_total_n'] >= 0.45
                    and (self.practical or not self.ledger.left_anchor_slip_exceeded)
                    and self.bypass_separation_motion is None and self.bypass_backoff_start_s is None
                    and age - self.bypass_last_clearance_check_s >= 0.08
                )
                clearance = fixture_clearance
                if allow_non_pinch:
                    self.bypass_last_clearance_check_s = age
                    measured_right = pads_env['right']
                    composed_pocket = open_pkt.copy()
                    if stroke is not None:
                        composed_pocket += sum(np.asarray(part['offset_m']) for part in (stroke, *followups))

                    def clearance(offset):
                        delta = composed_pocket + offset - measured_right['pocket']
                        fixture_gap = fixture_clearance(delta)
                        if fixture_gap <= 0.0:
                            return fixture_gap
                        wire_gap = _bypass_wire_clearance(
                            physics_nodes, self.wire_radius_m, self.right_meshes, right_mesh_poses,
                            delta[None], separating=True,
                        )[0]
                        return min(fixture_gap, float(wire_gap)) if wire_gap > 0.0 else float(wire_gap)

                motion = self.bypass_release.select_contact_relief(
                    residual=residual, thumb_normal=contacts.get('right_thumb_normal_on_wire_world'),
                    fingers_unloaded=jaws_unloaded, clearance=clearance, allow_non_pinch=allow_non_pinch,
                )
                if motion is not None:
                    motion['started_s'] = age
                    if allow_non_pinch:
                        motion['hold_rot'] = pads_env['right']['base_rot'].tolist()
                        motion['hold_q_rad'] = actual_q.tolist()
                    if followup_ready:
                        stroke.setdefault('followups', []).append(motion)
                    else:
                        self.bypass_normal_stroke = motion
            stroke = self.bypass_normal_stroke
            last_stroke = None
            if stroke is not None:
                for segment in (stroke, *stroke.get('followups', ())):
                    open_pkt += _smoothstep((age - segment['started_s']) / 0.29) * np.asarray(segment['offset_m'])
                    last_stroke = segment
            if peg_release and self.bypass_unclamped_s is None:
                # Open only loaded groups while the measured palm relief settles.
                loaded = contacts.get('right_digit_loads_n', (contacts['right_thumb_n'], contacts['right_index_n'], 0., 0., 0.))
                actual = previous_right[2]
                incremental = np.clip(self.cmd_q[1] - actual, -0.035, 0.035)
                budget = np.repeat(np.asarray(loaded) >= 0.015, (2, 1, 1, 1, 1))
                if actual_q is not None and actual_q[2] > 0.20 and age > 0.05:
                    budget[2] = True  # Continue opening to make physical room for the palm.
                if not self.bypass_thumb_opening:
                    self.cmd_q[1] = actual + np.where(budget, incremental, 0.0)

                stroke_settled = last_stroke is not None and age >= last_stroke['started_s'] + 0.22
                compact_thumb_only = (
                    self.board_spec.name == 'one_peg_one_bore_compact' and last_stroke is None
                    and age >= .45 and contacts.get('right_other_n', 0.0) < .015
                )
                if ((stroke_settled or compact_thumb_only) and index_unloaded
                        and contacts['right_thumb_n'] >= 0.015 and contacts.get('right_palm_n', 0.0) < 0.015):
                    if self.bypass_thumb_relief_start_s is None:
                        self.bypass_thumb_relief_start_s = age
                if self.bypass_thumb_relief_start_s is not None:
                    # The remaining thumb is free to swivel once the index and palm have released.
                    # The full-hand load gate still controls translation around the fixture.
                    thumb_goal = WIDE_RELEASE_PINCH_RAD[0]
                    self.cmd_q[1, 0] = actual[0] + np.clip(thumb_goal - actual[0], -0.025, 0.025)

            digit_relief_active = False
            if last_stroke is not None and 'hold_rot' in last_stroke:
                byp_r0 = np.asarray(last_stroke['hold_rot'])
                digit_relief_active = age < last_stroke['started_s'] + 0.29
                if digit_relief_active:
                    self.cmd_q[1] = np.asarray(last_stroke['hold_q_rad'])

            separation = self.bypass_separation_motion
            separations = () if separation is None else (separation, *separation.get('followups', ()))
            last_separation = separations[-1] if separations else None
            separation_ready = (
                last_separation is None
                or (len(separations) < 3 and release_load >= 0.015 and age >= last_separation['started_s'] + 0.32)
            )
            if (peg_release and separation_ready and not digit_relief_active and self.bypass_unclamped_s is None
                    and self.bypass_thumb_relief_start_s is not None
                    and age >= self.bypass_thumb_relief_start_s + 0.35 and index_unloaded
                    and contacts.get('right_palm_n', 0.0) < 0.015
                    and right_mesh_poses is not None and self.bypass_fixtures
                    and age - self.bypass_last_clearance_check_s >= 0.08):
                self.bypass_last_clearance_check_s = age
                offsets = np.array([[8., 0.], [0., 9.], [6., 7.], [-8., 0.], [-6., 7.]]) @ frame[:, [0, 2]].T * 0.001
                cable_gap = _bypass_wire_clearance(
                    physics_nodes, self.wire_radius_m, self.right_meshes, right_mesh_poses, offsets, separating=True,
                )
                thumb_normal = contacts.get('right_thumb_normal_on_wire_world')
                # Prefer separating the loaded thumb along its observed normal. Positive
                # clearance throughout the release stroke is still checked for each fixture.
                priority = cable_gap if thumb_normal is None else offsets @ -np.asarray(thumb_normal)
                for idx in np.argsort(-priority, kind='stable'):
                    if cable_gap[idx] <= 0.0:
                        continue
                    fixture_gap = _bypass_release_clearance(
                        self.right_meshes, right_mesh_poses, self.bypass_fixtures, offsets[idx], self.table_top_z,
                    )
                    if fixture_gap > 0.0:
                        motion = {
                            'started_s': age, 'offset_m': offsets[idx].tolist(),
                            'wire_end_clearance_m': float(cable_gap[idx]) if math.isfinite(cable_gap[idx]) else None,
                            'fixture_clearance_m': fixture_gap,
                        }
                        if separation is None:
                            self.bypass_separation_motion = motion
                        else:
                            separation.setdefault('followups', []).append(motion)
                        separations = (*separations, motion)
                        last_separation = motion
                        break

            for motion in separations:
                open_pkt += _smoothstep((age - motion['started_s']) / 0.30) * np.asarray(motion['offset_m'])
            clearance_blocker = None
            if self.bypass_unclamped_s is None:
                # The planner starts from the measured pose; an unloaded hand with
                # a verified swept retreat need not wait for the old target to settle.
                released = self.bypass_thumb_opening and release_load < 0.015 and not digit_relief_active
                backed_off = (open_pkt - pads_env['right']['pocket']) @ forward >= 0.016
                local_stroke_active = (
                    self.bypass_from_guided_compact and last_separation is not None
                    and age - last_separation['started_s'] < 0.32
                )
                if released and not local_stroke_active and (self.bypass_backoff_start_s is None or backed_off):
                    certified_lift_offset = None
                    if self.right_meshes:
                        if right_mesh_poses is None:
                            raise ValueError('measured right-hand mesh poses required for bypass')
                        extra_offset = None
                        if last_stroke is not None:
                            candidate = np.asarray(last_stroke['offset_m'])
                            if _bypass_release_clearance(
                                self.right_meshes, right_mesh_poses, self.bypass_fixtures, candidate, self.table_top_z,
                            ) > 0.0:
                                extra_offset = candidate
                        cleared = {}
                        if self.bypass_fixtures:
                            measured_pocket = pads_env['right']['pocket']
                            measured_rot = pads_env['right']['base_rot'] if steep_release or peg_release else byp_r0
                            final_pocket = center + 0.0154 * e0 + 0.0165 * forward + 0.0711 * e2
                            if compact_bypass:
                                final_pocket += COMPACT_EXIT_HOVER_OFFSET_M
                            rel_rot = Rotation.from_matrix(r_recv_rot @ measured_rot.T).as_rotvec()

                            def fixture_clearance(candidate):
                                lift = candidate - 0.015 * forward + (0.062 - candidate @ e2) * e2
                                distance = _bypass_release_clearance(
                                    self.right_meshes, right_mesh_poses, self.bypass_fixtures,
                                    candidate, self.table_top_z,
                                    trajectory=(lift, (final_pocket - measured_pocket, measured_pocket, rel_rot)),
                                )
                                cleared[tuple(candidate)] = distance
                                return distance
                        else:
                            fixture_clearance = None
                        offset = _select_bypass_offset(
                            nodes_local_env, frame, self.wire_radius_m, self.right_meshes, right_mesh_poses,
                            extra_offset=extra_offset, fixture_clearance=fixture_clearance,
                        )
                        clearance_m = None if offset is None else (cleared[tuple(offset)] if self.bypass_fixtures else 0.003)
                        if (offset is None and self.bypass_from_guided_compact and self.bypass_fixtures
                                and last_separation is not None and age - self.bypass_last_clearance_check_s >= .12):
                            self.bypass_last_clearance_check_s = age
                            # The hand may have small positive clearance at the start.
                            # Denser sampling reduces the certified covering radius.
                            outward = .008 * e0
                            lift = outward + .050 * e2
                            lifted_poses = right_mesh_poses.copy()
                            lifted_poses[:, :3] += outward
                            outward_clear = _bypass_wire_clearance(
                                physics_nodes, self.wire_radius_m, self.right_meshes, right_mesh_poses, outward[None],
                            )[0]
                            lift_clear = _bypass_wire_clearance(
                                physics_nodes, self.wire_radius_m, self.right_meshes, lifted_poses, (lift - outward)[None],
                            )[0]
                            if min(outward_clear, lift_clear) > 0.0:
                                dense_clearance = _bypass_release_clearance(
                                    self.right_meshes, right_mesh_poses, self.bypass_fixtures, outward, self.table_top_z,
                                    trajectory=(lift, (final_pocket - measured_pocket, measured_pocket, rel_rot)),
                                    samples_per_leg=65,
                                )
                                if dense_clearance > 0.0:
                                    offset, clearance_m, certified_lift_offset = outward, dense_clearance, lift
                        if offset is None:
                            clearance_blocker = 'fixture_sdf_overlap' if cleared else 'wire_sdf_overlap'
                            if (self.board_spec.name == 'one_peg_one_bore_compact' and len(separations) < 3
                                    and (last_separation is None or age - last_separation['started_s'] >= .32)):
                                # Short supports can block the full arc at the release pose. Advance
                                # only a cleared local stroke, then certify the full arc from its measured end.
                                if self.bypass_from_guided_compact:
                                    # The loaded sending pose can clear vertically before the wrist turns.
                                    # Do not drag the curled middle finger back along the exposed wire.
                                    offsets = np.array([[0., 14.], [0., 6.], [-3., 8.], [3., 8.]])
                                else:
                                    offsets = np.array([[14., 6.], [10., 12.], [6., 16.]])
                                offsets = offsets @ frame[:, [0, 2]].T * .001
                                wire_gaps = _bypass_wire_clearance(
                                    nodes_local_env, self.wire_radius_m, self.right_meshes, right_mesh_poses, offsets,
                                )
                                for delta, wire_gap in zip(offsets, wire_gaps, strict=True):
                                    gap = _bypass_release_clearance(
                                        self.right_meshes, right_mesh_poses, self.bypass_fixtures, delta, self.table_top_z,
                                    )
                                    if wire_gap <= 0.0 or gap <= 0.0:
                                        continue
                                    local_offset = delta
                                    if self.bypass_from_guided_compact:
                                        local_offset = measured_pocket + delta - open_pkt
                                    motion = dict(started_s=age, offset_m=local_offset.tolist(), fixture_clearance_m=gap,
                                                  wire_end_clearance_m=float(wire_gap), reason='compact_preclear')
                                    if separation is None:
                                        self.bypass_separation_motion = motion
                                    else:
                                        separation.setdefault('followups', []).append(motion)
                                    last_separation = motion
                                    break
                    else:
                        offset = 0.064 * e0 - 0.010 * e2
                        clearance_m = 0.003
                    if clearance_m is not None and self.bypass_release.begin_retreat(
                        clearance_m=clearance_m, right_load_n=release_load,
                    ):
                        self.bypass_unclamped_s = age
                        self.bypass_escape_start = pads_env['right']['pocket'].copy()
                        self.bypass_escape_offset = offset
                        self.bypass_escape_lift_offset = certified_lift_offset
                        if steep_release or peg_release:
                            byp_r0 = pads_env['right']['base_rot'].copy()
                            self.bypass_start_rot = byp_r0
                    elif (self.segment_contact and age >= 0.32 and not self.bypass_from_guided_compact
                          and self.bypass_backoff_start_s is None and self.bypass_normal_stroke is None):
                        self.bypass_backoff_start_s = age
                    elif self.bypass_backoff_start_s is not None:
                        # Open further once the measured wrist has cleared the ring and strut.
                        self.bypass_extra_index_opening = True
                release_timeout = ((2.10 if peg_release else 1.40 if steep_release else 0.60)
                                   if self.bypass_backoff_start_s is None
                                   else self.bypass_backoff_start_s + 0.80)
                if last_stroke is not None:
                    release_timeout = max(release_timeout, last_stroke['started_s'] + 0.45)
                if last_separation is not None:
                    release_timeout = max(release_timeout, last_separation['started_s'] + 0.60)
                if age >= release_timeout and self.bypass_unclamped_s is None:
                    cause = 'bypass_no_clear_wrist_path' if release_load < 0.015 else 'right_jaws_loaded_during_bypass_release'
                    if cause == 'bypass_no_clear_wrist_path':
                        self.bypass_contact_state['geometry_blocker'] = clearance_blocker
                        if clearance_blocker == 'fixture_sdf_overlap':
                            self.bypass_contact_state['mode'] = ContactState.from_contacts(
                                contacts, fixture_blocked=True,
                            ).mode.value
                    if steep_release or peg_release:
                        self.failure_reason = cause
                        self.done = True
                    else:
                        self._trigger_recovery(cause, sim_time_s, pads)
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
            if self.bypass_extra_index_opening:
                self.cmd_q[1, 2:] = (0.12, 0.18, 0.18, 0.18)

            escape_start = self.bypass_escape_start if self.bypass_escape_start is not None else open_pkt
            escape_offset = self.bypass_escape_offset if self.bypass_escape_offset is not None else np.zeros(3)
            side_clear_pkt = escape_start + escape_offset
            retreat_pkt = side_clear_pkt - 0.015 * forward + (0.062 - escape_offset @ e2) * e2
            if self.bypass_escape_lift_offset is not None:
                retreat_pkt = escape_start + self.bypass_escape_lift_offset
            # Smoothstep peaks at 1.5 times the mean speed.
            lift_duration = max(0.12, 1.5 * np.linalg.norm(retreat_pkt - side_clear_pkt)
                                / ROUTING_MOUNT_CONTRACT['velocity_limit_m_s'])
            arc_start = 0.30 + lift_duration
            open_slot_comp = 0.0074 * e0 - 0.0035 * forward + 0.0151 * e2
            goal_pkt = center + open_slot_comp + 0.008 * e0 + 0.020 * forward + 0.056 * e2
            if compact_bypass:
                goal_pkt += COMPACT_EXIT_HOVER_OFFSET_M
            rel_rv = Rotation.from_matrix(byp_r0.T @ r_recv_rot).as_rotvec()

            if self.bypass_unclamped_s is None:
                u_un = _smoothstep((age + DT_CTRL) / 0.10)
                r_pkt_now = byp_p0 + u_un * (open_pkt - byp_p0)
                if self.bypass_backoff_start_s is not None:
                    retreat_fraction = _smoothstep((age - self.bypass_backoff_start_s) / 0.24)
                    r_pkt_now -= 0.018 * retreat_fraction * forward
                r_rot_now = byp_r0.copy()
                if steep_release and self.bypass_palm_relief_s is not None:
                    peel_age = age - max(0.60, self.bypass_palm_relief_s + 0.34)
                    peel_rad = math.radians(6.0) * _smoothstep(peel_age / 0.23)
                    r_rot_now = Rotation.from_rotvec(peel_rad * forward).as_matrix() @ byp_r0
                    r_pkt_now += (r_rot_now - byp_r0) @ RIGHT_PINCH_POCKET_LOCAL_M
                byp_done = False
            else:
                dt_free = age - self.bypass_unclamped_s
                if dt_free < 0.30:
                    u_sd = _smoothstep(dt_free / 0.30)
                    r_pkt_now = escape_start + u_sd * escape_offset
                    r_rot_now = byp_r0.copy()
                elif dt_free < arc_start:
                    u_up = _smoothstep((dt_free - 0.30) / lift_duration)
                    r_pkt_now = side_clear_pkt + u_up * (retreat_pkt - side_clear_pkt)
                    r_rot_now = byp_r0.copy()
                else:
                    u_fw = _smoothstep((dt_free - arc_start) / 1.04)
                    r_pkt_now = retreat_pkt + u_fw * (goal_pkt - retreat_pkt)
                    r_rot_now = byp_r0 @ Rotation.from_rotvec(u_fw * rel_rv).as_matrix()
                byp_done = dt_free >= arc_start + 1.04
                if dt_free >= arc_start and np.linalg.norm(pads_env["right"]["pocket"] - retreat_pkt) <= .020:
                    self.bypass_guided_ready = True

            self.cmd_rot[1] = r_rot_now
            self.cmd_pos[1] = r_pkt_now - (r_rot_now @ RIGHT_PINCH_POCKET_LOCAL_M)

            outer_r = bore.inner_radius_m + bore.outer_wall_offset_m
            for p_key in ('thumb', 'index', 'palm'):
                rel = (pads_env['right'][p_key] - center) @ frame
                axial_gap = max(0.0, abs(float(rel[1])) - 0.5 * bore.axial_thickness_m)
                radial_gap = max(0.0, math.hypot(float(rel[0]), float(rel[2])) - outer_r)
                clear_bushing = math.hypot(axial_gap, radial_gap)
                self.min_bypass_clearance_m = min(self.min_bypass_clearance_m, clear_bushing)

            if byp_done and self.bypass_release.begin_regrasp():
                if not bm['threaded'] or bm['exposed_past_exit_face_m'] is None:
                    if steep_release:
                        self.failure_reason = 'thread_end_retracted'
                        self.done = True
                    else:
                        self._trigger_recovery('thread_end_retracted', sim_time_s, pads)
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
                self.bypass_start_pocket = r_pkt_now.copy()
                self.locked_recv_pkt = None
                self.frozen_pad_offset = None
                self.pull_trim_radial[:] = 0.0
                hold_l_world = (self.cmd_pos[0] + self.origin_xyz).copy()
                self.pull_trim_left[:] = 0.0
                self._enter('thread_receive', sim_time_s, pads)
                self.stage_origin_pos[0] = hold_l_world

        # ---------------- STAGE 5: THREAD RECEIVE ----------------
        elif self.stage == 'thread_receive':
            sg = self._current_subgoal()
            bore_id = sg['fixture_id']
            bore = control_bores[bore_id]
            bm = bore_metrics_by_id[bore_id]
            center = np.asarray(bore.center_m, dtype=np.float64)
            frame = bore.frame
            e0, forward, e2 = frame[:, 0], frame[:, 1], frame[:, 2]
            radial_frame = frame[:, [0, 2]]
            cross_err = _bore_crossing_err_radial(nodes_local_env, bore)

            self.cmd_q[0] = self.left_hold_rad.copy()
            if (not self.completed_pegs and bm['threaded']
                    and contacts['fixture_loads_n'].get(bore_id, 0.0) <= 1e-6):
                self.pull_trim_left = np.clip(self.pull_trim_left - 0.055 * cross_err, -0.042, 0.042)
                l_rcv_corr = np.clip(self.pull_trim_left - 0.45 * cross_err, -0.048, 0.048)
                self.cmd_pos[0] = (self.stage_origin_pos[0] - self.origin_xyz) + radial_frame @ l_rcv_corr
            self.ledger.update_during_release(
                sim_time_s=sim_time_s,
                left_force_n=contacts['left_total_n'],
                current_exposed_m=bm.get('exposed_past_exit_face_m'),
            )

            if not bm['threaded'] and age > 0.25:
                self._trigger_recovery('thread_end_retracted', sim_time_s, pads)
                return self.cmd_pos, self.cmd_rot, self.cmd_q

            r_recv_rot = _coaxial_send_rot(forward)
            self.cmd_rot[1] = r_recv_rot
            pocket_off = r_recv_rot @ RIGHT_PINCH_POCKET_LOCAL_M
            # Exact open-jaw-to-closed-pocket compensation (+7.4 mm e0, -3.5 mm forward, +15.1 mm e2 at open -> 0 at closed!)
            open_slot_comp = 0.0074 * e0 - 0.0035 * forward + 0.0151 * e2
            close_comp = 0.0005 * e0 + 0.0010 * e2
            steep_receive = self.segment_contact and self.board_spec.name == 'up30_single_bore'

            if age < 0.52:
                pts_local = (nodes_local_env - center[None, :]) @ frame
                if self.rgb_route1 and observed_tip is not None and (
                        (observed_tip-center)@forward > .5*bore.axial_thickness_m):
                    exit_local = np.array([0., .5*bore.axial_thickness_m, 0.])
                    tail = np.stack((exit_local,(observed_tip-center)@frame))
                else:
                    tail = pts_local[-6:]
                tip_y = float(tail[-1, 1])
                y_tgt = float(np.clip(tip_y - 0.0105, 0.0165, 0.0245))
                order = np.argsort(tail[:, 1])
                rx = float(np.interp(y_tgt, tail[order, 1], tail[order, 0]))
                rz = float(np.interp(y_tgt, tail[order, 1], tail[order, 2]))
                self.locked_recv_pkt = center + rx * e0 + y_tgt * forward + rz * e2

                self.cmd_q[1] = RECV_SYM_PINCH_RAD.copy() if age >= 0.26 else OPEN_PINCH_RAD.copy()
                if self.board_spec.name == 'one_peg_one_bore_compact':
                    # Seat the cable with the index after the steepest part of the wrist descent.
                    index_progress = _smoothstep((age - 0.32) / 0.20)
                    self.cmd_q[1, 2] = OPEN_PINCH_RAD[2] + index_progress * (
                        RECV_SYM_PINCH_RAD[2] - OPEN_PINCH_RAD[2]
                    )
                u_z = _smoothstep((age - 0.08) / (0.44 if steep_receive else 0.38))
                standoff_x = 0.003 if age >= 0.26 else 0.008
                standoff_z = 0.056 * (1.0 - u_z)
                r_pkt_now = self.locked_recv_pkt + open_slot_comp + standoff_x * e0 + standoff_z * e2
                if self.board_spec.name == 'one_peg_one_bore_compact':
                    # Come in from the outboard hover before lowering into the calibrated pocket.
                    r_pkt_now += (1.0 - _smoothstep((age - .06) / .42)) * COMPACT_EXIT_HOVER_OFFSET_M
                self.cmd_pos[1] = r_pkt_now - pocket_off
            elif age < 0.86:
                u_cl = _smoothstep((age - 0.52) / 0.30)
                lock_pkt = self.locked_recv_pkt if self.locked_recv_pkt is not None else (center + 0.019 * forward)
                c_fb = -0.10 * u_cl * cross_err
                r_pkt_now = (
                    lock_pkt
                    + (1.0 - u_cl) * (open_slot_comp + 0.003 * e0)
                    + u_cl * close_comp
                    + radial_frame @ c_fb
                )
                self.cmd_pos[1] = r_pkt_now - pocket_off
                self.cmd_q[1] = RECV_SYM_PINCH_RAD + u_cl * (CLOSED_PINCH_PULL_RAD - RECV_SYM_PINCH_RAD)
                self.right_pinch_close_rad = self.cmd_q[1].copy()
            else:
                lock_pkt = self.locked_recv_pkt if self.locked_recv_pkt is not None else (center + 0.019 * forward)
                self.pull_trim_radial = np.clip(self.pull_trim_radial - 0.030 * cross_err, -0.008, 0.008)
                r_pkt_now = lock_pkt + close_comp + radial_frame @ (self.pull_trim_radial - 0.16 * cross_err)
                self.cmd_pos[1] = r_pkt_now - pocket_off
                self._regulate_right_pinch(contacts, target_load_n=5.2)

            receive_settled_s = 1.08
            roll_start = 0.18 if steep_receive else 0.52
            if self.segment_contact and abs(float(forward[2])) > 0.01 and age >= roll_start:
                # At 30 degrees the open index needs rim clearance before it reaches the cable.
                fraction = _smoothstep((age - roll_start) / (0.36 if steep_receive else 0.72))
                roll = Rotation.from_rotvec(math.radians(20.0) * fraction * e0).as_matrix()
                pivot = self.locked_recv_pkt - 0.005 * forward
                closing = _smoothstep((age - 0.52) / 0.72)
                self.cmd_pos[1] = pivot + roll @ (self.cmd_pos[1] - pivot) + closing * (
                    0.001 * e0 - 0.005 * forward - 0.002 * e2
                )
                self.cmd_rot[1] = roll @ r_recv_rot
                receive_settled_s = 1.24

            if self.terminal_airborne_pinch and bm['threaded']:
                if age >= 1.65 and contacts['right_thumb_n'] < 0.08 and contacts['right_index_n'] >= 0.15:
                    self.receive_seat_s += DT_CTRL
                self.cmd_pos[1] += _smoothstep(self.receive_seat_s / 0.22) * (-e0 + forward + e2) * 0.001
                loads = (contacts['right_thumb_n'], contacts['right_index_n'])
                if age >= 1.98 and self.receive_seat_s >= 0.22 and 0.01 <= min(loads) < 0.08 and max(loads) < 0.15:
                    self.receive_contact_trim_s += DT_CTRL
                contact_trim = _smoothstep(self.receive_contact_trim_s / 0.17)
                self.cmd_pos[1] += contact_trim * (0.000025 * forward + 0.00010 * e2)
                self.cmd_q[1, 1:3] += contact_trim * np.array([0.006, 0.004])

            mean_st = new_contact_station(
                thumb_force_n=contacts['right_thumb_n'], index_force_n=contacts['right_index_n'],
                thumb_station_m=contacts['right_thumb_station_m'], index_station_m=contacts['right_index_station_m'],
            )
            on_exit = False
            if physical_bore_metrics[bore_id]['threaded'] and mean_st is not None:
                contact_xyz = polyline_material_xyz(physics_nodes, mean_st, self.wire_length_m)
                physical_bore = control_bores[bore_id]
                on_exit = float((contact_xyz - physical_bore.center_m) @ physical_bore.frame[:, 1]) >= 0.0030

            if self.receive_station_target_m is None and self.locked_recv_pkt is not None:
                self.receive_station_target_m, _, _ = polyline_nearest_station(
                    physics_nodes, self.locked_recv_pkt, wire_length_m=self.wire_length_m,
                    rest_material_s=self.rest_material_s,
                )
            self.dwell = self.dwell + 1 if (age >= receive_settled_s and on_exit) else 0
            if self.dwell >= 6 and mean_st is not None:
                physical = physical_bore_metrics[bore_id]
                self.exposed_before_pull_m = float(physical['exposed_past_exit_face_m'])
                self.material_before_pull_m = float(physical['material_past_center_m'])
                self.pull_station_m = mean_st
                self.pull_pad_offset_w = (
                    pads_env['right']['pocket'] - polyline_material_xyz(nodes_local_env, mean_st, self.wire_length_m)
                ).copy()
                self.pull_axis_w = forward.copy()
                self.pull_trim_radial[:] = 0.0
                self.pull_trim_left[:] = 0.0

                l_st = contacts['left_station_m'] or self.ledger.left_station_m or 0.425
                self.ledger.commit_new_right_anchor(
                    sim_time_s=sim_time_s,
                    new_right_station_m=mean_st,
                    left_station_m=l_st,
                    left_force_n=contacts['left_total_n'],
                    bilateral_contact=True,
                    exposed_m=self.exposed_before_pull_m,
                    require_non_retracted=True,
                    target_station_m=self.receive_station_target_m,
                )
                self.frozen_pad_offset = None
                pull_l_orig = (self.cmd_pos[0] + self.origin_xyz).copy()
                pull_r_orig = (self.cmd_pos[1] + self.origin_xyz).copy()
                if self.multibore_relay:
                    self._capture_relay_grasp(physics_nodes, pads_env, l_st, mean_st)
                self.pull_trim_radial[:] = 0.0
                self.pull_trim_left[:] = 0.0
                self.tabletop_right_pivot = None
                self._enter('thread_pull', sim_time_s, pads)
                self.stage_origin_pos[0] = pull_l_orig
                self.stage_origin_pos[1] = pull_r_orig
            elif age >= 2.8:
                if self.terminal_airborne_pinch and bm['threaded']:
                    self.failure_reason = 'thread_receive_failed_while_threaded'
                    self.done = True
                else:
                    self._trigger_recovery('thread_receive_failed', sim_time_s, pads)
                return self.cmd_pos, self.cmd_rot, self.cmd_q

        # ---------------- STAGE 6: THREAD PULL & >=0.5s HOLD ----------------
        elif self.stage == 'thread_pull':
            sg = self._current_subgoal()
            bore_id = sg['fixture_id']
            bore = control_bores[bore_id]
            bm = bore_metrics_by_id[bore_id]
            center = np.asarray(bore.center_m, dtype=np.float64)
            frame = bore.frame
            forward = frame[:, 1]
            radial_frame = frame[:, [0, 2]]

            self.cmd_q[0] = self.left_hold_rad.copy()
            self._regulate_right_pinch(contacts, target_load_n=5.0)

            pull_target_m = 0.038
            u_pull = _smoothstep(age / 1.05)
            l_orig = self.stage_origin_pos[0] - self.origin_xyz
            r_orig = self.stage_origin_pos[1] - self.origin_xyz

            # Overdamped bore-crossing PI radial trim + 0.985 gentle upstream feed keeps wire coaxial (<= 0.15 mm penetration)
            cross_err = _bore_crossing_err_radial(nodes_local_env, bore)
            self.pull_trim_radial = np.clip(self.pull_trim_radial - 0.028 * cross_err, -0.012, 0.012)
            if not self.completed_pegs:
                self.pull_trim_left = np.clip(self.pull_trim_left - 0.020 * cross_err, -0.010, 0.010)
            r_corr = np.clip(self.pull_trim_radial - 0.16 * cross_err, -0.015, 0.015)
            self.cmd_pos[1] = r_orig + (pull_target_m * u_pull) * forward + radial_frame @ r_corr
            peg_pull = self.board_spec.name in ('one_peg_one_bore', 'one_peg_one_bore_compact') and self.peg_left_pivot is not None
            if (peg_pull and bm['threaded'] and contacts['left_total_n'] >= 0.15
                    and self.control_peg_compliance[self.completed_pegs[-1]]['passed']
                    and (contacts['table_n'] > 0.0 or min_wire_clear_m < 0.003)):
                # Use the free-tail clearance to raise the upstream grip while preserving the peg route.
                lift_rate_m_s = 0.040 + 0.025 * min(1.0, self.soft_wire_lift_m / .022)
                self.pull_trim_left[1] = min(
                    0.060 + self.soft_wire_lift_m, self.pull_trim_left[1] + lift_rate_m_s * DT_CTRL,
                )
                if self.pull_trim_left[1] >= 0.030:
                    pitch_extra = 5.0 * self.soft_wire_lift_m
                    self.peg_tail_pitch_rad = min(
                        0.240 + pitch_extra, self.peg_tail_pitch_rad + (0.160 + pitch_extra) * DT_CTRL,
                    )
            left_pull_m = ((0.65 if peg_pull else 0.985) * self._left_follow_gain(bore, control_pegs)
                           * pull_target_m * u_pull)
            self.cmd_pos[0] = l_orig + left_pull_m * forward + radial_frame @ self.pull_trim_left
            if (peg_pull and self.soft_wire_lift_m > 0.0 and self.ledger.left_station_m is not None
                    and self.rest_material_s is not None and contacts['left_total_n'] >= 0.15):
                work_clearance, _ = _tabletop_pull_clearances(
                    physics_nodes[:, 2], self.rest_material_s, self.ledger.left_station_m,
                    self.table_top_z + self.wire_radius_m,
                )
                lift_target = _soft_pull_lift_target(self.soft_wire_lift_m, work_clearance)
                # Keep the clearance recovery once needed; avoid cycling as load leaves the table.
                self.pull_work_lift_m += np.clip(lift_target - self.pull_work_lift_m, 0.0, .040 * DT_CTRL)
                self.cmd_pos[0, 2] += self.pull_work_lift_m
            if peg_pull:
                # Rotate about the measured grasp pocket to lift the free tail without translating the anchor.
                left_ref = self.stage_origin_rot[0]
                pitch = Rotation.from_rotvec(-self.peg_tail_pitch_rad * frame[:, 0]).as_matrix()
                self.cmd_rot[0] = pitch @ left_ref
                self.cmd_pos[0] += (left_ref - self.cmd_rot[0]) @ self.peg_left_pivot
                peg_y = control_pegs[self.completed_pegs[-1]].center_m[1]
                pocket_y = float((self.cmd_rot[0] @ self.peg_left_pivot)[1])
                self.cmd_pos[0, 1] = min(self.cmd_pos[0, 1], peg_y - 0.065 - pocket_y)
                if self.board_spec.name == 'one_peg_one_bore_compact':
                    peg = control_pegs[self.completed_pegs[-1]]
                    front_x = self.board_spec.board_center_m[0] + .5 * self.board_spec.board_size_m[0]
                    state = self.control_peg_compliance[peg.slot]
                    crossing = state['crossing_xyz_m']
                    if crossing is not None:
                        wanted_x = _compact_seat_depth(front_x, peg, self.wire_radius_m)
                        inward_m = np.clip(crossing[0] - wanted_x, 0., min(.008, .18 * peg.half_length_m))
                        self.cmd_pos[0, 0] = max(self.cmd_pos[0, 0] - u_pull * inward_m,
                                                 _compact_plate_floor(front_x, pads_env['left']))

            self._cooperative_feed(nodes_local_env, pads_env, contacts, bore,
                                   self.peg_left_pivot if peg_pull else LEFT_POWER_POCKET_LOCAL_M, pegs=control_pegs)
            _, pocket_wire_dist, _ = polyline_nearest_station(
                physics_nodes, pads_env['right']['pocket'], wire_length_m=self.wire_length_m
            )
            physical = physical_bore_metrics[bore_id]
            exposed_now = physical['exposed_past_exit_face_m']
            ext_m = 0.0
            if physical['threaded'] and exposed_now is not None and self.exposed_before_pull_m is not None:
                ext_m = float(exposed_now - self.exposed_before_pull_m)
                self.pulled_extension_m = max(self.pulled_extension_m, ext_m)

            prior_pegs_ok = all(self.control_peg_compliance[pid]['passed'] for pid in self.completed_pegs)
            prior_bores_ok = all(physical_bore_metrics[bid]['threaded'] for bid in self.completed_bores)
            exit_pinch_ok = (min(contacts['right_thumb_n'], contacts['right_index_n']) >= 0.06) or (
                contacts['right_thumb_n'] + contacts['right_index_n'] >= 0.25 and pocket_wire_dist <= 0.015
            )
            left_ok = contacts['left_total_n'] >= 0.15
            peak_qualified = max(self.peak_bore_penetration_m, self.peak_bore_conservative_upper_m)
            penetration_ok = peak_qualified <= self.bore_limit_m

            work_table_clear = contacts['table_n'] == 0.0
            if self.start_mode == 'tabletop':
                table_material_loads = contacts.get('table_material_loads')
                if table_material_loads is None:
                    table_material_loads = ((self.wire_length_m, contacts['table_n']),)
                self.note_sdk_pull_table_sample(
                    audit_true_nodes, table_material_loads=table_material_loads, sdk_sample=False,
                )
                work_table_clear = not self.pull_table_window_violation
                self.pull_table_window_violation = False

            hold_ready = (
                age >= 1.10
                and physical['threaded']
                and ext_m >= ROUTING_PULL_EXTENSION_M
                and exit_pinch_ok
                and left_ok
                and prior_pegs_ok and prior_bores_ok
                and (self.practical or work_table_clear)
                and not self.airborne_table_support_seen
                and penetration_ok
            )
            self.dwell = self.dwell + 1 if hold_ready else 0
            self.max_held_pull_s = max(self.max_held_pull_s, self.dwell * DT_CTRL)

            if self.dwell >= 30:  # >=0.5 s continuous retained pull.
                self.held_extension_by_bore_m[bore_id] = ext_m
                if bore_id not in self.completed_bores:
                    self.completed_bores.append(bore_id)
                self.subgoal_idx += 1
                next_sg = self._current_subgoal()
                if next_sg is None:
                    self.success = True
                    self.done = True
                elif next_sg['fixture_kind'] == 'peg':
                    self._enter('route_peg', sim_time_s, pads)
                else:
                    self._enter('thread_send', sim_time_s, pads)
            elif age >= 3.8:
                if not prior_pegs_ok:
                    self.failure_reason = 'prior_peg_route_lost_during_pull'
                elif not prior_bores_ok:
                    self.failure_reason = 'prior_bore_route_lost_during_pull'
                elif self.airborne_table_support_seen:
                    self.failure_reason = 'airborne_wire_used_table_support'
                elif not penetration_ok:
                    self.failure_reason = (f'practical_bore_interference:{peak_qualified * 1000:.3f}mm' if self.practical
                                           else f'bore_penetration_exceeded_0p15mm:{peak_qualified * 1000:.3f}mm')
                elif not bm['threaded']:
                    self.failure_reason = 'thread_end_retracted_during_pull'
                elif not exit_pinch_ok:
                    self.failure_reason = f'exit_pinch_lost_during_pull:d={pocket_wire_dist*1000:.1f}mm'
                elif not self.practical and not work_table_clear:
                    self.failure_reason = 'working_wire_not_clear_of_table_during_pull'
                else:
                    self.failure_reason = f'thread_extension_not_held:{ext_m * 1000:.2f}mm'
                self.done = True

        # ---------------- STAGE 7: REGRASP & RECOVER ----------------
        elif self.stage == 'regrasp_and_recover':
            self.cmd_q[0] = self.left_hold_rad.copy()
            plan = self.rgb_air_regrasp_plan
            planned = plan is not None and plan['status'] == 'active'
            if contacts['left_total_n'] < (.55 if planned else .12):
                self.failure_reason = 'recovery_left_power_lost'
                self.done = True
                return self.cmd_pos, self.cmd_rot, self.cmd_q

            r_orig = self.stage_origin_pos[1] - self.origin_xyz
            settle = .18 if planned else 0.
            retreat = np.zeros(3)
            if planned:
                bore = control_bores[self._current_subgoal()['fixture_id']]
                peg = self.completed_pegs[-1]
                optical = self.rgb_air_peg_observation
                fresh = optical is not None and 0. <= sim_time_s-optical[0] <= 3*DT_CTRL
                if fresh and optical[0] != plan.get('peg_last_stereo_s'):
                    plan['peg_last_stereo_s'] = optical[0]
                    plan['peg_negative_frames'] = plan.get('peg_negative_frames',0)+1 if optical[1] is False else 0
                compliance = self.control_peg_compliance[peg]
                fixture_touch = contacts['fixture_loads_n'].get(peg,0.) >= .05
                contact_supported = fixture_touch and (compliance.get('side_margin_m') or 0.) >= -.006
                visually_supported = fresh and optical[1] is True
                observed_safe = self.control_peg_compliance[peg]['passed'] and (not fresh or optical[1] is not False)
                if visually_supported or observed_safe or contact_supported:
                    plan['peg_support_s'] = sim_time_s
                support_age = sim_time_s-plan.setdefault('peg_support_s',self.stage_enter_s)
                plan['peg_support_age_s'] = support_age
                plan['peg_optical_side'] = optical[1] if fresh else None
                plan['peg_contact_n'] = float(contacts['fixture_loads_n'].get(peg,0.))
                if plan.get('peg_negative_frames',0) >= 3 or support_age > .50:
                    plan['status'] = ('peg_side_contradicted' if plan.get('peg_negative_frames',0) >= 3
                                      else 'peg_support_unobserved')
                    self.failure_reason, self.done = 'planned_air_regrasp_'+plan['status'], True
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
                retreat = -.003*bore.frame[:,1]
                if age < settle:
                    self.cmd_pos[1] = r_orig+_smoothstep(age/settle)*retreat
                    self.cmd_q[1] = self.right_pinch_close_rad.copy()
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
            age -= settle
            if not self.ledger.planned_release_active:
                if planned:
                    plan['pre_station_m'] = self.ledger.right_station_m
                    plan['initial_requested_station_m'] = self._airborne_planned_regrasp_target(sim_time_s)
                    plan['requested_overhang_m'] = self.wire_length_m-plan['initial_requested_station_m']
                self.ledger.begin_planned_release(
                    kind='planned_air_upstream_regrasp' if planned else 'recovery_regrasp',
                    sim_time_s=sim_time_s,
                    left_force_n=contacts['left_total_n'],
                )
            self.ledger.update_during_release(sim_time_s=sim_time_s, left_force_n=contacts['left_total_n'])

            r_orig = r_orig+retreat
            if planned:
                if .48 <= age < .78:
                    self.cmd_pos[1] = r_orig + [.065,-.040,.025]
                    self.cmd_q[1] = OPEN_PINCH_RAD.copy()
                    return self.cmd_pos, self.cmd_rot, self.cmd_q
                if 'target_station_m' not in plan and age >= .78:
                    plan['target_station_m'] = self._airborne_planned_regrasp_target(sim_time_s)
                    plan['requested_overhang_m'] = self.wire_length_m-plan['target_station_m']
                s_rec = plan.get('target_station_m', plan['initial_requested_station_m'])
                if age >= .78:
                    age -= .30
            else:
                s_rec = self.wire_length_m - 0.072
            rec_pt = polyline_material_xyz(nodes_local_env, s_rec, self.wire_length_m)
            tan_rec = polyline_material_xyz(nodes_local_env, min(self.wire_length_m, s_rec + 0.020), self.wire_length_m) - polyline_material_xyz(nodes_local_env, max(0.0, s_rec - 0.020), self.wire_length_m)
            r_nom_rot = (
                _rot_between(np.array([0.0, 1.0, 0.0]), tan_rec / np.linalg.norm(tan_rec), max_rad=0.42)
                @ _quat_wxyz_to_rotmat(R_SEND_Y_QUAT_WXYZ)
                if float(np.linalg.norm(tan_rec)) > 1e-5
                else _quat_wxyz_to_rotmat(R_SEND_Y_QUAT_WXYZ)
            )
            self.cmd_rot[1] = r_nom_rot
            pocket_off = r_nom_rot @ RIGHT_PINCH_POCKET_LOCAL_M
            target_rec = np.array([rec_pt[0], rec_pt[1], max(self.table_top_z + 0.012, rec_pt[2])])

            if age < 0.50:
                self.cmd_q[1] = OPEN_PINCH_RAD.copy()
                self.cmd_pos[1] = r_orig + _smoothstep(age / 0.45) * np.array([0.065, -0.040, 0.025])
            elif age < 1.35:
                self.cmd_q[1] = PRE_PINCH_RAD.copy()
                depart = r_orig + np.array([0.065, -0.040, 0.025])
                standoff = 0.050 * (1.0 - _smoothstep((age - 0.90) / 0.40))
                desired_r = target_rec - pocket_off + np.array([standoff, 0.0, 0.0])
                self.cmd_pos[1] = depart + _smoothstep((age - 0.50) / 0.65) * (desired_r - depart)
            else:
                self.cmd_pos[1] = target_rec - pocket_off
                if min(contacts['right_thumb_n'], contacts['right_index_n']) < 0.18:
                    u_cl = _smoothstep((age - 1.35) / 0.35)
                    self.cmd_q[1] = PRE_PINCH_RAD + u_cl * (CLOSED_PINCH_BASE_RAD - PRE_PINCH_RAD)
                    self.right_pinch_close_rad = self.cmd_q[1].copy()
                elif planned:
                    if self.rgb_air_regrasp_close_q is None:
                        self.rgb_air_regrasp_close_q = self.right_pinch_close_rad.copy()
                    self.right_pinch_close_rad = _rgb_verified_carry_q(
                        self.right_pinch_close_rad, self.rgb_air_regrasp_close_q,
                        (contacts['right_thumb_n'],contacts['right_index_n']), age,
                        handoff=True, airborne=True, overforce_n=2.55, relief_step_rad=.002,
                    )
                    self.cmd_q[1] = self.right_pinch_close_rad.copy()
                else:
                    self._regulate_right_pinch(contacts, target_load_n=4.2)

            r_st_t = contacts['right_thumb_station_m']
            r_st_i = contacts['right_index_station_m']
            rec_ok = (
                age >= 1.65
                and contacts['right_thumb_n'] >= 0.18
                and contacts['right_index_n'] >= 0.18
                and r_st_t is not None
                and r_st_i is not None
                and (not planned or (max(contacts['right_thumb_n'],contacts['right_index_n']) <= 3.5
                     and abs(.5*(r_st_t+r_st_i)-s_rec) <= self.wire_length_m/(len(self.rest_material_s)-1)
                     and abs(r_st_t-r_st_i) <= .026))
            )
            self.dwell = self.dwell + 1 if rec_ok else 0
            if self.dwell >= 8:
                mean_st = 0.5 * (float(r_st_t) + float(r_st_i))
                l_st = contacts['left_station_m'] or self.ledger.left_station_m or 0.435
                self.ledger.commit_new_right_anchor(
                    sim_time_s=sim_time_s,
                    new_right_station_m=mean_st,
                    left_station_m=l_st,
                    left_force_n=contacts['left_total_n'],
                    bilateral_contact=True,
                    target_station_m=s_rec if planned else None,
                )
                if planned:
                    right = pads_env['right']
                    self.rgb_air_regrasp_pivot = right['base_rot'].T @ (right['pinch_mid']-right['base_pos'])
                    before_tip = plan.pop('tip_before_m')
                    plan.update(status='committed', post_station_m=mean_st,
                                measured_overhang_m=self.wire_length_m-mean_st,
                                anchor_epoch=len(self.ledger.handoff_events),
                                left_min_support_n=self.ledger.handoff_events[-1]['min_left_power_force_n'],
                                right_load_n=[contacts['right_thumb_n'],contacts['right_index_n']],
                                pre_send_tip_displacement_m=float(np.linalg.norm(nodes_local_env[-1]-before_tip)),
                                pivot_local_m=self.rgb_air_regrasp_pivot.tolist())
                    self.events['planned_air_upstream_regrasp_committed'] = round(sim_time_s, 5)
                else:
                    self.recovery_attempts[-1]['recovered_s'] = round(float(sim_time_s), 5)
                    if self.rgb_air_regrasp_pivot is not None:
                        right = pads_env['right']
                        self.rgb_air_regrasp_pivot = right['base_rot'].T @ (right['pinch_mid']-right['base_pos'])
                self.tabletop_right_pivot = None
                self.air_regrasp_pivots = None
                sg = self._current_subgoal()
                if sg is not None and sg['fixture_kind'] == 'peg':
                    self._enter('route_peg', sim_time_s, pads)
                else:
                    self._enter('thread_send', sim_time_s, pads)
            elif age >= 2.8:
                if planned:
                    plan['status'] = 'timeout'
                self.failure_reason = 'planned_air_regrasp_timeout' if planned else 'recovery_regrasp_timeout'
                self.done = True

        return self.cmd_pos, self.cmd_rot, self.cmd_q

    def summary(self) -> dict:
        ledger = self.ledger
        qualification_failure = None
        if self.success:
            if not ledger.left_anchor_slip_samples:
                qualification_failure = 'left_anchor_slip_unverified'
            elif ledger.left_anchor_slip_exceeded:
                qualification_failure = 'left_anchor_slip_exceeded'
            elif self.start_mode == 'tabletop' and self.pull_table_audit['control_samples']:
                work_clearance = self.pull_table_audit['min_working_clearance_mm']
                if (self.pull_table_audit['peak_working_table_n'] > 0.0
                        or work_clearance is None or work_clearance <= 0.0):
                    qualification_failure = 'working_wire_not_clear_of_table_during_pull'
        work = self.pull_table_audit
        slip_ledger = self.rgb_audit_anchor if self.rgb_control else ledger
        qualification = classify_routing_completion(
            task_completed=self.success, physical_failure=self.failure_reason,
            required_pegs=self.pegs_by_id, required_bores=self.bores_by_id,
            peg_retained={slot: row['passed'] for slot, row in self.peg_compliance_latest.items()},
            peg_contact_windows=self.peg_contact_windows,
            bore_threaded={slot: row['threaded'] for slot, row in self.physical_bore_metrics.items()},
            bore_held_extension_m=(self.rgb_held_extension_by_bore if self.rgb_control else self.held_extension_by_bore_m),
            left_slip_samples=slip_ledger.left_anchor_slip_samples, left_slip_exceeded=slip_ledger.left_anchor_slip_exceeded,
            peak_bore_m=max(self.peak_bore_penetration_m, self.peak_bore_conservative_upper_m),
            work_table_n=work['peak_working_table_n'] if self.start_mode == 'tabletop' and work['control_samples'] else None,
            work_clearance_mm=work['min_working_clearance_mm'],
        )
        if self.practical:
            accepted = qualification['practical_pass']
            failure = self.failure_reason or next(iter(qualification['practical_failures']), None)
        elif self.rgb_route1:
            accepted = qualification['diagnostic_strict_pass']
            failure = self.failure_reason or next(iter(qualification['diagnostic_strict_failures']), None)
        else:
            accepted = self.success and qualification_failure is None
            failure = self.failure_reason or qualification_failure
        return {
            'env_id': self.env_id,
            'routing_gate_mode': self.routing_gate_mode,
            'physical_task_completed': bool(self.success),
            **({'rgb_pickup': self.rgb_pickup_audit} if self.rgb_control and self.start_mode == 'tabletop' else {}),
            **qualification,
            'left_feed_right_draw': dict(self.cooperative_motion),
            'held_extension_by_bore_mm': {slot: 1000. * m for slot, m in self.held_extension_by_bore_m.items()},
            'max_bore_sweep_mm': 1000. * max(self.peak_bore_penetration_m, self.peak_bore_conservative_upper_m),
            'working_span_table_n': work['peak_working_table_n'],
            'max_left_anchor_slip_mm': (1000.0 * slip_ledger.max_left_anchor_slip_m
                                        if slip_ledger.left_anchor_slip_samples else None),
            'mean_left_anchor_slip_mm': (1000.0 * slip_ledger.left_anchor_slip_sum_m / slip_ledger.left_anchor_slip_samples
                                       if slip_ledger.left_anchor_slip_samples else None),
            'left_anchor_slip_samples': slip_ledger.left_anchor_slip_samples,
            'left_anchor_slip_exceeded': slip_ledger.left_anchor_slip_exceeded,
            'left_anchor_first_slip_exceedance': self.left_anchor_first_slip_exceedance,
            'max_left_anchor_slip_by_stage_mm': dict(self.left_anchor_slip_by_stage_mm),
            'material_span_by_stage': dict(self.material_span_by_stage),
            'left_anchor_squeeze': {
                'enabled': self.anchor_squeeze,
                'updates': self.left_anchor_squeeze_updates,
                'adaptive_whole_lift_updates': self.left_whole_lift_squeeze_updates,
                'first_update': self.left_anchor_squeeze_first_update,
                'max_force_before_update_n': self.left_anchor_squeeze_max_force_n,
                'final_left_hold_rad': self.left_hold_rad.tolist(),
            },
            'max_right_regrasp_station_error_mm': (None if ledger.max_right_regrasp_station_error_m is None
                                                   else 1000.0 * ledger.max_right_regrasp_station_error_m),
            'tip_rollback_mm': 1000.0 * ledger.max_tip_rollback_m,
            'thread_crossing_count': len(self.crossing_events),
            'crossing_events': self.crossing_events.copy(),
            'final_bore_threaded': {slot: row['threaded'] for slot, row in self.physical_bore_metrics.items()},
            'peg_compliance_rate': (self.peg_compliant_windows / self.peg_retention_windows
                                    if self.peg_retention_windows else None),
            'success': bool(accepted),
            'final_stage': self.stage,
            'failure_reason': failure,
            'events_s': dict(self.events),
            'completed_pegs': list(self.completed_pegs),
            'completed_bores': list(self.completed_bores),
            'exposed_at_release_mm': None if self.exposed_at_release_m is None else round(1000.0 * self.exposed_at_release_m, 3),
            'exposed_at_receive_mm': None if self.exposed_before_pull_m is None else round(1000.0 * self.exposed_before_pull_m, 3),
            'pulled_through_mm': round(1000.0 * (self.rgb_true_extension if self.rgb_control else self.pulled_extension_m), 3),
            **({'visual_pulled_through_mm': round(1000. * self.pulled_extension_m, 3),
                'physically_held_extension_mm': {name: 1000. * value
                                                 for name, value in self.rgb_held_extension_by_bore.items()}}
               if self.rgb_control else {}),
            'peak_exposed_mm': round(1000.0 * self.peak_exposed_m, 3),
            'max_held_pull_s': round(self.max_held_pull_s, 4),
            'pull_table_audit': dict(self.pull_table_audit),
            'min_bypass_clearance_mm': None if not math.isfinite(self.min_bypass_clearance_m) else round(1000.0 * self.min_bypass_clearance_m, 3),
            'bypass_min_residual': self.bypass_min_residual,
            'bypass_controller': self.bypass_release.snapshot(),
            'bypass_thumb_relief_start_s': self.bypass_thumb_relief_start_s,
            'bypass_separation_motion': self.bypass_separation_motion,
            'bypass_feed_recovery_mm': 1000.0 * self.bypass_feed_recovery_m,
            'bypass_contact_state': self.bypass_contact_state,
            'bypass_min_left_force_n': (self.ledger.min_left_force_during_release_n
                                        if math.isfinite(self.ledger.min_left_force_during_release_n) else None),
            'bypass_normal_stroke': self.bypass_normal_stroke,
            'bypass_first_full_unload': self.bypass_first_full_unload,
            'peg_transfer_pause': self.peg_transfer_pause,
            'peg_send_best': self.peg_send_best,
            'peg_rim_retry_feed_target_m': self.send_rim_target_m,
            'peak_bore_segment_penetration_mm': round(1000.0 * self.peak_bore_penetration_m, 4),
            'airborne_table_support_seen': self.airborne_table_support_seen,
            'table_pickup_peak_lift_mm': round(1000.0 * self.table_pickup_peak_lift_m, 4),
            'table_handoff_lift_mm': round(1000.0 * self.table_handoff_lift_m, 4),
            'table_handoff_physical_lift_mm': (None if self.table_handoff_physical_lift_m is None
                                               else round(1000.*self.table_handoff_physical_lift_m,4)),
            'terminal_airborne_pinch': self.terminal_airborne_pinch,
            'terminal_departure_fixture_clearance_m': self.terminal_departure_clearance_m,
            'terminal_airborne_seat_z_m': self.terminal_airborne_seat_z_m,
            'terminal_airborne_clearance_peak_m': self.terminal_airborne_clearance_peak_m,
            'terminal_airborne_angle_error_rad': self.terminal_airborne_angle_error_rad,
            'bore_sdk_sweep_samples': self.sdk_bore_samples,
            'bore_sdk_first_exceedance': self.bore_sdk_first_exceedance,
            'bore_sdk_worst_exceedance': self.bore_sdk_worst_exceedance,
            'peak_bore_conservative_upper_bound_mm': 1000.0 * self.peak_bore_conservative_upper_m,
            'peak_bore_spatiotemporal_penetration_mm': 1000.0 * self.peak_bore_spatiotemporal_m,
            'peak_bore_sdk_segment_penetration_mm': None if not self.sdk_bore_samples
            else round(1000.0 * self.peak_bore_sdk_penetration_m, 4),
            'bypass_backoff_start_s': self.bypass_backoff_start_s,
            'bypass_escape_offset_m': None if self.bypass_escape_offset is None
            else self.bypass_escape_offset.round(6).tolist(),
            'bypass_escape_lift_offset_m': None if self.bypass_escape_lift_offset is None
            else self.bypass_escape_lift_offset.round(6).tolist(),
            'peak_bore_node_penetration_mm': round(1000.0 * self.peak_bore_node_penetration_m, 4),
            'peg_contact_windows': dict(self.peg_contact_windows),
            'peg_seat_grip': self.peg_seat_grip,
            'send_approach_by_bore': self.send_approach_by_bore,
            'send_handoff_gate_failures': self.send_handoff_gate_failures,
            **({'compact_peg_stage': self.compact_peg_stage} if self.compact_peg_stage else {}),
            'peg_final_compliance': dict(self.peg_compliance_latest),
            'handoff_events': list(self.ledger.handoff_events),
            'rollback_or_slip_events': list(self.ledger.rollback_or_slip_events),
            'unplanned_anchor_losses': int(self.ledger.unplanned_anchor_losses),
            'planned_air_regrasp': (None if self.rgb_air_regrasp_plan is None else {
                k:v for k,v in self.rgb_air_regrasp_plan.items() if k != 'tip_before_m'
            }),
            'recovery_attempts': list(self.recovery_attempts),
            'bypass_recovery_events': self.bypass_recovery_events.copy(),
        }


def compute_normalized_24d_action(
    cur_q_active: np.ndarray,
    cur_pos_env: np.ndarray,
    cur_angles_xyz: np.ndarray,
    des_q_active: np.ndarray,
    des_pos_env: np.ndarray,
    des_angles_xyz: np.ndarray,
    *,
    joint_rate_rad_s: float = 2.0,
    wrist_rate_m_s: float = 0.25,
    rot_rate_rad_s: float = 1.0,
    dt_s: float = DT_CTRL,
) -> np.ndarray:
    """Encode desired step change into canonical normalized 24D action [-1, 1]."""
    dq = np.clip((des_q_active - cur_q_active) / (joint_rate_rad_s * dt_s), -1.0, 1.0)
    dp = np.clip((des_pos_env - cur_pos_env) / (wrist_rate_m_s * dt_s), -1.0, 1.0)
    da = np.clip((des_angles_xyz - cur_angles_xyz) / (rot_rate_rad_s * dt_s), -1.0, 1.0)
    return np.concatenate([dq.reshape(-1), dp.reshape(-1), da.reshape(-1)], axis=0).astype(np.float64)


def _source_inventory(root=PROJECT_ROOT) -> dict[str, str]:
    return {
        str(p.relative_to(root)): file_sha256(p)
        for p in sorted((root / 'src/dh116').rglob('*'))
        if p.is_file() and p.suffix in ('.py', '.cu')
    }


def _wilson_95_ci(successes: int, total: int) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    phat = successes / total
    denom = 1.0 + z * z / total
    center = (phat + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _routing_piece_xy_offsets(num_envs: int, seed: int, radius_mm: float) -> np.ndarray:
    # Uniform disk in the tabletop plane. Each lane translates both hands and the wire together.
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 2.0 * math.pi, num_envs)
    radius_m = 1e-3 * radius_mm * np.sqrt(rng.random(num_envs))
    return np.column_stack((radius_m * np.cos(theta), radius_m * np.sin(theta), np.zeros(num_envs)))



def _rgb_peg_seat_contact(compliance, peg, wire_radius_m, peg_load_n):
    if peg_load_n <= .02 or compliance.get('crossing_xyz_m') is None:
        return False
    side_sign = 1. if peg.pass_side == 'above' else -1.
    signed_height = side_sign * (compliance['crossing_xyz_m'][2] - peg.center_m[2])
    contact_height = peg.radius_m + wire_radius_m
    return (compliance['depth_margin_m'] >= .015 and signed_height >= .5 * contact_height
            and abs(signed_height - contact_height) <= .012)


def _rgb_pickup_open_q(profile, scale):
    return TABLETOP_PINCH_CLOSED_RAD[profile] - scale * np.array([.24, .012, .235, 0., 0., 0.])


def _rgb_unilateral_step(pads, loads):
    if max(loads) < .15 or min(loads) >= .08:
        return None
    direction = np.asarray(pads['thumb']) - pads['index']
    direction[2] = 0.
    magnitude = np.linalg.norm(direction)
    if magnitude < .002:
        return None
    return .006 * np.sign(loads[0] - loads[1]) * direction / magnitude


def _rgb_micro_lift_gate(pads, table_z, bilateral_windows, before, after, *, low_force_capture=False):
    gap = np.linalg.norm(pads['thumb'] - pads['index'])
    if gap < .005:
        return 'empty_pad_gap'
    observed_rises = [top - bottom for bottom, top in zip(before, after, strict=True)
                      if bottom is not None and top is not None]
    wide_supported = low_force_capture and .0165 < gap <= .0205 and bilateral_windows >= 10
    if (not .006 <= gap <= .0165) and not wide_supported:
        return 'pickup_pad_gap_out_of_band'
    if min(pads['thumb'][2], pads['index'][2]) < table_z + .020:
        return 'pads_not_clear'
    if bilateral_windows < 8:
        return 'bilateral_load_not_sustained'
    if not observed_rises:
        return 'visual_uncertain'
    return 'verified' if max(observed_rises) >= .010 else 'visible_wire_did_not_rise'


def _rgb_pickup_flanks(wire, site, directions):
    if not wire.valid or wire.confidence < .40:
        return tuple(None for _ in directions)
    points = wire.points_m
    rel = points - site
    lateral = np.abs(rel[:, 0]) <= .045
    heights = []
    for sign in directions:
        distance = sign * rel[:, 1]
        visible = points[lateral & (distance >= .025) & (distance <= .070), 2]
        heights.append(float(np.median(visible)) if len(visible) >= 4 else None)
    return tuple(heights)


def _routing_material(radius_m, density, gravity, observed_ei):
    return np.array((radius_m, (observed_ei/(density*gravity))**(1/3), observed_ei, 0., density), dtype=np.float32)


def _rgb_palm_approach(wrist, placement, phase):
    """Cross above the wire, then seat the palm without sweeping the fingers across it."""
    height = placement[2]+.065
    if phase == 0 and wrist[2] >= height-.007:
        phase = 1
    if phase == 1 and np.linalg.norm(wrist[:2]-placement[:2]) <= .010:
        phase = 2
    goal = placement.copy()
    if phase < 2:
        goal[2] = max(height,wrist[2]) if phase == 1 else height
    if phase == 0:
        goal[:2] = wrist[:2]
    delta = goal-wrist
    limit = .0022 if phase < 2 else .0012
    return wrist+delta*min(1.,limit/max(np.linalg.norm(delta),1.e-9)),phase


def _rgb_fk_handoff_point(right_fk, desk_right, desk_left, visual_point, *, material_backoff=False,
                          registered_offset=None, backoff_m=None):
    desk_delta = np.asarray(desk_left)-desk_right
    point = np.asarray(right_fk).copy()
    planar_span = float(np.linalg.norm(desk_delta[:2]))
    backoff = max(.174, planar_span) if material_backoff and planar_span >= .02 else .86*planar_span
    if backoff_m is not None:
        backoff = float(backoff_m)
    point[:2] += backoff*desk_delta[:2]/max(planar_span, 1.e-9)
    if material_backoff:
        if visual_point is not None and np.linalg.norm(visual_point[:2]-point[:2]) <= .042:
            return np.asarray(visual_point, dtype=np.float64).copy()
        if registered_offset is not None:
            return np.asarray(right_fk, dtype=np.float64) + registered_offset
        point[2] = desk_left[2]
        return point
    # The upstream span stays lower than the raised pinch. The raw view
    # can correct that sag without dragging along the inferred material grid.
    point[2] -= np.clip(.26*planar_span, .026, .055)
    if visual_point is not None and abs(visual_point[1]-point[1]) <= .035:
        point[[0, 2]] += np.clip(.65*(visual_point-point)[[0, 2]], [-.020, -.026], [.020, .026])
    return point


def _rgb_palm_entry_step(wrist, goal, loaded_digits, palm_n):
    delta = goal-wrist
    # Distal contact before palm seating needs enough time for the opposing pinch to regulate.
    max_step = .00080 if loaded_digits and palm_n < .08 else .00145
    return wrist+delta*min(1., max_step/max(np.linalg.norm(delta), 1.e-9))


def _rgb_underhand_approach(pocket, point, table_wire_z, phase, palm_n):
    near_wire = np.linalg.norm(pocket-point) <= .040
    if near_wire and (palm_n >= .08 or (phase == 2 and palm_n >= .035)):
        return pocket.copy(), 2
    if phase == 2:
        phase = 1
    below = max(table_wire_z+.010, point[2]-.019)
    if phase == 0 and np.linalg.norm(pocket[:2]-point[:2]) <= .010 and pocket[2] <= below+.009:
        phase = 1
    target = point.copy()
    target[2] = below if phase == 0 else point[2]+.012
    if phase == 0 and pocket[2] > below+.008:
        target[:2] = pocket[:2]
    delta = target-pocket
    limit = .0022 if phase == 0 else .0010
    return pocket+delta*min(1., limit/max(np.linalg.norm(delta), 1.e-9)), phase


def _rgb_air_send_ready(tip,center,axis,loads):
    offset = tip-center
    axial = float(offset@axis)
    return (min(loads) >= .50 and -.06 <= axial <= .015
            and np.linalg.norm(offset-axial*axis) <= .018)


def _rgb_pickup_tactile_only(stage, wrist_goal, *, descending=False, route1=False):
    if route1 and stage in ('pickup_descend', 'pickup_retry'):
        # Before lock this path can park and request another view, but cannot descend.
        return True
    return wrist_goal is not None and (stage in (
        'pickup_tactile_close','pickup_tactile_recenter','pickup_micro_lift_verify','pickup_retry',
    ) or (stage == 'pickup_descend' and descending))


def _rgb_closure_height(goal_z, wrist_z, pad_z, table_z, peak_load):
    measured_goal = wrist_z + table_z + .006 - pad_z
    target = np.clip(measured_goal, goal_z-.037, goal_z+.018)
    if peak_load >= .45:
        target = max(wrist_z, min(target,wrist_z+.002))
    return _rgb_pickup_descent_z(target,wrist_z,pad_z,table_z,peak_load)[0]


def _rgb_tactile_close_ready(low_pad_z, table_z, loads):
    return low_pad_z <= table_z+.010 or min(loads) >= .45


def _rgb_pickup_descent_z(goal_z, wrist_z, pad_z, table_z, peak_load):
    """Brake at measured wrist height and reserve open-pad clearance."""
    floor = wrist_z + table_z + .004 - pad_z
    brake = peak_load >= .45
    descend_step = .002 if pad_z-table_z > .018 else .00075
    return max(goal_z, floor, wrist_z - (0. if brake else descend_step)), brake


def _rgb_pickup_closing_q(previous, closed, loads):
    """Complete the opposition stroke independently of the closing fingers."""
    force = np.asarray(loads)
    result = previous.copy()
    result[0] += np.clip(closed[0]-previous[0], -.006, .006)
    if force.max() > 2.6:
        result[1:3] = _rgb_verified_carry_q(previous, closed, loads, 0.)[1:3]
    elif force.min() < 1.1 and force.max() < 2.2:
        step = np.array([.0009,.004])*np.clip((2.2-force)/1.3,0.,1.)
        # After reaching the calibrated closure, build only the measured
        # load missing from the hold band. Limit travel about that calibration.
        approaching = previous[1:3] < closed[1:3] - .0002
        regulation = _rgb_verified_carry_q(previous, closed, loads, 0.)[1:3]
        result[1:3] = np.where(
            approaching, np.minimum(closed[1:3], previous[1:3]+step), regulation,
        )
    return result


def _rgb_route1_send_pinch(previous, loads):
    """Regulate each loaded jaw without releasing its opposing contact."""
    result = np.asarray(previous).copy()
    force = np.asarray(loads)
    add = np.array([.00125,.00165])*np.clip((1.55-force)/.60, 0., 1.)
    release = .0022*np.clip((force-4.8)/2., 0., 1.)
    current = result[1:3]
    lower = np.minimum(current, [.210,.788])
    upper = np.maximum(current, [.278,.850])
    result[1:3] = np.clip(current+add-release, lower, upper)
    return result


def _rgb_verified_carry_q(previous, verified, loads, elapsed_s, *, handoff=False, airborne=False,
                          handoff_min_n=1.78, overforce_n=2.60, freeze_closing=False,
                          relief_step_rad=None):
    """Keep the minimum useful pinch with an immediate overforce release."""
    result = previous.copy()
    force = np.asarray(loads)
    minimum = handoff_min_n if handoff else 1.
    if force.max() > overforce_n:
        delta = -np.array([.0025, .0032])*np.clip((force-2.25)/1.1, 0., 1.8)
        if relief_step_rad is not None:
            delta = np.maximum(delta, -relief_step_rad)
    elif not freeze_closing and force.min() < minimum and force.max() < 2.45:
        ramp = np.array([.00125,.00165]) if handoff else np.array([.00065,.0010])
        delta = ramp*np.clip((minimum-force)/.60, 0., 1.)
    else:
        delta = np.zeros(2)
    lower = np.minimum(verified[1:3] - [.018, .028], previous[1:3])
    travel = [.026,.034] if handoff else [.014,.018]
    ceiling = [.280,.880] if airborne else [.069,.785]
    upper = np.maximum(np.minimum(verified[1:3] + travel, ceiling),previous[1:3])
    result[1:3] = np.clip(result[1:3] + delta, lower, upper)
    if not airborne:
        thumb_ceiling = .423 - .024 * _smoothstep((elapsed_s-.50)/1.26)
        result[0] -= np.clip(result[0]-thumb_ceiling, 0., .0015)
    return result


def _rgb_tactile_lift_step(previous_m, filtered_n, goal_m, pad_loads_n):
    # Hold on a sustained loss of opposition. A short force dip reduces speed
    # and a re-established pinch resumes from the commanded rise.
    filtered_n = .8 * filtered_n + .2 * min(pad_loads_n)
    speed_m_s = .048 * _smoothstep((filtered_n - .075) / .30)
    rise_m = min(goal_m, previous_m + DT_CTRL * speed_m_s)
    return rise_m, filtered_n


def _rgb_pinch_local_correction(previous, pads, loads, elapsed_s, *, tabletop):
    """Keep a bilateral capture and center a unilateral touch in the opposing jaws."""
    thumb, index = np.asarray(loads)
    if min(thumb, index) >= .12:
        return previous
    axis = np.asarray(pads['thumb']) - np.asarray(pads['index'])
    if tabletop:
        axis[2] = 0.
    axis /= max(np.linalg.norm(axis), 1.e-8)
    if max(thumb, index) >= .10:
        change = .00055 * float(np.sign(thumb - index)) * axis
    else:
        scan = .008 * np.sin(2. * np.pi * min(max(elapsed_s, 0.), 2.) / .96)
        change = np.clip(scan - previous @ axis, -.0007, .0007) * axis
    correction = previous + change
    return correction * min(1., .010 / max(np.linalg.norm(correction), 1.e-8))


def _rgb_material_contacts(contacts, pads_env, nodes, rest_material_s):
    """Replace solver material IDs with visual stations at measured contact pads."""
    result = dict(contacts)
    for field, load, side, pad in (
        ('left_station_m', 'left_total_n', 'left', 'pocket'),
        ('right_thumb_station_m', 'right_thumb_n', 'right', 'thumb'),
        ('right_index_station_m', 'right_index_n', 'right', 'index'),
    ):
        result[field] = None
        if contacts[load] > .02:
            station, distance, _ = polyline_nearest_station(
                nodes, pads_env[side][pad], rest_material_s=rest_material_s)
            if distance <= .028:
                result[field] = float(station)
    return result


def _rgb_fixture_meshes(meshes, bores, pegs, peg_axis):
    placed = []
    for mesh in meshes:
        name = mesh['name']
        if name in bores:
            spec = bores[name]
            pose = (np.asarray(spec.center_m), spec.quaternion_xyzw)
        elif name in pegs:
            spec = pegs[name]
            pose = (np.asarray(spec.center_m), Rotation.from_matrix(
                _rot_between((1., 0., 0.), peg_axis, max_rad=math.pi)).as_quat())
        else:
            placed.append(mesh)
            continue
        placed.append({**mesh, 'static_pose': pose})
    return tuple(placed)


def _rgb_wrist_guard(guard, meshes, bores, pegs, peg_axis, *, board_front_x=None, board_thickness=None):
    if guard is None:
        return None
    view = copy(guard)
    view.bores = tuple(bores.values())
    placed = _rgb_fixture_meshes(meshes, bores, pegs, peg_axis)
    if board_front_x is not None and board_thickness is not None:
        for index, mesh in enumerate(placed):
            if mesh['name'] == 'pegboard':
                pos, quat = mesh['static_pose']
                pos = np.asarray(pos).copy()
                pos[0] = board_front_x - .5*board_thickness
                placed = (*placed[:index], {**mesh, 'static_pose': (pos, quat)}, *placed[index+1:])
                break
    view.fixtures = tuple((pose[0], Rotation.from_quat(pose[1]).as_matrix(), *entry[2:])
                          for mesh, entry in zip(placed, guard.fixtures, strict=True)
                          for pose in (mesh['static_pose'],))
    return view


def _routing_stereo_checkpoint(perception_mode, checkpoint):
    if checkpoint is None and perception_mode == 'stereo_closed_loop':
        return Path('runs/routing-p4-perception/agy-r36/training/stereo.pt')
    return checkpoint


def _wide_routing_control_options(args):
    policy = getattr(args, 'routing_policy', 'physics_guided_diffusion')
    if args.perception_mode != 'stereo_closed_loop':
        return 'visuotactile requires stereo_closed_loop' if policy == 'visuotactile' else None
    if policy not in ('expert', 'physics_guided_diffusion', 'visuotactile'):
        return 'stereo_closed_loop requires a compatible routing policy'
    if policy == 'visuotactile':
        if args.routing_depth_checkpoint is None or args.skill_fgn_checkpoint is None:
            return 'visuotactile requires a depth checkpoint and an FGN risk checkpoint'
        if getattr(args, 'skill_disturbance_mm', 0.) > 0.:
            return 'visuotactile does not accept learned-skill disturbance commands'
    if args.stereo_dlo_checkpoint is None:
        return 'stereo_closed_loop requires a markerless stereo checkpoint'
    if args.stereo_dlo_size != '1280x720' or args.stereo_baseline_m != .16:
        return 'stereo_closed_loop requires 1280x720 and a 0.16 m baseline'
    if args.board not in ('one_peg_one_bore', 'one_peg_one_bore_compact'):
        return 'markerless online control requires a supported one-peg/one-bore board'
    if args.stereo_appearance not in ('orange', 'black_on_dark', 'compact_markerless'):
        return 'stereo_closed_loop requires an explicit markerless appearance'
    if (args.stereo_appearance == 'compact_markerless') != (args.board == 'one_peg_one_bore_compact'):
        return 'compact_markerless requires the compact board, and the compact board requires compact_markerless'
    return None


def _routing_audit_scalar(value):
    """Encode NumPy sensor and gate scalars without changing their JSON type."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def _rgb_routing_control(observation, node_count, *, requires_fixtures):
    nodes = None if observation is None else observation.wire_nodes_m
    if nodes is None or nodes.shape != (node_count, 3) or not np.isfinite(nodes).all():
        return None, 'stereo_unavailable'
    if requires_fixtures and (not observation.bores or not observation.pegs):
        return None, 'stereo_unavailable'
    source = 'stereo_partial' if observation.visual_partial else 'stereo'
    return observation, source


def _routing_control_source(mode, observation, node_count, nominal_bores, *, stage):
    if mode != 'stereo_closed_loop':
        return None, None, None, 'ground_truth'
    if observation is None:
        return None, None, None, 'ground_truth_fallback'
    nodes, bores, tip = observation.wire_nodes_m, observation.bores, observation.tip_m
    if nodes is not None and (nodes.shape != (node_count, 3) or not np.isfinite(nodes).all()):
        nodes = None
    if bores.keys() != nominal_bores.keys() or stage not in (
        'dual_handoff_lift', 'whole_wire_lift', 'route_peg',
        'thread_send', 'thread_bypass', 'thread_receive', 'thread_pull',
    ):
        bores = None
    if tip is None or tip.shape != (3,) or not np.isfinite(tip).all() or stage != 'thread_send' or nodes is not None:
        tip = None
    if nodes is not None and bores is not None:
        source = 'stereo'
    elif any(signal is not None for signal in (nodes, bores, tip)):
        source = 'stereo_partial'
    else:
        source = 'ground_truth_fallback'
    return nodes, bores, tip, source


def _routing_wire_views(stage, nodes_world, wire_radius_m, path, material, *, sides=12):
    from pxr import UsdGeom, UsdShade, Vt
    from dh116.env.cameras import rod_preview_mesh

    meshes = []
    for lane, nodes in enumerate(nodes_world):
        points, faces = rod_preview_mesh(nodes, wire_radius_m, sides=sides)
        tube = UsdGeom.Mesh.Define(stage, f'{path}/Wire_{lane}')
        tube.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        tube.CreateFaceVertexCountsAttr([len(face) for face in faces])
        tube.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        surface = tube.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        if material is not None:
            UsdShade.MaterialBindingAPI.Apply(tube.GetPrim()).Bind(material)
        meshes.append(surface)
    return meshes


class _RoutingStereo:
    """Native RGB acquisition and separate physics-reference audit for one route attempt."""

    def __init__(self, sim, origins, args, board, run_uuid, output, cleanup, *, env_prefixes):
        from pxr import Gf, Sdf, UsdGeom, UsdShade
        from dh116.env.cameras import TiledStereoCapture, parallel_stereo_rig
        from dh116.physics.routing_perception import (
            BORE_EXIT_MARKER_COLOR, BORE_MARKER_COLORS, PEG_MARKER_COLOR, BoreFitPrior, RoutedStereoEstimator,
            RoutingStereoTemporalFilter, bore_exit_marker_center, bore_marker_centers, peg_marker_centers,
        )
        from dh116.physics.vision import StereoCalibration

        self.sim, self.origins, self.args = sim, origins, args
        self.board, self.run_uuid = board, run_uuid
        self.hero = getattr(args, 'render_profile', 'default') == 'realistic'
        self.compact = args.micro_angle_profile == 'compact_v3' or board.name == 'one_peg_one_bore_compact'
        self.render_preview = None
        self.realistic_clip = None
        self.dataset_profile = getattr(args, 'stereo_dlo_collect', None)
        self.appearance = self.dataset_profile or getattr(args, 'stereo_appearance', None)
        self.studio_sha256 = None
        self.studio_renderer = None
        self.rgb_control = args.perception_mode == 'stereo_closed_loop'
        self.rgb_keyframes = {}
        self.stereo_evidence = None
        self.studio_main = None
        self.stereo_evidence_lane = getattr(args, 'stereo_evidence_lane', None)
        if self.stereo_evidence_lane is not None:
            from dh116.env.routing_evidence import RoutingStereoEvidence

            self.stereo_evidence = RoutingStereoEvidence(output / 'stereo_evidence')
            cleanup.callback(self.stereo_evidence.finish)
        self.fixture_scan_locks = {}
        self.fixture_scan_reports = []
        self.depth_head = None
        self.fusion_transition = None
        self.predictor = None
        self.depth_profile = getattr(args, 'routing_depth_checkpoint', None)
        if self.depth_profile is not None:
            import torch
            from dh116.physics.stereo_dlo_net import RoutingStereoDepthHead

            self.depth_head = RoutingStereoDepthHead().to(sim.device).eval()
            depth_checkpoint = torch.load(self.depth_profile, map_location=sim.device, weights_only=True)
            if depth_checkpoint['schema'] != self.depth_head.schema:
                raise ValueError('unexpected routing depth checkpoint schema')
            self.depth_head.load_state_dict(depth_checkpoint['state_dict'])
        self.rgb_to_3d_times = []
        self.native_capture_ms = []
        self.capture_times = []
        self.command_times = []
        self.control_journal = None
        if self.rgb_control:
            from dh116.physics.routing_perception import RoutingControlWire

            self.control_journal = cleanup.enter_context((output / 'stereo_control_windows.jsonl').open('x'))
            self.control_wires = tuple(RoutingControlWire(args.wire_length_m, args.nodes) for _ in origins)
            self.control_fixtures = [({}, {}, None) for _ in origins]
            self.control_trial = None
        self.dataset_size = 0
        self.dataset_stages = {}
        self.dataset_journal = None
        checkpoint = getattr(args, 'stereo_dlo_checkpoint', None)
        markerless_model = None
        if checkpoint is not None:
            from dh116.physics.routing_perception import load_stereo_dlo

            markerless_model = load_stereo_dlo(checkpoint, device=sim.device)
            self.markerless_sha256 = file_sha256(checkpoint)
            if self.rgb_control and markerless_model.version != 9:
                raise ValueError('wide online routing requires a calibrated V8.1 or V8.2 checkpoint')
        self.tube_sides = 48 if self.hero else 12
        self.checkpoint_step = sim.current_time_step_index
        self.checkpoint_time = float(sim.current_time)
        self.rows = None
        self.skill_frame = None
        self.meshes = None
        self.active_sample_count = self.valid_wire_count = self.valid_tip_count = self.valid_bore_count = 0
        self.control_sources = {
            'ground_truth': 0, 'stereo': 0, 'stereo_partial': 0, 'ground_truth_fallback': 0,
        }
        self.visual_signal_frames = {'centerline': 0, 'bore': 0, 'tip_only': 0, 'peg': 0}
        self.audit_metrics = {}
        self.bore_frames = {'raw': 0, 'raw_usable': 0, 'usable': 0, 'latched': 0}
        self.tip_sources = {}
        self.tip_rejections = {}
        self.bore_lock_windows = {}
        self.peg_lock_windows = {}
        self.valid_peg_count = 0
        self.optical_peg_axes = [None] * len(origins)
        self.grid_counts = {'fitted': 0, 'correct': 0}
        self.output_dir = output
        self.per_frame_path = output / 'stereo_frames.jsonl'
        self.audit_file = (None if self.hero or self.dataset_profile else
                           cleanup.enter_context(self.per_frame_path.open('x', encoding='utf-8')))
        self.path = '/World/DH116RoutingVisuals'
        stage = sim.stage
        UsdGeom.Scope.Define(stage, self.path)

        def material(name, rgb, *, emission=1.0):
            usd_material = UsdShade.Material.Define(stage, f'{self.path}/{name}')
            shader = UsdShade.Shader.Define(stage, f'{self.path}/{name}/Surface')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(emission * channel for channel in rgb)))
            usd_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            return usd_material

        if self.hero:
            import carb.settings
            from dh116.env.routing import (
                RoutingRealisticClip, author_routing_realistic_visuals, configure_routing_realistic_renderer,
            )

            self.material = author_routing_realistic_visuals(stage, env_prefixes[0], origins[0], board, self.path)
            self.render_settings = configure_routing_realistic_renderer(
                carb.settings.get_settings(), cleanup, no_history=getattr(args, 'realistic_no_history', False),
            )
            record_range = getattr(args, 'realistic_record_range', None)
            if record_range is not None:
                self.realistic_clip = RoutingRealisticClip(
                    output, start_s=record_range[0], duration_s=record_range[1], control_dt_s=DT_CTRL,
                )
                cleanup.callback(self.realistic_clip.finish, publish=False)
        elif self.appearance:
            from dh116.env.routing import author_routing_stereo_dataset_visuals

            self.dataset_visuals = author_routing_stereo_dataset_visuals(
                stage, env_prefixes, origins, self.path, self.appearance, args.seed, studio=args.routing_studio, board=board,
            )
            self.studio_sha256 = self.dataset_visuals.get('studio_sha256')
            self.material = self.dataset_visuals.pop('wire_material', None)
            if self.material is None:
                self.material = material('DatasetCable', self.dataset_visuals['cable_rgb'], emission=0.)
        elif markerless_model is not None:
            self.material = material('MatteCable', (0.055, 0.053, 0.051), emission=0.)
        else:
            self.material = material('OrangeCable', (0.55, 0.15, 0.025))
            materials = [material(f'MarkerMaterial_{i}', color, emission=3.0) for i, color in enumerate(BORE_MARKER_COLORS)]
            if self.compact:
                exit_material = material('ExitMaterial', BORE_EXIT_MARKER_COLOR, emission=3.)
                peg_material = material('PegMaterial', PEG_MARKER_COLOR, emission=3.)

            def marker_sphere(name, center, surface):
                sphere = UsdGeom.Sphere.Define(stage, f'{self.path}/{name}')
                sphere.CreateRadiusAttr(0.004)
                sphere.AddTranslateOp().Set(Gf.Vec3d(*center))
                UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(surface)

            for lane, origin in enumerate(origins):
                for slot in board.bores:
                    for marker, center in enumerate(bore_marker_centers(slot.bore)):
                        marker_sphere(f'Lane{lane}_{slot.slot}_{marker}', origin + center, materials[marker])
                    if self.compact:
                        marker_sphere(f'Lane{lane}_{slot.slot}_exit', origin + bore_exit_marker_center(slot.bore), exit_material)
                if self.compact:
                    for peg in board.pegs:
                        for marker, center in enumerate(peg_marker_centers(peg)):
                            marker_sphere(f'Lane{lane}_{peg.slot}_{marker}', origin + center, peg_material)

        base_path = PROJECT_ROOT / 'configs/cameras/student_stereo.json'
        base = StereoCalibration.from_json(base_path)
        if self.hero:
            eye, target = (1.60, -1.19, 1.15), (0.49, 0.12, 0.44)
            horizontal_fov = math.degrees(2. * math.atan(36. / (2. * 42.)))
            width, height = 1600, 1000
        elif args.stereo_baseline_m == .16:
            from dh116.env.cameras import routing_wide_stereo_calibration

            cal, self.dataset_rig_profile = routing_wide_stereo_calibration()
            width, height = map(int, args.stereo_dlo_size.split('x'))
            if (width, height) != (cal.width, cal.height):
                raise ValueError('capture resolution does not match the wide stereo camera profile')
            horizontal_fov = self.dataset_rig_profile['horizontal_fov_degrees']
        elif self.appearance:
            rng = np.random.default_rng(args.seed)
            offset = rng.uniform([-.055, -.095, -.055], [.055, .095, .055])
            if self.appearance == 'compact_markerless':
                offset[0] -= .08
            eye, target = np.array([1.27, -.46, 1.20]) + offset, (.51, .04, .48)
            horizontal_fov = 86.
            width, height = map(int, getattr(args, 'stereo_dlo_size', '320x240').split('x'))
        else:
            eye, target = (1.27, -0.46, 1.20), (0.51, 0.04, 0.48)
            horizontal_fov = 86.0
            width, height = 960, 720
        baseline_m = getattr(args, 'stereo_baseline_m', None)
        if baseline_m != .16 or self.hero:
            self.dataset_rig_profile = None
            cal = parallel_stereo_rig(base, eye, target,
                                      baseline_m=base.baseline_m if baseline_m is None else baseline_m)
        clip_m = (.01, 10.)
        if self.studio_sha256 is not None:
            import carb.settings
            from dh116.env.routing import ROUTING_STUDIO_CLIP_M, configure_routing_studio_renderer

            clip_m = ROUTING_STUDIO_CLIP_M
            self.studio_renderer = configure_routing_studio_renderer(carb.settings.get_settings(), cleanup)
        self.capture_pair = TiledStereoCapture.from_native(
            sim, origins, cal, lambda: self.rows,
            width=width, height=height, horizontal_fov_degrees=horizontal_fov,
            initial_reset_clock=True, include_depth=getattr(args, 'stereo_dlo_depth', False), clip_m=clip_m,
        )
        cleanup.callback(self.capture_pair.close)
        self.calibration = self.capture_pair.calibration
        if self.studio_renderer is not None:
            self.studio_renderer['camera_clip_readback_m'] = {
                side: [list(UsdGeom.Camera.Get(stage, path).GetClippingRangeAttr().Get())
                       for path in camera.camera_paths]
                for side, camera in self.capture_pair.reader.cameras.items()
            }
            self.studio_renderer['lane_origins_m'] = np.asarray(origins).tolist()
        if self.studio_sha256 is not None and self.stereo_evidence_lane is not None:
            from dh116.env.cameras import FixedNativeCameraReader
            from dh116.physics.vision import stere_calib__rerender_calibration

            view = parallel_stereo_rig(base, (1.49, -1.20, 1.05), (.51, .02, .44), baseline_m=.002)
            view = stere_calib__rerender_calibration(view, 1280, 720, horizontal_fov_degrees=52.)
            lane = self.stereo_evidence_lane
            self.studio_main = FixedNativeCameraReader(
                sim, np.asarray(origins)[lane:lane+1], view, sim.device,
                rig_path='/World/DH116StudioMainView', side='left', include_depth=False, clip_m=clip_m,
            )
            cleanup.callback(self.studio_main.close)
        if self.dataset_rig_profile is not None:
            from dh116.rl.qualification import require_routing_stereo_calibration

            calibration_sha256 = require_routing_stereo_calibration(self.dataset_rig_profile, self.calibration)
            if self.rgb_control and not (
                getattr(markerless_model, 'balanced_v82', False)
                and calibration_sha256 in markerless_model.source_calibration_sha256
            ):
                raise ValueError('closed-loop routing requires a version 9 checkpoint trained on Candidate C calibration')
            if self.rgb_control and not args.studio_precheck:
                from dh116.rl.qualification import require_routing_studio_checkpoint

                require_routing_studio_checkpoint(
                    self.studio_sha256, getattr(markerless_model, 'source_studio_sha256', ()))
        if self.hero:
            return
        if self.dataset_profile:
            self.dataset_path = output / 'stereo_dataset'
            self.dataset_path.mkdir()
            self.dataset_journal = cleanup.enter_context(
                (self.dataset_path / 'frames.jsonl').open('x', encoding='utf-8'))
            self.dataset_manifest = {
                'schema': 'dh116-native-routing-stereo-v1',
                'backend': 'native_tiled_reader',
                'source_scope': 'native_tiled_reader',
                'profile': self.dataset_profile,
                'run_uuid': run_uuid,
                'board': board.name,
                'board_spec_sha256': digest(board.to_support_scene_dict()),
                'micro_seed': args.micro_seed,
                'seed': args.seed,
                'split': args.stereo_dlo_split,
                'cadence_windows': args.stereo_dlo_stride,
                'visual_recipe': self.dataset_visuals,
                'depth_semantics': ('distance to optical image plane in metres, same verified render clock as RGB'
                                    if args.stereo_dlo_depth else None),
                'source_attempt_sha256': file_sha256(output.parent / 'attempt.json'),
                'calibration': self.calibration.to_dict(),
                'calibration_sha256': self.calibration.sha256,
                **({'rig_profile': self.dataset_rig_profile} if self.dataset_rig_profile else {}),
                'landmarks': ['wire_tip', 'peg_base', 'peg_tip', 'bore_entry', 'bore_exit'],
                'frame_coordinates': 'lane-local world; native pinhole optical x-right y-down z-forward',
                'pixel_coordinates': 'continuous image coordinates; pixel centers at (col+.5,row+.5)',
            }
            write_new(self.dataset_path / 'capture.json', self.dataset_manifest)
            return
        # The board installation datum bounds marker search, while stereo determines the pose.
        grid_z = 0.575 if board.name == 'one_peg_one_bore' else 0.580
        # The work volume is fixed in the lane frame. This removes visible peer
        # tables and cables from the wide-FOV rig without relocating physics.
        self.workspace_m = ((0.15, -0.78, 0.24), (0.96, 0.80, 1.05))
        model_option = {} if markerless_model is None else {'markerless_model': markerless_model}
        self.estimator = RoutedStereoEstimator(
            self.calibration, near_m=0.45, far_m=1.80, wire_radius_m=args.wire_radius_m,
            workspace_bounds_m=self.workspace_m,
            bore_priors=tuple(
                BoreFitPrior(slot.slot, (0.514621, 0.480, grid_z), measure_thickness=self.compact,
                             marker_search_half_extent_m=(0.12, 0.14, 0.14) if self.compact else (0.055, 0.075, 0.075))
                for slot in board.bores
            ),
            observe_compact_peg=(self.compact or markerless_model is not None) and bool(board.pegs),
            peg_workspace_bounds_m=((.380, .085, .520), (.590, .265, .675))
            if self.compact and board.pegs and markerless_model is None else None,
            **model_option,
        )
        from dh116.physics.routing_cantilever import stereo_cantilever_projection

        self.cantilever_projection = stereo_cantilever_projection(self.calibration)
        self.cantilever_camera_origins = np.stack((
            self.calibration.T_world_left[:3,3].numpy(),self.calibration.T_world_right[:3,3].numpy()))
        self.cantilever_capture_tick = None
        self.grid_priors = self.estimator.bore_priors
        self.temporal = tuple(
            RoutingStereoTemporalFilter(
                self.grid_priors, wire_length_m=args.wire_length_m,
                markerless_fixture_consensus=getattr(markerless_model, 'version', 0) >= 4,
                online_fixture_lock=self.rgb_control,
            )
            for _ in origins
        )
        self.student_calibration_sha256 = file_sha256(base_path)

    def _control_frame(self, trial, window, lane, sample, grasps, expert, *, raw_wire=None, optical_pads=None):
        from dh116.physics.routing_perception import (
            BandedRoutingWire, RoutingControlWire, RoutingEIProbe, RoutingWorldAlignment,
            project_routing_table_rays, routing_grasp_aligned_arc, routing_lifted_arc_on_grasp_plane,
            routing_lifted_arc_support,
        )
        from dh116.rl.routing_mpc import soft_wire_working_lift_m

        if trial != self.control_trial:
            self.control_trial = trial
            self.pickup_samples = [[] for _ in self.origins]
            self.control_wires = tuple(
                BandedRoutingWire(self.args.wire_length_m, self.args.nodes, self.calibration.T_world_left[:3, 3].numpy(),
                                  camera_axes=self.calibration.T_world_left[:3, :3].numpy())
                if self.depth_head is not None else RoutingControlWire(self.args.wire_length_m, self.args.nodes)
                for _ in self.origins
            )
            self.ei_probes = [RoutingEIProbe(expert.table_top_z, self.args.wire_length_m/(self.args.nodes-1),
                                                 wire_length_m=self.args.wire_length_m,
                                                 nominal_weight_n=700.*np.pi*self.args.wire_radius_m**2
                                                 *self.args.wire_length_m*9.81,
                                                 camera_origin=self.calibration.T_world_left[:3, 3].numpy(),
                                                 settle_windows=(125 if expert.start_mode == 'airborne' else 81)
                                                 if expert.rgb_route1 else 0)
                              for _ in self.origins]
            self.fgn_residual = [None]*len(self.origins)
            self.control_fixtures = [({}, {}, None) for _ in self.origins]
            self.raw_control_fixtures = self.control_fixtures.copy()
        bores, pegs, peg_axis = self.raw_control_fixtures[lane]
        if sample is not None:
            locked = tuple(bore for bore in sample.bores if bore.temporal_samples >= 6)
            direct_bores = self._bore_geometry(replace(sample, bores=locked), expert, markerless=True)
            if direct_bores:
                bores = direct_bores
            lock = self.fixture_scan_locks.get(trial)
            locked_pegs = () if lock is None else lock[lane].pegs_for_control(len(expert.pegs_by_id))
            if locked_pegs:
                pegs = {name: replace(spec, center_m=tuple(item.center_m), half_length_m=.5*item.length_m)
                        for (name, spec), item in zip(expert.pegs_by_id.items(), locked_pegs, strict=True)}
                peg_axis = locked_pegs[0].axis_xyz
            elif (self.depth_head is None and sample.peg is not None and sample.peg.valid
                  and sample.peg.temporal_samples >= (4 if lock else 6)):
                spec = expert.pegs_by_id['peg_0']
                peg = replace(spec, center_m=tuple(sample.peg.center_m), half_length_m=.5 * sample.peg.length_m)
                if .027 <= peg.half_length_m <= .180:
                    pegs = {'peg_0': peg}
                    peg_axis = sample.peg.axis_xyz
            self.raw_control_fixtures[lane] = bores, pegs, peg_axis
        if expert.rgb_world_alignment is None:
            expert.rgb_world_alignment = RoutingWorldAlignment(
                self.calibration.T_world_left[:3, 3].numpy(), table_z=expert.table_top_z)
        alignment = expert.rgb_world_alignment
        tracker = self.control_wires[lane]
        previous = tracker.state
        loads = expert.rgb_world_contacts
        goal = expert._current_subgoal()
        # Keep the independent suspension identification on its original optical
        # reference. The locked EI subsequently supplies the rod model.
        if raw_wire is not None and raw_wire.valid and expert.rgb_ei_nm2 is not None:
            if raw_wire.confidence >= .50:
                alignment.observe_grasps(raw_wire.points_m, grasps)
            raw_wire = replace(raw_wire, points_m=alignment.correct(raw_wire.points_m),
                               tip_m=None if raw_wire.tip_m is None else alignment.correct(raw_wire.tip_m))
            if goal is not None and expert.stage == 'route_peg' and goal['fixture_id'] in pegs:
                slot = goal['fixture_id']
                peg = pegs[slot]
                points = raw_wire.points_m
                axis = np.asarray(peg_axis)
                radius = peg.radius_m+self.args.wire_radius_m
                relative = points-alignment.fixture(slot, peg.center_m)
                axial = relative@axis
                distance = np.linalg.norm(relative-axial[:, None]*axis, axis=1)
                residual = abs(distance-radius) + np.maximum(0., abs(axial)-peg.half_length_m)
                if len(points):
                    alignment.observe_fixture(slot, peg.center_m, axis, points[np.argmin(residual)],
                                              radius, peg.half_length_m, loads.get(slot, 0.))
            if (goal is not None and expert.stage == 'thread_send' and goal['fixture_id'] in bores
                    and previous is not None and 'right' in grasps
                    and getattr(tracker, 'tip_gate', None) in ('fk_stub_prediction', 'stereo_stub_agreement')):
                slot = goal['fixture_id']
                bore = bores[slot]
                alignment.observe_fixture(slot, bore.center_m, bore.frame[:, 1], previous.tip_m,
                                          bore.inner_radius_m-self.args.wire_radius_m,
                                          .5*bore.axial_thickness_m, loads.get(slot, 0.))
        bores = {slot: replace(bore, center_m=tuple(alignment.fixture(slot, bore.center_m)))
                 for slot, bore in bores.items()}
        pegs = {slot: replace(peg, center_m=tuple(alignment.fixture(slot, peg.center_m)))
                for slot, peg in pegs.items()}
        self.control_fixtures[lane] = bores, pegs, peg_axis
        scan_locks = self.fixture_scan_locks.get(trial)
        front = None if scan_locks is None else scan_locks[lane].board_front_x_m
        if front is not None:
            expert.rgb_board_front_x = front
        elif pegs and peg_axis is not None:
            expert.rgb_board_front_x = min(
                peg.center_m[0]-peg.half_length_m*abs(peg_axis[0]) for peg in pegs.values())
        if raw_wire is not None and raw_wire.valid and raw_wire.confidence >= .50:
            points = raw_wire.points_m
            for slot, peg in pegs.items():
                radial = points-np.asarray(peg.center_m)
                near = (abs(radial[:, 1]) <= .020) & (abs(radial[:, 0]) <= peg.half_length_m+.012)
                if near.sum() >= 4:
                    side = 1. if peg.pass_side == 'above' else -1.
                    displacement = float(np.median(radial[near, 2]))*side
                    if displacement < -.008:
                        expert.rgb_peg_negative_evidence[slot] = expert.rgb_peg_negative_evidence.get(slot, 0)+1
                    elif displacement > .003:
                        expert.rgb_peg_negative_evidence[slot] = 0
        if (expert.rgb_route1 and expert.start_mode == 'airborne' and raw_wire is not None
                and expert.rgb_air_regrasp_plan is not None and expert.completed_pegs
                and expert.rgb_air_regrasp_plan['status'] == 'active'):
            peg = pegs.get(expert.completed_pegs[-1])
            side = None if peg is None else _route1_optical_peg_side(raw_wire,peg,self.args.wire_radius_m)
            expert.rgb_air_peg_observation = (window*DT_CTRL,side)
        if (expert.rgb_route1 and expert.start_mode == 'airborne' and raw_wire is not None
                and raw_wire.tip_valid and self.fusion_transition is not None and {'left', 'right'} <= grasps.keys()
                and expert.stage in ('airborne_stabilize', 'route_peg')):
            proprio = self.fusion_transition[lane][1]
            wrist = proprio['wrist_pos'][1]
            rotation = _quat_wxyz_to_rotmat(proprio['wrist_rot'][1])
            grasp = wrist + rotation @ RIGHT_PINCH_POCKET_LOCAL_M
            forward = rotation @ TERMINAL_AIR_AXIS_LOCAL[0]
            if forward @ (grasp-grasps['left']) < 0.:
                forward = -forward
            eye = self.calibration.T_world_left[:3, 3].numpy()
            corrected = routing_lifted_arc_on_grasp_plane(raw_wire, eye, grasp, forward)
            tracked_span = None
            state = tracker.state
            station = tracker.grasps.get('right')
            if state is not None and station is not None and state.observed_mask[station+1:].sum() >= 3:
                tracked_span = tracker.gripped_overhang_m
            stub = measured_distal_arc(raw_wire, grasp, forward=forward, tracked_span=tracked_span,
                                      points_m=corrected if len(corrected) else None)
            mode = 'connected_stereo_arc'
            if stub is None or raw_wire.confidence < .50:
                stub = measured_distal_tip_chord(raw_wire, grasp, forward, tracked_span=tracked_span)
                mode = 'bilateral_optical_chord'
            expert.rgb_air_stub_observation = dict(
                window=window, span_m=stub, mode=mode, right_wire_center_m=grasp.tolist(),
                tip_m=None if raw_wire.tip_m is None else raw_wire.tip_m.tolist(),
                tip_confidence=raw_wire.tip_confidence, tip_source=raw_wire.tip_source,
                grip_direction=forward.tolist(), causal_ribbon_span_m=tracked_span,
            )
            if stub is not None and .058 <= stub <= .132:
                expert.rgb_air_stub_lock.observe(window, stub, station_m=expert.rgb_air_stub_station_m)
        acquiring = expert.stage in ('pickup_descend', 'pickup_retry')
        view_s = window * DT_CTRL
        if (raw_wire is not None and self.args.start_mode == 'tabletop'
                and expert.stage in ('pickup_descend', 'pickup_tactile_close', 'pickup_tactile_recenter',
                                     'pickup_micro_lift_verify', 'pickup_retry', 'pickup_raise_for_power', 'airborne_power_wrap')):
            right_site, left_site = optical_pads[:2]
            flanks = _rgb_pickup_flanks(raw_wire, right_site, (-1., 1.))
            (upstream,) = _rgb_pickup_flanks(raw_wire, left_site, (-1.,))
            expert.rgb_pickup_view = (view_s, window, flanks, upstream)
            if expert.rgb_table_pickup is not None:
                desk_right, desk_left = expert.rgb_table_pickup
                wrap_points = (routing_grasp_aligned_arc(raw_wire, self.calibration.T_world_left[:3, 3].numpy(),
                                                        right_site)
                               if expert.rgb_route1 and 'right' in grasps else raw_wire.points_m)
                target = _rgb_fk_handoff_point(right_site, desk_right, desk_left, None,
                                               material_backoff=expert.rgb_route1,
                                               backoff_m=expert.rgb_handoff_backoff_m if expert.rgb_route1 else None)
                if expert.rgb_route1 and expert.stage == 'pickup_raise_for_power' and right_site[2] >= expert.table_top_z + .090:
                    target_band = (abs(wrap_points[:, 1] - target[1]) < .014) & (
                        abs(wrap_points[:, 0] - target[0]) < .030)
                    if target_band.sum() >= 4 and np.median(wrap_points[target_band, 2]) < expert.table_top_z + .058:
                        can_reach_closer = (right_site[2] >= expert.table_top_z+.095
                                            and expert.board_spec.name == 'one_peg_one_bore')
                        minimum_backoff = .130 if can_reach_closer else .145
                        expert.rgb_handoff_backoff_m = max(minimum_backoff, expert.rgb_handoff_backoff_m-.001)
                        target = _rgb_fk_handoff_point(right_site, desk_right, desk_left, None,
                                                       material_backoff=True, backoff_m=expert.rgb_handoff_backoff_m)
                offsets = wrap_points-target
                if expert.rgb_route1:
                    valid = ((abs(offsets[:, 1]) <= .025) & (abs(offsets[:, 0]) <= .038)
                             & (wrap_points[:, 2] >= expert.table_top_z)
                             & (wrap_points[:, 2] <= right_site[2]+.012))
                else:
                    valid = ((abs(offsets[:, 1]) <= .026) & (abs(offsets[:, 0]) <= .055)
                             & (abs(offsets[:, 2]) <= .040))
                raised_arc_required = (expert.rgb_route1 and 'right' in grasps
                                       and right_site[2] >= expert.table_top_z + .060
                                       and expert.stage in ('pickup_raise_for_power', 'airborne_power_wrap'))
                if raised_arc_required:
                    # Table-height returns are not evidence about the lifted
                    # upstream arc, even if they share its horizontal corridor.
                    valid &= wrap_points[:, 2] >= expert.table_top_z + .040
                bracketed_point = None
                if raised_arc_required and valid.sum() < 4:
                    ribbon = routing_lifted_arc_on_grasp_plane(
                        raw_wire, self.calibration.T_world_left[:3, 3].numpy(),
                        right_site, desk_right-desk_left)
                    if len(ribbon):
                        backoffs = [expert.rgb_handoff_backoff_m]
                        if (expert.stage == 'pickup_raise_for_power'
                                and right_site[2] >= expert.table_top_z + .095
                                and expert.board_spec.name == 'one_peg_one_bore'):
                            backoffs.extend(v for v in (.145, .135, .130) if v < backoffs[0])
                        for index, distance in enumerate(backoffs):
                            candidate = _rgb_fk_handoff_point(
                                right_site, desk_right, desk_left, None, material_backoff=True, backoff_m=distance)
                            minimum_z = expert.table_top_z + (.050 if index else .040)
                            supported = routing_lifted_arc_support(
                                ribbon, raw_wire.segment_ids, right_site, candidate[1], minimum_z,
                                half_band_m=.026 if index else .018, bracket=bool(index))
                            if not supported.any():
                                continue
                            if index:
                                section = ribbon[supported]
                                section = section[np.argsort(section[:,1])]
                                bracketed_point = np.array([
                                    np.interp(candidate[1], section[:,1], section[:,0]),
                                    candidate[1],
                                    np.interp(candidate[1], section[:,1], section[:,2]),
                                ])
                            target = candidate
                            expert.rgb_handoff_backoff_m = distance
                            wrap_points, valid = ribbon, supported
                            offsets = wrap_points-target
                            audit = expert.rgb_pickup_audit
                            audit['wrap_grasp_plane_registrations'] = audit.get('wrap_grasp_plane_registrations', 0)+1
                            if index:
                                audit['wrap_closer_backoff_registrations'] = audit.get(
                                    'wrap_closer_backoff_registrations', 0)+1
                            break
                if valid.sum() >= 4:
                    if expert.rgb_route1 and 'right' in grasps:
                        ids, counts = np.unique(raw_wire.segment_ids[valid], return_counts=True)
                        segment = int(ids[np.argmax(counts)])
                        connected = wrap_points[raw_wire.segment_ids == segment]
                        separation = np.linalg.norm(connected - right_site, axis=1)
                        if counts.max() >= 4 and np.any(separation <= .032):
                            selection = valid & (raw_wire.segment_ids == segment)
                            expert.rgb_wrap_cradle_arc = (view_s, right_site.copy(),
                                                         wrap_points[selection].copy())
                    if expert.rgb_route1 and expert.stage == 'pickup_raise_for_power':
                        arc_valid = valid
                        if expert.board_spec.name == 'one_peg_one_bore_compact':
                            arc_valid = ((abs(offsets[:, 1]) <= .047) & (abs(offsets[:, 0]) <= .067)
                                         & (wrap_points[:, 2] >= expert.table_top_z)
                                         & (wrap_points[:, 2] <= right_site[2]+.012))
                        expert.rgb_wrap_arc = wrap_points[arc_valid].copy()
                    visual = (np.median(wrap_points[valid], axis=0) if bracketed_point is None
                              else bracketed_point)
                    if expert.rgb_route1:
                        # Refine the same registered material neighborhood used for standby and transfer.
                        visual[0] = target[0] + np.clip(visual[0]-target[0], -.008, .008)
                        visual[1] = target[1] + np.clip(visual[1]-target[1], -.008, .008)
                    expert.rgb_wrap_visual_point = visual
                    if (expert.rgb_route1 and 'right' in grasps and right_site[2] >= expert.table_top_z + .065
                            and visual[2] >= expert.table_top_z + .040):
                        offset = visual-right_site
                        old = expert.rgb_wrap_registered_offset
                        expert.rgb_wrap_registered_offset = offset if old is None else .65*old+.35*offset
                        expert.rgb_wrap_visual_s = view_s
                elif expert.rgb_route1:
                    expert.rgb_wrap_visual_point = None
        if expert.rgb_route1 and (expert.rgb_wrap_visual_s is None or view_s-expert.rgb_wrap_visual_s > .08):
            expert.rgb_wrap_visual_point = None
            expert.rgb_wrap_arc = None
        if (raw_wire is not None and self.args.start_mode == 'tabletop' and acquiring
                and (expert.stage != 'pickup_retry' or (
                    view_s >= expert.rgb_retry_view_s
                    and (not expert.rgb_route1 or expert.rgb_retry_camera_clear)))):
            from dh116.physics.routing_perception import stereo_tabletop_pickup

            target = stereo_tabletop_pickup(
                raw_wire, self.calibration.T_world_left[:3, 3].numpy(),
                expert.table_top_z + self.args.wire_radius_m,
            )
            if expert.rgb_route1:
                audit = expert.rgb_pickup_audit
                lock = expert.rgb_pickup_lock
                if target is None:
                    audit['projection_failures'] = audit.get('projection_failures', 0)+1
                elif not lock.observe(target, tick=window, confidence=raw_wire.confidence):
                    audit['consensus_pending'] = audit.get('consensus_pending', 0)+1
                else:
                    if expert.rgb_pickup_clear_pose is None:
                        expert.rgb_pickup_clear_pose = expert.stage_origin_pos[1]-expert.origin_xyz
                    expert.rgb_table_pickup = lock.sites
                    expert.rgb_table_pickup_time_s = lock.tick * DT_CTRL
                    expert.rgb_pickup_audit['tabletop_stereo_lock'] = dict(
                        window=lock.tick, time_s=expert.rgb_table_pickup_time_s, tangent=lock.tangent.tolist(),
                        right_world_m=(lock.sites[0] + expert.origin_xyz).tolist(),
                        left_world_m=(lock.sites[1] + expert.origin_xyz).tolist(),
                    )
            elif target is not None:
                history = self.pickup_samples[lane]
                if expert.stage == 'pickup_retry' and expert.rgb_table_pickup_time_s < expert.rgb_retry_view_s:
                    history.clear()
                history.append(target)
                del history[:-5]
                expert.rgb_table_pickup = np.median(history, axis=0)
                expert.rgb_table_pickup_time_s = view_s
        tracker = self.control_wires[lane]
        guarded = expert.stage in ('route_peg', 'thread_send', 'thread_bypass', 'thread_receive', 'thread_pull',
                                   'fixture_relay', 'regrasp_and_recover')
        if self.depth_head is None:
            fit = tracker.update(
                None if sample is None else sample.wire, tick=window, grasps=grasps, tip_guard=guarded,
                raw_wire=raw_wire, hand_bounds=None if optical_pads is None else optical_pads[2],
            )
        else:
            probe = self.ei_probes[lane]
            from dh116.physics.routing_perception import RoutingWireBeliefStep

            context = None if self.fusion_transition is None else self.fusion_transition[lane]
            previous = tracker.state
            forecast = None
            if self.predictor is not None and probe.locked is not None and previous is not None and context is not None:
                action, exogenous, _ = context
                measured = dict(exogenous, material=_routing_material(
                    self.args.wire_radius_m, self.depth_density, self.depth_gravity, probe.locked))
                forecast, _ = self.predictor(previous, RoutingWireBeliefStep(window, action, measured))
                if self.fgn_residual[lane] is not None:
                    forecast = forecast + self.fgn_residual[lane]
            send_frame = None
            retain_bore = expert.rgb_route1 and expert.stage in ('thread_bypass', 'thread_receive')
            if (expert.stage == 'thread_send' or retain_bore) and context is not None and optical_pads is not None:
                goal = expert._current_subgoal()
                bore = bores.get(goal['fixture_id']) if goal is not None else None
                if bore is not None and expert.ledger.left_station_m is not None:
                    station = expert._registered_send_station()
                    if station is not None:
                        send_frame = dict(right_fk=optical_pads[0],
                                          right_rotation=_quat_wxyz_to_rotmat(context[1]['wrist_rot'][1]),
                                          exit_axis=bore.frame[:,1],
                                          left_station_m=expert.ledger.left_station_m,right_station_m=station,
                                          anchor_epoch=len(expert.ledger.handoff_events)+expert.rgb_air_anchor_epoch)
                        if expert.rgb_route1:
                            verified_stub = expert.rgb_air_stub_lock.length_m
                            if verified_stub is not None and .058 <= verified_stub <= .132:
                                send_frame['verified_overhang_m'] = verified_stub
                            send_frame.update(bore_center=bore.center_m, bore_half_thickness_m=.5*bore.axial_thickness_m,
                                              bore_load_n=self.fixture_loads[lane].get(goal['fixture_id'], 0.),
                                              retain_bore=retain_bore,
                                              sliding_guide=expert.rgb_left_guide.sliding and not retain_bore,
                                              bore_radial_clearance_m=bore.inner_radius_m-self.args.wire_radius_m)
            tracker_grasps = grasps
            use_cantilever = getattr(self.args,'route1_cantilever',False)
            if (send_frame is not None and expert.rgb_route1 and not retain_bore
                    and (use_cantilever or 'right' in grasps)):
                wrist = context[1]['wrist_pos'][1]
                pivot = expert.tabletop_right_pivot
                if pivot is None:
                    pivot = expert.rgb_air_regrasp_pivot
                if pivot is None:
                    pivot = RIGHT_PINCH_POCKET_LOCAL_M if use_cantilever else expert.rgb_send_contact_pivot
                right_center = (optical_pads[0] if pivot is None else
                                wrist + send_frame['right_rotation'] @ pivot)
                send_frame['right_fk'] = right_center
                send_frame['wire_weight_per_m'] = (self.depth_density*np.pi*self.args.wire_radius_m**2
                                                   *self.depth_gravity)
                maps = getattr(self.estimator,'cantilever_maps',None)
                tips = getattr(self.estimator,'cantilever_tip_maps',None)
                send_frame.update(physics_cantilever=use_cantilever,projection=self.cantilever_projection,
                                  probability_maps=(maps[lane] if maps is not None
                                      and self.cantilever_capture_tick==(trial,window) else None),
                                  tip_maps=(tips[lane] if tips is not None
                                      and self.cantilever_capture_tick==(trial,window) else None),
                                  camera_origins=self.cantilever_camera_origins,hand_bounds=optical_pads[2])
                if 'right' in grasps:
                    tracker_grasps = {**grasps, 'right':right_center}
            measured_wire = raw_wire
            if (expert.rgb_route1 and raw_wire is not None and raw_wire.valid and not grasps
                    and expert.stage in ('pickup_descend','pickup_retry')):
                height = expert.table_top_z+self.args.wire_radius_m
                points = raw_wire.points_m.copy()
                on_table = abs(points[:, 2]-height) <= .055
                points[on_table] = project_routing_table_rays(
                    points[on_table], self.calibration.T_world_left[:3, 3].numpy(), height)
                if np.isfinite(points).all():
                    measured_wire = replace(raw_wire, points_m=points)
            fit = tracker.update(measured_wire, tick=window, grasps=tracker_grasps, forecast=forecast,
                                 ei_nm2=probe.locked, send_frame=send_frame,
                                 anchor_stable=not expert.rgb_grip_motion_inhibit)
            if expert.rgb_route1 and expert.stage == 'terminal_regrasp' and raw_wire is not None:
                tail = None if fit is None else fit.nodes_m[-8:]
                expert.rgb_terminal_arc_clear = bool(
                    tail is not None and raw_wire.valid and fit.observed_mask[-8:].sum() >= 4
                    and tail[:, 2].min() >= expert.table_top_z+.055
                    and np.max(np.linspace(tail[0, 2], tail[-1, 2], len(tail))-tail[:, 2]) <= .008
                )
            if (expert.rgb_route1 and expert.start_mode == 'airborne'
                    and expert.stage in ('route_peg', 'regrasp_and_recover') and raw_wire is not None):
                tail = None if fit is None else fit.nodes_m[-9:]
                arc_clear = bool(tail is not None and raw_wire.valid and fit.observed_mask[-9:].sum() >= 4
                                 and tail[:, 2].min() >= expert.table_top_z+.055
                                 and np.linalg.norm(tail[-1]-tail[0]) >= .095
                                 and np.max(np.linspace(tail[0, 2],tail[-1, 2],len(tail))-tail[:, 2]) <= .008)
                expert.rgb_air_arc_evidence = (window*DT_CTRL, arc_clear)
            if fit is not None and context is not None:
                if forecast is not None and tracker.fgn_prior_accepted and fit.observed_mask.any():
                    residual = np.zeros_like(fit.nodes_m)
                    mask = fit.observed_mask
                    residual[mask] = np.clip(fit.nodes_m[mask]-forecast[mask], -.003, .003)
                    previous_residual = self.fgn_residual[lane]
                    self.fgn_residual[lane] = .10*residual if previous_residual is None else .9*previous_residual+.1*residual
                _, _, vertical_loads = context
                right_index = tracker.grasps.get('right')
                left_index = tracker.grasps.get('left')
                distal_contact = left_index is not None and right_index is not None and left_index >= right_index-2
                anchors = (grasps['left'],grasps['right']) if {'left','right'} <= grasps.keys() else None
                end_tangents = None
                if expert.rgb_route1 and expert.start_mode == 'airborne' and anchors is not None:
                    exogenous = context[1]
                    wrists = exogenous['wrist_pos']
                    rotations = [_quat_wxyz_to_rotmat(q) for q in exogenous['wrist_rot']]
                    # Mechanical palm and pinch-pocket calibration, shared
                    # with hand placement. No simulator rod state is used.
                    anchors = (wrists[0]+rotations[0]@LEFT_POWER_POCKET_LOCAL_M,
                               wrists[1]+rotations[1]@RIGHT_PINCH_POCKET_LOCAL_M)
                    end_tangents = (rotations[0][:,0], rotations[1]@TERMINAL_AIR_AXIS_LOCAL[0])
                locked_ei = probe.observe(
                    fit, right_index, None if vertical_loads is None else vertical_loads[1],
                    tick=window, other_grasp=distal_contact,left_index=left_index,
                    vertical_loads_n=vertical_loads, optical_wire=raw_wire, anchors_m=anchors,
                    end_tangents_xyz=end_tangents,
                    fixture_loaded=expert.rgb_route1 and any(
                        force > .04 for force in self.fixture_loads[lane].values()),
                )
                expert.rgb_ei_audit = {
                    'status': probe.reason, 'initial_ei': probe.initial, 'ei_nm2': locked_ei,
                    'lock_tick': probe.lock_tick, 'identification_ms': probe.lock_ms,
                    'support_mode':probe.mode,'optical_measurement':probe.last_measurement,
                }
                expert.rgb_ei_nm2 = locked_ei
                if locked_ei is not None:
                    expert.soft_wire_lift_m = soft_wire_working_lift_m(
                        (locked_ei/(self.depth_density*self.depth_gravity))**(1/3),
                        reference_lg_m=(.009/(self.depth_density*self.depth_gravity))**(1/3),
                    )
        if fit is None:
            return None
        return SimpleNamespace(wire_nodes_m=fit.nodes_m, wire_velocity_m_s=fit.velocities_m_s, bores=bores,
                               pegs=pegs, peg_axis=peg_axis, tip_m=fit.tip_m, fresh=sample is not None,
                               visible_fraction=float(fit.observed_mask.mean()), tip_gate=tracker.tip_gate,
                               gripped_overhang_m=tracker.gripped_overhang_m,
                               tip_reacquisitions=tracker.tip_reacquisitions,
                        cantilever_fit_ms=getattr(tracker,'cantilever_fit_ms',None),
                               ribbon_depth_authority=getattr(tracker, 'ribbon_depth_authority', None),
                               fusion_solve_ms=getattr(tracker, 'last_solver_ms', None),
                               optical_bias_m=getattr(tracker, 'bias', None),
                               common_camera_bias_m=alignment.depth_bias_m,
                               fixture_contact_offsets_m={name: offset.tolist()
                                                          for name, offset in alignment.fixture_offsets.items()},
                               fgn_prediction_m=forecast if self.depth_head is not None else None,
                               fgn_prior_accepted=getattr(tracker, 'fgn_prior_accepted', None),
                               fgn_prior_innovation_mm=getattr(tracker, 'fgn_prior_innovation_mm', None),
                               fusion_grasp_indices=getattr(tracker, 'grasps', None),
                               visual_partial=(not fit.observed_mask.all() or not fit.tip_accepted or not bores or not pegs))

    def _capture_rgb(self, trial, window, runtime, nodes_world, link_poses_world):
        from pxr import Vt
        from dh116.env.cameras import rod_preview_mesh

        step = self.sim.current_time_step_index
        sdk_time = float(self.sim.current_time)
        run_steps = step - self.checkpoint_step
        physical_time = sdk_time - self.checkpoint_time
        solver_time, rod_ticks = runtime.snapshot_clock(physics_step=step)
        if self.meshes is None:
            self.meshes = _routing_wire_views(
                self.sim.stage, nodes_world, self.args.wire_radius_m, self.path, self.material, sides=self.tube_sides,
            )
        else:
            for mesh, nodes in zip(self.meshes, nodes_world, strict=True):
                points, _ = rod_preview_mesh(nodes, self.args.wire_radius_m, sides=self.tube_sides)
                mesh.Set(Vt.Vec3fArray.FromNumpy(points))
        self.rows = []
        for i, (wire, poses) in enumerate(zip(nodes_world, link_poses_world, strict=True)):
            SHA = hashlib.sha256(wire.tobytes() + poses.tobytes()).hexdigest()
            episode = f'{self.run_uuid}:{i}:{trial + 1}'
            self.rows.append(dict(
                run_uuid=self.run_uuid, env_id=i, episode_uid=episode, reset_id=trial,
                policy_tick=window, physics_tick_start=step, physics_tick_end=step,
                rod_step=run_steps * ROD_SUBSTEPS, state_sha256=SHA, simulation_timestamp=physical_time,
                calibration_sha256=self.calibration.sha256, sdk_step=step, sdk_timestamp_s=sdk_time,
                rod_tick=rod_ticks[i], solver_time_s=solver_time, material_reference_uid=episode,
                rod_uid=f'{self.run_uuid}:{i}',
            ))
        before_capture = perf_counter()
        packet = self.capture_pair.capture()
        self.native_capture_ms.append(1000.*(perf_counter()-before_capture))
        if runtime.snapshot_clock(physics_step=step) != (solver_time, rod_ticks):
            raise RuntimeError('owned rod clock changed during stereo render')
        if packet['source_scope'] != 'native_tiled_reader':
            raise RuntimeError('routing stereo requires a native RGB source')
        return packet, step, physical_time

    def _fixture_occlusions(self, estimate, link_poses_world, lane):
        from dh116.physics.routing_perception import stereo_landmarks_occluded

        eyes = np.stack([t[:3, 3].numpy()
                         for t in (self.calibration.T_world_left, self.calibration.T_world_right)])
        links = link_poses_world[..., :3].reshape(-1, 3) - np.asarray(self.origins[lane])
        detected = {b.slot for b in estimate.bores if b.valid and stereo_landmarks_occluded(b.center_m, links, eyes)}
        peg = estimate.peg
        if peg is not None and peg.valid and stereo_landmarks_occluded(
            np.vstack((peg.endpoints_m, peg.center_m)), links, eyes,
        ):
            detected.add(None)
        return detected

    def fixture_scan_sample(self, trial, index, runtime, nodes_world, link_poses, scans, archive,
                            audit_temporal=None, *, airborne_grasps=None):
        import torch

        packet, step, timestamp = self._capture_rgb(trial, 0, runtime, nodes_world, link_poses)
        left, right = (packet[f'{eye}_rgb'].mul(255.).round().to(torch.uint8) for eye in ('left', 'right'))
        raw = self.estimator.estimate(left, right)
        enhanced = None
        if (self.dataset_rig_profile is not None and index >= 20
                and any(not scans[lane].supports_bore(bore)
                        for lane, estimate in enumerate(raw) for bore in estimate.bores)):
            # A modest pair-shared exposure increase recovers contrast in the
            # edge-on rim. Keep raw RGB for the dense scan and the sealed archive.
            def increase_exposure(rgb):
                return rgb.float().mul_(1.15).round_().clamp_(0, 255).to(torch.uint8)

            enhanced = self.estimator.estimate(increase_exposure(left), increase_exposure(right))
        rows = []
        for lane, (estimate, scan) in enumerate(zip(raw, scans, strict=True)):
            observation_audit = None
            if audit_temporal is not None:
                filtered = audit_temporal[lane].update(estimate, timestamp_s=timestamp, trial=trial)

                def centers(value):
                    peg = value.peg
                    return dict(peg=peg.center_m.tolist() if peg is not None and peg.valid else None,
                                bores={bore.slot: bore.center_m.tolist() for bore in value.bores if bore.valid})

                observation_audit = {'raw_optical': centers(estimate), 'temporal_filter': centers(filtered)}
                from dh116.physics.routing_perception import (
                    audit_routing_stereo, project_routing_table_rays, routing_airborne_scan_tip,
                )

                # Score only. Neither the support-plane projection nor the
                # estimator reads the simulator reference below.
                truth = nodes_world[lane]-self.origins[lane]
                raw_wire = estimate.wire
                observation_audit['wire_raw'] = audit_routing_stereo(
                    replace(estimate, bores=()), wire_truth_m=truth, bore_truth_by_slot={})['wire']
                if airborne_grasps is not None:
                    left_grasp, right_grasp = airborne_grasps[lane]
                    forward = right_grasp - left_grasp
                    ordered_wire = routing_airborne_scan_tip(raw_wire, right_grasp-self.origins[lane], forward)
                    observation_audit['wire_airborne_ordered'] = audit_routing_stereo(
                        replace(estimate, wire=ordered_wire, bores=()), wire_truth_m=truth,
                        bore_truth_by_slot={})['wire']
                if self.args.start_mode == 'tabletop' and raw_wire.valid:
                    eye = self.calibration.T_world_left[:3, 3].numpy()
                    # The task table datum is calibrated, like the controller's pickup plane.
                    height = .300 + self.args.wire_radius_m
                    points = raw_wire.points_m.copy()
                    supported = abs(points[:, 2]-height) <= .055
                    points[supported] = project_routing_table_rays(points[supported], eye, height)
                    tip = raw_wire.tip_m
                    if raw_wire.tip_valid and abs(tip[2]-height) <= .055:
                        tip = project_routing_table_rays(tip[None], eye, height)[0]
                    if np.isfinite(points).all() and (tip is None or np.isfinite(tip).all()):
                        projected = replace(estimate, wire=replace(raw_wire, points_m=points, tip_m=tip), bores=())
                        observation_audit['wire_table_plane'] = audit_routing_stereo(
                            projected, wire_truth_m=truth, bore_truth_by_slot={})['wire']
            plane_diagnostic = None
            gain_recovered = ()
            rim_supported = []
            if enhanced is not None:
                bores = scan.prefer_supported_bores(estimate.bores, enhanced[lane].bores)
                gain_recovered = tuple(new.slot for old,new in zip(estimate.bores,bores,strict=True) if new is not old)
                estimate = replace(estimate, bores=bores)
            occluded = self._fixture_occlusions(estimate, link_poses[lane], lane)
            if self.depth_head is None:
                scan.observe(estimate, occluded_fixtures=occluded)
            else:
                scan.observe(estimate if scan.fuse_peg_transverse else replace(estimate, peg=None),
                             occluded_fixtures=occluded)
                from dh116.physics.routing_perception import (
                    _RectifiedPair, refine_routing_bore_rim, routing_depth_fixture_cloud,
                )

                dense_tick = index in (0, 3, 7, 11, 15, 19)
                refine_tick = self.studio_sha256 is not None and len(self.board.bores) == 1
                if dense_tick or refine_tick:
                    images = np.stack((left[lane].cpu().numpy(), right[lane].cpu().numpy()))
                    if refine_tick:
                        pair = _RectifiedPair(self.calibration)
                        gray = tuple(image.astype(np.float32) / 255. for image in images[:, 1])
                        for bore in estimate.bores:
                            if bore.slot not in occluded and scan.supports_bore(bore):
                                center = refine_routing_bore_rim(pair, gray, bore.center_m)
                                if center is not None:
                                    scan.observe_bore_rim(bore, center)
                                    rim_supported.append(bore.slot)
                if dense_tick:
                    hands = link_poses[lane, :, :, :3] - self.origins[lane]
                    bounds = np.stack((hands.min(axis=1)-.020,hands.max(axis=1)+.020),axis=1)
                    plane_diagnostic = {} if self.studio_sha256 is not None else None
                    scan.observe_cloud(routing_depth_fixture_cloud(
                        images, self.depth_head, self.calibration, self.workspace_m,
                    ), max_pegs=len(self.board.pegs), max_peg_length_m=.140 if self.compact else .340,
                       hand_bounds=bounds, camera_origin=self.calibration.T_world_left[:3,3].numpy(),
                       visible_face=self.studio_sha256 is not None, plane_diagnostic=plane_diagnostic,
                       bore_centers=[
                        b.center_m for b in estimate.bores if b.valid and b.center_m is not None and b.slot not in occluded
                    ])
            rows.append({
                'lane': lane, 'sdk_step': step, 'time_s': timestamp,
                'camera_clock': packet['render_timing']['raw_left_clock'],
                'occluded': sorted('peg_0' if slot is None else slot for slot in occluded),
                'peg_visible': bool(estimate.peg is not None and estimate.peg.valid),
                'bore_visible': [b.slot for b in estimate.bores if b.valid],
                'bore_support_from_exposure_gain': [slot for slot in gain_recovered if slot not in occluded],
                'dense_cylinders': len(scan.dense_frames[-1]) if scan.dense_frames else None,
                'front_plane_fit': plane_diagnostic,
                'bilateral_bore_rim_supported': rim_supported,
                **({'fixture_observations': observation_audit} if observation_audit is not None else {}),
            })
        if index == 0:
            from PIL import Image

            for lane in range(len(scans)):
                rgb = np.concatenate([eye[lane].permute(1, 2, 0).cpu().numpy() for eye in (left, right)], axis=1)
                Image.fromarray(rgb).save(self.output_dir / f'fixture_scan_trial{trial}_lane{lane}.png')
        if archive is not None:
            archive.append(np.stack([eye.cpu().numpy() for eye in (left, right)], axis=1))
        return rows

    def seal_fixture_scan(self, trial, scans, frames, park_poses):
        locks = tuple(scan.seal() for scan in scans)
        self.fixture_scan_locks[trial] = locks
        # Evaluate the sealed observation only. These fields are never read by control.
        actual_bores = {slot.slot: slot.bore for slot in self.board.bores}
        actual_peg = self.board.pegs[0] if self.board.pegs else None
        for pair in frames:
            for frame in pair:
                observations = frame.get('fixture_observations') or {}
                for field_name in ('raw_optical', 'temporal_filter'):
                    if field_name not in observations:
                        continue
                    observed = observations[field_name]
                    observed['peg_error_mm'] = (None if observed['peg'] is None or actual_peg is None else
                        float(1000. * np.linalg.norm(np.asarray(observed['peg']) - actual_peg.center_m)))
                    observed['bore_error_mm_by_slot'] = {
                        slot: float(1000. * np.linalg.norm(np.asarray(center) - actual_bores[slot].center_m))
                        for slot, center in observed['bores'].items()
                    }
        lanes = []
        for lane, (lock, scan) in enumerate(zip(locks, scans, strict=True)):
            peg, bores = lock.peg, lock.bores
            pegs_ready = lock.pegs_ready(len(self.board.pegs), require_dense=self.depth_head is not None)
            lanes.append({
                'lane': lane, 'ready': pegs_ready and len(bores) == len(scan.bore_slots),
                'accepted_peg_samples': len(scan.samples[None]),
                'accepted_bore_samples': {slot: len(scan.samples[slot]) for slot in scan.bore_slots},
                'peg': None if peg is None else peg.as_dict(),
                'dense_pegs': [p.as_dict() for p in lock.dense_pegs],
                'board_front_x_m': lock.board_front_x_m,
                'bores': [b.as_dict() for b in bores],
                'peg_error_mm': None if peg is None or actual_peg is None else 1000. * float(np.linalg.norm(peg.center_m - actual_peg.center_m)),
                'peg_xyz_error_mm': None if peg is None or actual_peg is None else (
                    1000. * (peg.center_m - actual_peg.center_m)).tolist(),
                'bore_center_error_mm_by_slot': {b.slot: 1000. * float(np.linalg.norm(
                    b.center_m - actual_bores[b.slot].center_m)) for b in bores},
                'bore_xyz_error_mm_by_slot': {b.slot: (
                    1000. * (b.center_m - actual_bores[b.slot].center_m)).tolist() for b in bores},
            })
        self.fixture_scan_reports.append({
            'trial': trial, 'source': 'native_tiled_reader:RGB+calibration',
            'ground_truth_fallback_windows': 0, 'parked_root_xyz_by_lane': park_poses.tolist(),
            'frames': frames, 'lanes': lanes, 'frames_per_lane': len(frames),
            'bore_axis_scope': 'calibrated mount direction aggregated with the optical center estimates',
            'reference_scope': 'simulator fixture coordinates used only after scan lock for diagnostics',
        })
        return locks

    def capture(self, trial, window, runtime, nodes_world, link_poses_world, experts, grasps=None, optical_pads=None):
        packet, step, physical_time = self._capture_rgb(trial, window, runtime, nodes_world, link_poses_world)
        timings = packet['render_timing']
        if self.dataset_profile:
            self._record_dataset(packet, trial, window, nodes_world, experts)
            return None
        if self.hero:
            recording = self.wants_recording_frame(trial, window)
            if recording or self.render_preview is None:
                rgb = packet['left_rgb'][0].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                if recording:
                    self.realistic_clip.write(rgb)
            if self.render_preview is None:
                from PIL import Image

                filename = ('realistic_preview_compact.png' if self.board.name == 'one_peg_one_bore_compact'
                            else 'realistic_preview.png')
                path = self.output_dir / filename
                with path.open('xb') as stream:
                    Image.fromarray(rgb).save(stream, format='PNG')
                self.render_preview = {
                    'mode': 'render_only', 'profile': 'realistic', 'filename': path.name,
                    'sha256': file_sha256(path), 'source_scope': packet['source_scope'], 'hdri': False,
                    'lane': 0, 'sdk_step': step, 'simulation_timestamp': physical_time,
                    'clock': timings['raw_left_clock'], 'resolution_px': [rgb.shape[1], rgb.shape[0]],
                    'focal_length_equivalent_mm': 42., 'tonemap': 'ACES',
                    'render_settings': self.render_settings,
                }
            return [(None, None, None, None) for _ in experts]
        if trial == 0 and window == 0:
            from PIL import Image

            for side in ('left', 'right'):
                rgb = packet[f'{side}_rgb'][0].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                Image.fromarray(rgb).save(self.output_dir / f'stereo_reset_{side}.png')
        fusion_started = perf_counter()
        if getattr(self, 'markerless_sha256', None) is not None:
            import torch

            left, right = (packet[f'{name}_rgb'].mul(255.).round().to(torch.uint8) for name in ('left', 'right'))
        else:
            left, right = packet['left_rgb'], packet['right_rgb']
        self.estimator.capture_cantilever_maps = getattr(self.args,'route1_cantilever',False) and any(
            expert.rgb_route1 and expert.stage=='thread_send' and not expert.done for expert in experts)
        self.estimator.cantilever_maps = self.estimator.cantilever_tip_maps = None
        raw_samples = self.estimator.estimate(left, right)
        self.cantilever_capture_tick = (trial,window)
        lane = self.stereo_evidence_lane
        if self.stereo_evidence is not None and not experts[lane].done:
            identity = self.rows[lane]
            main = None
            main_frame_number = None
            if self.studio_main is not None:
                clock = self.studio_main.read_clock()
                if clock == timings['raw_left_clock']:
                    scene_frame = self.studio_main.read()
                    if scene_frame is not None and scene_frame['raw_clock'] == clock:
                        main = scene_frame['rgb'][0]
                        main_frame_number = clock['render_frame_number']
            self.stereo_evidence.submit(left[lane], right[lane], dict(
                trial=trial, lane=lane, policy_tick=window, sdk_step=step,
                capture_id=timings['capture_id'], calibration_sha256=packet['calibration_sha256'],
                sim_time_s=physical_time, stage=experts[lane].stage,
                state_sha256=identity['state_sha256'], episode_uid=identity['episode_uid'],
                studio_sha256=self.studio_sha256, main_render_frame_number=main_frame_number,
                stereo_render_frame_number=timings['raw_left_clock']['render_frame_number'],
            ), main=main)
        fused_samples = []
        occlusions = []
        locked = self.fixture_scan_locks.get(trial)
        for lane, (temporal, raw, expert) in enumerate(zip(self.temporal, raw_samples, experts, strict=True)):
            masked = self._fixture_occlusions(raw, link_poses_world[lane], lane) if self.rgb_control and not expert.done else ()
            occlusions.append(masked)
            estimate = (temporal.update(raw, timestamp_s=physical_time, trial=trial, occluded_fixtures=masked)
                        if not expert.done else raw)
            if locked is not None:
                estimate = replace(estimate, bores=locked[lane].bores, peg=locked[lane].peg)
            fused_samples.append(estimate)
        fused_samples = tuple(fused_samples)
        if self.args.routing_policy == 'stereo' or self.args.collect_stereo_skills:
            self.skill_frame = (packet['left_rgb'], packet['right_rgb'], fused_samples)
        self.rgb_to_3d_times.append((perf_counter() - fusion_started) * 1000.)
        if self.rgb_control:
            for lane, expert in enumerate(experts):
                key = (trial, lane, expert.stage)
                if (not expert.done and key not in self.rgb_keyframes and expert.stage in
                        ('pickup_descend', 'airborne_power_wrap', 'terminal_regrasp', 'route_peg',
                         'thread_send', 'thread_bypass', 'thread_receive', 'thread_pull')):
                    self.rgb_keyframes[key] = np.stack([
                        eye[lane, :, ::2, ::2].permute(1, 2, 0).cpu().numpy() for eye in (left, right)
                    ])
        samples = [None] * len(experts)
        for lane, (raw, sample, expert) in enumerate(zip(raw_samples, fused_samples, experts, strict=True)):
            if expert.done:
                continue
            observation, record = self._observe(sample, raw, nodes_world[lane] - self.origins[lane], expert)
            record['wrist_occluded_fixtures'] = sorted('peg_0' if slot is None else slot for slot in occlusions[lane])
            for bore in sample.bores:
                if bore.validation == 'locked':
                    self.bore_lock_windows.setdefault(f'{trial}:{lane}:{bore.slot}', window)
            nodes, bores, tip, source = _routing_control_source(
                self.args.perception_mode, observation, len(nodes_world[lane]), expert.bores_by_id,
                stage=expert.stage,
            )
            pegs = None
            if sample.peg is not None:
                self.optical_peg_axes[lane] = sample.peg.axis_xyz if sample.peg.valid else None
                if sample.peg.valid:
                    self.valid_peg_count += 1
                if sample.peg.temporal_samples:
                    self.peg_lock_windows.setdefault(f'{trial}:{lane}:peg_0', window)
                if self.args.perception_mode == 'stereo_closed_loop' and expert.stage in (
                    'whole_wire_lift', 'route_peg', 'thread_send', 'thread_bypass', 'thread_receive', 'thread_pull',
                ) and observation.pegs.keys() == expert.pegs_by_id.keys() and observation.pegs:
                    pegs = observation.pegs
                    if source == 'ground_truth_fallback':
                        source = 'stereo_partial'
            if self.rgb_control:
                samples[lane] = self._control_frame(
                    trial, window, lane, sample, grasps[lane], expert, raw_wire=raw.wire,
                    optical_pads=optical_pads[lane],
                )
            else:
                samples[lane] = (nodes, bores, tip, pegs)
                self.control_sources[source] += 1
            used_visual = {'centerline': nodes is not None, 'bore': bores is not None,
                           'tip_only': tip is not None, 'peg': pegs is not None}
            for signal, used in used_visual.items():
                self.visual_signal_frames[signal] += int(used)
            if not self.rgb_control:
                record.update(control_source=source, visual_inputs=used_visual)
            self.audit_file.write(json.dumps({
                'trial': trial, 'env': lane, 'window': window, 'sdk_step': step,
                'physical_time_s': physical_time, 'clock': timings['raw_left_clock'],
                'state_sha256': self.rows[lane]['state_sha256'], 'stage': experts[lane].stage, **record,
            }, sort_keys=True, allow_nan=False) + '\n')
        return samples

    def _observe(self, estimate, raw, truth_nodes, expert):
        from dh116.physics.routing_perception import audit_routing_stereo

        if estimate.calibration_sha256 != self.calibration.sha256:
            raise ValueError('routing stereo estimate used a different calibration')
        truth = dict(wire_truth_m=truth_nodes, bore_truth_by_slot=expert.bores_by_id)
        report = audit_routing_stereo(estimate, **truth)
        raw_report = audit_routing_stereo(raw, **truth)
        for optics, audit in ((estimate, report), (raw, raw_report)):
            for bore in optics.bores:
                if bore.valid and bore.axial_thickness_m is not None:
                    audit['bores'][bore.slot]['thickness_error_mm'] = 1000. * abs(
                        bore.axial_thickness_m - expert.bores_by_id[bore.slot].axial_thickness_m
                    )
            if optics.peg is not None and optics.peg.valid:
                peg = expert.pegs_by_id['peg_0']
                audit['peg_0'] = {
                    'center_error_mm': 1000. * float(np.linalg.norm(optics.peg.center_m - peg.center_m)),
                    'length_error_mm': 1000. * abs(optics.peg.length_m - 2. * peg.half_length_m),
                    'axis_error_deg': float(np.degrees(np.arccos(np.clip(optics.peg.axis_xyz[0], -1., 1.)))),
                }
        self.active_sample_count += 1
        wire = estimate.wire
        self.valid_wire_count += int(wire.valid)
        self.valid_tip_count += int(wire.tip_valid)
        self.valid_bore_count += int(all(bore.valid for bore in estimate.bores))
        self.bore_frames['raw'] += int(all(bore.valid for bore in raw.bores))
        self.bore_frames['raw_usable'] += int(len(self._bore_geometry(raw, expert)) == len(raw.bores))
        self.bore_frames['latched'] += int(bool(estimate.bores) and all(
            bore.temporal_samples > 0 for bore in estimate.bores
        ))
        tip_source = wire.tip_source if wire.tip_valid else 'unavailable'
        self.tip_sources[tip_source] = self.tip_sources.get(tip_source, 0) + 1
        if wire.tip_rejection is not None:
            self.tip_rejections[wire.tip_rejection] = self.tip_rejections.get(wire.tip_rejection, 0) + 1
        for prefix, reference in (('', report), ('raw/', raw_report)):
            for group, values in (('wire', reference['wire']), *reference['bores'].items(),
                                  ('peg_0', reference.get('peg_0', {}))):
                for key, value in values.items():
                    if value is not None:
                        self.audit_metrics.setdefault(f'{prefix}{group}/{key}', []).append(value)
        for bore, prior in zip(estimate.bores, self.grid_priors, strict=True):
            if bore.grid_cell is not None:
                self.grid_counts['fitted'] += 1
                expected = np.rint(
                    np.asarray(prior.grid_axes_xyz) @ (
                        np.asarray(expert.bores_by_id[bore.slot].center_m) - prior.grid_origin_m
                    ) / prior.grid_spacing_m
                )
                self.grid_counts['correct'] += int(np.array_equal(expected, bore.grid_cell))
        nodes = None
        if (not self.rgb_control and wire.reason == 'ok' and wire.tip_valid and wire.tip_source != 'predicted'
                and wire.confidence >= 0.75 and len(wire.points_m) >= 2
                and 0.90 * self.args.wire_length_m <= wire.visible_length_m <= 1.10 * self.args.wire_length_m):
            points = wire.points_m.copy()
            points[-1] = wire.tip_m
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            if np.all(np.diff(arc) > 0.0):
                stations = np.linspace(0., arc[-1], len(truth_nodes))
                nodes = np.column_stack([np.interp(stations, arc, coords) for coords in points.T])
        bores = self._bore_geometry(estimate, expert)
        self.bore_frames['usable'] += int(len(bores) == len(estimate.bores))
        confidence = wire.confidence if wire.tip_confidence is None else wire.tip_confidence
        tip = wire.tip_m if wire.tip_valid and not wire.fov_clipped and confidence >= 0.65 else None
        pegs = {}
        if estimate.peg is not None and estimate.peg.valid:
            pegs['peg_0'] = PegSpec(
                'peg_0', tuple(estimate.peg.center_m), radius_m=0.015, half_length_m=.5 * estimate.peg.length_m,
            )
        return SimpleNamespace(wire_nodes_m=nodes, bores=bores, tip_m=tip, pegs=pegs), {
            'observation': estimate.as_dict(), 'physical_reference_error': report,
            'raw_bore_observations': [bore.as_dict() for bore in raw.bores],
            'raw_tip': {'valid': raw.wire.tip_valid, 'tip_m': None if raw.wire.tip_m is None else raw.wire.tip_m.tolist()},
            'raw_physical_reference_error': raw_report,
        }

    @staticmethod
    def _bore_geometry(estimate, expert, *, markerless=False):
        return {
            bore.slot: replace(expert.bores_by_id[bore.slot], center_m=tuple(bore.center_m),
                               axis_xyz=tuple(bore.axis_xyz), **(
                                   {'axial_thickness_m': float(np.clip(bore.axial_thickness_m, .004, .012))}
                                   if bore.axial_thickness_m is not None else {}
                               ))
            for bore in estimate.bores if bore.valid and bore.confidence >= 0.60
            and (bore.grid_cell is not None or bore.axial_thickness_m is not None
                 or (markerless and bore.validation in ('provisional', 'locked')))
        }

    def _record_dataset(self, packet, trial, window, nodes_world, experts):
        from dh116.env.cameras import measure_rectified_framing

        rgb = np.stack([packet[f'{side}_rgb'].mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                        for side in ('left', 'right')], axis=1)
        intrinsics = np.stack([np.asarray(packet[f'K_{side}'].cpu()) for side in ('left', 'right')], axis=1)
        transforms = np.stack([np.asarray(packet[f'T_world_{side}'].cpu()) for side in ('left', 'right')], axis=1).copy()
        transforms[:, :, :3, 3] -= np.asarray(self.origins)[:, None, :]
        depth = (np.stack([packet[f'{side}_depth_m'].cpu().numpy() for side in ('left', 'right')], axis=1)
                 if 'left_depth_m' in packet else None)
        peg, bore = self.board.pegs[0], self.board.bores[0].bore
        peg_base = np.asarray(peg.center_m) - np.array([peg.half_length_m, 0., 0.])
        peg_tip = np.asarray(peg.center_m) + np.array([peg.half_length_m, 0., 0.])
        bore_delta = bore.axial_thickness_m * .5 * bore.frame[:, 1]
        for lane, expert in enumerate(experts):
            if expert.done:
                continue
            wire = nodes_world[lane] - self.origins[lane]
            landmarks = np.stack((wire[-1], peg_base, peg_tip,
                                  np.asarray(bore.center_m) - bore_delta, np.asarray(bore.center_m) + bore_delta))
            name = f'view_{self.dataset_size:08d}.npz'
            path = self.dataset_path / name
            with path.open('xb') as stream:
                np.savez(stream, rgb=rgb[lane], wire_world=wire, landmarks_world=landmarks,
                         K=intrinsics[lane], T_world_optical=transforms[lane],
                         radius_m=np.float64(self.args.wire_radius_m),
                         **({'depth_m': depth[lane]} if depth is not None else {}))
            identity = self.rows[lane]
            timing = packet['render_timing']
            row = {
                'file': name, 'sha256': file_sha256(path), 'trial': trial, 'lane': lane,
                'window': window, 'stage': expert.stage, 'trajectory_group': identity['episode_uid'],
                'state_sha256': identity['state_sha256'], 'sdk_step': identity['sdk_step'],
                'render_frame': timing['capture_id'], 'physical_time_s': timing['physical_timestamp_s'],
            }
            if self.dataset_rig_profile is not None:
                row['framing'] = {
                    name: measure_rectified_framing(
                        points, intrinsics[lane], transforms[lane],
                        width=self.calibration.width, height=self.calibration.height,
                    )
                    for name, points in (('wire', wire), ('fixtures', landmarks[1:]))
                }
            self.dataset_journal.write(json.dumps(row, allow_nan=False, sort_keys=True) + '\n')
            self.dataset_journal.flush()
            self.dataset_size += 1
            self.dataset_stages[expert.stage] = self.dataset_stages.get(expert.stage, 0) + 1

    def wants_dataset_frame(self, window, experts):
        return self.dataset_profile and any(not expert.done for expert in experts) and (
            window % self.args.stereo_dlo_stride == 0
            or (window == 0)
        )

    def wants_recording_frame(self, trial, window):
        return self.realistic_clip is not None and self.realistic_clip.wants_frame(trial, window)

    def summary(self):
        from dh116.rl.routing_mpc import RoutingPolicyMetrics

        if self.dataset_profile:
            manifest = {
                **self.dataset_manifest, 'frames': self.dataset_size, 'stage_counts': self.dataset_stages,
                'frames_sha256': file_sha256(self.dataset_path / 'frames.jsonl'),
            }
            write_new(self.dataset_path / 'manifest.json', manifest)
            return {'mode': 'native_stereo_dataset', 'frames': self.dataset_size,
                    'manifest_sha256': file_sha256(self.dataset_path / 'manifest.json')}
        if self.hero:
            if self.realistic_clip is not None:
                self.render_preview['recording'] = self.realistic_clip.finish()
            return self.render_preview
        self.audit_file.flush()
        metrics = {
            key: {'count': len(values), 'median': float(np.median(values)), 'p95': float(np.percentile(values, 95))}
            for key, values in sorted(self.audit_metrics.items()) if values
        }
        total = self.active_sample_count
        windows = sum(self.control_sources.values())
        keyframe_path = self.output_dir / 'stereo_control_keyframes.npz'
        if self.rgb_control:
            self.control_journal.flush()
            if self.rgb_keyframes and not keyframe_path.exists():
                with keyframe_path.open('xb') as stream:
                    np.savez_compressed(stream, **{
                        f'trial{trial}_lane{lane}_{phase}': pair
                        for (trial, lane, phase), pair in self.rgb_keyframes.items()
                    })
        return {
            'mode': self.args.perception_mode,
            'fallback': 'hold_then_stop' if self.rgb_control else 'simulation_ground_truth',
            'calibration': self.calibration.to_dict(), 'calibration_sha256': self.calibration.sha256,
            **({'stereo_evidence': self.stereo_evidence.finish()} if self.stereo_evidence is not None else {}),
            'student_config_sha256': self.student_calibration_sha256, 'frames_sha256': file_sha256(self.per_frame_path),
            'workspace_bounds_m': self.workspace_m,
            'lane_frames': total, 'valid_wire_frames': self.valid_wire_count, 'valid_bore_frames': self.valid_bore_count,
            'valid_tip_frames': self.valid_tip_count,
            **({'valid_peg_frames': self.valid_peg_count, 'peg_lock_windows': self.peg_lock_windows}
               if self.compact else {}),
            'valid_wire_fraction': self.valid_wire_count / max(total, 1),
            'valid_tip_fraction': self.valid_tip_count / max(total, 1),
            'bore_miss_fraction': 1.0 - self.valid_bore_count / max(total, 1),
            'raw_bore_miss_fraction': 1.0 - self.bore_frames['raw'] / max(total, 1),
            'raw_usable_bore_miss_fraction': 1.0 - self.bore_frames['raw_usable'] / max(total, 1),
            'usable_bore_miss_fraction': 1.0 - self.bore_frames['usable'] / max(total, 1),
            'latched_bore_frames': self.bore_frames['latched'],
            'bore_first_lock_window_by_trial_lane_slot': self.bore_lock_windows,
            'tip_source_frames': self.tip_sources,
            'tip_rejected_measurements': self.tip_rejections,
            'grid_cell_frames': self.grid_counts,
            'grid_identification_fraction': self.grid_counts['correct'] / max(total, 1),
            'control_sources': self.control_sources,
            'control_window_count': windows,
            'rgb_to_3d_ms': RoutingPolicyMetrics._percentiles(self.rgb_to_3d_times),
            'render_and_reconstruction_ms': RoutingPolicyMetrics._percentiles(self.capture_times),
            'observation_to_command_window_ms': RoutingPolicyMetrics._percentiles(self.command_times),
            'appearance': self.appearance,
            'studio_sha256': self.studio_sha256,
            'studio_renderer': self.studio_renderer,
            'studio_dressing': (self.dataset_visuals if self.studio_sha256 is not None else None),
            'native_capture_ms': RoutingPolicyMetrics._percentiles(self.native_capture_ms),
            'native_pairs_per_s': (1000. / float(np.mean(self.native_capture_ms))
                                   if self.native_capture_ms else None),
            'clear_view_fixture_scan': self.fixture_scan_reports,
            'keyframes': ({'filename': keyframe_path.name, 'sha256': file_sha256(keyframe_path)}
                          if keyframe_path.exists() else None),
            'stereo_checkpoint_sha256': getattr(self, 'markerless_sha256', None),
            **({'routing_depth_checkpoint_sha256': file_sha256(self.depth_profile),
                'fusion': 'native_rgb_depth_banded_fk_with_measured_ei'} if self.depth_profile is not None else {}),
            **({'control_audit': 'stereo_control_windows.jsonl',
                'control_audit_sha256': file_sha256(Path(self.control_journal.name)),
                'capture_stride': self.args.stereo_control_stride,
                'fixture_orientation_scope': 'mount priors for fixture orientation; bilateral RGB centers and peg endpoints',
                'simulator_reference_usage': 'rendering, reference errors, independent qualification and emergency stop'}
               if self.rgb_control else {}),
            'visual_signal_frames': self.visual_signal_frames,
            'visual_participation_fraction': (
                self.control_sources['stereo'] + self.control_sources['stereo_partial']
            ) / max(windows, 1),
            'complete_fallback_fraction': self.control_sources['ground_truth_fallback'] / max(windows, 1),
            'fallback_fraction': (
                self.control_sources['ground_truth_fallback'] + (
                    self.control_sources.get('stereo_unavailable', 0) if self.rgb_control
                    else self.control_sources['stereo_partial']
                )
            ) / max(windows, 1),
            'metrics': metrics,
        }

def _stage_diffusion_inputs(values, observation, controls, *, device, async_upload=False):
    """Upload the control-window FP32 inputs together and keep field shapes as views."""
    import torch

    features = values | observation
    arrays = tuple(np.asarray(value) for value in (*features.values(), *controls))
    packed = np.concatenate([array.reshape(-1) for array in arrays], dtype=np.float32)
    tensor = torch.from_numpy(packed)
    if async_upload and torch.device(device).type == 'cuda':
        tensor = tensor.pin_memory()
    parts = tensor.to(device=device, non_blocking=async_upload).split([array.size for array in arrays])
    views = tuple(part.reshape(array.shape) for part, array in zip(parts, arrays, strict=True))
    count = len(features)
    state = {key: view[None] for key, view in zip(features, views[:count], strict=True)}
    return state, views[count:]


def _hold_measured_wrists(pos_target, angle_target, wrist_poses, origin, anchor_rot, measured_rotation):
    pos_target[:] = wrist_poses[:, :3] - origin
    for side in range(2):
        angle_target[side] = _intrinsic_xyz_from_world_rot(anchor_rot[side], measured_rotation[side])


def _project_skill_action(action, nominal, axis):
    """Preserve the expert contact schedule and project the residual into the guarded plane."""
    import torch

    source = action if isinstance(action, torch.Tensor) else torch.as_tensor(action)
    base = torch.as_tensor(nominal, dtype=source.dtype, device=source.device)
    axis = torch.as_tensor(axis, dtype=source.dtype, device=source.device)
    desired = source[..., 15:18] - base[15:18]
    radial = desired - (desired * axis).sum(dim=-1, keepdim=True) * axis
    norm = radial.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    radial = radial * (0.12 / norm).clamp(max=1.)
    room = (1. - base[15:18] * radial.sign()) / radial.abs().clamp_min(1e-12)
    radial = radial * room.amin(dim=-1, keepdim=True).clamp(0., 1.)
    result = base.expand_as(source).clone()
    result[..., 15:18] = (base[15:18] + radial).clamp(-1., 1.)
    return result if isinstance(action, torch.Tensor) else result.numpy()


def _swap_wrist_action(action):
    value = np.asarray(action)
    return np.r_[value[6:12], value[:6], value[15:18], value[12:15], value[21:24], value[18:21]]


def _verify_spatial_routing_action(candidate, predicted, *, right, left, nominal, bore_margin_m=None,
                                   penetration_limit_m=None, wire_guard=True):
    if np.any(np.abs(np.asarray(candidate)[18:21] - nominal[18:21]) > 2.e-7):
        return 'left_wrist_rotation_contract'
    overrides = {} if bore_margin_m is None else {'bore_margin_m': bore_margin_m}
    if penetration_limit_m is not None:
        overrides['penetration_limit_m'] = penetration_limit_m
    if not wire_guard:
        overrides['_skip_shared_wire'] = True
    reason = right(candidate, predicted, **overrides)
    if reason is not None:
        return reason
    # Both wrist guards share the measured wire, bore specs, radius and prediction.
    reason = left(_swap_wrist_action(candidate), predicted, _skip_shared_wire=True)
    return None if reason is None else 'left_' + reason


def _left_fixture_keepout(guard, poses):
    # Evaluate the measured link envelope against the board, peg and bore.
    zero = np.zeros((1, 3), dtype=np.float64)
    padding = .012
    clearance = guard.fixture_translation_clearances(poses, zero, refine_below_m=padding)[0]
    if clearance >= padding:
        return zero[0]
    offsets = np.array([[.008, 0., 0.], [0., 0., .008], [.006, 0., .006]])
    alternatives = guard.fixture_translation_clearances(poses, offsets, refine_below_m=padding)
    best = int(np.argmax(alternatives))
    if alternatives[best] <= clearance + .0005:
        return zero[0]
    return .45 * _smoothstep((padding - clearance) / .010) * offsets[best] / np.linalg.norm(offsets[best])


def _bounded_rgb_send_action(action,axis,loads):
    """Project the same motion envelope before prediction and execution."""
    opposition = min(loads)
    radial_limit = .06 if opposition < .35 else .14
    upper_feed = .26 if opposition >= .35 else 0.
    angular_limit = .09 if opposition >= .35 else 0.
    if not isinstance(action,np.ndarray):
        import torch

        translation = action[...,12:18].reshape(*action.shape[:-1],2,3)
        axial = (translation*axis).sum(-1,keepdim=True)
        radial = translation-axial*axis
        radial = radial*(radial_limit/radial.norm(dim=-1,keepdim=True).clamp_min(1.e-9)).clamp(max=1.)
        translation = radial+axial.clamp(-.18,upper_feed)*axis
        rotation = action[...,18:24].reshape(*action.shape[:-1],2,3)
        rotation = rotation*(angular_limit/rotation.norm(dim=-1,keepdim=True).clamp_min(1.e-9)).clamp(max=1.)
        return torch.cat((action[...,:12],translation.flatten(-2),rotation.flatten(-2)),dim=-1)
    limited = action.copy()
    for offset in (12,15):
        axial = float(limited[offset:offset+3]@axis)
        radial = limited[offset:offset+3]-axial*axis
        radial *= min(1.,radial_limit/max(np.linalg.norm(radial),1.e-9))
        limited[offset:offset+3] = radial+float(np.clip(axial,-.18,upper_feed))*axis
    for offset in (18,21):
        angular = limited[offset:offset+3]
        angular *= min(1.,angular_limit/max(np.linalg.norm(angular),1.e-9))
    return limited


@dataclass
class _RgbGuidePush:
    """Bounded optical/tactile feed with a stationary right wrist."""

    phase: str | None = None
    origin: np.ndarray | None = None
    direction: np.ndarray | None = None
    stroke_m: float = 0.
    budget_m: float = 0.
    blocked: int = 0
    ticks: int = 0
    pause: int = 0
    best_transfer_m: float = 0.
    abort_reason: str | None = None
    occluded_probe: bool = False
    fixture_lookahead_m: np.ndarray | None = None
    lookahead_eligible: bool = False
    candidate_ready: bool = False
    candidate_gates: dict | None = None
    entry_source: str | None = None
    entry_support: dict | None = None
    admission_reason: str | None = None
    start_reason: str | None = None
    last_right_fixture_rejection: str | None = None
    attempted: bool = False
    exits: int = 0
    regrip_windows: int = 0
    recovery_required: bool = False
    hold_q: np.ndarray | None = None
    near_windows: list[bool] = field(default_factory=list)
    feed_windows: list[tuple[float, bool]] = field(default_factory=list)
    increment: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def sliding(self):
        return self.phase is not None

    def observe_right_feed(self, clearances, pad_axial, requested_m, fixture_rejection):
        """Use measured progress while the ordinary controller requests forward motion."""
        self.near_windows.append(_rgb_guide_fixture_limit(clearances))
        self.near_windows = self.near_windows[-3:]
        self.admission_reason = None
        if requested_m < .00010:
            self.feed_windows.clear()
        else:
            limited = (fixture_rejection == 'native_fixture_sdf' or _rgb_guide_fixture_limit(clearances))
            self.feed_windows.append((float(pad_axial), limited))
            self.feed_windows = self.feed_windows[-9:]  # Nine positions bound eight elapsed windows.
        if sum(self.near_windows) >= 2:
            self.admission_reason = 'fixture_lookahead'
        elif len(self.feed_windows) == 9:
            progress = self.feed_windows[-1][0]-self.feed_windows[0][0]
            if -.0003 <= progress < .00085 and any(limited for _, limited in self.feed_windows[-3:]):
                self.admission_reason = 'positive_feed_stall'
        return self.admission_reason

    def audit_candidate(self, direction, axis, room, loads, *, left_supported, rim_load,
                        peg_intact, pad_axial, evidence):
        self.candidate_gates = dict(
            available=bool(self.phase is None and not self.attempted),
            wrist_blocked=bool(self.admission_reason is not None),
            optical_entry=bool(evidence.crossing_ready or evidence.entry_ready),
            rollback_free=not evidence.rollback,
            peg_intact=bool(peg_intact),
            left_supported=bool(left_supported),
            left_travel=bool(room >= .008),
            bilateral_contact=bool(min(loads) >= .35),
            rim_clear=bool(0. <= rim_load <= .15),
            entrance_clearance=bool(-.065 <= pad_axial <= -.012),
            left_axis_alignment=bool(direction@axis >= .55),
        )
        self.candidate_ready = all(self.candidate_gates.values())
        return self.candidate_ready

    def step(self, wrist, direction, axis, room, loads, *, left_supported, rim_load,
             peg_intact, pad_axial, evidence, hold_q=None):
        self.increment.fill(0.)
        if self.phase is None:
            if not self.audit_candidate(direction, axis, room, loads, left_supported=left_supported,
                                        rim_load=rim_load, peg_intact=peg_intact, pad_axial=pad_axial,
                                        evidence=evidence):
                return False
            self.attempted = True
            self.start_reason = self.admission_reason
            self.origin = wrist.copy()
            self.direction = direction.copy()
            self.hold_q = None if hold_q is None else hold_q.copy()
            self.occluded_probe = not evidence.crossing_ready
            self.entry_source = evidence.entry_source if self.occluded_probe else evidence.source
            self.budget_m = min(.004 if self.occluded_probe else .032, room-.004)
            self.phase = 'preload'
        if self.phase == 'regrip':
            self.regrip_windows += 1
            if min(loads) >= .85 or self.regrip_windows >= 36:
                if min(loads) < .85:
                    self.abort_reason = 'right_regrip_timeout'
                    self.recovery_required = True
                self.exits += 1
                self.phase = None
                return False
            return True
        self.ticks += 1
        moved = float((wrist-self.origin)@self.direction)
        violation = (
            'rollback' if evidence.rollback else
            'rim_load' if rim_load >= .30 else
            'peg_retention' if not peg_intact else
            'contact_loss' if not left_supported or min(loads) < .35 else
            'unobserved_transfer' if not (evidence.crossing_ready or (
                self.occluded_probe and evidence.entry_ready)) else
            'guide_stall' if self.ticks > 190 or self.blocked >= 30 else None
        )
        if violation is not None:
            self.abort_reason = violation
            self.phase = 'regrip'
            return True
        if self.phase == 'preload':
            self.increment = self.direction*np.clip(.0008-moved, 0., .00025)
            if moved >= .00065:
                self.phase = 'relax'
        elif self.phase == 'relax':
            if max(loads) <= 1.15:
                self.stroke_m = min(self.budget_m, .004)
                self.phase = 'push'
        elif self.phase == 'push':
            self.increment = self.direction*np.clip(self.stroke_m-moved, 0., .00045)
            if moved >= self.stroke_m-.00035:
                self.phase = 'settle'
                self.pause = 0
        elif self.phase == 'settle':
            self.pause += 1
            if self.pause >= 6:
                transferred = (evidence.crossing_ready
                               and evidence.transfer_m >= self.best_transfer_m+.0008)
                if self.occluded_probe and transferred:
                    self.occluded_probe = False
                    self.budget_m = min(.032,moved+room-.004)
                if not transferred or self.stroke_m >= self.budget_m:
                    self.abort_reason = (
                        'occluded_probe_no_independent_material_motion' if self.occluded_probe else
                        'budget_reached' if self.stroke_m >= self.budget_m else 'no_measured_material_transfer')
                    self.phase = 'regrip'
                else:
                    self.best_transfer_m = evidence.transfer_m
                    self.stroke_m = min(self.budget_m,self.stroke_m+.004)
                    self.phase = 'push'
        return True


def _rgb_guide_fixture_limit(clearances):
    """Detect a small current and virtual approach envelope; no motion is issued."""
    if clearances is None:
        return False
    clearance = np.asarray(clearances)
    return bool(
        clearance.shape == (3,) and np.isfinite(clearance).all()
        and 0. < clearance[0] <= .0009 and clearance[1:].min() <= .0007
    )


def _rgb_route1_feed_limit(feed_m, pad_axial_m, half_thickness_m):
    # Axial coordinates are relative to the bore center, so the approach clearance starts at the entrance.
    return min(.125, feed_m+max(0., -pad_axial_m-half_thickness_m-.012))


def _rgb_impedance_feed(grip, tip, bore, finger_loads, rim_load, hold_axial):
    forward = bore.frame[:, 1]
    center = np.asarray(bore.center_m)
    offset = np.asarray(tip)-center
    radial = offset-float(offset@forward)*forward
    error = float(np.linalg.norm(radial))
    delta = -radial*min(.18,.00065/max(error,1.e-9))
    if min(finger_loads) < .35:
        return .25*delta
    if rim_load >= .30:
        return delta-.00042*forward
    if not hold_axial and error <= .012 and float((grip-center)@forward) <= -.011:
        delta += .00040*forward*_smoothstep((.014-error)/.011)
    return delta


def _rgb_route1_shield(command, nodes, velocity, wrists, stations, rest_s, wrist_rate, guard, *,
                       angles, anchor_rot, guide_axis=None):
    """Certify bounded wrist motion and its contact-driven wire sweep in FP64."""
    points = np.asarray(nodes, dtype=np.float64)
    motion = np.zeros_like(points) if velocity is None else np.clip(
        np.asarray(velocity, dtype=np.float64) * DT_CTRL, -.0015, .0015)
    weight_right = np.linspace(0., 1., len(points))
    if all(station is not None for station in stations) and abs(stations[1]-stations[0]) > .020:
        weight_right = np.clip((rest_s-stations[0])/(stations[1]-stations[0]), 0., 1.)
    weights = np.stack((1.-weight_right, weight_right), axis=1)
    relative = points[:, None, :] - np.asarray(wrists)[None, :, :]
    world_now = anchor_rot @ Rotation.from_euler('XYZ', angles).as_matrix()
    reason = None
    for scale in (1., .50, .25):
        candidate = command.copy()
        candidate[12:18] *= scale
        candidate[21:24] *= scale
        translation = candidate[12:18].reshape(2, 3) * (wrist_rate * DT_CTRL)
        next_angles = angles + candidate[18:24].reshape(2, 3)*DT_CTRL
        world_next = anchor_rot @ Rotation.from_euler('XYZ', next_angles).as_matrix()
        displacement = world_next @ world_now.transpose(0, 2, 1) - np.eye(3)
        anchor_motion = translation + np.einsum('sij,nsj->nsi', displacement, relative)
        predicted = points + motion + np.sum(anchor_motion*weights[:, :, None], axis=1)
        reason = guard(candidate, predicted)
        if reason is None and guide_axis is not None:
            # Bound the transmitting case as well as the blocked/cable-bending case.
            # This is a prospective swept envelope, never an exposure estimate.
            stroke = max(0., float(translation[0]@guide_axis))
            sliding = predicted + stroke*weight_right[:, None]*guide_axis
            reason = guard(candidate, sliding)
        if reason is None:
            return candidate, None
        if reason in ('action_contract', 'joint_limit', 'missing_native_geometry'):
            break
    return np.zeros_like(command), reason


def _rgb_route1_peg_rotation(measured, target, loads):
    """Advance the commanded orientation around the measured cable pivot."""
    change = Rotation.from_matrix(measured.T @ target).as_rotvec()
    limit = .0025 if max(loads) > 3.2 else .012
    change *= min(1., limit/max(1.e-9, np.linalg.norm(change)))
    return measured @ Rotation.from_rotvec(change).as_matrix()


def _rgb_route1_rim_escape(command, nodes, bore, wrist_rate, rim_n):
    """Offer bounded radial and upstream alternatives without retracting the grasp."""
    if not .15 <= rim_n <= .65:
        return ()
    local = (np.asarray(nodes[-12:]) - np.asarray(bore.center_m)) @ bore.frame
    half_length = .5*bore.axial_thickness_m
    near = local[(local[:,1] >= -half_length-.016) & (local[:,1] <= half_length+.016)]
    if not len(near):
        return ()
    offsets = near[:, [0, 2]]
    error = offsets[np.linalg.norm(offsets, axis=1).argmax()]
    radial = -bore.frame[:, [0, 2]] @ error
    radial *= min(.33, .00055/max(1.e-9, np.linalg.norm(radial)))
    upstream = -.00035*bore.frame[:, 1]
    target = np.asarray(command).copy()
    target[12:] = 0.
    candidates = []
    for shift in (radial, radial+upstream, upstream):
        if np.linalg.norm(shift) <= 1.e-8:
            continue
        candidate = target.copy()
        candidate[15:18] = shift/(DT_CTRL*wrist_rate)
        candidate[12:15] = .6*shift/(DT_CTRL*wrist_rate)
        candidates.append(candidate)
    return tuple(candidates)


def _rgb_visual_continuation(reason, rejection, *, rgb, practical):
    # The independent native safety stop still evaluates actual interference.
    return rgb and practical and reason == 'guided_shield_stop' and rejection == 'native_bore_sweep'


def _rgb_visual_servo_action(action, stage, bore, slot, contacts):
    command = np.asarray(action).copy()
    if stage != 'thread_send':
        return command
    axis = bore.frame[:, 1]
    loads = (contacts['right_thumb_n'], contacts['right_index_n'])
    bounded = _bounded_rgb_send_action(command, axis, loads)
    if contacts['fixture_loads_n'].get(slot, 0.) > .45:
        # A real rim load blocks forward motion. Let radial correction and
        # an upstream retreat dissipate it before adding axial feed again.
        for start in (12, 15):
            bounded[start:start+3] -= max(0., float(bounded[start:start+3]@axis))*axis
    return bounded


def _rgb_certified_visual_action(command, guard):
    rejection = guard(command)
    if rejection is None:
        return command, None
    if rejection.endswith('native_fixture_sdf'):
        for ratio in (.45, .18):
            slow = command.copy()
            slow[12:18] *= ratio
            slow[21:24] *= ratio
            if guard(slow) is None:
                return slow, None
    return np.zeros_like(command), rejection


def _skill_contact_gate(stage, expert, contact):
    """Only adjust wrists in the native production phase permitted for that skill."""
    if expert.done or expert.peak_bore_conservative_upper_m > getattr(expert, 'bore_limit_m', STRICT_BORE_LIMIT_M):
        return False
    if not (.15 <= contact['left_total_n'] < 30.0):
        return False
    if stage == 'thread_bypass':
        release_load = contact['right_thumb_n'] + contact['right_index_n'] + contact['right_other_n']
        return release_load < .015
    if stage == 'thread_receive':
        return True
    return stage in ('thread_send', 'thread_pull') and (
        (stage != 'thread_send' or expert.send_staged
         or (expert.start_mode == 'airborne' and expert.feed_insertion_m > 0.))
        and min(contact['right_thumb_n'], contact['right_index_n']) >= .08
        and max(contact['right_thumb_n'], contact['right_index_n']) < 30.0
    )


def _guided_wrist_authority(stage, expert, contact):
    if expert.guided_owned_stage == stage:
        return True
    if stage == 'thread_bypass':
        return expert.bypass_guided_ready and _skill_contact_gate(stage, expert, contact)
    return stage != 'thread_send' or (expert.send_staged and _skill_contact_gate(stage, expert, contact))


def _skill_stereo_observation(stereo, lane, stage, slot, wrist_pos, wrist_rot, active_q):
    from dh116.rl.routing_skills import stereo_observation, world_to_fixture_frame

    left, right, estimates = stereo.skill_frame
    estimate = estimates[lane]
    bore = next((value for value in estimate.bores if value.slot == slot
                 and value.valid and value.confidence >= .60
                 and value.validation != 'conflict_fallback'), None)
    if bore is None:
        return None, None
    cal = stereo.calibration
    obs = stereo_observation(
        left_rgb=left[lane], right_rgb=right[lane], image_valid=np.ones(2, dtype=bool),
        intrinsics=np.stack((cal.K_left, cal.K_right)),
        world_from_camera=np.stack((cal.T_world_left, cal.T_world_right)),
        wrist_pos=wrist_pos, wrist_rot=wrist_rot, active_q=active_q,
        stage=stage, slot=slot, estimate=estimate,
    )
    return obs, world_to_fixture_frame(bore.center_m, bore.axis_xyz)


def _write_skill_stereo_batch(output, trial, lane, rows, source):
    if not rows:
        return None
    path = output / f'stereo_skill_lane{lane}.npz' if trial == 0 else output / f'stereo_skill_trial{trial}_lane{lane}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
    return {
        'file': path.name, 'sha256': file_sha256(path), 'samples': len(rows), 'env_id': lane,
        'trial': trial, 'source': 'native_tiled_reader', **source,
    }


_WIDE_SCAN_FRAME_CAP = 96


def _run_clear_view_fixture_scan(sim, batch, stereo, runtime, bridge, initial, trial, effort, stiffness):
    import torch
    from dh116.hand.articulation import capture_regex_state, restore_regex_seed
    from dh116.physics.routing_perception import RoutingFixtureScan
    from dh116.physics.runtime import mesh_reset

    lanes = list(range(len(stereo.origins)))

    def install(seed):
        restored = restore_regex_seed(
            sim, batch, seed, env_ids=lanes, active_effort_limit_nm=effort, active_stiffness=stiffness,
        )
        batch.reset_composers()
        mesh_reset(runtime.solver, bridge, restored, lanes, verify=False)
        return restored

    roots = initial['seed_root_pose_w'].clone()
    park_local = np.array([[.78, -.22, .46], [.82, .16, .46]])
    roots[..., :3] = torch.as_tensor(
        park_local + np.asarray(stereo.origins)[:, None, :], device=roots.device, dtype=roots.dtype,
    )
    airborne_grasps = None
    if stereo.args.start_mode == 'airborne' and stereo.args.stereo_qualification == 'fixture_scan':
        current = capture_regex_state(batch)['link_pose_wxyz'].double().cpu().numpy()
        measured = [compute_hand_pad_sites_world(pose, batch.sides['left'].body_names) for pose in current]
        airborne_grasps = [(pads['left']['pocket'], pads['right']['pinch_mid']) for pads in measured]
    state = install(dict(initial, seed_root_pose_w=roots))
    slots = tuple(slot.slot for slot in stereo.board.bores)
    scans = [RoutingFixtureScan(
        slots, fuse_peg_transverse=stereo.dataset_rig_profile is not None,
        single_peg=len(stereo.board.pegs) == 1,
        allow_short_optical_peg=(stereo.dataset_rig_profile is not None
                                 and stereo.board.name == 'one_peg_one_bore_compact'),
    ) for _ in lanes]
    frames = []
    captured_rgb = [] if stereo.args.stereo_qualification == 'fixture_scan' else None
    audit_temporal = None
    if captured_rgb is not None:
        from dh116.physics.routing_perception import RoutingStereoTemporalFilter

        audit_temporal = [RoutingStereoTemporalFilter(stereo.grid_priors, markerless_fixture_consensus=True)
                          for _ in lanes]
    wide = stereo.dataset_rig_profile is not None
    for index in range(_WIDE_SCAN_FRAME_CAP if wide else 20):
        for _ in range(SUBSTEPS_PER_CTRL if index else 0):
            step = sim.current_time_step_index + 1
            if step == 3:
                runtime.initial_reaction(physics_step=step)
            else:
                runtime.consume(physics_step=step)
            batch.write_data_to_sim()
            sim.step(render=False)
            batch.update(DT_PHYSX)
            state = capture_regex_state(batch, body_com_pose_b_xyzw=initial['body_com_pose_b_xyzw'])
            poses = state['link_pose_xyzw'].clone()
            poses[..., 3:] = torch.nn.functional.normalize(poses[..., 3:], dim=-1)
            bridge.submit(runtime.solver, poses)
            runtime.advance(physics_step=sim.current_time_step_index)
        frames.append(stereo.fixture_scan_sample(
            trial, index, runtime, torch.as_tensor(runtime.solver.positions()).double().cpu().numpy(),
            state['link_pose_wxyz'].double().cpu().numpy(), scans, captured_rgb, audit_temporal,
            airborne_grasps=airborne_grasps,
        ))
        if wide and index >= 19 and all(scan.has_bore_consensus() for scan in scans):
            # Keep sampling optical peg endpoints when a clear aperture alone
            # would otherwise end the two-lane fixture qualification early.
            if stereo.studio_sha256 is not None and index < 27 and any(
                    len(scan.samples[None]) < scan.peg_min_samples for scan in scans):
                continue
            break
    locks = stereo.seal_fixture_scan(trial, scans, frames, park_local)
    if captured_rgb is not None:
        path = stereo.output_dir / f'fixture_scan_trial{trial}_rgb.npz'
        np.savez_compressed(path, rgb=np.stack(captured_rgb))
        stereo.fixture_scan_reports[-1]['rgb_archive'] = {'filename': path.name, 'sha256': file_sha256(path)}
    runtime.park_rods(lanes)
    return install(initial), locks


def _exercise_routing_native(
    sim,
    owners,
    trace,
    project,
    prepared,
    archive,
    lanes,
    output,
    gpu,
    max_sdk_step,
    *,
    args,
    reset,
    bundle_meta,
    board_spec: RoutingBoardSpec,
    route_plan: dict,
    profile,
    cleanup,
):
    import torch
    from dh116.env.scene import read_surface
    from dh116.hand.articulation import capture_regex_state, prepare_regex_task, restore_regex_seed
    from dh116.physics.geometry import TensorMeshBridge, rotated_points
    from dh116.physics.runtime import mesh_reset
    from dh116.physics.solver import TensorRodOwner, make_solver, validate_snapshot
    from dh116.rl.training import load_candidate

    batch, seed, rod_nodes_template, bindings, initial = prepare_regex_task(
        sim, owners, trace, project, prepared, archive, lanes, seed_height=None, scene_build_mode=args.scene_build_mode
    )
    mesh_names = tuple(row['name'] for row in archive.mesh_plan['entries'])
    right_meshes = tuple(row for row in archive.mesh_plan['entries'] if row['name'].startswith('right.'))
    right_mesh_body_ids = [bindings[row['name']]['body_index'] for row in right_meshes]
    right_mesh_slots = tuple(mesh_names.index(row['name']) for row in right_meshes)
    slot_audit = verify_unused_fixture_slots_absent(sim.stage, batch.prefixes[0], board_spec, mesh_names)

    backend = load_candidate(profile)
    segment_mesh_id = None if args.segment_contact_manifest is None else mesh_names.index('bore_0')
    table_mesh_id = mesh_names.index('table') if 'table' in mesh_names else None
    node_count = int(args.nodes)
    capacity = node_count * len(mesh_names) * ROD_SUBSTEPS
    env_origins_np = initial['env_origins'].double().cpu().numpy()
    solver_origins = env_origins_np
    native_jitter = None
    if segment_mesh_id is not None and args.jitter_mm > 0.0:
        native_jitter = _routing_piece_xy_offsets(len(lanes), args.seed, args.jitter_mm)
        solver_origins = env_origins_np + native_jitter
        roots = initial['seed_root_pose_w'].clone()
        jitter_t = torch.as_tensor(native_jitter, device=roots.device, dtype=roots.dtype)
        roots[:, :, :3] += jitter_t[:, None, :]
        initial['seed_root_pose_w'] = roots
        prior_bases = initial['base_link_pose_w'][:, :, :3]
        jittered_state = restore_regex_seed(
            sim, batch, initial,
            active_effort_limit_nm=float(prepared['candidate_physics']['hand']['active_effort_limit_nm']),
            active_stiffness=float(prepared['candidate_physics']['hand'].get('active_stiffness', 10.0)),
        )
        measured_bases = jittered_state['base_link_pose_w'][:, :, :3]
        if not torch.allclose(measured_bases.double(), prior_bases.double() + jitter_t[:, None],
                              rtol=0.0, atol=2e-6):
            raise ValueError('routing initial hand jitter failed native readback')
        measured_hand_offsets = (measured_bases.double() - prior_bases.double()).cpu().tolist()
        initial.update(jittered_state)
    solver = make_solver(
        backend,
        archive.mesh_plan,
        reset,
        solver_origins.astype(np.float32),
        style=archive.style,
        capacity=capacity if segment_mesh_id is None else None,
        empty_lane=False,
    )
    if segment_mesh_id is not None:
        solver.set_segment_contact_mesh(segment_mesh_id)
        solver.enable_segment_contact_pair_capture(capacity)
    mechanics = None
    parameter_fields = validate_snapshot(
        solver.parameter_snapshot(), expected_num_envs=len(lanes), expected_nodes=node_count,
        expected_time_s=0.0,
    )['fields']
    rest = np.asarray(parameter_fields['rest_lengths_m']['value'], dtype=np.float64)
    rest_material_s = np.pad(np.cumsum(rest, axis=1), ((0, 0), (1, 0)))
    if not np.allclose(rest_material_s[:, -1], bundle_meta['initial_centerline_length_m'], rtol=2e-6, atol=0.):
        raise ValueError('routing native rest lengths do not match the reset wire')
    if args.identify_wire:
        radius = parameter_fields['contact_radius_m']['value']
        ei = np.asarray(parameter_fields['bend_ei_n_m2']['value'])
        inverse_mass = np.asarray(parameter_fields['inverse_masses_kg_inv']['value'])
        if np.any(inverse_mass <= 0.):
            raise ValueError('wire identification requires an unpinned native cable')
        masses = np.sum(1. / inverse_mass, axis=1)
        if (not np.isclose(radius, args.wire_radius_m, rtol=2e-6, atol=0.)
                or not np.allclose(ei, args.wire_ei, rtol=2e-6, atol=0.)
                or not np.allclose(rest.sum(axis=1), bundle_meta['initial_centerline_length_m'], rtol=2e-6, atol=0.)
                or not np.allclose(masses, bundle_meta['initial_rod_mass_kg'], rtol=2e-6, atol=0.)):
            raise ValueError('requested wire specification differs from native parameter readback')
        mechanics = {
            'contact_radius_m': radius, 'rest_length_m_by_lane': rest.sum(axis=1).tolist(),
            'bending_ei_min_n_m2': float(ei.min()), 'bending_ei_max_n_m2': float(ei.max()),
            'mass_kg_by_lane': masses.tolist(), 'gravity_world_m_s2': parameter_fields['gravity_world_m_s2']['value'],
            'source': 'RopeBatch.parameter_snapshot',
        }
    owners.keep('shared_rod_solver', solver)
    run_uuid = uuid.uuid4().hex
    device = initial['q'].device
    runtime = TensorRodOwner(
        solver,
        run_uuid=run_uuid,
        physics_step=sim.current_time_step_index,
        episodes=tuple(f'{run_uuid}:{i}:1' for i in range(len(lanes))),
        mesh_names=mesh_names,
        device=device,
        expected_vertices=node_count,
        segment_mesh_id=segment_mesh_id,
    )
    bridge = TensorMeshBridge(
        mesh_names,
        bindings,
        initial['mesh_positions_world_m'],
        initial['mesh_quaternions_xyzw'],
    )
    mesh_reset(solver, bridge, initial, list(range(len(lanes))), verify=True)
    if native_jitter is not None:
        expected_nodes = torch.as_tensor(
            np.asarray(reset['rod_reset']['node_positions'], dtype=np.float32)
            + solver_origins.astype(np.float32)[:, None, :],
            device=device,
        )
        measured_nodes = torch.as_tensor(solver.positions(), device=device)
        if not torch.allclose(measured_nodes, expected_nodes, rtol=0.0, atol=2e-6):
            raise ValueError('routing initial rod jitter failed native readback')
        nominal_nodes = torch.as_tensor(
            np.asarray(reset['rod_reset']['node_positions'], dtype=np.float32)
            + env_origins_np.astype(np.float32)[:, None, :], device=device,
        )
        measured_rod_offsets = (measured_nodes.double() - nominal_nodes.double()).mean(dim=1).cpu().tolist()

    # Precompute hand joint & contact body index tables.
    # Exclude passive mimic middle phalanges (notably finger32_link with anomalous CAD inertia) from
    # external PhysX wrench injection while keeping all 32 hand links active in DeformX SdfStore!
    unactuated_middle_links = {'finger22_link', 'finger32_link', 'finger42_link'}
    write_joint_ids = []
    contact_slots = []
    hand_force_slots = []
    contact_bodies = []
    for side in ('left', 'right'):
        owner = batch.sides[side]
        j_ids = [owner.joint_names.index(n) for n in (*ACTIVE_JOINTS, *WRIST_LINEAR_NAMES, *ANGULAR_JOINT_NAMES)]
        write_joint_ids.append(j_ids)
        c_slots, c_bods = [], []
        for m_idx, m_name in enumerate(mesh_names):
            if (
                m_name in bindings
                and bindings[m_name]['side'] == side
                and bindings[m_name]['body_name'] not in unactuated_middle_links
            ):
                c_slots.append(m_idx)
                c_bods.append(int(bindings[m_name]['body_index']))
        contact_slots.append(torch.tensor(c_slots, device=device, dtype=torch.long))
        hand_force_slots.append(torch.tensor(
            [i for i, name in enumerate(mesh_names) if name in bindings and bindings[name]['side'] == side],
            device=device, dtype=torch.long))
        contact_bodies.append(c_bods)

    q_lo, q_hi = active_limits()
    mount_lim = float(ROUTING_MOUNT_CONTRACT['limit_m'])
    wrist_rate = float(ROUTING_MOUNT_CONTRACT['velocity_limit_m_s'])
    effort = float(prepared['candidate_physics']['hand']['active_effort_limit_nm'])
    active_stiffness = float(prepared['candidate_physics']['hand'].get('active_stiffness', 10.0))
    body_names = batch.sides['left'].body_names
    right_body_names = batch.sides['right'].body_names
    optical_hand_links = [i for i, name in enumerate(body_names)
                          if name == 'base_link' or name.startswith('finger')]
    right_collision_shapes = tuple(
        (right_body_names.index(name), np.asarray(read_surface(
            sim.stage, batch.prefixes[0] + '/rightHand/' + name,
        )['points_body'], dtype=np.float64))
        for name in prepared['hands']['right']['source_colliders']
    ) if args.start_mode == 'tabletop' else ()
    compact_left_shapes = tuple(
        (body_names.index(name), np.asarray(read_surface(
            sim.stage, batch.prefixes[0] + '/leftHand/' + name,
        )['points_body'], dtype=np.float64))
        for name in prepared['hands']['left']['source_colliders']
    ) if (board_spec.name == 'one_peg_one_bore_compact' and board_spec.pegs
          or args.routing_policy == 'visuotactile' and args.start_mode == 'tabletop') else ()
    left_entry_link_names = np.repeat(
        [body_names[body] for body, _ in compact_left_shapes],
        [len(points) for _, points in compact_left_shapes],
    )
    num_envs = len(lanes)

    pickup_drive_damping = None
    if args.start_mode == 'tabletop':
        hand = batch.sides['right'].hand
        finger_ids = [hand.joint_names.index(name) for name in ('finger11', 'finger12', 'finger21')]
        before = hand.root_physx_view.get_dof_dampings().detach().clone()
        expected = before.clone()
        expected[:, finger_ids] = 0.70
        hand.write_joint_damping_to_sim(0.70, joint_ids=finger_ids)
        actual = hand.root_physx_view.get_dof_dampings()
        if not torch.allclose(actual, expected, rtol=0.0, atol=1e-6):
            raise ValueError('tabletop pickup drive damping differs from native readback')
        pickup_drive_damping = {
            'joints': ['finger11', 'finger12', 'finger21'],
            'baseline_nm_s_rad': before[0, finger_ids].double().tolist(),
            'actual_nm_s_rad': actual[0, finger_ids].double().tolist(),
        }
        del hand, before, expected, actual

    state = initial
    rod_nodes_gpu = torch.as_tensor(solver.positions(), device=device)
    if mechanics is not None:
        from pxr import UsdGeom
        visual_path = '/World/DH116RoutingSpec'
        UsdGeom.Scope.Define(sim.stage, visual_path)
        world_nodes = rod_nodes_gpu.detach().cpu().numpy()
        surfaces = _routing_wire_views(sim.stage, world_nodes, args.wire_radius_m, visual_path, material=None)
        measured_radius = []
        for surface, nodes in zip(surfaces, world_nodes, strict=True):
            rings = np.asarray(surface.Get(), dtype=np.float64).reshape(node_count, 12, 3)
            radii = np.linalg.norm(rings - nodes[:, None, :], axis=-1)
            if not np.allclose(radii, args.wire_radius_m, rtol=0.0, atol=1e-6):
                raise ValueError('routing visual mesh radius differs from solver contact radius')
            measured_radius.append([float(radii.min()), float(radii.max())])
        mechanics['usd_display_radius_range_m_by_lane'] = measured_radius
        identification_path = output / 'wire_identification.jsonl'
        identification_file = cleanup.enter_context(identification_path.open('x', encoding='utf-8'))
        identification_counts = {
            'gravity_length': {'attempted': 0, 'valid': 0, 'reasons': {}, 'first_valid': None},
            'diameter': {'attempted': 0, 'valid': 0, 'reasons': {}, 'first_valid': None},
        }
        gravity = parameter_fields['gravity_world_m_s2']['value']
        reference_lg = (args.wire_ei / (bundle_meta['linear_density_kg_m'] * np.linalg.norm(gravity))) ** (1 / 3)
        mechanics['identification_reference'] = {
            'diameter_m': 2 * args.wire_radius_m, 'gravity_length_m': float(reference_lg),
            'source': 'native solver configuration held out from estimation',
            'free_span_clearance_uses_fixed_radius_envelope_m': 0.006,
        }
        from dh116.physics.routing_perception import identify_opposed_pad_diameter, identify_suspended_overhang
        pad_names = ('right.finger14_link', 'right.finger23_link')
        pad_surfaces = {
            row['name']: (row, bindings[row['name']]['body_index'])
            for row in archive.mesh_plan['entries'] if row['name'] in pad_names
        }
    from dh116.rl.routing_mpc import (
        NativeRightWristGuard, RoutingActionProbe, RoutingChoice, RoutingPolicyMetrics, bore_sweep_sample_clear,
        fixture_tensor,
        load_routing_mpc, pack_contact_normals, pocket_anchor, project_material_station,
        routing_contact_stable, sag_routing_choice, soft_wire_bore_margin_m, soft_wire_working_lift_m,
    )

    policy_mode = args.routing_policy
    route1 = policy_mode == 'visuotactile'
    use_mpc = policy_mode in ('data_mpc', 'fgn_mpc')
    counterfactual = args.counterfactual_probability > 0.
    probe_counts = {}
    mpc_stages = ('route_peg', 'thread_send') if use_mpc or counterfactual else ('thread_send',)
    observation_rng = None
    if args.fgn_observation_noise == 'noisy' or args.skill_perturbation == 'noisy':
        from dh116.rl.cosserat_fgn import perturb_routing_observation
        observation_rng = torch.Generator(device=device).manual_seed(int(args.seed) + 5127)
    mpc_stage_counts = {}
    use_skill = policy_mode in ROUTING_SKILL_POLICIES
    use_diffusion = policy_mode in ROUTING_DIFFUSION_POLICIES
    guided_diffusion = policy_mode == 'physics_guided_diffusion'
    use_skill_safety = use_skill or args.skill_disturbance_mm > 0.
    skill = skill_fgn = None
    spatial_skill = route1
    skill_stages = ('thread_send', 'thread_bypass', 'thread_receive', 'thread_pull')
    if args.skill_takeover != 'all':
        skill_stages = (args.skill_takeover,)
    guided_handoff_reserve_m = guided_bore_margin_m = 0.0
    if use_skill or args.collect_stereo_skills:
        from dh116.rl.routing_skills import (
            GUIDED_BORE_MARGIN_M, GUIDED_EXECUTION_WINDOWS, GUIDED_HANDOFF_RESERVE_M, LOCAL_RESIDUAL_LAYOUT,
            GuidedRoutingHorizon, RoutingRecoveryGate, apply_routing_residual, augment_routing_stereo, choose_diffusion,
            encode_routing_residual, fixture_to_world_action, load_routing_skill, resolve_guided_action, guided_shield_primitives, skill_condition,
            world_to_fixture_action, world_to_fixture_frame,
        )
        if use_skill:
            skill = load_routing_skill(args.routing_checkpoint, device,
                                       variant='diffusion' if use_diffusion else policy_mode)
            spatial_skill = skill.action_layout == LOCAL_RESIDUAL_LAYOUT
        if policy_mode in ROUTING_FGN_DIFFUSION_POLICIES:
            skill_fgn = load_routing_mpc(args.skill_fgn_checkpoint, device, variant='full')
            if (skill_fgn.model.position_model != 'cv_residual'
                    or not skill_fgn.model.action_chunk or skill_fgn.model.horizon < 8):
                raise ValueError('diffusion requires an H8 action-conditioned residual Cosserat-FGN checkpoint')
            if policy_mode == 'physics_guided_diffusion':
                if skill_fgn.model.architecture != 'v2':
                    raise ValueError('physics-guided diffusion requires Cosserat-FGN v2')
                guided_handoff_reserve_m = GUIDED_HANDOFF_RESERVE_M
                guided_bore_margin_m = GUIDED_BORE_MARGIN_M
    if route1:
        skill_fgn = load_routing_mpc(args.skill_fgn_checkpoint, device, variant='full')
        if skill_fgn.model.architecture != 'v2':
            raise ValueError('visuotactile requires Cosserat-FGN v2')
    policy_mpc = None
    if use_mpc:
        policy_mpc = load_routing_mpc(
            args.routing_checkpoint, device, variant='data' if policy_mode == 'data_mpc' else 'full',
        )
    fixture_features = fixture_tensor(board_spec)
    compact = args.micro_angle_profile == 'compact_v3' or board_spec.name == 'one_peg_one_bore_compact'
    optical_policy = args.perception_mode == 'stereo_closed_loop'
    fixture_dimensions = ({item.slot: 2. * item.half_length_m for item in board_spec.pegs}
                          | {item.slot: item.bore.axial_thickness_m for item in board_spec.bores})
    native_guard = left_native_guard = None
    practical = args.routing_gate_mode == 'practical'
    guard_penetration_limit = PRACTICAL_BORE_LIMIT_M if practical else STRICT_BORE_LIMIT_M
    fixture_preplan = (args.micro_seed is not None or (practical and len(board_spec.pegs) > 1)) and bool(board_spec.pegs)
    if policy_mode != 'expert' or use_skill_safety or counterfactual or fixture_preplan or optical_policy:
        fixture_meshes = tuple(row for row in archive.mesh_plan['entries'] if row['name'].startswith(('peg', 'bore')))
        bores_for_guard = tuple(slot.bore for slot in board_spec.bores)
        exact_plate = (routing_board_sdf(board_spec.board_size_m)
                       if (fixture_preplan or route1 or (guided_diffusion and compact)) and board_spec.board_size_m is not None
                       else None)
        native_guard = NativeRightWristGuard(
            right_meshes, fixture_meshes, bores_for_guard, args.wire_radius_m, refine_fixtures=guided_diffusion or route1,
            analytic_board_sdf=exact_plate,
        )
        if spatial_skill or fixture_preplan:
            left_meshes = tuple(row for row in archive.mesh_plan['entries'] if row['name'].startswith('left.'))
            left_mesh_body_ids = [bindings[row['name']]['body_index'] for row in left_meshes]
            left_native_guard = NativeRightWristGuard(
                left_meshes, fixture_meshes, bores_for_guard, args.wire_radius_m,
                refine_fixtures=guided_diffusion or fixture_preplan or route1,
                analytic_board_sdf=exact_plate,
            )
    density = float(bundle_meta['linear_density_kg_m'])
    gravity_m_s2 = float(np.linalg.norm(parameter_fields['gravity_world_m_s2']['value']))
    measured_ei_policy = optical_policy and getattr(args, 'routing_depth_checkpoint', None) is not None
    policy_ei = .009 if measured_ei_policy else args.wire_ei
    material_features = _routing_material(args.wire_radius_m, density, gravity_m_s2, policy_ei)
    policy_lg = float(material_features[1])
    nominal_lg = (.009/(density*gravity_m_s2))**(1/3)
    soft_wire_lift_m = 0. if measured_ei_policy else soft_wire_working_lift_m(policy_lg, reference_lg_m=nominal_lg)

    total_windows_executed = 0
    all_trial_summaries = []
    all_policy_metrics = RoutingPolicyMetrics()
    all_window_ms = []
    skill_decisions = RoutingPolicyMetrics()
    skill_stereo_artifacts = []
    skill_sensor_times = []
    skill_stage_counts = {}
    guided_rejection_counts = {}
    guided_authority_latency_ms = []
    prepared_guided_keys = set()
    skill_noise_cpu_rng = None
    if use_skill and args.skill_perturbation == 'noisy' and policy_mode != 'stereo':
        skill_noise_cpu_rng = torch.Generator().manual_seed(int(args.seed) + 6323)
    skill_recovery_triggers = 0
    skill_recovery_signals = 0
    skill_perturbation_windows = 0
    saved_traj_sha = None
    reachability_report = None
    stereo = None
    perception = None
    if _needs_routing_cameras(args):
        stereo = _RoutingStereo(sim, env_origins_np, args, board_spec, run_uuid, output, cleanup,
                                env_prefixes=batch.prefixes)
        if route1:
            stereo.fixture_loads = [{} for _ in range(num_envs)]
        if measured_ei_policy:
            from dh116.physics.routing_perception import CosseratBeliefPredictor

            stereo.depth_density, stereo.depth_gravity = density, gravity_m_s2
            if skill_fgn is not None:
                stereo.predictor = CosseratBeliefPredictor(
                    skill_fgn.model, np.linspace(0., args.wire_length_m, args.nodes), device=device,
                )

    rng = np.random.default_rng(int(args.seed))
    demonstrations = []
    if measured_ei_policy:
        stereo.control_fixtures = [({}, {}, None) for _ in range(num_envs)]
    if args.collect_routing_data or use_mpc or use_diffusion or measured_ei_policy:
        pad_bodies = tuple(
            [batch.sides[side].body_names.index(name) for name in
             ('finger14_link', 'finger23_link', 'finger33_link', 'finger43_link', 'finger53_link', 'base_link')]
            for side in ('left', 'right')
        )
    if args.collect_routing_data:
        from dh116.rl.routing_data import RoutingEpisodeWriter

        git_sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, text=True).strip()
        solver_sha = file_sha256(profile.binary_path)
        config_sha = digest({
            'bundle': bundle_meta['seed_sha256'],
            'routing': file_sha256(PROJECT_ROOT / 'configs/tasks/routing.json'),
            'left_anchor_squeeze': args.left_anchor_squeeze,
            'routing_gate_mode': args.routing_gate_mode,
            'board_spec_sha256': digest(board_spec.to_support_scene_dict()),
            'micro_seed': args.micro_seed,
            'micro_fixtures': args.micro_fixtures,
            'skill_disturbance_mm': args.skill_disturbance_mm,
            **({'counterfactual_probability': args.counterfactual_probability} if counterfactual else {}),
            'routing_policy': policy_mode,
            'routing_checkpoint_sha256': (
                None if args.routing_checkpoint is None else file_sha256(args.routing_checkpoint)
            ),
        })
        gravity = np.linalg.norm(parameter_fields['gravity_world_m_s2']['value'])
        lg = float((args.wire_ei / (bundle_meta['linear_density_kg_m'] * gravity)) ** (1 / 3))
        fixture_slots = {f.slot for f in (*board_spec.pegs, *board_spec.bores)}
        fixture_geometry = {
            row['name']: [part.tolist() for part in map(np.asarray, row['static_pose'])]
            for row in archive.mesh_plan['entries'] if row['name'] in fixture_slots
        }
        wire_spec_label = f'L={args.wire_length_m:g}/r={args.wire_radius_m:g}/EI={args.wire_ei:g}/N={node_count:d}'
    max_windows_per_trial = int(args.max_windows)

    for trial_idx in range(int(args.trials)):
        probes = [
            RoutingActionProbe(seed=[args.seed, trial_idx, lane, 719], probability=args.counterfactual_probability)
            for lane in range(num_envs)
        ] if counterfactual else []
        trial_initial = dict(initial)
        if trial_idx > 0:
            # Zero-step native episode reset across all lanes
            if args.jitter_mm > 0.0:
                jit = rng.uniform(-args.jitter_mm / 1000.0, args.jitter_mm / 1000.0, size=(num_envs, 2, 3))
                jit[:, :, 2] *= 0.35
                roots_jit = initial['seed_root_pose_w'].clone()
                roots_jit[:, :, :3] += torch.as_tensor(jit, device=device, dtype=roots_jit.dtype)
                trial_initial['seed_root_pose_w'] = roots_jit
            state = restore_regex_seed(
                sim,
                batch,
                trial_initial,
                env_ids=list(range(num_envs)),
                active_effort_limit_nm=effort,
                active_stiffness=active_stiffness,
            )
            batch.reset_composers()
            runtime.reset_lanes(
                tuple(range(num_envs)),
                episode_uids=tuple(f'{run_uuid}:{i}:{trial_idx + 1}' for i in range(num_envs)),
            )
            mesh_reset(solver, bridge, state, list(range(num_envs)), verify=False)
            rod_nodes_gpu = torch.as_tensor(solver.positions(), device=device)

        fixture_locks = ()
        scan_for_pickup = route1 and args.stereo_qualification in ('pickup', 'pickup_hold')
        if stereo is not None and optical_policy and (
            args.stereo_qualification in ('full', 'fixture_scan') or scan_for_pickup
        ):
            state, fixture_locks = _run_clear_view_fixture_scan(
                sim, batch, stereo, runtime, bridge, trial_initial, trial_idx, effort, active_stiffness,
            )
            rod_nodes_gpu = torch.as_tensor(solver.positions(), device=device)

        # Initialize per-lane experts & commanded state
        anchor_wxyz_np = initial['seed_root_pose_w'].double().cpu().numpy()
        anchor_env_np = anchor_wxyz_np.copy()
        anchor_env_np[:, :, :3] -= env_origins_np[:, None, :]

        cur_q_active = np.stack([
            state['q'][:, s, batch.sides[side].active_ids].double().cpu().numpy()
            for s, side in enumerate(('left', 'right'))
        ], axis=1)
        cur_pos_env = anchor_env_np[:, :, :3].copy()
        if trial_idx > 0 and args.jitter_mm > 0.0:
            cur_pos_env = state['base_link_pose_w'].double().cpu().numpy()[:, :, :3] - env_origins_np[:, None, :]
        cur_angles = np.zeros((num_envs, 2, 3), dtype=np.float64)

        experts = [
            SingleLaneRoutingExpert(
                env_id=i,
                board_spec=board_spec,
                route_plan=route_plan,
                start_mode=args.start_mode,
                wire_length_m=args.wire_length_m,
                wire_radius_m=args.wire_radius_m,
                anchor_poses_wxyz=anchor_wxyz_np[i],
                initial_q_active=cur_q_active[i],
                origin_xyz=env_origins_np[i],
                right_meshes=right_meshes,
                segment_contact=segment_mesh_id is not None,
                anchor_squeeze=args.left_anchor_squeeze,
                soft_wire_lift_m=soft_wire_lift_m,
                handoff_reserve_m=guided_handoff_reserve_m,
                routing_gate_mode=args.routing_gate_mode,
                bypass_fixtures=tuple(row for row in archive.mesh_plan['entries']
                                      if row['name'].startswith(('peg', 'bore_'))),
            )
            for i in range(num_envs)
        ]

        previous_applied = np.zeros((num_envs, 24))
        if measured_ei_policy:
            stereo.control_fixtures = [({}, {}, None) for _ in range(num_envs)]
        optical_ei_rotation = [None]*num_envs
        for expert, material_s, initial_nodes, origin in zip(
            experts, rest_material_s, rod_nodes_gpu.double().cpu().numpy(), env_origins_np, strict=True,
        ):
            expert.rgb_requires_ei = measured_ei_policy
            expert.rgb_ei_probe_only = args.stereo_qualification == 'ei_probe'
            expert.rest_material_s = material_s
            expert.previous_sdk_nodes = initial_nodes - origin

        writers = []
        if args.collect_routing_data:
            writers = [
                RoutingEpisodeWriter(
                    output / 'demonstrations', episode_id=f'{run_uuid}:{trial_idx}:{i}',
                    seed=args.seed + trial_idx, env_id=i, git_sha=git_sha, config_sha=config_sha,
                    solver_sha=solver_sha,
                    board=(board_spec.name if args.micro_seed is None else
                           f'{board_spec.name}@micro-{args.micro_fixtures}-{args.micro_seed}'),
                    wire_spec=wire_spec_label, length=args.wire_length_m, radius=args.wire_radius_m,
                    EI=args.wire_ei, Lg=lg,
                    tilt=round(math.degrees(math.asin(float(board_spec.bores[0].bore.frame[2, 1]))), 6),
                )
                for i in range(num_envs)
            ]

        # Bootstrap contact dictionary at window 0
        contacts_latest = [
            {
                'right_thumb_n': 0.0, 'right_thumb_station_m': None,
                'right_index_n': 0.0, 'right_index_station_m': None, 'right_other_n': 0.0,
                'left_total_n': 0.0, 'left_palm_n': 0.0, 'left_station_m': None,
                'left_loaded_digits': 0, 'left_digit_loads_n': (0.0,) * 5,
                'table_n': 0.0, 'fixture_loads_n': {},
            }
            for _ in range(num_envs)
        ]

        record_traj = (trial_idx == 0)
        rgb_waits = [0] * num_envs
        for expert in experts:
            expert.rgb_control = optical_policy
            expert.rgb_route1 = route1
            if route1:
                expert.bore_limit_m = STRICT_BORE_LIMIT_M
            expert.rgb_guide_enabled = args.route1_guide_mode == 'enabled'
            expert.rgb_hold_probe = args.stereo_qualification == 'pickup_hold'
            if route1:
                expert.rgb_visual_control_stage = 'visuotactile'
        route1_by_lane = [dict(windows=0, motion_windows=0, risk_windows=0, risk_slowed_windows=0,
                               peak_risk=0., rejections={}, optical_sweep_inconclusive_windows=0,
                               fixture_translation_windows=0, fixture_escape_windows=0,
                               tactile_microstep_windows=0, expert_fallback_windows=0, diffusion_windows=0)
                          for _ in experts] if route1 else []
        bypass_fixture_templates = tuple(expert.bypass_fixtures for expert in experts)
        decisions = [RoutingPolicyMetrics() for _ in range(num_envs)]
        stereo_rows = [[] for _ in range(num_envs)]
        recovery_gates = [RoutingRecoveryGate() for _ in range(num_envs)] if use_skill else []
        guided_horizons = [GuidedRoutingHorizon() for _ in range(num_envs)] if guided_diffusion else []
        guided_lane_counts = [dict(authority_windows=0, learner_applied_windows=0, retained_windows=0,
                                   shield_progress_windows=0, shield_recenter_windows=0, shield_retreat_windows=0,
                                   shield_hold_windows=0, shield_stop_windows=0, handoff_brake_windows=0,
                                   shield_physical_rejections={},
                                   expert_fallback_windows=0, shield_axis_align_windows=0,
                                   shield_peg_support_windows=0, visual_tactile_switches=0,
                                   visual_tactile_windows=0, visual_tactile_motion_windows=0)
                              for _ in range(num_envs)] if guided_diffusion else []
        guided_recenter_streak = [0] * num_envs if guided_diffusion else []
        guided_timing_by_lane = [[] for _ in range(num_envs)] if guided_diffusion else []
        disturbance_left_m = np.full(num_envs, args.skill_disturbance_mm / 1000.)
        skill_generator = None
        if use_diffusion:
            skill_generator = torch.Generator(device=device).manual_seed(int(args.seed) + trial_idx)
        sensor_rest_s = np.linspace(0., args.wire_length_m, node_count)
        anchor_refs = [None] * num_envs
        previous_rot = [None] * num_envs
        previous_contact_load = [None] * num_envs
        previous_residual = np.zeros((num_envs, 3), dtype=np.float64)
        traj_time, traj_stage, traj_actions, traj_nodes, traj_wrists = [], [], [], [], []
        traj_loads, traj_right_pads, traj_right_meshes = [], [], []
        traj_right_q_measured, traj_right_q_target = [], []
        traj_left_q_measured, traj_left_q_target = [], []
        pickup_sdk_forces = []
        pickup_sdk_by_lane, pickup_sdk_right_links = [], []
        pickup_sdk_start_nodes, pickup_sdk_start_velocities = {}, {}
        load_fields = (
            'left_total_n', 'right_thumb_n', 'right_index_n', 'right_other_n', 'bore_0_n', 'table_n',
            'left_palm_n', 'left_loaded_digits',
        )

        for expert, lock in zip(experts, fixture_locks):
            pegs_ready = lock.pegs_ready(len(board_spec.pegs), require_dense=stereo.depth_head is not None)
            ready = pegs_ready and len(lock.bores) == len(board_spec.bores)
            if args.stereo_qualification == 'fixture_scan' or not ready:
                expert.stage = 'clear_view_fixture_scan'
                expert.done = True
                if not ready:
                    expert.failure_reason = 'clear_view_fixture_scan_unavailable'
        for win_idx in range(0 if all(exp.done for exp in experts) else max_windows_per_trial):
            if sim.current_time_step_index + SUBSTEPS_PER_CTRL > max_sdk_step:
                break
            window_started = perf_counter()
            sim_t = win_idx * DT_CTRL
            link_wxyz_np = state['link_pose_wxyz'].double().cpu().numpy()
            nodes_w_np = rod_nodes_gpu.double().cpu().numpy()
            base_w_np = state['base_link_pose_w'].double().cpu().numpy()
            visual_samples = None
            online_records = []
            grasps = optical_pads = None
            if optical_policy:
                grasps, optical_pads = [], []
                if measured_ei_policy:
                    stereo.fusion_transition = []
                    optical_active_q = np.stack([
                        state['q'][:, side_idx, batch.sides[side].active_ids].double().cpu().numpy()
                        for side_idx, side in enumerate(('left', 'right'))
                    ], axis=1)
                for i, measured in enumerate(contacts_latest):
                    pads_now = compute_hand_pad_sites_world(link_wxyz_np[i], body_names)
                    experts[i].rgb_world_contacts = measured['fixture_loads_n']
                    hand_positions = link_wxyz_np[i][:, optical_hand_links, :3] - env_origins_np[i]
                    hand_bounds = np.stack((hand_positions.min(axis=1)-.006,
                                            hand_positions.max(axis=1)+.006), axis=1)
                    optical_pads.append((pads_now['right']['pinch_mid'] - env_origins_np[i],
                                         pads_now['left']['pocket'] - env_origins_np[i], hand_bounds))
                    hints = {}
                    left_ok = ((measured['left_palm_n'] >= .15 and measured['left_loaded_digits'] >= 2)
                               if measured_ei_policy else measured['left_total_n'] >= .45)
                    load_pair = measured.get('hand_weight_n')
                    air_palm_supported = (
                        measured_ei_policy and experts[i].stage == 'airborne_stabilize'
                        and load_pair is not None and load_pair[0] >= .04
                        and measured['left_palm_n'] >= .70 and measured['left_loaded_digits'] >= 1
                        and measured['left_total_n'] >= 1.5
                    )
                    if left_ok or air_palm_supported:
                        hints['left'] = pads_now['left']['pocket'] - env_origins_np[i]
                    if min(measured['right_thumb_n'], measured['right_index_n']) >= (.35 if measured_ei_policy else .12):
                        right_now = pads_now['right']
                        anchor = right_now['pinch_mid']
                        if route1 and args.start_mode == 'airborne' and experts[i].stage in (
                            'airborne_stabilize', 'route_peg',
                        ):
                            anchor = right_now['base_pos'] + right_now['base_rot'] @ RIGHT_PINCH_POCKET_LOCAL_M
                        hints['right'] = anchor - env_origins_np[i]
                    grasps.append(hints)
                    if measured_ei_policy:
                        if route1:
                            stereo.fixture_loads[i] = measured['fixture_loads_n']
                        rotations = np.stack([pads_now[side]['base_rot'] for side in ('left','right')])
                        old_rot = optical_ei_rotation[i]
                        ang = (np.zeros((2,3)) if old_rot is None else
                               Rotation.from_matrix(rotations@old_rot.transpose(0,2,1)).as_rotvec()/DT_CTRL)
                        optical_ei_rotation[i] = rotations
                        pads_visual = np.stack([link_wxyz_np[i, side_idx, ids].copy()
                                                for side_idx, ids in enumerate(pad_bodies)])
                        pads_visual[..., :3] -= env_origins_np[i]
                        optical_bores, optical_pegs, _ = stereo.control_fixtures[i]
                        fixtures = fixture_tensor(replace(
                            board_spec,
                            bores=tuple(replace(b,bore=optical_bores[b.slot]) for b in board_spec.bores if b.slot in optical_bores),
                            pegs=tuple(optical_pegs.values()),
                        ))
                        exogenous = dict(wrist_pos=base_w_np[i,:,:3]-env_origins_np[i], wrist_rot=base_w_np[i,:,3:7],
                                         wrist_angular_vel=ang, active_q=optical_active_q[i], pad_poses=pads_visual,
                                         per_finger_n=np.asarray((measured['left_digit_loads_n'],
                                                                  measured.get('right_digit_loads_n',(0.,)*5))),
                                         palm_n=np.asarray((measured['left_palm_n'], measured.get('right_palm_n',0.))),
                                         fixtures=fixtures)
                        stereo.fusion_transition.append((previous_applied[i],exogenous,measured.get('hand_weight_n')))
            skill_windows = any(not lane.done and lane.stage in skill_stages for lane in experts)
            perception_tick = args.perception_mode != 'ground_truth' and win_idx % args.stereo_control_stride == 0
            if stereo is not None and (
                stereo.wants_dataset_frame(win_idx, experts)
                or (not stereo.dataset_profile and (
                    perception_tick or win_idx == 0 or (args.perception_mode == 'ground_truth' and skill_windows)
                    or stereo.wants_recording_frame(trial_idx, win_idx)
                ))
            ):
                sensor_started = perf_counter()
                visual_samples = stereo.capture(
                    trial_idx, win_idx, runtime, nodes_w_np, link_wxyz_np, experts, grasps, optical_pads,
                )
                sensor_elapsed = (perf_counter() - sensor_started) * 1000.
                stereo.capture_times.append(sensor_elapsed)
                if skill_windows:
                    skill_sensor_times.append(sensor_elapsed)
            elif optical_policy:
                visual_samples = [None if expert.done else stereo._control_frame(trial_idx, win_idx, i, None,
                                                                                grasps[i], expert,
                                                                                optical_pads=optical_pads[i])
                                  for i, expert in enumerate(experts)]
            left_active_q = state['q'][:, 0, batch.sides['left'].active_ids].detach().cpu().numpy()
            right_active_q = state['q'][:, 1, batch.sides['right'].active_ids].detach().cpu().numpy()

            des_q_all = np.zeros_like(cur_q_active)
            des_pos_all = np.zeros_like(cur_pos_env)
            des_ang_all = np.zeros_like(cur_angles)
            actions_24d = np.zeros((num_envs, 24), dtype=np.float64)

            nodes_vel = None
            if writers or (use_mpc and any(expert.stage in mpc_stages for expert in experts)) or (
                use_skill and policy_mode != 'stereo' and skill_windows and not optical_policy
            ):
                nodes_vel = torch.as_tensor(runtime.solver.velocities(), device=device).double().cpu().numpy()
            for i in range(num_envs):
                expert = experts[i]
                was_active = not expert.done
                data_stage = expert.stage
                owned_before_step = guided_diffusion and (
                    expert.guided_owned_stage == data_stage or (
                        optical_policy and expert.rgb_visual_control_stage is not None and data_stage in skill_stages
                    ))
                data_subgoal = expert._current_subgoal()
                pads_i = compute_hand_pad_sites_world(link_wxyz_np[i], body_names)
                pads_i['left']['active_q_rad'] = left_active_q[i]
                pads_i['right']['active_q_rad'] = right_active_q[i]
                if experts[i].stage == 'terminal_regrasp':
                    pads_i['right']['collision_points_w'] = np.concatenate([
                        rotated_points(link_wxyz_np[i, 1, body], points) for body, points in right_collision_shapes
                    ])
                if route1 and was_active and data_stage in ('pickup_raise_for_power', 'airborne_power_wrap',
                                                           'dual_handoff_lift'):
                    for side, shape_set in (('left', compact_left_shapes), ('right', right_collision_shapes)):
                        axis = int(side == 'right')
                        world_shapes = [rotated_points(link_wxyz_np[i, axis, body], points) for body, points in shape_set]
                        pads_i[side]['entry_points'] = np.concatenate(world_shapes) - env_origins_np[i]
                        if data_stage == 'dual_handoff_lift':
                            pads_i[side]['entry_bounds'] = np.array([
                                [shape.min(axis=0), shape.max(axis=0)] for shape in world_shapes
                            ]) - env_origins_np[i]
                    pads_i['left']['entry_link_names'] = left_entry_link_names
                if compact_left_shapes and was_active and data_stage in ('route_peg', 'thread_send', 'thread_pull'):
                    left_min_x = min(float(rotated_points(link_wxyz_np[i, 0, body], points)[:, 0].min())
                                     for body, points in compact_left_shapes)
                    pads_i['left']['collision_min_x_env_m'] = left_min_x - env_origins_np[i, 0]
                nodes_env_i = nodes_w_np[i] - env_origins_np[i][None, :]
                right_mesh_poses = None
                if experts[i].stage in ('thread_bypass', 'fixture_relay') or (
                    args.board == 'slalom_three_guided' and experts[i].stage == 'terminal_regrasp'
                ):
                    right_mesh_poses = link_wxyz_np[i, 1, right_mesh_body_ids].copy()
                    right_mesh_poses[:, :3] -= env_origins_np[i]
                observed_nodes, observed_bores, observed_tip, observed_pegs = (None, None, None, None)
                policy_velocity = nodes_vel[i] if nodes_vel is not None else None
                lane_guard, lane_left_guard = native_guard, left_native_guard
                online_record = None
                lane_material = material_features
                if measured_ei_policy and expert.rgb_ei_nm2 is not None:
                    lane_material = _routing_material(args.wire_radius_m, density, gravity_m_s2, expert.rgb_ei_nm2)
                if optical_policy:
                    if not was_active:
                        continue
                    requires_fixtures = data_stage in (
                        'terminal_regrasp', 'whole_wire_lift', 'route_peg', 'thread_send',
                        'thread_bypass', 'thread_receive', 'thread_pull', 'fixture_relay', 'regrasp_and_recover',
                    )
                    if measured_ei_policy and requires_fixtures and expert.rgb_ei_nm2 is None:
                        expert.done = True
                        expert.failure_reason = 'routing_ei_unobservable'
                        continue
                    optical, source = _rgb_routing_control(
                        visual_samples[i], node_count, requires_fixtures=requires_fixtures)
                    tactile_only = optical is None and _rgb_pickup_tactile_only(
                        data_stage, expert.rgb_pickup_wrist_goal, descending=expert.rgb_descend_s is not None,
                        route1=route1,
                    )
                    if tactile_only:
                        source = ('stereo_locked_tactile_pickup' if route1 and expert.rgb_pickup_lock.sites is not None
                                  else 'stereo_pickup_reacquiring' if route1 and data_stage in ('pickup_descend','pickup_retry')
                                  else 'tactile_pickup')
                    stereo.control_sources[source] = stereo.control_sources.get(source, 0) + 1
                    online_record = dict(trial=trial_idx, lane=i, window=win_idx, stage=data_stage,
                                         control_source=source, decision='hold_missing_rgb')
                    online_records.append(online_record)
                    if optical is None and not tactile_only:
                        rgb_waits[i] += 1
                        expert.stage_enter_s += DT_CTRL
                        _hold_measured_wrists(cur_pos_env[i], cur_angles[i], base_w_np[i], env_origins_np[i],
                                              expert.anchor_rot, np.stack([pads_i[side]['base_rot']
                                                                          for side in ('left', 'right')]))
                        if guided_diffusion:
                            guided_horizons[i].clear()
                        if rgb_waits[i] >= 60:
                            expert.failure_reason, expert.done = 'stereo_required_geometry_unavailable', True
                        continue
                    rgb_waits[i] = 0
                    if optical is not None:
                        expert.rgb_handoff_visible_fraction = optical.visible_fraction
                        observed_nodes, observed_tip = optical.wire_nodes_m, optical.tip_m
                        observed_bores, observed_pegs = optical.bores, optical.pegs
                        policy_velocity = optical.wire_velocity_m_s
                    if observed_bores and observed_pegs:
                        registered_board = (dict(board_front_x=expert.rgb_board_front_x,
                                                 board_thickness=board_spec.board_size_m[0]) if route1 else {})
                        lane_guard = _rgb_wrist_guard(native_guard, fixture_meshes, observed_bores, observed_pegs,
                                                      optical.peg_axis, **registered_board)
                        lane_left_guard = _rgb_wrist_guard(left_native_guard, fixture_meshes, observed_bores,
                                                           observed_pegs, optical.peg_axis, **registered_board)
                        expert.rgb_handoff_peg_axis = optical.peg_axis
                        expert.bypass_fixtures = _rgb_fixture_meshes(
                            bypass_fixture_templates[i], observed_bores, observed_pegs, optical.peg_axis)
                    for key, present in (('centerline', optical is not None), ('bore', bool(observed_bores)),
                                         ('peg', bool(observed_pegs))):
                        stereo.visual_signal_frames[key] += int(present)
                    online_record.update(decision='tactile_pickup' if tactile_only else 'rgb_state_machine',
                                         fresh_rgb=False if tactile_only else optical.fresh,
                                         visible_station_fraction=0. if tactile_only else optical.visible_fraction,
                                         fixture_observed=bool(observed_bores and observed_pegs),
                                         tip_gate=None if tactile_only else optical.tip_gate,
                                          right_pinch_load_n=[contacts_latest[i]['right_thumb_n'],
                                                              contacts_latest[i]['right_index_n']],
                                          left_palm_load_n=contacts_latest[i]['left_palm_n'],
                                          left_loaded_digits=contacts_latest[i]['left_loaded_digits'],
                                          left_digit_loads_n=contacts_latest[i]['left_digit_loads_n'],
                                         estimation_axes='bore_mount_prior_and_bilateral_peg_axis')
                elif visual_samples is not None and not experts[i].done:
                    observed_nodes, observed_bores, observed_tip, observed_pegs = visual_samples[i]
                if route1:
                    tracker = stereo.control_wires[i]
                    expert.rgb_guide_evidence = getattr(tracker, 'guide_evidence', None)
                    expert.rgb_bore_continuation_m = tracker.bore_calibrated_exposure_m
                    expert.rgb_causal_exit_m = tracker.bore_continuation_lower_m
                    if expert.rgb_causal_release and expert.rgb_bore_continuation_m is None:
                        expert.rgb_bore_continuation_m = tracker.bore_continuation_lower_m
                    evidence = expert.rgb_guide_evidence
                    guide = expert.rgb_left_guide
                    guide.fixture_lookahead_m = None
                    guide.lookahead_eligible = False
                    if (data_stage == 'thread_send' and expert.send_staged
                            and guide.phase is None and not guide.attempted
                            and observed_pegs and len(observed_bores or ()) == 1):
                        bore = next(iter(observed_bores.values()))
                        measured = contacts_latest[i]
                        direction = bore.frame[:, 1]
                        pad = pads_i['right']['pinch_mid']-env_origins_np[i]
                        upstream = float((pad-bore.center_m)@direction)
                        if -.065 <= upstream <= -.012:
                            guide.lookahead_eligible = bool(
                                evidence is not None and (evidence.entry_ready or evidence.crossing_ready)
                                and measured['fixture_loads_n'].get(next(iter(observed_bores)),0.) <= .15
                                and min(measured['right_thumb_n'],measured['right_index_n']) >= .35
                            )
                            poses = link_wxyz_np[i,1,right_mesh_body_ids].copy()
                            poses[:, :3] -= env_origins_np[i]
                            offsets = np.array([0.,.002,.004])[:,None]*direction
                            guide.fixture_lookahead_m = lane_guard.fixture_translation_clearances(
                                poses,offsets,refine_below_m=.012,
                            )
                    if data_stage in ('thread_send', 'thread_bypass', 'thread_receive') and tracker.bore_calibrated_tip_m is not None:
                        observed_tip = tracker.bore_calibrated_tip_m
                c_pos, c_rot, c_q = experts[i].step(
                    sim_t, nodes_env_i, pads_i, contacts_latest[i], right_mesh_poses=right_mesh_poses,
                    observed_nodes=observed_nodes, observed_bores=observed_bores, observed_tip=observed_tip,
                    observed_pegs=observed_pegs,
                )
                if route1 and was_active and expert.start_mode == 'airborne':
                    online_record.update(
                        airborne_verified_stub_m=expert.rgb_air_stub_lock.length_m,
                        airborne_stub_measurement=expert.rgb_air_stub_observation,
                        airborne_stub_candidates=len(expert.rgb_air_stub_lock.samples),
                        airborne_material_station_m=expert.rgb_air_stub_station_m,
                        airborne_inconsistent_station_windows=expert.rgb_air_stub_inconsistent_windows,
                    )
                if route1 and was_active and data_stage in (
                    'pickup_raise_for_power', 'airborne_power_wrap', 'dual_handoff_lift',
                ):
                    right_material_station = expert.rgb_grip_material_stations
                    online_record.update(
                        right_pinch_site_m=(pads_i['right']['pinch_mid']-env_origins_np[i]).tolist(),
                        left_base_m=(pads_i['left']['base_pos']-env_origins_np[i]).tolist(),
                        left_pocket_m=(pads_i['left']['pocket']-env_origins_np[i]).tolist(),
                        left_q_rad=left_active_q[i].tolist(),
                        right_grip_blend=expert.rgb_airborne_grip_blend,
                        right_grip_pause=expert.rgb_grip_pause,
                        right_grip_motion_inhibit=expert.rgb_grip_motion_inhibit,
                        right_closure_frozen=expert.rgb_grip_closure_frozen,
                        right_thumb_opposition_delta_rad=expert.rgb_thumb_opposition_delta_rad,
                        right_wrist_world_m=pads_i['right']['base_pos'].tolist(),
                        right_wrist_command_m=c_pos[1].tolist(),
                        right_low_force_windows=expert.rgb_grip_low_windows,
                        right_pinched_right_material_station_m=list(right_material_station),
                        right_station_recession_mm=(None if expert.rgb_grip_station is None or
                                                    any(station is None for station in right_material_station) else
                                                    1000.*(expert.rgb_grip_station-.5*sum(right_material_station))),
                        compact_underreach_mm=1000.*expert.rgb_power_entry.extra_drop_m,
                        right_active_q_rad=pads_i['right']['active_q_rad'].tolist(),
                        right_active_target_rad=c_q[1].tolist(),
                        right_flexion_command_lead_rad=(c_q[1,1:3]-pads_i['right']['active_q_rad'][1:3]).tolist(),
                        isolated_hold_station_slip_mm=(
                            None if expert.rgb_hold_probe_station_m is None
                            or any(station is None for station in right_material_station) else
                            1000.*abs(.5*sum(right_material_station)-expert.rgb_hold_probe_station_m)
                        ),
                        left_palm_confirmed=expert.rgb_power_entry.palm_latched,
                        left_palm_recent_hits=list(expert.rgb_power_entry.palm_hits),
                        left_palm_missing_windows=expert.rgb_power_entry.palm_missing_windows,
                        left_power_close_s=expert.table_power_close_s,
                        left_power_locked=expert.table_power_locked,
                        left_vertical_entry=expert.rgb_power_entry.vertical_entry,
                        left_low_load_continue_windows=expert.rgb_power_entry.low_load_windows,
                        left_low_load_continue_mm=1000.*expert.rgb_power_entry.low_load_travel_m,
                        handoff_gates=expert.rgb_handoff_gates.copy(),
                        left_entry_outboard_ready=expert.rgb_power_entry.ready,
                        left_palm_confirmation_windows=sum(expert.rgb_power_entry.palm_hits),
                        left_handoff_target_m=(None if expert.rgb_wrap_wire_target is None
                                               else expert.rgb_wrap_wire_target.tolist()),
                    )
                if optical_policy:
                    # Keep the simulator reference strictly on the data-logging side.
                    reference_nodes = nodes_w_np[i] - env_origins_np[i]
                    if expert.rgb_air_regrasp_plan is not None:
                        online_record['planned_air_regrasp'] = {
                            k:v for k,v in expert.rgb_air_regrasp_plan.items() if k != 'tip_before_m'
                        }
                        online_record['registered_right_station_m'] = expert._registered_send_station()
                        online_record['registered_anchor_epoch'] = len(expert.ledger.handoff_events)
                    if optical is not None:
                        online_record['gripped_overhang_m'] = optical.gripped_overhang_m
                        online_record['tip_reacquisitions'] = optical.tip_reacquisitions
                        online_record['ribbon_depth_authority'] = getattr(optical, 'ribbon_depth_authority', None)
                        online_record['common_camera_bias_m'] = optical.common_camera_bias_m
                        online_record['fixture_contact_offsets_m'] = optical.fixture_contact_offsets_m
                        online_record['table_z_w_m'] = expert.table_top_z + env_origins_np[i,2]
                        online_record['board_front_x_w_m'] = (
                            None if expert.rgb_board_front_x is None else expert.rgb_board_front_x+env_origins_np[i,0])
                        online_record['registered_fixture_position_errors_mm'] = {
                            **{slot: (1000.*(np.asarray(spec.center_m)-expert.pegs_by_id[slot].center_m)).tolist()
                               for slot, spec in observed_pegs.items()},
                            **{slot: (1000.*(np.asarray(spec.center_m)-expert.bores_by_id[slot].center_m)).tolist()
                               for slot, spec in observed_bores.items()},
                        }
                    if measured_ei_policy and optical is not None:
                        online_record['fusion_solve_ms'] = optical.fusion_solve_ms
                        online_record['optical_bias_m'] = optical.optical_bias_m
                        online_record['ei_hat'] = expert.rgb_ei_nm2
                        if expert.rgb_terminal_station_m is not None:
                            online_record['terminal_requested_overhang_mm'] = 1000.*(
                                expert.wire_length_m-expert.rgb_terminal_station_m)
                        online_record['ei_audit'] = expert.rgb_ei_audit.copy()
                        if optical.fgn_prediction_m is not None:
                            error_mm = 1000.*np.linalg.norm(optical.fgn_prediction_m-reference_nodes, axis=-1)
                            online_record['fgn_h1_error_mm'] = float(error_mm.mean())
                            left_index = optical.fusion_grasp_indices.get('left')
                            if left_index is not None:
                                online_record['fgn_h1_working_error_mm'] = float(error_mm[left_index:].mean())
                            online_record['fgn_prior_accepted'] = optical.fgn_prior_accepted
                            online_record['fgn_prior_innovation_mm'] = optical.fgn_prior_innovation_mm
                    if data_stage in ('pickup_descend', 'pickup_tactile_close', 'pickup_tactile_recenter',
                                      'pickup_micro_lift_verify', 'pickup_retry', 'pickup_raise_for_power',
                                      'airborne_power_wrap', 'dual_handoff_lift'):
                        right = pads_i['right']
                        online_record['right_pad_gap_mm'] = 1000. * float(np.linalg.norm(right['thumb'] - right['index']))
                        online_record['min_right_pad_z_m'] = float(min(right['thumb'][2], right['index'][2]) - env_origins_np[i, 2])
                        online_record['micro_lift_bilateral_windows'] = expert.dwell if data_stage == 'pickup_micro_lift_verify' else None
                        online_record['pickup_retry_count'] = expert.rgb_pickup_audit['retries']
                        if data_stage == 'pickup_retry':
                            online_record['pickup_retry_budget'] = {
                                **expert.rgb_retry_audit, 'episode_windows_remaining': args.max_windows-win_idx-1,
                            }
                        online_record['pickup_projection_failures'] = expert.rgb_pickup_audit.get(
                            'projection_failures', 0)
                        online_record['pickup_consensus_pending'] = expert.rgb_pickup_audit.get(
                            'consensus_pending', 0)
                        if data_stage in ('pickup_raise_for_power', 'airborne_power_wrap', 'dual_handoff_lift'):
                            relative = reference_nodes - (right['pinch_mid'] - env_origins_np[i])
                            nearest = relative[np.argmin(np.linalg.norm(relative, axis=1))]
                            online_record['score_wire_relative_to_right_pad_m'] = nearest.tolist()
                    if optical is not None:
                        error = 1000.*(observed_tip-reference_nodes[-1])
                        online_record['control_tip_error_mm'] = float(np.linalg.norm(error))
                        online_record['control_material_node_mae_mm'] = 1000.*float(
                            np.linalg.norm(observed_nodes-reference_nodes,axis=-1).mean())
                        if data_stage == 'thread_send':
                            online_record['control_tip_xyz_error_mm'] = error.tolist()
                            online_record['send_staged'] = expert.send_staged
                            online_record['feed_insertion_mm'] = 1000.*expert.feed_insertion_m
                pickup_done_stages = ('terminal_regrasp', 'route_peg') if route1 else ('dual_handoff_lift', 'route_peg')
                if args.stereo_qualification == 'pickup_hold' and expert.rgb_hold_probe_windows >= 500:
                    expert.done = True
                    expert.rgb_pickup_audit['isolated_hold_windows'] = expert.rgb_hold_probe_windows
                    online_record['pickup_hold_qualification_reached'] = True
                if args.stereo_qualification == 'pickup' and expert.stage in pickup_done_stages:
                    expert.done = True
                    online_record['pickup_qualification_reached'] = expert.stage
                if (args.stereo_qualification == 'ei_probe' and expert.rgb_ei_nm2 is not None
                        and win_idx-expert.rgb_ei_audit['lock_tick'] >= 10):
                    expert.done = True
                    online_record['ei_qualification_reached'] = True
                if optical_policy and expert.done:
                    online_record['decision'] = 'terminated'
                    _hold_measured_wrists(cur_pos_env[i], cur_angles[i], base_w_np[i], env_origins_np[i],
                                          expert.anchor_rot, np.stack([pads_i[side]['base_rot']
                                                                       for side in ('left', 'right')]))
                    continue
                if record_traj and i == 0:
                    observed_right_meshes = link_wxyz_np[i, 1, right_mesh_body_ids].copy()
                    observed_right_meshes[:, :3] -= env_origins_np[i]
                    traj_right_meshes.append(observed_right_meshes)
                    active_right = batch.sides['right'].active_ids
                    traj_right_q_measured.append(state['q'][i, 1, active_right].detach().cpu().numpy().copy())
                    traj_left_q_measured.append(left_active_q[i].copy())
                    traj_right_q_target.append(c_q[1].copy())
                    traj_left_q_target.append(c_q[0].copy())
                    measured = contacts_latest[0]
                    traj_loads.append([measured[field] for field in load_fields[:4]]
                                      + [measured['fixture_loads_n'].get('bore_0', 0.0)]
                                      + [measured[field] for field in load_fields[5:]])
                    traj_right_pads.append(np.stack([pads_i['right'][key] - env_origins_np[0]
                                                     for key in ('thumb', 'index', 'pocket')]))
                des_q_all[i] = np.clip(c_q, q_lo[None, :], q_hi[None, :])
                des_pos_all[i] = c_pos
                for s in range(2):
                    des_ang_all[i, s] = _intrinsic_xyz_from_world_rot(experts[i].anchor_rot[s], c_rot[s])
                actions_24d[i] = compute_normalized_24d_action(
                    cur_q_active[i], cur_pos_env[i], cur_angles[i],
                    des_q_all[i], des_pos_all[i], des_ang_all[i],
                    wrist_rate_m_s=wrist_rate,
                )

                expert_action_for_demo = actions_24d[i].copy() if writers else None
                current = contacts_latest[i]
                if optical_policy:
                    nodes_env_i = observed_nodes
                if optical_policy and observed_nodes is not None:
                    local_pads = {side: {pad: pads_i[side][pad] - env_origins_np[i] for pad in ('thumb', 'index', 'pocket')}
                                  for side in ('left', 'right')}
                    current = _rgb_material_contacts(current, local_pads, observed_nodes, sensor_rest_s)
                wrist_rotations = np.stack([pads_i[side]['base_rot'] for side in ('left', 'right')])
                prev_rotation = previous_rot[i]
                previous_rot[i] = wrist_rotations
                contact_load = np.array([
                    current['left_total_n'], current['right_thumb_n'], current['right_index_n'], current['table_n'],
                ])
                prior_load = previous_contact_load[i]
                previous_contact_load[i] = contact_load
                last_residual = previous_residual[i].copy()
                previous_residual[i] = 0.0
                if use_mpc and anchor_refs[i] is None and (
                    data_stage in ('dual_handoff_lift', 'terminal_regrasp', 'whole_wire_lift',
                                   'route_peg', 'thread_send', 'thread_bypass', 'thread_receive', 'thread_pull')
                    and current['left_total_n'] >= 0.15
                ):
                    anchor_refs[i] = pocket_anchor(
                        nodes_env_i, rest_material_s[i], base_w_np[i, 0, :3] - env_origins_np[i], base_w_np[i, 0, 3:],
                    )

                target_slot = None if data_subgoal is None else data_subgoal['fixture_id']
                control_fixtures = fixture_features
                optical_fixtures_ready = not optical_policy or bool(observed_bores and observed_pegs)
                if optical_policy and optical_fixtures_ready:
                    control_fixtures = fixture_tensor(replace(
                        board_spec, bores=tuple(replace(b, bore=observed_bores[b.slot]) for b in board_spec.bores),
                        pegs=tuple(observed_pegs.values()) if observed_pegs is not None else (),
                    ))
                    if observed_pegs:
                        control_fixtures[1, 3:6] = optical.peg_axis
                probe_label = None
                if probes and (expert.done or data_stage != expert.stage or data_stage not in mpc_stages):
                    probes[i].remaining = 0
                # Route 1 owns send alignment through its optical fixture and tactile/FK state.
                if (not route1 and not use_skill_safety and was_active
                        and data_stage == expert.stage and data_stage in mpc_stages
                        and (target_slot in expert.bores_by_id or (
                            data_stage == 'route_peg' and target_slot in expert.pegs_by_id
                        ))):
                    decision_started = perf_counter()
                    is_peg = data_stage == 'route_peg'
                    slot_index = int(target_slot.rsplit('_', 1)[-1])
                    bore = None if is_peg else expert.bores_by_id[target_slot]
                    axis = np.array([1., 0., 0.]) if is_peg else bore.frame[:, 1]
                    axial_tip = 0.0
                    if not is_peg:
                        tip_offset = nodes_env_i[-1] - bore.center_m
                        axial_tip = float(tip_offset @ axis)
                    if is_peg or -0.120 <= axial_tip <= 0.008:
                        if not is_peg:
                            decisions[i].bore_error_mm.append(
                                float(np.linalg.norm(tip_offset - axial_tip * axis) * 1000.0),
                            )
                        nominal = actions_24d[i].copy()
                        allowed = (
                            (is_peg or expert.send_staged) and routing_contact_stable(prior_load, contact_load)
                            and expert.peak_bore_conservative_upper_m <= 0.00015
                        )
                        if (policy_mode == 'expert' and not counterfactual) or not allowed or not optical_fixtures_ready:
                            if probes:
                                probes[i].remaining = 0
                            reason = ('expert' if policy_mode == 'expert' else
                                      'invalid_visual_fixture' if not optical_fixtures_ready else 'contact_or_stage')
                            choice = RoutingChoice(nominal, reason, (perf_counter() - decision_started) * 1000.)
                        else:
                            poses = link_wxyz_np[i, 1, right_mesh_body_ids].copy()
                            poses[:, :3] -= env_origins_np[i]
                            angle_limit = min(1.42, float(ROTATION_CONTRACT['angle_limit_rad']) - 0.05)
                            bore_margin_m = (soft_wire_bore_margin_m(float(lane_material[2]), gravity_length_m=float(lane_material[1]))
                                             if use_mpc and not is_peg else 0.)
                            guard = partial(
                                native_guard.verify, nominal=nominal, nodes=nodes_env_i, right_mesh_poses=poses,
                                bore_margin_m=bore_margin_m,
                                q=cur_q_active[i], pos=cur_pos_env[i], angles=cur_angles[i],
                                q_low=q_lo, q_high=q_hi, anchor_pos=anchor_env_np[i, 1, :3],
                                anchor_rot=expert.anchor_rot[1], mount_limit=mount_lim,
                                wrist_rate=wrist_rate, angular_limit=angle_limit, bore_axis=axis,
                                spatial=counterfactual or (policy_mpc is not None and policy_mpc.spatial_actions),
                            )
                            if counterfactual:
                                started_burst, proposed = probes[i].propose(data_stage, nominal, axis, expert.anchor_rot[1])
                                changed = np.linalg.norm(proposed - nominal) > 1e-7
                                rejection = guard(proposed, nodes_env_i) if changed else None
                                accepted = changed and rejection is None
                                choice = RoutingChoice(proposed if accepted else nominal,
                                    'counterfactual' if accepted else rejection or 'expert',
                                    (perf_counter() - decision_started) * 1000.)
                                if changed:
                                    probe_label = dict(started=started_burst, remaining=probes[i].remaining,
                                                       applied=accepted, rejection=rejection,
                                                       delta=(proposed - nominal).tolist())
                                    outcome = probe_counts.setdefault(data_stage, {'applied': 0, 'rejected': 0, 'bursts': 0})
                                    outcome['applied' if accepted else 'rejected'] += 1
                                    outcome['bursts'] += int(started_burst)
                                if rejection is not None:
                                    probes[i].remaining = 0
                            elif policy_mpc is None:
                                choice = sag_routing_choice(
                                    nodes_env_i, nominal, bore, policy_lg, guard, started_at=decision_started,
                                )
                            else:
                                measured_wrist_pos = base_w_np[i, :, :3] - env_origins_np[i]
                                pad_poses = np.stack(
                                    [link_wxyz_np[i, side, ids].copy() for side, ids in enumerate(pad_bodies)],
                                )
                                pad_poses[..., :3] -= env_origins_np[i]
                                angular_vel = Rotation.from_matrix(
                                    wrist_rotations @ prev_rotation.transpose(0, 2, 1)
                                ).as_rotvec() / DT_CTRL if prev_rotation is not None else np.zeros((2, 3))
                                anchor_ref = anchor_refs[i]
                                anchor_s, anchor_xyz, existing_drift = (-1., measured_wrist_pos[0], 0.)
                                if anchor_ref is not None:
                                    original_s, ref_local = anchor_ref
                                    anchor_xyz = measured_wrist_pos[0] + wrist_rotations[0] @ ref_local
                                    anchor_s, _ = project_material_station(
                                        nodes_env_i, rest_material_s[i], anchor_xyz, around_s=original_s,
                                    )
                                    existing_drift = anchor_s - original_s
                                pad_centers = pad_poses[..., :3].copy()
                                for hand, side in enumerate(('left', 'right')):
                                    for pad, name in ((0, 'thumb'), (1, 'index'), (5, 'palm')):
                                        pad_centers[hand, pad] = pads_i[side][name] - env_origins_np[i]
                                values = {
                                    'pad_contact_xyz': pad_centers,
                                    'nodes_xyz': nodes_env_i, 'nodes_vel': nodes_vel[i], 'rest_material_s': rest_material_s[i],
                                    'wrist_pos': measured_wrist_pos, 'wrist_rot': base_w_np[i, :, 3:],
                                    'wrist_angular_vel': angular_vel,
                                    'active_q': np.stack((left_active_q[i], right_active_q[i])), 'pad_poses': pad_poses,
                                    'per_finger_n': [current['left_digit_loads_n'], current.get('right_digit_loads_n', (0.,) * 5)],
                                    'palm_n': [current['left_palm_n'], current.get('right_palm_n', 0.0)],
                                    'contact_normal': pack_contact_normals({
                                        pad: detail['normal'] for pad, detail in current.get('contact_details', {}).items()
                                    }),
                                    'fixtures': control_fixtures, 'material': lane_material,
                                    'anchor_s': anchor_s, 'anchor_xyz': anchor_xyz,
                                }
                                fgn_state = {
                                    k: torch.as_tensor(v, dtype=torch.float32, device=device)[None]
                                    for k, v in values.items()
                                }
                                if args.fgn_observation_noise == 'noisy':
                                    fgn_state = perturb_routing_observation(
                                         fgn_state, generator=observation_rng, clean_probability=0.,
                                     )
                                choice = policy_mpc.choose(
                                    fgn_state, nominal, bore_index=None if is_peg else slot_index,
                                    peg_index=slot_index if is_peg else None, guard=guard, command_axis=axis,
                                    previous_residual=last_residual,
                                    active_pegs=tuple(int(name.rsplit('_', 1)[-1]) for name in expert.completed_pegs),
                                    expect_crossing=(not is_peg and -0.018 <= axial_tip and
                                                     not expert.physical_bore_metrics[target_slot]['threaded']),
                                    existing_anchor_drift=existing_drift,
                                    failure_context=(False, False, False,
                                                     anchor_s >= 0 and abs(existing_drift) <= 0.008, True),
                                    started_at=decision_started, rotation_basis=expert.anchor_rot[1],
                                    bore_margin_m=bore_margin_m,
                                )
                            actions_24d[i] = choice.action
                            previous_residual[i] = choice.action[15:18] - nominal[15:18]
                        decisions[i].accept(choice)
                        if use_mpc:
                            phase = mpc_stage_counts.setdefault(data_stage, {})
                            phase[choice.reason] = phase.get(choice.reason, 0) + 1

                left_keepout = None
                if fixture_preplan and was_active and not expert.done and expert.stage in (
                    'route_peg', 'thread_send', 'thread_pull',
                ):
                    support_poses = link_wxyz_np[i, 0, left_mesh_body_ids].copy()
                    support_poses[:, :3] -= env_origins_np[i]
                    left_keepout = _left_fixture_keepout(lane_left_guard, support_poses)
                    speed = np.linalg.norm(left_keepout)
                    if speed > 0.0:
                        direction = left_keepout / speed
                        planned = actions_24d[i, 12:15]
                        planned += max(0., speed - float(planned @ direction)) * direction
                        np.clip(planned, -1., 1., out=planned)

                if owned_before_step and (expert.done or data_stage != expert.stage):
                    _hold_measured_wrists(
                        cur_pos_env[i], cur_angles[i], base_w_np[i], env_origins_np[i],
                        expert.anchor_rot, wrist_rotations,
                    )
                    actions_24d[i].fill(0.)
                    guided_horizons[i].clear()
                    if was_active and not expert.done:
                        guided_lane_counts[i]['handoff_brake_windows'] += 1
                skill_bore_stage = (was_active and data_stage == expert.stage and data_stage in skill_stages
                                    and data_subgoal is not None and data_subgoal['fixture_id'] in expert.bores_by_id)
                if (route1 and was_active and not expert.done and observed_nodes is not None
                        and data_stage in ('route_peg', 'thread_send', 'thread_bypass', 'thread_receive',
                                           'thread_pull', 'regrasp_and_recover')):
                    started = perf_counter()
                    audit = route1_by_lane[i]
                    audit['windows'] += 1
                    command = actions_24d[i].copy()
                    tracker = stereo.control_wires[i]
                    if (stereo.predictor is not None and tracker.state is not None
                            and data_stage in ('route_peg', 'thread_send')):
                        from dh116.physics.routing_perception import RoutingWireBeliefStep

                        _, proprio, _ = stereo.fusion_transition[i]
                        measured = dict(proprio, material=lane_material)
                        _, _, risk = stereo.predictor.risk_forecast(
                            tracker.state, RoutingWireBeliefStep(win_idx + 1, command, measured))
                        audit['risk_windows'] += 1
                        audit['peak_risk'] = max(audit['peak_risk'], risk)
                        if risk > .90:
                            command[12:18] *= .78
                            command[21:24] *= .78
                            audit['risk_slowed_windows'] += 1
                        online_record['fgn_peak_risk'] = risk
                    slot, bore = next(iter(observed_bores.items()))
                    rim_n = current['fixture_loads_n'].get(slot, 0.)
                    if data_stage == 'thread_send' and rim_n >= .15 and not expert.rgb_pre_release_active:
                        axis = bore.frame[:,1]
                        for start in (12, 15):
                            shift = command[start:start+3]
                            shift -= max(0., float(shift @ axis))*axis
                    guards = []
                    angle_limit = min(1.42, float(ROTATION_CONTRACT['angle_limit_rad']) - .05)
                    for side, wrist_guard, ids in ((1, lane_guard, right_mesh_body_ids),
                                                   (0, lane_left_guard, left_mesh_body_ids)):
                        poses = link_wxyz_np[i, side, ids].copy()
                        poses[:, :3] -= env_origins_np[i]
                        order = slice(None) if side == 1 else slice(None, None, -1)
                        guards.append(partial(
                            wrist_guard.verify, nodes=observed_nodes, right_mesh_poses=poses,
                            q=cur_q_active[i][order], pos=cur_pos_env[i][order], angles=cur_angles[i][order],
                            q_low=q_lo, q_high=q_hi, anchor_pos=anchor_env_np[i, side, :3],
                            anchor_rot=expert.anchor_rot[side], mount_limit=mount_lim, wrist_rate=wrist_rate,
                            angular_limit=angle_limit, bore_axis=bore.frame[:, 1], spatial=True,
                            allow_fixture_escape=True, penetration_limit_m=STRICT_BORE_LIMIT_M,
                            nominal=command if side == 1 else _swap_wrist_action(command),
                        ))
                    sliding_guide = data_stage == 'thread_send' and expert.rgb_left_guide.sliding
                    certify = partial(
                        _verify_spatial_routing_action, right=guards[0], left=guards[1], nominal=command,
                        penetration_limit_m=STRICT_BORE_LIMIT_M if sliding_guide else None,
                    )
                    nominal = command
                    guide_right_station = (
                        expert.ledger.right_station_m if not sliding_guide or tracker.send_indices is None
                        else float(sensor_rest_s[tracker.send_indices['right']])
                    )
                    command, rejected = _rgb_route1_shield(
                        nominal, observed_nodes, policy_velocity, cur_pos_env[i],
                        (expert.ledger.left_station_m, guide_right_station),
                        sensor_rest_s, wrist_rate, certify, angles=cur_angles[i], anchor_rot=expert.anchor_rot,
                        guide_axis=bore.frame[:,1] if sliding_guide else None,
                    )
                    initial_rejection = rejected
                    if rejected in ('native_fixture_sdf', 'left_native_fixture_sdf'):
                        blocked_left = rejected.startswith('left_')
                        blocker = (lane_left_guard if blocked_left else lane_guard).last_fixture_blocker
                        if blocker:
                            online_record['route1_fixture_blocker'] = dict(side='left' if blocked_left else 'right', **blocker)
                    if (not sliding_guide and rejected in ('native_fixture_sdf', 'left_native_fixture_sdf')
                            and data_stage == 'thread_send' and not expert.rgb_pre_release_active
                            and min(current['right_thumb_n'],current['right_index_n']) >= .35 and rim_n < .30):
                        axis = bore.frame[:, 1]
                        start = 12 if blocked_left else 15
                        guard_instance = lane_left_guard if blocked_left else lane_guard
                        poses = guards[int(blocked_left)].keywords['right_mesh_poses']
                        away = _left_fixture_keepout(guard_instance, poses)
                        # Keep the unblocked hand's motion. On the blocked side,
                        # offer a tangent and then a separating stroke.
                        away -= max(0., float(away @ axis))*axis
                        if np.linalg.norm(away) <= 1.e-8:
                            away = -.15*axis
                        away *= min(1., .00090/(DT_CTRL*wrist_rate*np.linalg.norm(away)))
                        straight = np.zeros_like(nominal)
                        straight[12:18] = nominal[12:18]
                        projected = straight.copy()
                        projected[start:start+3] = away
                        if not blocked_left and away @ axis >= -1.e-8:
                            projected[15:18] += max(0., .5*float(nominal[15:18]@axis))*axis
                        separating = np.zeros_like(nominal)
                        separating[start:start+3] = away
                        for candidate in (projected, straight, separating):
                            trial_guard = partial(_verify_spatial_routing_action, nominal=candidate,
                                                  right=partial(guards[0], nominal=candidate),
                                                  left=partial(guards[1], nominal=_swap_wrist_action(candidate)),
                                                  penetration_limit_m=STRICT_BORE_LIMIT_M)
                            trial_command, trial_reason = _rgb_route1_shield(
                                candidate, observed_nodes, policy_velocity, cur_pos_env[i],
                                (expert.ledger.left_station_m,expert.ledger.right_station_m),
                                sensor_rest_s, wrist_rate, trial_guard, angles=cur_angles[i], anchor_rot=expert.anchor_rot)
                            if trial_reason is None and np.linalg.norm(trial_command[12:18]) > 1.e-8:
                                command, rejected = trial_command, None
                                audit['fixture_translation_windows' if candidate is straight else 'fixture_escape_windows'] += 1
                                break
                            if trial_reason == 'native_bore_sweep' and candidate is straight:
                                nominal, rejected = straight, trial_reason
                    escape = None
                    if not sliding_guide and data_stage == 'thread_send' and not expert.rgb_pre_release_active:
                        escape = expert.rgb_rim_recovery.step(
                            cur_pos_env[i,1], bore.frame[:,1], rejected=rejected=='native_bore_sweep',
                            rim_n=rim_n, supported=expert.send_staged and (expert.rgb_guide_evidence is None or not expert.rgb_guide_evidence.crossing_ready)
                            and min(current['right_thumb_n'],current['right_index_n']) >= .35)
                    if escape is not None:
                        alternative = nominal.copy()
                        alternative[12:] = 0.
                        alternative[15:18] = escape/(DT_CTRL*wrist_rate)
                        recovery_guard = partial(
                            _verify_spatial_routing_action, nominal=alternative,
                            right=partial(guards[0], nominal=alternative, bore_escape=True),
                            left=partial(guards[1], nominal=_swap_wrist_action(alternative)),
                            penetration_limit_m=STRICT_BORE_LIMIT_M,
                        )
                        command, rejected = _rgb_route1_shield(
                            alternative, observed_nodes, policy_velocity, cur_pos_env[i],
                            (expert.ledger.left_station_m, guide_right_station),
                            sensor_rest_s, wrist_rate, recovery_guard, angles=cur_angles[i], anchor_rot=expert.anchor_rot,
                        )
                        if rejected is None:
                            audit['rim_recenter_windows'] = audit.get('rim_recenter_windows', 0)+1
                        online_record['route1_rim_phase'] = expert.rgb_rim_recovery.phase
                        online_record['route1_rim_attempt'] = expert.rgb_rim_recovery.attempts
                        online_record['route1_rim_delta_m'] = escape.tolist()
                    elif (not sliding_guide and data_stage == 'thread_send'
                            and not expert.rgb_pre_release_active and min(current['right_thumb_n'], current['right_index_n']) >= .35
                            and (rejected == 'native_bore_sweep'
                                 or current['fixture_loads_n'].get(slot, 0.) >= .15)):
                        rim_n = current['fixture_loads_n'].get(slot, 0.)
                        for alternative in _rgb_route1_rim_escape(
                            nominal, observed_nodes, bore, wrist_rate, rim_n,
                        ):
                            recovery_guard = partial(
                                _verify_spatial_routing_action, nominal=alternative,
                                right=partial(guards[0], nominal=alternative),
                                left=partial(guards[1], nominal=_swap_wrist_action(alternative)),
                                penetration_limit_m=STRICT_BORE_LIMIT_M,
                            )
                            recovered, recovery_reason = _rgb_route1_shield(
                                alternative, observed_nodes, policy_velocity, cur_pos_env[i],
                                (expert.ledger.left_station_m, guide_right_station),
                                sensor_rest_s, wrist_rate, recovery_guard, angles=cur_angles[i],
                                anchor_rot=expert.anchor_rot,
                            )
                            if recovery_reason is None:
                                command, rejected = recovered, None
                                audit['rim_recenter_windows'] = audit.get('rim_recenter_windows', 0)+1
                                online_record['route1_rim_recenter'] = True
                                break
                    used_tactile_microstep = False
                    if (escape is None and not sliding_guide and not expert.rgb_pre_release_active
                            and rejected == 'native_bore_sweep' and practical):
                        audit['optical_sweep_inconclusive_windows'] += 1
                        # When the visual wire cannot certify a full step, allow only a bounded, unloaded-rim microstep.
                        # The native FP64 interlock still checks every substep at the original limit.
                        if rim_n < .15:
                            microstep = np.zeros_like(nominal)
                            step = DT_CTRL*wrist_rate
                            microstep[12:18] = nominal[12:18]*min(
                                1., .00023/max(step*np.linalg.norm(nominal[12:18]), 1.e-9))
                            micro_reason = _verify_spatial_routing_action(
                                microstep, observed_nodes, nominal=microstep, wire_guard=False,
                                right=partial(guards[0], nominal=microstep),
                                left=partial(guards[1], nominal=_swap_wrist_action(microstep)),
                            )
                            if micro_reason is None:
                                command, rejected = microstep, None
                                audit['tactile_microstep_windows'] += 1
                                used_tactile_microstep = True
                    if data_stage == 'thread_send':
                        expert.rgb_last_send_sweep_certified = rejected is None and not used_tactile_microstep
                    actions_24d[i] = command
                    if rejected is not None:
                        audit['rejections'][rejected] = audit['rejections'].get(rejected, 0) + 1
                    elif np.linalg.norm(command[12:]) > 1.e-7:
                        audit['motion_windows'] += 1
                    if data_stage == 'thread_send':
                        push = expert.rgb_left_guide
                        push.blocked = push.blocked+1 if rejected in ('native_fixture_sdf', 'left_native_fixture_sdf') else 0
                        push.last_right_fixture_rejection = initial_rejection
                        evidence = expert.rgb_guide_evidence
                        # Simulator topology is archived for scoring only and never drives guide authority.
                        score = expert.physical_bore_metrics.get(slot,{}).get('exposed_past_exit_face_m')
                        online_record.update(
                            left_push_right_guide_enabled=expert.rgb_guide_enabled,
                            left_push_right_guide_phase=push.phase,
                            left_push_right_guide_admission=push.admission_reason,
                            left_push_right_guide_candidate_ready=push.candidate_ready,
                            left_push_right_guide_candidate_gates=push.candidate_gates,
                            left_push_right_guide_lookahead_eligible=push.lookahead_eligible,
                            left_push_right_guide_near_count=sum(push.near_windows),
                            left_push_right_guide_feed_sample_count=len(push.feed_windows),
                            left_push_right_guide_feed_progress_m=(
                                None if len(push.feed_windows) < 2 else
                                push.feed_windows[-1][0]-push.feed_windows[0][0]),
                            air_transfer_stage_age_s=sim_t-expert.stage_enter_s,
                            left_push_right_guide_start_reason=push.start_reason,
                            left_push_right_guide_exits=push.exits,
                            left_push_right_guide_entry_age_windows=(
                                None if evidence is None else evidence.entry_age_windows),
                            left_push_right_guide_requested_axial_m=(
                                float(nominal[15:18]@bore.frame[:,1])*wrist_rate*DT_CTRL),
                            left_push_right_guide_initial_shield_rejection=initial_rejection,
                            left_push_right_guide_transfer_m=None if evidence is None else evidence.transfer_m,
                            left_push_right_guide_exposure_m=None if evidence is None else evidence.exposure_m,
                            left_push_right_guide_crossing=evidence is not None and evidence.crossing_ready,
                            left_push_right_guide_entry_ready=evidence is not None and evidence.entry_ready,
                            left_push_right_guide_entry_source=push.entry_source,
                            left_push_right_guide_entry_support=push.entry_support,
                            left_push_right_guide_probe_only=push.occluded_probe,
                            left_push_right_guide_fixture_lookahead_mm=(
                                None if push.fixture_lookahead_m is None
                                else (1000.*push.fixture_lookahead_m).tolist()),
                            left_push_right_guide_virtual_limit=_rgb_guide_fixture_limit(push.fixture_lookahead_m),
                            left_push_right_guide_right_contact_n=min(current['right_thumb_n'],current['right_index_n']),
                            left_push_right_guide_abort_reason=push.abort_reason,
                            score_true_exposed_past_exit_mm=None if score is None else 1000.*score,
                        )
                    online_record.update(route1_shield_rejection=rejected, route1_shield_ms=(perf_counter()-started)*1000.,
                                         bore_continuation_exposure_m=tracker.bore_continuation_exposure_m,
                                         bore_calibrated_exposure_m=tracker.bore_calibrated_exposure_m,
                                         bore_causal_lower_m=tracker.bore_continuation_lower_m,
                                         causal_bore_release=expert.rgb_causal_release,
                                         causal_pre_release_active=expert.rgb_pre_release_active,
                                         causal_pre_release_s=expert.rgb_pre_release_s,
                                         causal_send_sweep_certified=expert.rgb_last_send_sweep_certified,
                                         effective_overhang_m=tracker.effective_overhang_m,
                                         route1_right_fk_axial_m=float((optical_pads[i][0]-bore.center_m)@bore.frame[:, 1]),
                                         route1_applied_right_axial_m=float(command[15:18]@bore.frame[:, 1])*wrist_rate*DT_CTRL,
                                         route1_rim_n=current['fixture_loads_n'].get(slot, 0.))
                if skill_bore_stage and (use_skill_safety or args.collect_stereo_skills):
                    started = perf_counter()
                    slot = data_subgoal['fixture_id']
                    bore = observed_bores[slot] if optical_policy else expert.bores_by_id[slot]
                    axis = bore.frame[:, 1]
                    nominal = actions_24d[i].copy()
                    wrist_pos = base_w_np[i, :, :3] - env_origins_np[i]
                    wrist_rot = base_w_np[i, :, 3:7]
                    active_q = np.stack((left_active_q[i], right_active_q[i]))
                    finger_n = np.asarray([
                        current['left_digit_loads_n'], current.get('right_digit_loads_n', (0.,) * 5),
                    ])
                    palm_n = np.array([current['left_palm_n'], current.get('right_palm_n', 0.)])
                    obs, visual_frame = (None, None)
                    if stereo is not None and visual_samples is not None and (
                        policy_mode == 'stereo' or args.collect_stereo_skills
                    ):
                        obs, visual_frame = _skill_stereo_observation(
                            stereo, i, data_stage, slot, wrist_pos, wrist_rot, active_q,
                        )
                        if obs is not None and args.collect_stereo_skills:
                            stereo_rows[i].append({
                                **{field: np.asarray(value).copy() for field, value in obs.items()},
                                'expert_local_action': world_to_fixture_action(nominal, visual_frame).astype(np.float32),
                                'expert_local_residual': encode_routing_residual(
                                    nominal, visual_frame, wrist_rotations[1], expert.anchor_rot[1],
                                ).astype(np.float32),
                                'contact_target': np.concatenate((finger_n, palm_n[:, None]), axis=1).reshape(12).astype(np.float32),
                                'control_step': np.int64(win_idx),
                            })
                    if use_skill_safety:
                        stage_counts = skill_stage_counts.setdefault(data_stage, {})
                        visual_servo = optical_policy and practical and expert.rgb_visual_control_stage is not None
                        authority = (guided_diffusion and not visual_servo
                                     and _guided_wrist_authority(data_stage, expert, current))
                        if authority:
                            live_grip = actions_24d[i, :12].copy()
                            expert.guided_owned_stage = data_stage
                            # The native finger servo keeps the grasp. The planner owns wrist motion.
                            nominal[12:] = 0.
                            if practical and data_stage == 'thread_send':
                                tip_axial = float((nodes_env_i[-1] - np.asarray(bore.center_m)) @ axis)
                                if tip_axial >= expert.guided_best_tip_axial_m + .002:
                                    expert.guided_best_tip_axial_m = tip_axial
                                    expert.guided_no_progress_windows = 0
                                elif tip_axial >= -.035:
                                    expert.guided_no_progress_windows += 1
                        if visual_servo:
                            nominal = _rgb_visual_servo_action(nominal, data_stage, bore, slot, current)
                        angle_limit = min(1.42, float(ROTATION_CONTRACT['angle_limit_rad']) - 0.05)
                        poses = link_wxyz_np[i, 1, right_mesh_body_ids].copy()
                        poses[:, :3] -= env_origins_np[i]
                        guard = partial(
                            lane_guard.verify, nominal=nominal, nodes=nodes_env_i, right_mesh_poses=poses,
                            q=cur_q_active[i], pos=cur_pos_env[i], angles=cur_angles[i],
                            q_low=q_lo, q_high=q_hi, anchor_pos=anchor_env_np[i, 1, :3],
                            anchor_rot=expert.anchor_rot[1], mount_limit=mount_lim, wrist_rate=wrist_rate,
                            angular_limit=angle_limit, bore_axis=axis, spatial=spatial_skill,
                            bore_margin_m=guided_bore_margin_m, diagnose_margin=not guided_diffusion,
                            allow_fixture_escape=guided_diffusion and practical,
                        )
                        if spatial_skill:
                            left_poses = link_wxyz_np[i, 0, left_mesh_body_ids].copy()
                            left_poses[:, :3] -= env_origins_np[i]
                            left_guard = partial(
                                lane_left_guard.verify, nominal=_swap_wrist_action(nominal), nodes=nodes_env_i,
                                right_mesh_poses=left_poses, q=cur_q_active[i][::-1], pos=cur_pos_env[i][::-1],
                                angles=cur_angles[i][::-1], q_low=q_lo, q_high=q_hi, anchor_pos=anchor_env_np[i, 0, :3],
                                anchor_rot=expert.anchor_rot[0], mount_limit=mount_lim,
                                wrist_rate=wrist_rate, angular_limit=angle_limit, bore_axis=axis, spatial=True,
                                allow_fixture_escape=guided_diffusion and practical,
                            )
                            guard = partial(_verify_spatial_routing_action, right=guard, left=left_guard, nominal=nominal)
                        optical_send_limit = authority and optical_policy and data_stage == 'thread_send'
                        if optical_send_limit:
                            send_loads = (current['right_thumb_n'],current['right_index_n'])
                            bounded_send = partial(_bounded_rgb_send_action,axis=axis,loads=send_loads)
                            certify = guard

                            def guard(action, rod, **kwargs):
                                if np.max(np.abs(bounded_send(action)-action)) > 2.e-7:
                                    return 'rgb_send_motion_envelope'
                                return certify(action,rod,**kwargs)
                        horizon = guided_horizons[i] if guided_diffusion else None
                        stage_key = (data_stage, slot)
                        guide_key = (*stage_key, tuple(expert.completed_pegs))
                        preflight = (guided_diffusion and not authority and guide_key not in prepared_guided_keys
                                     and disturbance_left_m[i] <= 1e-9)
                        retained = False
                        continuation = None
                        candidate = nominal.copy()
                        infer_ms = 0.
                        recovery = keep_recovery = False
                        chunk_candidate = False
                        reason = 'contact_or_stage'
                        oblique_bore = abs(float(axis[1])) < math.cos(.09)
                        peg_support = None
                        if practical and authority and oblique_bore and data_stage == 'thread_send' and expert.completed_pegs:
                            peg_id = expert.completed_pegs[-1]
                            prior_peg = observed_pegs[peg_id] if optical_policy else expert.pegs_by_id[peg_id]
                            side = expert.control_peg_compliance[peg_id]
                            margin = side.get('depth_margin_m')
                            if (prior_peg.half_length_m <= .07 and margin is not None and margin < .017
                                    and side['crossing_xyz_m'][0] > prior_peg.center_m[0]
                                    and current['left_total_n'] >= .25 and win_idx % 3 != 0
                                    and (left_keepout is None or np.linalg.norm(left_keepout) < .04)):
                                peg_support = np.array([-.22, 0., .14])
                        if visual_servo:
                            certified_guard = partial(
                                guard, predicted=nodes_env_i, **(
                                    {'wire_guard': False} if spatial_skill else {'_skip_shared_wire': True}))
                            actions_24d[i], rejection = _rgb_certified_visual_action(nominal, certified_guard)
                            reason = 'visual_tactile_control' if rejection is None else 'visual_tactile_hold:'+rejection
                            counts = guided_lane_counts[i]
                            counts['visual_tactile_windows'] += 1
                            counts['visual_tactile_motion_windows'] += int(np.any(actions_24d[i, 12:]))
                        elif not optical_fixtures_ready and policy_mode != 'stereo':
                            reason = 'invalid_visual_fixture'
                        elif guided_diffusion and data_stage == 'thread_bypass' and not authority:
                            reason = 'native_bypass_release_preparation'
                        elif not preflight and not _skill_contact_gate(data_stage, expert, current):
                            pass
                        elif peg_support is not None:
                            reason = 'short_peg_support'
                        elif not authority and disturbance_left_m[i] > 1e-9 and data_stage == 'thread_send':
                            step_m = min(disturbance_left_m[i], .12 * DT_CTRL * wrist_rate)
                            disturbed = nominal.copy()
                            disturbed[15:18] += bore.frame[:, 0] * (step_m / (DT_CTRL * wrist_rate))
                            candidate = _project_skill_action(disturbed, nominal, axis)
                            offset = float(np.linalg.norm(candidate[15:18] - nominal[15:18]) * DT_CTRL * wrist_rate)
                            rejected = guard(candidate, nodes_env_i)
                            if rejected is None and offset > 1e-8:
                                disturbance_left_m[i] = max(0., disturbance_left_m[i] - offset)
                                skill_perturbation_windows += 1
                                reason = 'controlled_perturbation'
                            else:
                                reason = rejected or 'perturbation_clipped'
                        elif horizon is not None and horizon.ready(win_idx, stage_key):
                            retained = True
                            candidate, reason = horizon.take(
                                win_idx, stage_key, nominal, axis, nodes_env_i, guard, keep_left_lift=compact,
                                keep_left_escape=left_keepout is not None and bool(np.any(left_keepout)),
                            )
                        elif use_skill:
                            if policy_mode == 'stereo' and obs is None:
                                reason = 'invalid_visual_observation'
                            elif policy_mode == 'stereo':
                                start_infer = perf_counter()
                                tensor_obs = {field: torch.as_tensor(value, device=device)[None]
                                              for field, value in obs.items()}
                                if args.skill_perturbation == 'noisy':
                                    tensor_obs = augment_routing_stereo(tensor_obs, generator=observation_rng)
                                with torch.inference_mode():
                                    local, _ = skill(tensor_obs)
                                    if spatial_skill:
                                        candidate = apply_routing_residual(
                                            local[0, 0], nominal, visual_frame, wrist_rotations[1], expert.anchor_rot[1],
                                        ).cpu().numpy()
                                    else:
                                        proposed = fixture_to_world_action(local[0, 0], visual_frame).cpu().numpy()
                                        candidate = _project_skill_action(proposed, nominal, axis)
                                infer_ms = (perf_counter() - start_infer) * 1000.
                                reason = guard(candidate, nodes_env_i) or 'applied'
                            else:
                                control_bore = bore if observed_bores is None else observed_bores[slot]
                                frame = world_to_fixture_frame(control_bore.center_m, control_bore.axis_xyz)
                                angular_velocity = Rotation.from_matrix(
                                    wrist_rotations @ prev_rotation.transpose(0, 2, 1)
                                ).as_rotvec() / DT_CTRL if prev_rotation is not None else np.zeros((2, 3))
                                values = {
                                    'nodes_xyz': nodes_env_i, 'nodes_vel': policy_velocity,
                                    'wrist_pos': wrist_pos, 'wrist_rot': wrist_rot, 'active_q': active_q,
                                    'wrist_angular_vel': angular_velocity,
                                    'material': lane_material,
                                }
                                if not use_diffusion:
                                    values.update(per_finger_n=finger_n, palm_n=palm_n)
                                observation = values
                                observed_center, observed_axis = control_bore.center_m, control_bore.axis_xyz
                                thickness = control_bore.axial_thickness_m if compact else 0.
                                if skill_noise_cpu_rng is not None:
                                    sampled = dict(values, fixtures=control_fixtures)
                                    sampled = perturb_routing_observation(
                                        {key: torch.as_tensor(value, dtype=torch.float32)[None] for key, value in sampled.items()},
                                        generator=skill_noise_cpu_rng,
                                    )
                                    observation = {key: value[0].numpy() for key, value in sampled.items()}
                                    observed_fixture = observation['fixtures'][4 + int(slot.rsplit('_', 1)[-1])]
                                    observed_center, observed_axis = observed_fixture[:3], observed_fixture[3:6]
                                    frame = world_to_fixture_frame(observed_center, observed_axis)
                                condition = skill_condition(
                                    observation, center_m=observed_center, axis_xyz=observed_axis, stage=data_stage,
                                    axial_thickness_m=thickness, include_contacts=not use_diffusion,
                                )
                                if use_diffusion:
                                    pads = np.stack([link_wxyz_np[i, side, ids].copy()
                                                     for side, ids in enumerate(pad_bodies)])
                                    pads[..., :3] -= env_origins_np[i]
                                    pad_centers = pads[..., :3].copy()
                                    for hand, side in enumerate(('left', 'right')):
                                        for pad, name in ((0, 'thumb'), (1, 'index'), (5, 'palm')):
                                            pad_centers[hand, pad] = pads_i[side][name] - env_origins_np[i]
                                    values.update(
                                        rest_material_s=sensor_rest_s, pad_poses=pads, pad_contact_xyz=pad_centers,
                                        fixtures=control_fixtures,
                                    )
                                    if guided_diffusion:
                                        values['left_follow_scale'] = float(expert._left_follow_gain(bore, observed_pegs if optical_policy else None))
                                        if fixture_preplan:
                                            values['left_keepout'] = (left_keepout if left_keepout is not None
                                                                     else np.zeros(3))
                                    fgn_state, staged = _stage_diffusion_inputs(
                                        values, observation,
                                        (condition, nominal, frame, wrist_rotations[1], expert.anchor_rot[1], axis),
                                        device=device, async_upload=guided_diffusion,
                                    )
                                    condition_dev, nominal_dev, frame_dev, wrist_dev, anchor_dev, axis_dev = staged
                                    decode = (lambda local: apply_routing_residual(
                                        local, nominal_dev, frame_dev, wrist_dev, anchor_dev,
                                    )) if spatial_skill else None
                                    if optical_send_limit:
                                        project = partial(_bounded_rgb_send_action,axis=axis_dev,loads=send_loads)
                                    elif spatial_skill:
                                        project = None
                                    else:
                                        project = lambda chunks: _project_skill_action(chunks,nominal_dev,axis_dev)
                                    decision = choose_diffusion(
                                        skill, condition_dev[None], frame_dev, skill_fgn, fgn_state, nominal,
                                        stage=data_stage, bore_index=int(slot.rsplit('_', 1)[-1]),
                                        guard=guard, decode_chunk=decode, nominal_tensor=nominal_dev,
                                        project_chunk=project,
                                        active_pegs=tuple(int(peg.rsplit('_', 1)[-1]) for peg in expert.completed_pegs),
                                         expect_crossing=(data_stage == 'thread_send' and np.dot(
                                             observation['nodes_xyz'][-1] - observed_center, observed_axis)
                                             < .5 * control_bore.axial_thickness_m),
                                        started_at=started, generator=skill_generator, mode=policy_mode,
                                        noisy_observation=skill_noise_cpu_rng is not None, prepare=preflight,
                                        bore_prefilter=(lambda forecasts: bore_sweep_sample_clear(
                                            nodes_env_i, forecasts, lane_guard.bores,
                                            lane_guard.wire_radius_m + guided_bore_margin_m,
                                        )) if guided_diffusion else None,
                                        decode_tensors=(nominal_dev, frame_dev, wrist_dev, anchor_dev)
                                        if spatial_skill and not optical_send_limit else None,
                                    )
                                    candidate, reason, infer_ms = decision.action, decision.reason, decision.inference_ms
                                    continuation = decision.continuation
                                    if preflight:
                                        prepared_guided_keys.add(guide_key)
                                    recovery = keep_recovery = reason in ('failure_risk', 'uncertainty')
                                else:
                                    condition = torch.as_tensor(condition, device=device)[None]
                                    decode = (lambda local: apply_routing_residual(
                                        local, nominal, frame, wrist_rotations[1], expert.anchor_rot[1],
                                    )) if spatial_skill else None
                                    start_infer = perf_counter()
                                    with torch.inference_mode():
                                        local, risk_logits = skill(condition)
                                        proposed = (decode(local[0, 0]) if decode is not None else
                                                    fixture_to_world_action(local[0, 0], frame))
                                        payload = torch.cat((proposed, risk_logits[0].flatten())).cpu().numpy()
                                    candidate = payload[:24] if spatial_skill else _project_skill_action(payload[:24], nominal, axis)
                                    infer_ms = (perf_counter() - start_infer) * 1000.
                                    threshold = getattr(skill, 'recovery_threshold', .65)
                                    chunk_candidate = policy_mode == 'chunk'
                                    if chunk_candidate:
                                        signal = float(payload[24:].max())
                                        lower = max(.000001, threshold - .08)
                                        recovery = signal >= math.log(threshold / (1. - threshold))
                                        keep_recovery = signal >= math.log(lower / (1. - lower))
                                    reason = guard(candidate, nodes_env_i) or 'applied'
                        if use_skill:
                            gate = recovery_gates[i]
                            already_active = gate.active and gate.stage == data_stage and gate.window == win_idx - 1
                            confirmed = gate.update(win_idx, data_stage, high=recovery, keep=keep_recovery)
                            skill_recovery_signals += int(recovery)
                            skill_recovery_triggers += int(confirmed and not already_active)
                            if chunk_candidate and confirmed and reason == 'applied':
                                reason = 'chunk_recovery_replan'
                        elapsed = (perf_counter() - started) * 1000.
                        if (infer_ms or retained) and elapsed >= 16.7:
                            reason = 'deadline'
                        if reason in ('applied', 'controlled_perturbation'):
                            actions_24d[i] = candidate
                        if reason == 'applied' and np.linalg.norm(candidate - nominal) < 1e-7:
                            reason = 'nominal_unchanged'
                        certified_learner = reason == 'applied'
                        stalled_feed = practical and expert.guided_no_progress_windows >= 72
                        if authority and stalled_feed and win_idx % 4 == 0 and expert.left_feed_direction is not None:
                            reason = 'cooperative_feed_probe'
                        shield_started = None
                        if authority and reason != 'applied':
                            shield_started = perf_counter()
                            rejected = reason
                            guided_rejection_counts[rejected] = guided_rejection_counts.get(rejected, 0) + 1
                            _hold_measured_wrists(
                                cur_pos_env[i], cur_angles[i], base_w_np[i], env_origins_np[i],
                                expert.anchor_rot, wrist_rotations,
                            )
                            opposing = min(current['right_thumb_n'], current['right_index_n'])
                            grip_for_escape = (
                                rejected != 'invalid_visual_fixture' and current['left_total_n'] >= .15
                                and max(current['right_thumb_n'], current['right_index_n']) < 30.
                                and (rejected != 'contact_or_stage' or opposing >= .025 or (
                                    max(current['right_thumb_n'], current['right_index_n']) >= .15
                                    and expert.ledger.right_station_m is not None
                                    and np.linalg.norm(
                                        polyline_material_xyz(nodes_env_i, expert.ledger.right_station_m, args.wire_length_m)
                                        - (pads_i['right']['pocket'] - env_origins_np[i])
                                    ) <= .024
                                ))
                            )
                            build_primitives = partial(guided_shield_primitives,
                                live_grip, nodes_env_i, policy_velocity, sensor_rest_s,
                                left_grasp_s=expert.ledger.left_station_m,
                                right_grasp_s=expert.ledger.right_station_m if grip_for_escape else None,
                                allow_feed=rejected != 'contact_or_stage' or opposing >= .045,
                                bore_center=bore.center_m, bore_axis=axis, bore_lateral=bore.frame[:, 0],
                                bore_half_thickness_m=(.5 * bore.axial_thickness_m
                                                       if data_stage == 'thread_send' else 0.),
                                wrist_step_m=DT_CTRL * wrist_rate,
                                bore_clearance_m=bore.inner_radius_m - lane_guard.wire_radius_m,
                                stalled_recenter=guided_recenter_streak[i] >= 3,
                                right_wrist_pos=cur_pos_env[i, 1], right_wrist_rot=wrist_rotations[1],
                                right_anchor_rot=expert.anchor_rot[1],
                                left_follow_scale=expert._left_follow_gain(bore, observed_pegs if optical_policy else None), left_keepout=left_keepout,
                                left_feed_direction=expert.left_feed_direction if stalled_feed else None,
                                adapt_tip_axis=practical and data_stage == 'thread_send'
                                and (oblique_bore or stalled_feed),
                                advance_seated_sleeve=practical and data_stage == 'thread_send'
                                and expert.guided_no_progress_windows >= 16
                                and expert.control_bore_metrics[slot]['threaded'],
                                left_peg_support=peg_support,
                                project_action=bounded_send if optical_send_limit else None,
                            )
                            physical_guard = partial(
                                guard, bore_margin_m=0.,
                                **({'penetration_limit_m': guard_penetration_limit} if practical else {}),
                            )
                            sweep_prefilter = partial(
                                bore_sweep_sample_clear, nodes_env_i,
                                bores=lane_guard.bores, radius_m=lane_guard.wire_radius_m,
                                penetration_limit_m=guard_penetration_limit,
                            )
                            actions_24d[i], reason, physical_rejections = resolve_guided_action(
                                build_primitives(), physical_guard, prefilter=sweep_prefilter, progress_axis=axis,
                            )
                            fixture_blocked = any(
                                cause.endswith('native_fixture_sdf') for cause in physical_rejections.values()
                            )
                            held_by_fixture = (reason == 'guided_shield_hold' and fixture_blocked
                                               and win_idx % 3 == 0)
                            if compact and (reason == 'guided_shield_stop' or held_by_fixture):
                                escaped, escape_reason, extra_rejected = resolve_guided_action(
                                    build_primitives(compact_rescue_only=True), physical_guard,
                                    prefilter=sweep_prefilter, progress_axis=axis,
                                )
                                physical_rejections.update(extra_rejected)
                                if escape_reason != 'guided_shield_stop':
                                    actions_24d[i], reason = escaped, escape_reason
                            counts = guided_lane_counts[i]['shield_physical_rejections']
                            for primitive, cause in physical_rejections.items():
                                by_cause = counts.setdefault(primitive, {})
                                by_cause[cause] = by_cause.get(cause, 0) + 1
                            if reason == 'guided_shield_stop' and rejected == 'cooperative_feed_probe' and certified_learner:
                                actions_24d[i], reason = candidate, 'applied'
                            if reason == 'guided_shield_stop':
                                blocked = physical_rejections['guided_shield_hold']
                                if _rgb_visual_continuation(reason, blocked, rgb=optical_policy, practical=practical):
                                    expert.rgb_visual_control_stage = data_stage
                                    expert.rgb_send_rebase_pending = data_stage == 'thread_send'
                                    expert.guided_owned_stage = None
                                    guided_lane_counts[i]['visual_tactile_switches'] += 1
                                    actions_24d[i].fill(0.)
                                    reason = 'visual_tactile_takeover'
                                else:
                                    expert.failure_reason = 'guided_shield_uncertified:' + blocked
                                    expert.done = True
                            elapsed = (perf_counter() - started) * 1000.
                        if horizon is not None:
                            if reason != 'applied':
                                horizon.clear()
                            elif continuation is not None:
                                horizon.start(win_idx, stage_key, continuation)
                            if authority:
                                guided_authority_latency_ms.append(elapsed)
                                if not retained and infer_ms > 0.:
                                    initial_ms = elapsed if shield_started is None else 1000. * (shield_started - started)
                                    guided_timing_by_lane[i].append((initial_ms, infer_ms, elapsed - initial_ms, elapsed))
                                counts = guided_lane_counts[i]
                                counts['authority_windows'] += 1
                                counts['learner_applied_windows'] += int(reason == 'applied')
                                counts['retained_windows'] += int(retained and reason == 'applied')
                                counts['shield_progress_windows'] += int(reason.startswith('guided_shield_progress'))
                                if reason == 'guided_shield_recenter':
                                    guided_recenter_streak[i] = min(6, guided_recenter_streak[i] + 1)
                                else:
                                    guided_recenter_streak[i] = max(0, guided_recenter_streak[i] - 1)
                                counts['shield_recenter_windows'] += int(reason == 'guided_shield_recenter')
                                counts['shield_retreat_windows'] += int(reason.startswith('guided_shield_retreat'))
                                counts['shield_hold_windows'] += int(reason == 'guided_shield_hold')
                                counts['shield_axis_align_windows'] += int(reason == 'guided_shield_align_tip_axis')
                                counts['shield_peg_support_windows'] += int(reason == 'guided_shield_support_peg')
                                counts['shield_stop_windows'] += int(reason == 'guided_shield_stop')
                        skill_decisions.accept(RoutingChoice(actions_24d[i].copy(), reason, elapsed, infer_ms))
                        stage_counts[reason] = stage_counts.get(reason, 0) + 1
                        if online_record is not None:
                            online_record.update(decision=reason, diffusion_inference=infer_ms > 0.,
                                                 guided_authority=authority, served_shield=shield_started is not None)

                if practical:
                    measured = base_w_np[i, :, :3] - env_origins_np[i]
                    previous = expert.last_cooperative_window
                    if previous is not None:
                        phase, past, previous_axis = previous
                        delta = measured - past
                        metric = expert.cooperative_motion[phase]
                        measured_feed = max(0., float(delta[0] @ previous_axis[0]))
                        measured_draw = max(0., float(delta[1] @ previous_axis[1]))
                        metric['left_measured_feed_mm'] += 1000. * measured_feed
                        metric['right_measured_draw_mm'] += 1000. * measured_draw
                    expert.last_cooperative_window = None
                    if was_active and data_stage == expert.stage and data_stage in ('thread_send', 'thread_pull'):
                        control_slots = observed_bores if optical_policy else expert.bores_by_id
                        active_bore = control_slots[data_subgoal['fixture_id']]
                        axis = active_bore.frame[:, 1]
                        feeder = expert.left_feed_direction if expert.left_feed_direction is not None else axis
                        left_step = float(actions_24d[i, 12:15] @ feeder)
                        right_step = float(actions_24d[i, 15:18] @ axis)
                        if left_step > .025 and right_step > .025:
                            phase = f"{data_stage}:{data_subgoal['fixture_id']}"
                            metric = expert.cooperative_motion.setdefault(phase, dict(
                                coordinated_windows=0, left_measured_feed_mm=0., right_measured_draw_mm=0.,
                            ))
                            metric['coordinated_windows'] += 1
                            expert.last_cooperative_window = phase, measured, (feeder.copy(), axis.copy())
                if writers and was_active:
                    material_s = rest_material_s[i]
                    gradient = np.gradient(nodes_env_i, material_s, axis=0)
                    tangent = gradient / np.maximum(np.linalg.norm(gradient, axis=1, keepdims=True), 1e-12)
                    curvature = np.linalg.norm(np.gradient(tangent, material_s, axis=0), axis=1)
                    strain = np.linalg.norm(np.diff(nodes_env_i, axis=0), axis=1) / rest[i] - 1.0
                    pad_poses = np.stack([link_wxyz_np[i, side, ids].copy()
                                          for side, ids in enumerate(pad_bodies)])
                    pad_poses[..., :3] -= env_origins_np[i]
                    labels = current.get('contact_details', {})
                    palm = current.get('right_palm_n', 0.0)
                    contact_mode = ContactState.from_contacts(
                        current, fixture_blocked=expert.failure_reason == 'bypass_no_clear_wrist_path',
                    ).mode.value
                    writers[i].append(
                        sim_time=sim_t, control_step=win_idx, nodes_xyz=nodes_env_i, nodes_vel=nodes_vel[i],
                        rest_material_s=material_s, tangent=tangent, curvature=curvature, strain=strain,
                        wrist_pos=base_w_np[i, :, :3] - env_origins_np[i], wrist_rot=base_w_np[i, :, 3:7],
                        active_q=np.stack((left_active_q[i], right_active_q[i])), pad_poses=pad_poses,
                        action_24d=actions_24d[i], expert_action=expert_action_for_demo,
                        per_finger_n=[current['left_digit_loads_n'], current.get('right_digit_loads_n', (0.,) * 5)],
                        palm_n=[current['left_palm_n'], palm],
                        contact_normal={pad: row['normal'] for pad, row in labels.items()},
                        contact_link={pad: row['link'] for pad, row in labels.items()}, contact_mode=contact_mode,
                        fixtures={
                            'poses': fixture_geometry,
                            **({'dimensions_m': fixture_dimensions} if compact else {}),
                            'axes': {slot: bore.frame[:, 1] for slot, bore in expert.bores_by_id.items()},
                            'peg_side': {peg.slot: peg.pass_side for peg in board_spec.pegs},
                            'sdf_clearance': {slot: metrics['segment_sweep']['min_surface_clearance_m']
                                              for slot, metrics in expert.physical_bore_metrics.items()},
                            'crossing_events': expert.crossing_events,
                            'compliance': expert.peg_compliance_latest,
                            'fixture_loads_n': current['fixture_loads_n'],
                            'rim_retry': expert.send_rim_target_m is not None,
                            **({'counterfactual': probe_label} if probe_label is not None else {}),
                        },
                        stage=data_stage, subgoal=data_subgoal, failure=expert.failure_reason,
                        recovery=[*expert.recovery_attempts, *expert.bypass_recovery_events] or None,
                    )

            if record_traj:
                traj_time.append(round(sim_t, 5))
                traj_stage.append(experts[0].stage)
                traj_actions.append(actions_24d[0].astype(np.float32))
                traj_nodes.append((nodes_w_np[0] - env_origins_np[0][None, :]).astype(np.float32))
                traj_wrists.append(base_w_np[:, :, :7].astype(np.float32))

            if optical_policy:
                command_elapsed = (perf_counter() - window_started) * 1000.
                stereo.command_times.append(command_elapsed)
                for report in online_records:
                    report['observation_to_command_window_ms'] = command_elapsed
                    report['wrist_action_applied'] = bool(np.any(actions_24d[report['lane'], 12:]))
                    stereo.control_journal.write(
                        json.dumps(report, allow_nan=False, default=_routing_audit_scalar) + '\n'
                    )

            # Execute 8 PhysX substeps (480 Hz) x 12 DeformX substeps per 60 Hz control window
            act_q = actions_24d[:, :12].reshape(num_envs, 2, 6)
            act_p = actions_24d[:, 12:18].reshape(num_envs, 2, 3)
            act_a = actions_24d[:, 18:24].reshape(num_envs, 2, 3)

            previous_applied = actions_24d.copy()
            capture_last = None
            hand_vertical_load = None
            pickup_stages = ('pickup_descend', 'pickup_raise_for_power')
            average_pickup = (
                args.start_mode == 'tabletop' and args.wire_length_m / (node_count - 1) > 0.020
                and sim_t >= 2.75 and any(not exp.done and exp.stage in pickup_stages for exp in experts)
            )
            pickup_captures = []
            pull_table_lanes = [
                i for i, expert in enumerate(experts)
                if not expert.done and expert.start_mode == 'tabletop' and expert.stage == 'thread_pull'
            ]
            for sdk_offset in range(SUBSTEPS_PER_CTRL):
                cur_q_active = np.clip(cur_q_active + act_q * 2.0 * DT_PHYSX, q_lo[None, None, :], q_hi[None, None, :])
                cur_pos_env = cur_pos_env + act_p * wrist_rate * DT_PHYSX
                cur_pos_env[:, :, 2] = np.maximum(cur_pos_env[:, :, 2], 0.335)
                ang_lim = min(1.42, float(ROTATION_CONTRACT['angle_limit_rad']) - 0.05)
                cur_angles = np.clip(
                    cur_angles + act_a * 1.0 * DT_PHYSX,
                    -ang_lim,
                    ang_lim,
                )

                # Convert world env-local wrist position -> mount prismatic local_translation: R_anchor^T @ (pos - anchor_pos)
                local_xyz = np.zeros_like(cur_pos_env)
                for i in range(num_envs):
                    for s in range(2):
                        delta_w = cur_pos_env[i, s] - anchor_env_np[i, s, :3]
                        local_xyz[i, s] = np.clip(experts[i].anchor_rot[s].T @ delta_w, -mount_lim, mount_lim)

                sdk_pre = sim.current_time_step_index
                if total_windows_executed == 0 and sdk_pre == 2:
                    reaction = runtime.initial_reaction(physics_step=sdk_pre + 1)
                else:
                    reaction = runtime.consume(physics_step=sdk_pre + 1)

                wrenches = reaction['mesh_wrenches']
                for s, side in enumerate(('left', 'right')):
                    owner = batch.sides[side]
                    owner.hand.permanent_wrench_composer.reset()
                    if len(contact_bodies[s]) > 0:
                        w = wrenches[:, contact_slots[s]].double()
                        mag = torch.linalg.vector_norm(w[..., :3], dim=-1)
                        w_clamped = w * (40.0 / mag.clamp_min(40.0))[..., None]
                        b_ids = contact_bodies[s]
                        orig = state['link_pose_xyzw'][:, s, b_ids, :3].double()
                        com = state['body_com_pose_w'][:, s, b_ids, :3].double()
                        forces_s = w_clamped[..., :3].float()
                        torques_s = (w_clamped[..., 3:] + torch.linalg.cross(orig - com, w_clamped[..., :3], dim=-1)).float()
                        owner.set_wrenches(forces=forces_s, torques=torques_s, body_ids=b_ids, is_global=True)

                    cmd_12 = np.concatenate([cur_q_active[:, s, :], local_xyz[:, s, :], cur_angles[:, s, :]], axis=1)
                    owner.set_joint_position_target(
                        torch.as_tensor(cmd_12, device=device, dtype=torch.float32),
                        joint_ids=write_joint_ids[s],
                    )

                batch.write_data_to_sim()
                sim.step(render=False)
                batch.update(DT_PHYSX)
                state = capture_regex_state(batch, body_com_pose_b_xyzw=initial['body_com_pose_b_xyzw'])
                lp_raw = state['link_pose_xyzw']
                if not bool(torch.isfinite(lp_raw).all()):
                    bad = (~torch.isfinite(lp_raw)).nonzero()[0].tolist()
                    raise RuntimeError(f'nonfinite PhysX link_pose_xyzw at win={win_idx} idx={bad}')
                q_nrm = lp_raw[..., 3:].double().norm(dim=-1)
                max_q_err = float((q_nrm - 1.0).abs().max().item())
                if max_q_err > 5e-3:
                    raise RuntimeError(f'unnormalized PhysX link quaternion err={max_q_err:.6f} at win={win_idx}')
                lp_unit = lp_raw.clone()
                lp_unit[..., 3:] = (lp_raw[..., 3:].double() / q_nrm[..., None]).float()
                state['link_pose_xyzw'] = lp_unit
                bridge.submit(runtime.solver, lp_unit, validate_values=False)
                capture_last = runtime.advance(physics_step=sim.current_time_step_index)
                if measured_ei_policy:
                    vertical = torch.stack([
                        -capture_last['mesh_wrenches'][:, slots, 2].sum(dim=1) for slots in hand_force_slots
                    ], dim=1)
                    hand_vertical_load = vertical if hand_vertical_load is None else hand_vertical_load+vertical
                if average_pickup:
                    pickup_captures.append(capture_last)
                if board_spec.bores:
                    sdk_nodes = torch.as_tensor(runtime.solver.positions(), device=device).double().cpu().numpy()
                    for i, expert in enumerate(experts):
                        if not expert.done:
                            expert.note_sdk_bore_sample(
                                sdk_nodes[i] - env_origins_np[i], sdk_step=sim.current_time_step_index,
                                sim_time_s=sim_t + (sdk_offset + 1) * DT_PHYSX,
                            )
                            if ((route1 or (optical_policy and practical and expert.rgb_visual_control_stage is not None))
                                    and expert.peak_bore_conservative_upper_m > expert.bore_limit_m):
                                act_q[i] = act_p[i] = act_a[i] = 0.
                                expert.failure_reason = ('practical_bore_interference' if practical else 'strict_bore_interference')
                                expert.done = True
                    if pull_table_lanes:
                        if table_mesh_id is None:
                            raise RuntimeError('tabletop pull requires the measured table contact slot')
                        loads = _sdk_pull_table_loads(capture_last, table_mesh_id, rest_material_s, pull_table_lanes)
                        for lane in pull_table_lanes:
                            experts[lane].note_sdk_pull_table_sample(
                                sdk_nodes[lane] - env_origins_np[lane], table_material_loads=loads[lane],
                            )
                    if record_traj:
                        for lane, expert in enumerate(experts):
                            if expert.stage != 'pickup_raise_for_power' or sim_t - expert.stage_enter_s >= 0.60:
                                continue
                            rows = capture_last['env_ids'] == lane
                            slots = capture_last['indices'][rows, 2].cpu().numpy()
                            vectors = capture_last['vectors'][rows].cpu().numpy()[np.isin(slots, right_mesh_slots)]
                            normals = (vectors[:, 3:6] * vectors[:, 6:9]).sum(axis=1)
                            vertical = vectors[:, 8].sum() / ROD_SUBSTEPS
                            normal_vertical = (normals * vectors[:, 5]).sum() / ROD_SUBSTEPS
                            speeds = torch.as_tensor(runtime.solver.velocities(), device=device)[lane]
                            sample = (
                                sim.current_time_step_index, float(vertical), float(normal_vertical),
                                float(vertical - normal_vertical),
                                float(sdk_nodes[lane, :, 2].max() - env_origins_np[lane, 2]),
                                float(torch.linalg.vector_norm(speeds, dim=-1).max()),
                            )
                            pickup_sdk_by_lane.append((lane, *sample))
                            right_links = lp_unit[lane, 1, right_mesh_body_ids].detach().cpu().numpy().copy()
                            right_links[:, :3] -= env_origins_np[lane]
                            pickup_sdk_right_links.append(right_links)
                            if lane not in pickup_sdk_start_nodes:
                                pickup_sdk_start_nodes[lane] = sdk_nodes[lane] - env_origins_np[lane]
                                pickup_sdk_start_velocities[lane] = speeds.detach().cpu().numpy().copy()
                            if lane == 0:
                                pickup_sdk_forces.append(sample)

            total_windows_executed += 1
            rod_nodes_gpu = torch.as_tensor(runtime.solver.positions(), device=device)
            contacts_latest = summarize_lane_contacts(
                capture_last, mesh_names, num_envs, node_count, args.wire_length_m,
                include_release_normal=args.collect_routing_data or any(
                    not exp.done and exp.stage == 'thread_bypass' for exp in experts
                ),
                rest_material_s=rest_material_s,
                include_contact_details=args.collect_routing_data or (
                    use_mpc and any(expert.stage == 'thread_send' and not expert.done for expert in experts)
                ),
            )
            if pickup_captures:
                combined = {field: torch.cat([row[field] for row in pickup_captures])
                            for field in ('env_ids', 'indices', 'normal_force')}
                combined['normal_force'] /= len(pickup_captures)
                pickup_contacts = summarize_lane_contacts(
                    combined, mesh_names, num_envs, node_count, args.wire_length_m,
                    rest_material_s=rest_material_s,
                )
                for i, exp in enumerate(experts):
                    if exp.stage in pickup_stages:
                        contacts_latest[i] = pickup_contacts[i]

            if measured_ei_policy:
                forces_n = (hand_vertical_load / SUBSTEPS_PER_CTRL).detach().cpu().numpy()
                for contact, load_n in zip(contacts_latest, forces_n, strict=True):
                    contact['hand_weight_n'] = load_n

            if mechanics is not None and win_idx % 6 == 0:
                capture_indices = capture_last['indices'].cpu().numpy()
                capture_lanes = capture_last['env_ids'].cpu().numpy()
                capture_normals = capture_last['vectors'][:, 3:6].cpu().numpy()
                capture_forces = capture_last['normal_force'].cpu().numpy()
                current_nodes = rod_nodes_gpu.double().cpu().numpy()
                velocities = torch.as_tensor(solver.velocities(), device=device).double().cpu().numpy()
                live_links = state['link_pose_wxyz'][:, 1].double().cpu().numpy()
                for lane, expert in enumerate(experts):
                    if expert.done:
                        continue
                    selected = capture_lanes == lane
                    ids, forces = capture_indices[selected], capture_forces[selected]
                    world = current_nodes[lane]
                    local = world - env_origins_np[lane]
                    complete = bool(capture_last['counts'][lane] == selected.sum())
                    raw_gravity = identify_suspended_overhang(
                        world, velocities[lane], rest[lane], ids, forces, mesh_names,
                        gravity_world_m_s2=gravity, position_uncertainty_m=5e-6,
                        rod_assumptions_verified=True, capture_complete=complete, substeps=ROD_SUBSTEPS,
                        clearance_verified=bool(
                            contacts_latest[lane].get('table_n', 0.) == 0.
                            and np.min(local[:, 2]) > expert.table_top_z + 0.0062
                            and not any(contacts_latest[lane]['fixture_loads_n'].values())
                        ),
                    )
                    raw_diameter = identify_opposed_pad_diameter(
                        world, ids, forces, capture_normals[selected], mesh_names,
                        {name: (mesh, live_links[lane, index]) for name, (mesh, index) in pad_surfaces.items()},
                        capture_complete=complete, substeps=ROD_SUBSTEPS,
                    )
                    record = {
                        'trial': trial_idx, 'env': lane, 'sdk_step': sim.current_time_step_index,
                        'elapsed_route_s': (win_idx + 1) * DT_CTRL, 'stage': expert.stage,
                        'gravity_length': raw_gravity, 'diameter': raw_diameter,
                    }
                    identification_file.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
                    for name, outcome in (('gravity_length', raw_gravity), ('diameter', raw_diameter)):
                        counts = identification_counts[name]
                        counts['attempted'] += 1
                        counts['valid'] += int(outcome['valid'])
                        if not outcome['valid']:
                            reason = outcome['reason']
                            counts['reasons'][reason] = counts['reasons'].get(reason, 0) + 1
                        elif counts['first_valid'] is None:
                            counts['first_valid'] = {
                                'env': lane, 'elapsed_route_s': record['elapsed_route_s'], 'result': outcome,
                            }

            all_window_ms.append((perf_counter() - window_started) * 1000.0)
            if all(exp.done for exp in experts):
                break

        for exp in experts:
            if not exp.done:
                exp.failure_reason = f'episode_window_budget_exhausted:{exp.stage}'
                exp.done = True
            s_row = exp.summary()
            policy = decisions[exp.env_id]
            s_row['routing_policy_metrics'] = policy.summary()
            if route1:
                s_row['visuotactile_shield'] = route1_by_lane[exp.env_id]
            if guided_diffusion:
                guided = guided_lane_counts[exp.env_id]
                recoveries = sum(event['from_stage'] in skill_stages for event in s_row['recovery_attempts'])
                expert_recoveries = 0 if optical_policy else recoveries
                timing = np.asarray(guided_timing_by_lane[exp.env_id])
                s_row['guided_replan_timing_components_ms'] = (
                    dict(zip(('before_shield_p95', 'model_p95', 'shield_p95', 'total_p95'),
                             np.percentile(timing, 95., axis=0).tolist(), strict=True))
                    | {'samples': len(timing)} if len(timing) else {}
                )
                s_row['guided_control'] = dict(
                    guided, expert_recoveries_from_skill=expert_recoveries,
                    visual_tactile_recoveries_from_skill=recoveries if optical_policy else 0,
                    practical_autonomous=bool(s_row['practical_pass'] and guided['learner_applied_windows'] > 0
                                              and guided['expert_fallback_windows'] == 0 and expert_recoveries == 0),
                    strict_autonomous=bool(s_row['diagnostic_strict_pass'] and guided['learner_applied_windows'] > 0
                                           and guided['expert_fallback_windows'] == 0 and expert_recoveries == 0),
                )
            all_policy_metrics.eligible += policy.eligible
            all_policy_metrics.sent += policy.sent
            all_policy_metrics.latency_ms.extend(policy.latency_ms)
            all_policy_metrics.inference_ms.extend(policy.inference_ms)
            all_policy_metrics.model_decision_ms.extend(policy.model_decision_ms)
            all_policy_metrics.bore_error_mm.extend(policy.bore_error_mm)
            for reason, count in policy.reasons.items():
                all_policy_metrics.reasons[reason] = all_policy_metrics.reasons.get(reason, 0) + count
            if measured_ei_policy:
                s_row['online_ei'] = dict(exp.rgb_ei_audit)
                inferred = exp.rgb_ei_nm2
                s_row['online_ei']['solver_reference_ei_nm2'] = args.wire_ei
                s_row['online_ei']['relative_error'] = (abs(inferred/args.wire_ei - 1.) if inferred is not None else None)
            s_row['trial_index'] = trial_idx
            all_trial_summaries.append(s_row)
            if writers:
                demonstrations.append(writers[exp.env_id].finish(
                    success=s_row['success'], failure=s_row['failure_reason'] or None,
                    recovery=[*s_row['recovery_attempts'], *s_row['bypass_recovery_events']] or None,
                ))
            if args.collect_stereo_skills:
                source = {
                    'board': board_spec.name, 'board_spec_sha256': digest(board_spec.to_support_scene_dict()),
                    'micro_seed': args.micro_seed, 'micro_fixtures': args.micro_fixtures,
                    'seed': int(args.seed) + trial_idx, 'ei': args.wire_ei,
                    'calibration_sha256': stereo.calibration.sha256,
                }
                artifact = _write_skill_stereo_batch(output, trial_idx, exp.env_id, stereo_rows[exp.env_id], source)
                if artifact is not None:
                    skill_stereo_artifacts.append(artifact)

        if record_traj and traj_wrists:
            wrists_arr = np.stack(traj_wrists, axis=0)  # [T, N, 2, 7]
            w_env0 = wrists_arr[:, 0]
            reachability_report = measure_routing_reachability(
                {'left': w_env0[:, 0, :3], 'right': w_env0[:, 1, :3]},
                {'left': anchor_wxyz_np[0, 0], 'right': anchor_wxyz_np[0, 1]},
            )
            traj_path = output.parent / 'trajectory_lane0.npz'
            with traj_path.open('wb') as f:
                np.savez_compressed(
                    f,
                    time_s=np.asarray(traj_time, dtype=np.float32),
                    stage=np.asarray(traj_stage),
                    applied_action_24d=np.stack(traj_actions, axis=0),
                    wire_nodes_m=np.stack(traj_nodes, axis=0),
                    wrist_poses_wxyz=w_env0,
                    measured_load_fields=np.asarray(load_fields),
                    measured_loads_n=np.asarray(traj_loads, dtype=np.float32),
                    right_pad_sites_m=np.asarray(traj_right_pads, dtype=np.float32),
                    right_mesh_names=np.asarray([row['name'] for row in right_meshes]),
                    right_mesh_poses_wxyz=np.asarray(traj_right_meshes, dtype=np.float32),
                    right_active_joint_fields=np.asarray(ACTIVE_JOINTS),
                    right_active_joint_measured_rad=np.asarray(traj_right_q_measured, dtype=np.float32),
                    right_active_joint_target_rad=np.asarray(traj_right_q_target, dtype=np.float32),
                    left_active_joint_measured_rad=np.asarray(traj_left_q_measured, dtype=np.float32),
                    left_active_joint_target_rad=np.asarray(traj_left_q_target, dtype=np.float32),
                    pickup_sdk_fields=np.asarray(('sdk_step', 'right_wire_fz_n', 'right_normal_fz_n',
                                                  'right_tangential_fz_n', 'wire_max_z_m', 'wire_peak_speed_m_s')),
                    pickup_sdk_forces=np.asarray(pickup_sdk_forces, dtype=np.float64).reshape(-1, 6),
                    pickup_sdk_by_lane=np.asarray(pickup_sdk_by_lane, dtype=np.float64).reshape(-1, 7),
                    pickup_sdk_right_links_xyzw=np.asarray(
                        pickup_sdk_right_links, dtype=np.float32).reshape(-1, len(right_meshes), 7),
                    pickup_sdk_start_lanes=np.asarray(tuple(pickup_sdk_start_nodes), dtype=np.int64),
                    pickup_sdk_start_nodes_m=np.asarray(tuple(pickup_sdk_start_nodes.values()), dtype=np.float32)
                    .reshape(-1, node_count, 3),
                    pickup_sdk_start_vel_m_s=np.asarray(tuple(pickup_sdk_start_velocities.values()), dtype=np.float32)
                    .reshape(-1, node_count, 3),
                )
            saved_traj_sha = file_sha256(traj_path)

    render_preview = None
    if stereo is not None:
        if stereo.hero:
            render_preview = stereo.summary()
        else:
            perception = stereo.summary()
    if mechanics is not None:
        identification_file.flush()
        mechanics['identification'] = identification_counts
        mechanics['identification_frames_sha256'] = file_sha256(identification_path)
        mechanics['identification_protocol'] = 'passive samples every 6 windows; no dedicated hold or pad calibration'

    # Clear local tensor references before returning plain JSON-ready dictionary to lifecycle
    sdk_final = int(sim.current_time_step_index)
    peak_mem = int(torch.cuda.max_memory_allocated())
    del state, initial, rod_nodes_gpu, bridge, runtime, batch, solver

    n_total = len(all_trial_summaries)
    n_succ = sum(1 for r in all_trial_summaries if r['success'])
    fail_counts: dict[str, int] = {}
    for r in all_trial_summaries:
        if not r['success']:
            key = r['failure_reason'] or 'unknown'
            fail_counts[key] = fail_counts.get(key, 0) + 1

    acquisition = {
        'sdk_step': sdk_final,
        'physics_rows': sdk_final - 2,
        'controls': total_windows_executed,
        'updates': 0,
        'perception': perception,
        **({'render_preview': render_preview} if render_preview is not None else {}),
        'wire_mechanics': mechanics,
        'demonstrations': demonstrations,
        'rest_material_s': rest_material_s.tolist(),
        'environments': num_envs,
        'trials_per_env': int(args.trials),
        'total_episodes': n_total,
        'success_count': n_succ,
        'routing_gate_mode': args.routing_gate_mode,
        'practical_pass_count': sum(row['practical_pass'] for row in all_trial_summaries),
        'diagnostic_strict_pass_count': sum(row['diagnostic_strict_pass'] for row in all_trial_summaries),
        'success_rate': round(n_succ / max(n_total, 1), 4),
        'wilson_95_ci': _wilson_95_ci(n_succ, n_total),
        'failure_counts': fail_counts,
        'unused_slot_isolation': slot_audit,
        'reachability': reachability_report,
        'trajectory_lane0_sha256': saved_traj_sha,
        'peak_cuda_allocated_bytes': peak_mem,
        'pickup_drive_damping': pickup_drive_damping,
        'initial_jitter': None if native_jitter is None else {
            'seed': args.seed,
            'radius_mm': args.jitter_mm,
            'distribution': 'uniform_xy_disk',
            'moved': ['both_hand_roots', 'rod_nodes'],
            'fixture_poses_fixed': True,
            'lane_offsets_m': native_jitter.tolist(),
            'measured_hand_offsets_m': measured_hand_offsets,
            'measured_rod_offsets_m': measured_rod_offsets,
        },
        'lane_episodes': all_trial_summaries,
        'routing_control': {
            'policy': policy_mode, 'eager': True, 'left_anchor_squeeze': bool(args.left_anchor_squeeze),
            'decision_limit_ms': 16.7,
            'fgn_cuda_graph_shapes': sum(controller.replayed_candidate_batches for controller in
                                        (policy_mpc, skill_fgn) if controller is not None),
            'scope': ('fixture-frame wrist increment and feed with two native wrist guards' if spatial_skill else
                      'expert-supervised right-wrist radial residual in bore skills' if use_skill_safety else
                       'peg and bore send spatial MPC' if use_mpc and policy_mpc.spatial_actions else
                       'peg and bore send radial MPC' if use_mpc else 'nominal expert or analytic bore send'),
            'native_window_ms': RoutingPolicyMetrics._percentiles(all_window_ms),
            'mpc_stage_decisions': mpc_stage_counts,
            **({'counterfactual': probe_counts} if counterfactual else {}),
            'fgn_observation_noise': args.fgn_observation_noise,
            'stereo_skill_captures': skill_stereo_artifacts,
            **(skill_decisions if use_skill_safety else all_policy_metrics).summary(),
        },
        'routing_skills': {
            'stage_decisions': skill_stage_counts,
            'takeover': args.skill_takeover,
            'perturbation': args.skill_perturbation,
            'action_layout': skill.action_layout if use_skill else None,
            'active_decision_ms': RoutingPolicyMetrics._percentiles(skill_decisions.model_decision_ms),
            'native_rgb_capture_and_geometry_ms': RoutingPolicyMetrics._percentiles(skill_sensor_times),
            'recovery_triggers': skill_recovery_triggers,
            'recovery_signal_windows': skill_recovery_signals,
            'perturbation_windows': skill_perturbation_windows,
            'fgn_measured_contact_normal_windows': 0,
            'diffusion_input_source': (
                ('causal_stereo_rgb_geometry_no_simulator_geometry' if optical_policy
                 else 'simulated_geometric_readback_without_contact_forces') if use_diffusion else None),
            'stereo_samples': skill_stereo_artifacts,
            'actor_uses_privileged_observations': use_skill and policy_mode != 'stereo' and not use_diffusion,
            'expert_stage_scheduler': True,
            **({
                'guided_execution_windows': GUIDED_EXECUTION_WINDOWS,
                'compares_expert_score': False,
                'guided_rejections': guided_rejection_counts,
                'authority_decision_ms': RoutingPolicyMetrics._percentiles(guided_authority_latency_ms),
                'handoff_brake_windows': sum(lane['guided_control']['handoff_brake_windows']
                                             for lane in all_trial_summaries),
                'shield_stop_windows': sum(lane['guided_control']['shield_stop_windows'] for lane in all_trial_summaries),
                'learner_applied_windows': sum(lane['guided_control']['learner_applied_windows']
                                               for lane in all_trial_summaries),
                'retained_windows': sum(lane['guided_control']['retained_windows'] for lane in all_trial_summaries),
                'shield_progress_windows': sum(lane['guided_control']['shield_progress_windows']
                                               for lane in all_trial_summaries),
                'shield_recenter_windows': sum(lane['guided_control']['shield_recenter_windows']
                                               for lane in all_trial_summaries),
                'shield_retreat_windows': sum(lane['guided_control']['shield_retreat_windows']
                                              for lane in all_trial_summaries),
                'shield_hold_windows': sum(lane['guided_control']['shield_hold_windows'] for lane in all_trial_summaries),
                'expert_fallback_windows': sum(lane['guided_control']['expert_fallback_windows']
                                               for lane in all_trial_summaries),
                'strict_autonomous_episodes': sum(lane['guided_control']['strict_autonomous']
                                                  for lane in all_trial_summaries),
            } if guided_diffusion else {}),
            'expert_action_used_in_safety_projection': use_skill_safety and not guided_diffusion,
            'native_grip_servo_during_guidance': guided_diffusion,
        },
        'code_config_sha256': bundle_meta['seed_sha256'],
        'physics_clock': {'dt_physx_s': DT_PHYSX, 'dt_ctrl_s': DT_CTRL, 'rod_substeps': ROD_SUBSTEPS},
        'physics_budget': {'max_sdk_step': max_sdk_step, 'completed_sdk_step': sdk_final},
    }
    if stereo is not None and stereo.appearance is not None and not stereo.dataset_profile:
        write_new(output / 'preclose_stereo_acquisition.json', {
            'attestation': 'acquisition finished; native process exit has not been verified',
            'attempt_sha256': file_sha256(output.parent / 'attempt.json'),
            'acquisition': acquisition,
        })
    return acquisition


def _routing_segment_candidate(path, *, baseline_sha, sdf_sha):
    from dh116.env.contracts import checked_file

    project = ProjectPaths(PROJECT_ROOT)
    manifest = project.file(path)
    manifest_path = manifest.relative_to(PROJECT_ROOT)
    if manifest_path.parts[0] != 'build':
        raise ValueError('experimental routing candidate must be built inside the project')
    manifest_sha = file_sha256(manifest)
    doc = json.loads(checked_file(manifest, manifest_sha))
    binary = project.file(doc['binary_path'])
    binary_path = binary.relative_to(PROJECT_ROOT)
    if (
        doc.get('schema') != 'dh116-routing-segment-candidate-v1'
        or doc.get('baseline_binary_sha256') != baseline_sha
        or doc.get('cuda_architecture') != 89
        or 'V12.8.61' not in doc.get('toolchain', '')
        or manifest.parent not in binary.parents
        or not binary.name.startswith('_ropesim.') or binary.suffix != '.so'
    ):
        raise ValueError('experimental routing binary or baseline differs')
    checked_file(binary, doc['binary_sha256'])
    sources = doc['candidate_source_sha256']
    if len(sources) != 6:
        raise ValueError('complete experimental source inventory required')
    for name, expected in sources.items():
        source = project.file(name)
        if manifest.parent / 'source' not in source.parents:
            raise ValueError('experimental source outside the bound candidate build')
        checked_file(source, expected)
    pairs = json.loads(checked_file(project.file(doc['readout_receipt_path']), doc['readout_receipt_sha256']))
    isolated = json.loads(checked_file(project.file(doc['isolated_receipt_path']), doc['isolated_receipt_sha256']))
    if (
        pairs.get('schema') != 'dh116-bore-segment-mixed-capture-v1'
        or pairs.get('candidate_binary_sha256') != doc['binary_sha256']
        or pairs.get('read_once') is not True or pairs.get('legacy_read_refused') is not True
        or isolated.get('schema') != 'dh116-isolated-segment-contact-candidate-v1'
        or isolated.get('binary_sha256') != doc['binary_sha256']
        or isolated.get('sdf_sha256') != sdf_sha
        or any(
            pairs['cases'][str(nodes)]['segment_rows'] < 2 or pairs['cases'][str(nodes)]['ordinary_node_rows'] < 1
            or pairs['cases'][str(nodes)]['internal_force_balance_residual_n'] > 0.001
            or any(isolated['rows'][str(nodes)][depth]['segment_misses'] != 0 for depth in ('3.3_mm', '4.0_mm'))
            for nodes in (41, 81)
        )
    ):
        raise ValueError('candidate needs same-bore 41- and 81-node contact and accounting proof')
    return {
        'manifest_path': str(manifest_path), 'manifest_sha256': manifest_sha,
        'binary_path': str(binary_path), 'binary_sha256': doc['binary_sha256'],
        'pair_receipt_sha256': doc['readout_receipt_sha256'],
        'isolated_receipt_sha256': doc['isolated_receipt_sha256'],
    }


def _exercise_with_cleanup(*args, **kwargs):
    with ExitStack() as cleanup:
        try:
            return _exercise_routing_native(*args, cleanup=cleanup, **kwargs)
        except Exception:
            import traceback

            traceback.print_exc()
            raise


def _requested_routing_board(args):
    if args.micro_seed is not None:
        from dh116.env.routing import random_routing_micro_board

        return random_routing_micro_board(
            args.micro_seed, fixture_count=args.micro_fixtures, angle_profile=args.micro_angle_profile,
            randomize_board_size=args.micro_randomize_board_size,
        )
    return preset_routing_boards()[args.board]


def _needs_routing_stereo(args):
    return (args.perception_mode != 'ground_truth' or args.routing_policy == 'stereo'
            or args.collect_stereo_skills or getattr(args, 'stereo_dlo_collect', None) is not None)


def _needs_routing_cameras(args):
    return _needs_routing_stereo(args) or getattr(args, 'render_profile', 'default') == 'realistic'


def _skill_checkpoint_sha(args):
    return None if args.skill_fgn_checkpoint is None else file_sha256(args.skill_fgn_checkpoint)


def _worker_entry(args, max_sdk_step: int):
    from dh116.env.lifecycle import native_gpu_lock, native_gpu_slot, run_native_session
    from dh116.hand.articulation import OWNED_NAMES
    from dh116.physics.solver import TensorBackendProfile

    with native_gpu_lock(args.gpu, min_free_mib=args.gpu_min_free_mib):
        board_spec = _requested_routing_board(args)
        route_plan = plan_board_route(
            board_spec,
            wire_length_m=args.wire_length_m,
            wire_radius_m=args.wire_radius_m,
        )
        archive, reset, bundle_meta = build_routing_task_bundle(
            board_spec,
            root=PROJECT_ROOT,
            wire_length_m=args.wire_length_m,
            wire_radius_m=args.wire_radius_m,
            wire_ei_n_m2=args.wire_ei,
            node_count=args.nodes,
            start_mode=args.start_mode,
            free_suspension_reset=args.routing_policy == 'visuotactile',
        )
        profile = TensorBackendProfile.load()
        attempt = json.loads((args.output.parent / 'attempt.json').read_text(encoding='utf-8'))
        if args.stereo_dlo_checkpoint is not None and (
            attempt.get('stereo_dlo_checkpoint_sha256') != file_sha256(args.stereo_dlo_checkpoint)
        ):
            raise ValueError('markerless stereo checkpoint must match the frozen attempt')
        if args.routing_depth_checkpoint is not None and (
            attempt.get('routing_depth_checkpoint_sha256') != file_sha256(args.routing_depth_checkpoint)
        ):
            raise ValueError('depth model must match the frozen attempt')
        if attempt.get('routing_gate_mode', 'strict') != args.routing_gate_mode:
            raise ValueError('routing gate mode must match the frozen attempt')
        if attempt.get('native_gpu_slot') != native_gpu_slot(args.gpu, min_free_mib=args.gpu_min_free_mib):
            raise ValueError('native GPU slot must match the frozen attempt')
        if (attempt.get('render_profile', 'default') != args.render_profile
                or attempt.get('realistic_no_history', False) != args.realistic_no_history
                or attempt.get('realistic_record_range') != args.realistic_record_range):
            raise ValueError('routing render profile must match the frozen attempt')
        if args.routing_checkpoint is not None and (
            attempt.get('routing_checkpoint_sha256') != file_sha256(args.routing_checkpoint)
            or attempt.get('routing_policy') != args.routing_policy
        ):
            raise ValueError('routing checkpoint must match the frozen attempt')
        if (attempt.get('skill_fgn_checkpoint_sha256') != _skill_checkpoint_sha(args)
                or attempt.get('board_spec_sha256') != digest(board_spec.to_support_scene_dict())):
            raise ValueError('routing board and ranking checkpoint must match the frozen attempt')
        if args.segment_contact_manifest is not None:
            candidate = _routing_segment_candidate(args.segment_contact_manifest, baseline_sha=profile.binary_sha256,
                                                   sdf_sha=bundle_meta['fixture_sdf_sha256']['bore_0'])
            if attempt.get('segment_contact_candidate') != candidate:
                raise ValueError('worker candidate differs from the frozen attempt')
            profile = SimpleNamespace(binary_path=PROJECT_ROOT / candidate['binary_path'])
        from dh116.env.routing import ROUTING_STUDIO_LANE_SPACING_M

        return run_native_session(
            PROJECT_ROOT,
            archive,
            args.gpu,
            args.num_envs,
            args.output,
            max_sdk_step=max_sdk_step,
            author_and_exercise=partial(
                _exercise_with_cleanup,
                args=args,
                reset=reset,
                bundle_meta=bundle_meta,
                board_spec=board_spec,
                route_plan=route_plan,
                profile=profile,
            ),
            owned_names=OWNED_NAMES,
            runtime_source_audit=True,
            enable_cameras=_needs_routing_cameras(args),
            min_lane_spacing_m=ROUTING_STUDIO_LANE_SPACING_M if args.routing_studio else 0.,
        )


def run_routing_main(argv=None) -> int:
    import argparse

    boards = preset_routing_boards()
    parser = argparse.ArgumentParser(description='Run native Isaac + DeformX bimanual cable routing gate or planner.')
    parser.add_argument('--board', choices=tuple(boards.keys()), default='horizontal_single_bore')
    parser.add_argument('--start-mode', choices=('airborne', 'tabletop'), default='airborne')
    parser.add_argument('--num-envs', type=int, default=2)
    parser.add_argument('--nodes', type=int, choices=(41, 81, 121), default=ROUTING_NODE_COUNT)
    parser.add_argument('--wire-length-m', type=float, default=1.0)
    parser.add_argument('--wire-radius-m', type=float, default=0.005)
    parser.add_argument('--wire-ei', type=float, default=0.009)
    parser.add_argument('--trials', type=int, default=1, help='Episodes per lane inside one native session')
    parser.add_argument('--jitter-mm', type=float, default=0.0,
                        help='Initial jitter in mm; segment contact uses a common XY shift of the wire and both hands')
    parser.add_argument('--seed', type=int, default=20261130)
    parser.add_argument('--max-windows', type=int, default=None)
    parser.add_argument('--scene-build-mode', choices=('reference', 'clone', 'replicated'), default='clone')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--gpu-min-free-mib', type=int, help='Opt-in capacity check under the DH116 GPU lease')
    parser.add_argument('--outer-timeout-s', type=int, default=900)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--realistic-record-range', type=float, nargs=2, metavar=('START_S', 'DURATION_S'),
                        help='Record trial-zero lane-zero at 30 FPS over this route-time interval.')
    parser.add_argument('--realistic-no-history', action='store_true',
                        help='Use independent path-traced frames for the realistic camera.')
    parser.add_argument('--render-profile', choices=('default', 'realistic'), default='default',
                        help='Render one opt-in industrial lab preview from the native scene')
    parser.add_argument('--collect-routing-data', action='store_true', help='Record per-control-window native routing demonstrations')
    parser.add_argument('--counterfactual-probability', type=float, default=0.,
                        help='Probability of starting a 5–15 step bounded probe on an eligible expert window')
    parser.add_argument('--identify-wire', action='store_true', help='Collect a native wire mechanics and identification audit')
    parser.add_argument(
        '--perception-mode', choices=('ground_truth', 'stereo_audit', 'stereo_closed_loop'),
        default='ground_truth',
        help='In stereo_closed_loop, missing visual geometry holds, then stops without simulator substitution.',
    )
    parser.add_argument('--stereo-dlo-collect',
                        choices=('orange', 'black_on_dark', 'unseen_background', 'compact_markerless'),
                        help='Collect calibrated markerless RGB and measured 3D labels from native routing.')
    parser.add_argument('--stereo-dlo-size', choices=('320x240', '384x288', '480x360', '1280x720'),
                        default='320x240', help='Native RGB and optional depth sensor size for markerless capture.')
    parser.add_argument('--stereo-baseline-m', type=float, choices=(.08, .16),
                        help='Physical baseline for markerless native collection. HD uses .16 m.')
    parser.add_argument('--stereo-dlo-depth', action='store_true',
                        help='Save depth to the image plane in the same native RGB render.')
    parser.add_argument('--stereo-dlo-split', choices=('train', 'val', 'test'), default='train')
    parser.add_argument('--stereo-dlo-stride', type=int, default=12, help='Control windows between native RGB captures.')
    parser.add_argument('--stereo-dlo-checkpoint', type=Path,
                        help='Use markerless calibrated stereo with this StereoDLOFixtureNet checkpoint.')
    parser.add_argument('--routing-depth-checkpoint', type=Path,
                        help='Use native-resolution depth, banded optical fusion and measured EI.')
    parser.add_argument('--route1-cantilever', action='store_true',
                        help='Enable the validated Route 1 FK and bilateral-image cantilever tracker')
    parser.add_argument('--segment-contact-manifest', type=Path, help='SHA-bound segment contact solver for bore_0')
    parser.add_argument('--routing-gate-mode', choices=('strict', 'practical'), default='strict',
                        help='Select the routing gate. Both completion and strict diagnostics are always reported.')
    parser.add_argument('--left-anchor-squeeze', action='store_true', help='Controlled post-table Power reinforcement')
    parser.add_argument(
        '--routing-policy', choices=('expert', 'sag', 'data_mpc', 'fgn_mpc', 'visuotactile', *ROUTING_SKILL_POLICIES),
        default='expert',
    )
    parser.add_argument('--route1-guide-mode', choices=('enabled', 'disabled'), default='enabled',
                        help='Enable left-push/right-guide or run the ordinary Route 1 control.')
    parser.add_argument('--micro-seed', type=int)
    parser.add_argument('--micro-fixtures', choices=(1, 2), type=int)
    parser.add_argument('--micro-randomize-board-size', action='store_true',
                        help='Sample the width and height of the micro board face.')
    parser.add_argument('--micro-angle-profile', choices=('legacy', 'tabletop_v2', 'compact_v3'), default='legacy')
    parser.add_argument('--skill-fgn-checkpoint', type=Path, help='Residual model for DDIM physics ranking or guidance')
    parser.add_argument('--fgn-observation-noise', choices=('clean', 'noisy'), default='clean')
    parser.add_argument('--skill-disturbance-mm', type=float, default=0., help='Guarded radial test disturbance')
    parser.add_argument('--skill-takeover', choices=('all', 'thread_send', 'thread_bypass'), default='all')
    parser.add_argument('--skill-perturbation', choices=('clean', 'noisy'), default='clean')
    parser.add_argument('--collect-stereo-skills', action='store_true', help='Capture RGB and separate expert labels')
    parser.add_argument('--routing-checkpoint', type=Path, help='Offline Cosserat-FGN variant checkpoint')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--stereo-appearance', choices=('orange', 'black_on_dark', 'compact_markerless'),
                        help='Native markerless RGB appearance')
    parser.add_argument('--stereo-qualification', choices=('full', 'fixture_scan', 'pickup', 'pickup_hold', 'ei_probe'), default='full',
                        help='Select an independent optical qualification or the full task.')
    parser.add_argument('--routing-studio', action='store_true', help='Use the shared Candidate C RTX studio.')
    parser.add_argument('--studio-precheck', action='store_true', help='Permit a reference checkpoint only for a fixture scan.')
    parser.add_argument('--stereo-control-stride', type=int, default=1,
                        help='Control windows between online stereo captures; intervening windows use causal vision history')
    parser.add_argument('--stereo-evidence-lane', type=int,
                        help='Record downsampled native RGB estimator input from one selected lane.')
    args = parser.parse_args(argv)
    if args.routing_studio and (args.render_profile != 'default' or args.stereo_baseline_m != .16
                                or not (args.stereo_appearance or args.stereo_dlo_collect)):
        parser.error('--routing-studio requires Candidate C and an explicit markerless appearance')
    if args.studio_precheck and (not args.routing_studio or args.stereo_qualification != 'fixture_scan'):
        parser.error('--studio-precheck requires a studio fixture scan')
    if args.stereo_evidence_lane is not None and (
        args.perception_mode != 'stereo_closed_loop' or args.stereo_dlo_collect
        or args.render_profile != 'default' or args.stereo_qualification == 'fixture_scan'
        or not 0 <= args.stereo_evidence_lane < args.num_envs
    ):
        parser.error('--stereo-evidence-lane requires an active lane for default-render stereo_closed_loop')
    if args.routing_depth_checkpoint is not None:
        if (args.perception_mode != 'stereo_closed_loop' or args.stereo_dlo_size != '1280x720'
                or args.stereo_baseline_m != .16 or (args.stereo_qualification == 'full' and args.stereo_control_stride != 1)
                or args.stereo_dlo_depth):
            parser.error('routing depth requires RGB-only wide stereo and stride 1 for full control')
        args.routing_depth_checkpoint = args.routing_depth_checkpoint.resolve(strict=True)
    supplied_checkpoint = args.stereo_dlo_checkpoint
    args.stereo_dlo_checkpoint = _routing_stereo_checkpoint(args.perception_mode, supplied_checkpoint)
    if supplied_checkpoint is None and args.stereo_dlo_checkpoint is not None:
        args.stereo_dlo_checkpoint = PROJECT_ROOT / args.stereo_dlo_checkpoint
        if not args.stereo_dlo_checkpoint.is_file():
            parser.error('archived V8.1 checkpoint is missing; specify --stereo-dlo-checkpoint')
    option_error = _wide_routing_control_options(args)
    if option_error:
        parser.error(option_error)
    if args.stereo_qualification != 'full' and args.perception_mode != 'stereo_closed_loop':
        parser.error('--stereo-qualification requires stereo_closed_loop')
    if args.stereo_qualification in ('pickup', 'pickup_hold') and args.start_mode != 'tabletop':
        parser.error('pickup qualification requires tabletop start')
    if args.stereo_qualification == 'pickup_hold' and args.routing_policy != 'visuotactile':
        parser.error('pickup_hold requires the visuotactile policy')
    if args.stereo_qualification == 'ei_probe' and (
        args.start_mode != 'airborne' or args.routing_depth_checkpoint is None
    ):
        parser.error('EI qualification requires airborne start and the RGB depth model')
    if not 1 <= args.stereo_control_stride <= 8:
        parser.error('--stereo-control-stride requires 1 to 8 control windows')
    rgb_in_use = args.stereo_dlo_collect or args.stereo_dlo_checkpoint
    if (args.stereo_dlo_size != '320x240' or args.stereo_baseline_m is not None) and not rgb_in_use:
        parser.error('native stereo sizing requires dataset collection or a markerless stereo checkpoint')
    if (args.stereo_dlo_size == '1280x720') != (args.stereo_baseline_m == .16):
        parser.error('wide native capture requires --stereo-dlo-size 1280x720 and --stereo-baseline-m 0.16')
    if args.stereo_dlo_depth and not args.stereo_dlo_collect:
        parser.error('--stereo-dlo-depth requires --stereo-dlo-collect')
    stereo_compact_micro = (
        args.board == 'one_peg_one_bore_compact' and args.micro_fixtures == 2
        and args.micro_angle_profile == 'compact_v3' and args.start_mode == 'tabletop'
    )
    if args.stereo_dlo_collect and (
        args.stereo_dlo_stride < 1 or args.routing_policy != 'expert' or args.render_profile != 'default'
        or args.perception_mode != 'ground_truth' or args.stereo_dlo_checkpoint or args.collect_stereo_skills
        or args.board not in ('one_peg_one_bore', 'one_peg_one_bore_compact')
        or (args.micro_seed is not None and not stereo_compact_micro)
    ):
        parser.error('native stereo collection requires a supported fixture pair and default expert acquisition')
    if args.gpu_min_free_mib is not None and (args.gpu not in (0, 2) or args.gpu_min_free_mib < 8192):
        parser.error('capacity admission requires physical GPU 0 or 2 and at least 8192 free MiB')
    learned_policies = ('data_mpc', 'fgn_mpc', *ROUTING_SKILL_POLICIES)
    if (args.routing_policy in learned_policies) != (args.routing_checkpoint is not None) and not args.plan_only:
        parser.error('--routing-checkpoint is required for a learned policy')
    if ((args.routing_policy in (*ROUTING_FGN_DIFFUSION_POLICIES, 'visuotactile')) != (args.skill_fgn_checkpoint is not None)
            and not args.plan_only):
        parser.error('--skill-fgn-checkpoint is required for FGN reranking, guided diffusion or visuotactile')
    if args.routing_policy not in ('expert', 'physics_guided_diffusion', 'visuotactile') and args.perception_mode != 'ground_truth':
        parser.error('stereo perception supports the routing expert and physics_guided_diffusion')
    if (args.micro_seed is None) != (args.micro_fixtures is None) or (
        args.micro_seed is not None and args.micro_seed < 0
    ):
        parser.error('random fixtures require nonnegative --micro-seed and --micro-fixtures')
    if args.micro_randomize_board_size and args.micro_seed is None:
        parser.error('--micro-randomize-board-size requires a micro board seed')
    if args.micro_angle_profile != 'legacy' and (args.micro_seed is None or args.start_mode != 'tabletop'):
        parser.error('randomized tabletop profiles require a tabletop board seed')
    if not 0. <= args.counterfactual_probability <= 1. or (args.counterfactual_probability > 0. and (
        not args.collect_routing_data or args.start_mode != 'tabletop' or args.routing_policy != 'expert'
        or args.skill_disturbance_mm > 0.
    )):
        parser.error('counterfactual sampling requires tabletop expert collection and a probability in [0, 1]')
    if not 0. <= args.skill_disturbance_mm <= 2.0:
        parser.error('--skill-disturbance-mm must be in [0, 2]')
    if args.skill_fgn_checkpoint is not None:
        args.skill_fgn_checkpoint = args.skill_fgn_checkpoint.resolve(strict=True)
    if args.routing_checkpoint is not None:
        args.routing_checkpoint = args.routing_checkpoint.resolve(strict=True)
    if not math.isfinite(args.jitter_mm) or args.jitter_mm < 0.0:
        parser.error('jitter must be finite and nonnegative')

    validate_runtime_execution()
    if args.max_windows is None:
        if args.start_mode == 'tabletop' and args.board in ('slalom_three_guided', 'two_peg_two_bore'):
            args.max_windows = 3300
        elif args.start_mode == 'tabletop' and args.board in ('one_peg_one_bore', 'one_peg_one_bore_compact'):
            args.max_windows = 2400
        else:
            args.max_windows = 720 if args.start_mode == 'airborne' else 1350

    board_spec = _requested_routing_board(args)
    if board_spec.name != args.board:
        parser.error('--board must match --micro-fixtures preset family')
    if args.stereo_dlo_checkpoint is not None and not _needs_routing_stereo(args):
        parser.error('--stereo-dlo-checkpoint requires a stereo perception mode')
    if _needs_routing_stereo(args) and len(board_spec.bores) != 1:
        parser.error('routing stereo currently requires exactly one bore')
    if args.realistic_no_history and args.render_profile != 'realistic':
        parser.error('--realistic-no-history requires --render-profile realistic')
    if args.realistic_record_range is not None:
        start, duration = args.realistic_record_range
        if args.render_profile != 'realistic':
            parser.error('--realistic-record-range requires --render-profile realistic')
        if not all(math.isfinite(t) for t in (start, duration)) or start < 0. or duration < 1 / 30:
            parser.error('recording requires a nonnegative start and a duration of at least one 30 FPS frame')
    if args.render_profile == 'realistic' and _needs_routing_stereo(args):
        parser.error('realistic preview uses its own optics and cannot collect stereo policy observations')
    if args.segment_contact_manifest is not None and (
        tuple(bore.slot for bore in board_spec.bores) != ('bore_0',)
        or args.nodes not in (41, 81) or args.num_envs != 2 or args.trials != 1
    ):
        parser.error('segment contact experiment requires a single bore_0, 41/81 nodes, two lanes and one trial')
    route_plan = plan_board_route(
        board_spec,
        wire_length_m=args.wire_length_m,
        wire_radius_m=args.wire_radius_m,
    )
    if args.plan_only:
        out_dir = ProjectPaths(PROJECT_ROOT).output(args.output)
        out_dir.mkdir(parents=True, exist_ok=False)
        write_new(out_dir / 'route_plan.json', route_plan)
        return 0

    scan_windows = 0
    if args.perception_mode == 'stereo_closed_loop':
        scan_windows = _WIDE_SCAN_FRAME_CAP + 4 if args.stereo_baseline_m == .16 else 24
    max_sdk_step = 2 + SUBSTEPS_PER_CTRL * (int(args.max_windows) + scan_windows) * int(args.trials) + 16
    if args.worker:
        _worker_entry(args, max_sdk_step)
        return 0

    if not 2 <= args.num_envs <= 4096:
        parser.error('--num-envs must be in 2..4096')

    from dh116.env.lifecycle import native_gpu_slot

    gpu_slot = native_gpu_slot(args.gpu, min_free_mib=args.gpu_min_free_mib)
    out_dir = ProjectPaths(PROJECT_ROOT).output(args.output)
    out_dir.mkdir(parents=True, exist_ok=False)
    native_dir = out_dir / 'native'
    native_dir.mkdir()

    _, _, bundle_meta = build_routing_task_bundle(
        board_spec,
        root=PROJECT_ROOT,
        wire_length_m=args.wire_length_m,
        wire_radius_m=args.wire_radius_m,
        wire_ei_n_m2=args.wire_ei,
        node_count=args.nodes,
        start_mode=args.start_mode,
        free_suspension_reset=args.routing_policy == 'visuotactile',
    )
    inventory = _source_inventory(PROJECT_ROOT)
    git_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, text=True).strip()
    backend_cfg = json.loads((PROJECT_ROOT / 'configs/runtime/backend.json').read_text(encoding='utf-8'))

    attempt_payload = {
        'schema': 'dh116-routing-native-attempt-v1',
        'git_head': git_head,
        'source_sha256': inventory,
        'board': args.board,
        'start_mode': args.start_mode,
        'num_envs': args.num_envs,
        'nodes': args.nodes,
        'trials': args.trials,
        'jitter_mm': args.jitter_mm,
        'seed': args.seed,
        'perception_mode': args.perception_mode,
        'stereo_qualification': args.stereo_qualification,
        **({'stereo_evidence_lane': args.stereo_evidence_lane} if args.stereo_evidence_lane is not None else {}),
        **({'routing_depth_checkpoint_sha256': file_sha256(args.routing_depth_checkpoint)}
           if args.routing_depth_checkpoint is not None else {}),
        **({'stereo_dlo_checkpoint_sha256': file_sha256(args.stereo_dlo_checkpoint)}
           if args.stereo_dlo_checkpoint is not None else {}),
        **({'render_profile': args.render_profile} if args.render_profile != 'default' else {}),
        **({'realistic_no_history': True} if args.realistic_no_history else {}),
        **({'realistic_record_range': args.realistic_record_range} if args.realistic_record_range else {}),
        'identify_wire': args.identify_wire,
        'collect_routing_data': args.collect_routing_data,
        **({'counterfactual_probability': args.counterfactual_probability} if args.counterfactual_probability else {}),
        **({'gpu_min_free_mib': args.gpu_min_free_mib} if args.gpu_min_free_mib is not None else {}),
        **({'native_gpu_slot': gpu_slot} if gpu_slot is not None else {}),
        'left_anchor_squeeze': args.left_anchor_squeeze,
        'routing_gate_mode': args.routing_gate_mode,
        'routing_policy': args.routing_policy,
        'routing_checkpoint_sha256': None if args.routing_checkpoint is None else file_sha256(args.routing_checkpoint),
        'micro_seed': args.micro_seed,
        'micro_fixtures': args.micro_fixtures,
        'board_spec_sha256': digest(board_spec.to_support_scene_dict()),
        'skill_fgn_checkpoint_sha256': _skill_checkpoint_sha(args),
        'fgn_observation_noise': args.fgn_observation_noise,
        'skill_disturbance_mm': args.skill_disturbance_mm,
        'collect_stereo_skills': args.collect_stereo_skills,
        **({'stereo_dlo_collect': args.stereo_dlo_collect, 'stereo_dlo_split': args.stereo_dlo_split,
            'stereo_dlo_stride': args.stereo_dlo_stride, 'stereo_dlo_depth': args.stereo_dlo_depth,
            'stereo_dlo_size': args.stereo_dlo_size,
            **({'stereo_baseline_m': args.stereo_baseline_m} if args.stereo_baseline_m is not None else {})}
           if args.stereo_dlo_collect else {}),
        'skill_takeover': args.skill_takeover,
        'skill_perturbation': args.skill_perturbation,
        'max_windows': args.max_windows,
        'max_sdk_step': max_sdk_step,
        'ppo_updates': 0,
        'scene_build_mode': args.scene_build_mode,
        'micro_angle_profile': args.micro_angle_profile,
        'micro_randomize_board_size': args.micro_randomize_board_size,
        'bundle_meta': bundle_meta,
    }
    candidate = None
    if args.segment_contact_manifest is not None:
        candidate = _routing_segment_candidate(args.segment_contact_manifest, baseline_sha=backend_cfg['binary_sha256'],
                                               sdf_sha=bundle_meta['fixture_sdf_sha256']['bore_0'])
        attempt_payload['segment_contact_candidate'] = candidate
    write_new(out_dir / 'attempt.json', attempt_payload)
    write_new(out_dir / 'route_plan.json', route_plan)

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Replace --output value with native_dir for worker
    worker_argv = []
    skip_next = False
    for tok in raw_argv:
        if skip_next:
            skip_next = False
            continue
        if tok == '--output':
            skip_next = True
            continue
        if tok.startswith('--output='):
            continue
        worker_argv.append(tok)
    command = [
        sys.executable,
        str(PROJECT_ROOT / 'scripts/run_routing.py'),
        *worker_argv,
        '--output',
        str(native_dir),
        '--worker',
    ]

    from dh116.env.lifecycle import resolve_physical_gpu_uuid

    gpu_uuid = resolve_physical_gpu_uuid(args.gpu)
    cache = PROJECT_ROOT / 'build' / 'native-cache' / gpu_uuid
    if gpu_slot is not None:
        cache /= f'slot-{gpu_slot}'
    from shutil import rmtree
    from tempfile import mkdtemp

    t0 = perf_counter()
    child = None
    short_tmp = None
    try:
        if gpu_slot is None:
            tmp = cache / 'tmp'
            tmp.mkdir(parents=True, exist_ok=True)
        else:
            # NVRTC rejects long paths in deeply nested experiment workspaces.
            short_tmp = mkdtemp(prefix='dh116-native-', dir='/tmp')
            tmp = Path(short_tmp)
        child_env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu_uuid,
            CUDA_DEVICE_ORDER='PCI_BUS_ID',
            TMPDIR=str(tmp),
            CUDA_CACHE_PATH=str(cache / 'cuda'),
            XDG_CACHE_HOME=str(cache / 'xdg'),
        )
        with (out_dir / 'native.log').open('wb') as log_stream:
            child = subprocess.Popen(command, env=child_env, stdout=log_stream, stderr=subprocess.STDOUT)
            write_new(out_dir / 'pid.json', {
                'pid': child.pid, 'command': command, 'gpu': args.gpu, 'gpu_uuid': gpu_uuid,
                **({'native_gpu_slot': gpu_slot} if gpu_slot is not None else {}),
            })
            try:
                returncode = child.wait(timeout=args.outer_timeout_s)
            except subprocess.TimeoutExpired:
                write_new(out_dir / 'timeout.json', {
                    'pid': child.pid,
                    'timeout_s': args.outer_timeout_s,
                    'natural_exit_verified': False,
                })
                raise RuntimeError('routing native worker exceeded timeout') from None
    finally:
        if short_tmp is not None and (child is None or child.poll() is not None):
            rmtree(short_tmp)
    wall_s = perf_counter() - t0
    write_new(out_dir / 'process_exit.json', {'returncode': returncode, 'wall_seconds': round(wall_s, 3)})
    if returncode != 0:
        raise RuntimeError(f"routing native worker exited {returncode}; inspect {out_dir / 'native.log'}")

    lifecycle = json.loads((native_dir / 'result.json').read_text(encoding='utf-8'))
    close_doc = json.loads((native_dir / 'app_close_returned.json').read_text(encoding='utf-8'))
    freeze_doc = json.loads((native_dir / 'source_freeze_audit.json').read_text(encoding='utf-8'))
    acq = lifecycle['acquisition']

    if (
        close_doc.get('app_close_returned') is not True
        or close_doc.get('close_mode') != 'normal'
        or lifecycle.get('close_mode') != 'normal'
        or lifecycle.get('failure') is not None
        or lifecycle.get('lifetime_released_before_close') is not True
        or freeze_doc.get('admissible') is not True
    ):
        raise ValueError('routing native session did not complete normal verified close and source audit')

    if args.stereo_dlo_checkpoint is not None and (
        attempt_payload['stereo_dlo_checkpoint_sha256'] != file_sha256(args.stereo_dlo_checkpoint)
    ):
        raise ValueError('markerless stereo checkpoint changed during native acquisition')
    if args.routing_depth_checkpoint is not None and (
        attempt_payload['routing_depth_checkpoint_sha256'] != file_sha256(args.routing_depth_checkpoint)
    ):
        raise ValueError('depth model changed during native acquisition')
    if candidate is not None and candidate != _routing_segment_candidate(
        args.segment_contact_manifest, baseline_sha=backend_cfg['binary_sha256'],
        sdf_sha=bundle_meta['fixture_sdf_sha256']['bore_0'],
    ):
        raise ValueError('experimental candidate changed during native acquisition')
    if args.routing_checkpoint is not None and (
        file_sha256(args.routing_checkpoint) != attempt_payload['routing_checkpoint_sha256']
    ):
        raise ValueError('routing checkpoint changed during native acquisition')
    if _skill_checkpoint_sha(args) != attempt_payload['skill_fgn_checkpoint_sha256']:
        raise ValueError('FGN checkpoint changed during native acquisition')
    binary_identity = backend_cfg if candidate is None else candidate
    receipt = {
        'schema': ROUTING_RECEIPT_SCHEMA,
        'git_head': git_head,
        'ropesim_binary_path': binary_identity['binary_path'],
        'ropesim_binary_sha256': binary_identity['binary_sha256'],
        'source_freeze_audit_sha256': file_sha256(native_dir / 'source_freeze_audit.json'),
        'native_result_sha256': file_sha256(native_dir / 'result.json'),
        'exit_code': returncode,
        'process_exit_verified': True,
        'close_mode': 'normal',
        'wall_seconds': round(wall_s, 3),
        'ppo_updates': 0,
        'board': args.board,
        'routing_gate_mode': args.routing_gate_mode,
        'board_spec': board_spec.to_support_scene_dict(),
        'board_spec_sha256': attempt_payload['board_spec_sha256'],
        'micro_seed': args.micro_seed,
        'micro_fixtures': args.micro_fixtures,
        'skill_fgn_checkpoint_sha256': attempt_payload['skill_fgn_checkpoint_sha256'],
        'start_mode': args.start_mode,
        'node_count': args.nodes,
        'wire_spec': {
            'length_m': args.wire_length_m,
            'radius_m': args.wire_radius_m,
            'bend_stiffness_n_m2': args.wire_ei,
        },
        'bundle_meta': bundle_meta,
        'route_plan_sha256': file_sha256(out_dir / 'route_plan.json'),
        'acquisition': acq,
        'existing_three_grasp_qualification_modified': False,
        'routing_checkpoint_sha256': attempt_payload['routing_checkpoint_sha256'],
    }
    if candidate is not None:
        receipt['segment_contact_candidate'] = candidate
    write_new(out_dir / 'routing_receipt.json', receipt)
    print(json.dumps({
        'board': args.board,
        'start_mode': args.start_mode,
        'nodes': args.nodes,
        'total_episodes': acq['total_episodes'],
        'success_count': acq['success_count'],
        'success_rate': acq['success_rate'],
        'wilson_95_ci': acq['wilson_95_ci'],
        'failure_counts': acq['failure_counts'],
        'wall_seconds': round(wall_s, 2),
        'receipt': str(out_dir / 'routing_receipt.json'),
    }, indent=2))
    return 0
