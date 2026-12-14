"""Batch residual routing control under the native Isaac geometry and action contracts."""

from dataclasses import dataclass, field
import math
from time import perf_counter
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from dh116.env.routing import RoutingBoardSpec
from dh116.physics.bore import (
    BoreSpec, axisymmetric_bushing_signed_distance, certify_bore_ensemble_clear,
    certify_bore_sweep, trilinear_sdf_sample,
)


ROUTING_MPC_CANDIDATES = 32
ROUTING_CONTROL_LIMIT_MS = 16.7
MPC_MAX_RESIDUAL = 0.12
POCKET_LOCAL = np.array([-0.024712, -0.003116, 0.108955], dtype=np.float64)
RIGHT_TRANSLATION = slice(15, 18)
PAD_NAMES = ('thumb', 'index', 'middle', 'ring', 'little', 'palm')
HAND_SIDES = ('left', 'right')


def fixture_tensor(board: RoutingBoardSpec, *, table_top_m: float = 0.300) -> np.ndarray:
    """Canonical table, peg0–2 and bore0–1 graph slots from the actual scene recipe."""
    result = np.zeros((6, 13), dtype=np.float32)
    result[:, 6] = -1
    result[0, 2] = table_top_m
    result[0, 5:7] = (1., 0.)
    for peg in board.pegs:
        slot = int(peg.slot.rsplit('_', 1)[-1]) + 1
        result[slot] = (*peg.center_m, 1., 0., 0., 1.,
                        1. if peg.pass_side == 'above' else -1., 0.,
                        peg.radius_m, peg.half_length_m, 0., 0.)
    for bore_slot in board.bores:
        bore = bore_slot.bore
        slot = int(bore_slot.slot.rsplit('_', 1)[-1]) + 4
        result[slot] = (
            *bore.center_m, *bore.frame[:, 1], 2., 0., bore.inner_radius_m,
            bore.outer_radius_m(), bore.axial_thickness_m * 0.5,
            bore.entrance_lead_in_m, bore.exit_lead_out_m,
        )
    return result


def pack_contact_normals(normals: dict) -> np.ndarray:
    """Pack measured wire-facing pad normals. A zero vector denotes no measured contact."""
    result = np.zeros((2, 6, 3), dtype=np.float32)
    for side, side_name in enumerate(HAND_SIDES):
        for pad, pad_name in enumerate(PAD_NAMES):
            normal = normals.get(f'{side_name}.{pad_name}')
            if normal is not None:
                value = np.asarray(normal, dtype=np.float32)
                if value.shape != (3,) or not np.isfinite(value).all():
                    raise ValueError('routing contact normals must be finite 3D vectors')
                result[side, pad] = value
    return result


def project_material_station(nodes_xyz, rest_material_s, point, *, around_s=None):
    # Project onto the observed polyline, optionally near the committed material station.
    steps = np.diff(nodes_xyz, axis=0)
    projection = np.sum((point[None, :] - nodes_xyz[:-1]) * steps, axis=-1)
    fraction = np.clip(projection / np.maximum(np.sum(steps * steps, axis=-1), 1e-12), 0.0, 1.0)
    nearest = nodes_xyz[:-1] + fraction[:, None] * steps
    candidate_s = rest_material_s[:-1] + fraction * np.diff(rest_material_s)
    distance = np.sum((nearest - point) ** 2, axis=-1)
    if around_s is not None:
        allowed = np.abs(candidate_s - around_s) <= 0.075 + 1e-6
        if np.any(allowed):
            distance = np.where(allowed, distance, np.inf)
    slot = int(np.argmin(distance))
    return float(candidate_s[slot]), nearest[slot]


def pocket_anchor(
    nodes_xyz: np.ndarray,
    rest_material_s: np.ndarray,
    wrist_pos: np.ndarray,
    wrist_rot_wxyz: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Measure a fixed left pocket reference from observed wire geometry once per grasp."""
    rotation = Rotation.from_quat(np.asarray(wrist_rot_wxyz)[[1, 2, 3, 0]]).as_matrix()
    point = np.asarray(wrist_pos) + rotation @ POCKET_LOCAL
    station, nearest = project_material_station(nodes_xyz, rest_material_s, point)
    return station, rotation.T @ (nearest - wrist_pos)


def routing_contact_stable(previous_load, load) -> bool:
    # Finger loads qualify both anchors. The table channel is monitored for
    # a support transition during send, where the expert can legally touch.
    # The hand-table SDF and the final no-table-support criterion are separate.
    minimum = np.array([0.15, 0.08, 0.08, 0.0])
    return bool(
        previous_load is not None
        and np.isfinite(load).all() and np.max(load) < 30.0
        and (load >= minimum).all() and (previous_load >= minimum).all()
        and np.max(np.abs(load - previous_load)) <= 1.0
        and (load[3] == 0.0) == (previous_load[3] == 0.0)
    )


def soft_wire_bore_margin_m(ei_nm2, *, gravity_length_m=None):
    """Extra predicted radial clearance for flexible or sag-prone wire."""
    stiffness = (0.007 - float(ei_nm2)) / 0.002
    sag = 0. if gravity_length_m is None else (0.24 - float(gravity_length_m)) / 0.035
    return 0.00065 * min(1.0, max(0.0, stiffness, sag))


def soft_wire_working_lift_m(gravity_length_m: float, *, reference_lg_m: float) -> float:
    """Bound the upstream lift reserve from the measured loss of gravity length."""
    if not (0.0 < gravity_length_m < math.inf and 0.0 < reference_lg_m < math.inf):
        raise ValueError('soft wire lift needs positive finite gravity lengths')
    relative_loss = 1.0 - gravity_length_m / reference_lg_m
    # Preserve the nominal trajectory within the identification tolerance.
    lift_fraction = min(1.0, max(0.0, (relative_loss - 0.03) / 0.15))
    return 0.022 * lift_fraction


def bore_sweep_sample_clear(nodes, predicted, bores, radius_m, *, penetration_limit_m=0.00015):
    """Batch rejection-only FP64 sample check. True still requires a continuous certificate."""
    nodes = np.asarray(nodes, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    possible = np.isfinite(predicted).all(axis=(1, 2))
    if not np.isfinite(nodes).all():
        return np.zeros_like(possible)
    for bore in bores:
        frame = bore.frame
        center = np.asarray(bore.center_m, dtype=np.float64)
        old_y = (nodes - center) @ frame[:, 1]
        new_y = (predicted - center) @ frame[:, 1]
        reach = 0.5 * bore.axial_thickness_m + radius_m
        low_y = np.minimum(np.minimum(old_y[:-1], old_y[1:]), np.minimum(new_y[:, :-1], new_y[:, 1:]))
        high_y = np.maximum(np.maximum(old_y[:-1], old_y[1:]), np.maximum(new_y[:, :-1], new_y[:, 1:]))
        member, segment = np.nonzero((low_y <= reach) & (high_y >= -reach) & possible[:, None])
        if not member.size:
            continue
        prior = np.stack((nodes[segment], nodes[segment + 1]), axis=1)
        future = np.stack((predicted[member, segment], predicted[member, segment + 1]), axis=1)
        times = np.stack((prior, (prior + future) * .5, future), axis=1)
        points = np.concatenate((times, times.mean(axis=2, keepdims=True)), axis=2)
        signed = axisymmetric_bushing_signed_distance((points - center) @ frame, bore)
        witnessed = (radius_m - signed).max(axis=(1, 2)) > penetration_limit_m + 1.e-10
        possible[member[witnessed]] = False
    return possible


def _exterior_bore_withdrawal_clear(nodes, future, bore, radius_m, limit):
    # A segment may withdraw from an already overlapping optical envelope only
    # on the entrance side. Prove distance is nondecreasing to every point of
    # the bushing, which also bounds the continuous swept maximum.
    local = (nodes - bore.center_m) @ bore.frame
    ahead = (future - bore.center_m) @ bore.frame
    delta = ahead - local
    entrance, mouth = bore.profile_stations()[0]
    outer = bore.outer_radius_m()
    # Only segments that cannot prove a strict swept cap need the separating
    # certificate. Remote free-tail prediction never overrides an exterior escape.
    for i in range(len(nodes) - 1):
        segment = slice(i, i + 2)
        start = certify_bore_sweep(nodes[segment], bore, wire_radius_m=radius_m,
                                   penetration_limit_m=limit, threshold_only=True)
        if start['max_penetration_upper_bound_m'] <= limit:
            swept = certify_bore_sweep(future[segment], bore, previous_nodes_world=nodes[segment],
                                       wire_radius_m=radius_m, penetration_limit_m=limit, threshold_only=True)
            if swept['max_penetration_upper_bound_m'] > limit:
                return False
            continue
        axial_gap = entrance - local[segment, 1].max()
        axial_retreat = -delta[segment, 1].max()
        if axial_gap < 0. or axial_retreat <= 0.:
            return False
        radial = np.vstack((local[segment][:, [0, 2]], ahead[segment][:, [0, 2]]))
        radial_near = np.linalg.norm(np.maximum(0., np.maximum(radial.min(axis=0), -radial.max(axis=0))))
        radial_far = np.linalg.norm(radial, axis=1).max()
        # For the annular face, every patch point projects directly onto
        # that face. Its SDF is exactly the axial separation.
        if not (radial_near >= mouth and radial_far <= outer):
            radial_motion = np.linalg.norm(delta[segment][:, [0, 2]], axis=1).max()
            if axial_gap * axial_retreat < (radial_far + outer) * radial_motion:
                return False
        end_limit = start['sampled_max_penetration_m'] - 1.e-6
        if end_limit <= 0.:
            return False
        end = certify_bore_sweep(future[segment], bore, wire_radius_m=radius_m,
                                 penetration_limit_m=end_limit, threshold_only=True)
        if end['max_penetration_upper_bound_m'] > end_limit:
            return False
    return True


def _bore_separation_clear(nodes, future, bore, radius_m, limit):
    """Prove an entrance-half separating sweep without raising the collision cap."""
    start = certify_bore_sweep(nodes,bore,wire_radius_m=radius_m,penetration_limit_m=limit)
    if start['max_penetration_upper_bound_m'] > limit:
        return _exterior_bore_withdrawal_clear(nodes, future, bore, radius_m, limit)
    bound = certify_bore_sweep(
        future,bore,previous_nodes_world=nodes,wire_radius_m=radius_m,
        penetration_limit_m=min(limit,start['sampled_max_penetration_m']),threshold_only=True,
    )
    if bound['max_penetration_upper_bound_m'] <= min(limit,start['sampled_max_penetration_m']):
        return True
    # On the entrance half the aperture widens upstream. For points
    # interior to the throat radius, shrinking radius and withdrawing away
    # from the midplane cannot decrease distance to the bushing.
    profile = np.asarray(bore.profile_stations())
    before_midplane = profile[profile[:,0] < 0.]
    radii = np.r_[before_midplane[:,1],np.interp(0.,profile[:,0],profile[:,1])]
    if np.any(np.diff(radii) > 1.e-12):
        return False
    current = (nodes-bore.center_m)@bore.frame
    proposed = (future-bore.center_m)@bore.frame
    displacement = proposed-current
    er = proposed[:,[0,2]]
    dr = displacement[:,[0,2]]
    entrance = (current[:,1] <= 0.) & (displacement[:,1] <= 1.e-12)
    in_throat = np.linalg.norm(current[:,[0,2]],axis=1) <= profile[:,1].min()
    # The dot product at the end of the sweep bounds its time derivative
    # earlier too; the four endpoint pairs bound every segment coordinate.
    radial_derivative = np.maximum.reduce([np.sum(er[a]*dr[b],axis=1)
        for a in (slice(None,-1),slice(1,None)) for b in (slice(None,-1),slice(1,None))])
    monotone = (entrance[:-1]&entrance[1:]&in_throat[:-1]&in_throat[1:]
                &(radial_derivative <= 1.e-15))
    for idx in np.flatnonzero(~monotone):
        segment = slice(idx,idx+2)
        cert = certify_bore_sweep(future[segment],bore,previous_nodes_world=nodes[segment],
                                 wire_radius_m=radius_m,penetration_limit_m=limit,threshold_only=True)
        if cert['max_penetration_upper_bound_m'] > min(limit,start['sampled_max_penetration_m']):
            return False
    return bool(monotone.any())


def predict_bore_motion_clear(
    nodes: np.ndarray,
    predicted: np.ndarray,
    bores: tuple[BoreSpec, ...],
    radius_m: float,
    *,
    penetration_limit_m: float = 0.00015,
    separating: bool = False,
) -> bool:
    """Check the first swept interval for each proposed ensemble member."""
    nodes = np.asarray(nodes, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if predicted.ndim == 2:
        predicted = predicted[None]
    if (predicted.ndim != 3 or not len(predicted) or predicted.shape[1:] != nodes.shape
            or not np.isfinite(predicted).all() or not np.isfinite(nodes).all()):
        return False
    if separating:
        limit = min(.00015, penetration_limit_m)
        return all(_bore_separation_clear(nodes,future,bore,radius_m,limit)
                   for bore in bores for future in predicted)
    if len(predicted) > 1:
        return all(certify_bore_ensemble_clear(nodes, predicted, bore, radius_m, penetration_limit_m) for bore in bores)
    return all(
        certify_bore_sweep(
            predicted[0], bore, previous_nodes_world=nodes,
            wire_radius_m=radius_m, penetration_limit_m=penetration_limit_m, threshold_only=True,
        )['max_penetration_upper_bound_m'] <= penetration_limit_m
        for bore in bores
    )


def _fixture_clearance_bound(centers, fixture):
    location, to_local, values, lower, upper, spacing, analytic = fixture
    local = (centers - location) @ to_local
    if analytic is not None:
        # The exact convex box distance is a lower bound on its interpolated bake.
        return analytic(local) - 1e-7
    clamped = np.clip(local, lower, upper)
    outside = np.linalg.norm(local - clamped, axis=1)
    sdf = trilinear_sdf_sample(values, lower, spacing, clamped)
    bound = np.where(outside > 0.0, np.maximum(outside, sdf - outside), sdf)
    return bound - math.sqrt(3.0) * spacing


def fixture_tangent_translation(step, normal):
    """Remove inward motion and add a small outward bias for a fresh sweep test."""
    delta = np.asarray(step, dtype=float)
    n = np.asarray(normal, dtype=float)
    norm = np.linalg.norm(n)
    if not np.isfinite(norm) or norm <= 1.e-8 or not np.isfinite(delta).all():
        return None
    n = n/norm
    result = delta-min(0., float(delta@n))*n
    result += max(0., .00030-float(result@n))*n
    return result*min(1., .0015/max(np.linalg.norm(result), 1.e-8))


def _fixture_barrier_allows_translation(world, radii, clearance, fixture, shift, deformation_budget):
    """Certify a monotone departure of each threatened link sphere, including the swept interval."""
    travel = np.linalg.norm(shift) + deformation_budget
    if travel <= .0002:
        return False
    threatened = clearance <= travel + 1e-6
    arrival = _fixture_clearance_bound(world + shift, fixture) - radii - deformation_budget
    if np.any(arrival[threatened] <= clearance[threatened] + .0002):
        return False
    fractions = np.arange(1, 4) * .25
    clouds = world[None] + fractions[:, None, None] * shift
    middle = _fixture_clearance_bound(clouds.reshape(-1, 3), fixture).reshape(clouds.shape[:2])
    middle -= radii + fractions[:, None] * deformation_budget
    distance = np.vstack((clearance, middle, arrival))
    if np.any(np.diff(distance[:, threatened], axis=0) < -1e-7):
        return False
    # Signed distance is 1-Lipschitz along a link sphere's center path.
    swept_lower = .5 * (distance[:-1] + distance[1:] - travel * .25)
    return bool(np.all(swept_lower >= np.minimum(clearance, 0.) - 1e-7))


class NativeRightWristGuard:
    """Conservative broad phase over measured collision links and native fixture SDFs."""

    penetration_limit_m = .00015

    def __init__(self, hand_meshes, fixture_meshes, bores, wire_radius_m, table_top_m=0.300, *,
                 refine_fixtures=False, analytic_board_sdf=None, penetration_limit_m=0.00015):
        self.penetration_limit_m = float(penetration_limit_m)
        if not 0. <= self.penetration_limit_m <= .0015:
            raise ValueError("native wire penetration limit must be in [0, 1.5] mm")
        centers, radii, link_covers = [], [], []
        for mesh in hand_meshes:
            spacing = float(mesh['spacing'])
            voxels = np.argwhere(mesh['values'] <= 0.0)
            if not len(voxels):
                raise ValueError('native hand mesh has no interior samples')
            occupied = np.asarray(mesh['origin'], dtype=np.float64) + spacing * voxels
            if refine_fixtures:
                # Cover the same occupied voxels with smaller local spheres.
                # Each retains the coarse envelope's 1.75-voxel padding.
                blocks, group = np.unique((voxels - voxels.min(0)) // 5, axis=0, return_inverse=True)
                low = np.full((len(blocks), 3), np.inf)
                high = np.full_like(low, -np.inf)
                np.minimum.at(low, group, occupied)
                np.maximum.at(high, group, occupied)
                subcenters = 0.5 * (low + high)
                radius_sq = np.zeros(len(blocks))
                np.maximum.at(radius_sq, group, np.square(occupied - subcenters[group]).sum(axis=1))
                link_covers.append((subcenters, np.sqrt(radius_sq) + 1.75 * spacing))
            center = (occupied.min(axis=0) + occupied.max(axis=0)) * 0.5
            centers.append(center)
            radii.append(np.linalg.norm(occupied - center, axis=1).max() + 1.75 * spacing)
        self.centers, self.radii = np.asarray(centers), np.asarray(radii)
        self.link_covers = tuple(link_covers)
        if not len(self.centers) or not fixture_meshes:
            raise ValueError('native MPC requires measured hand meshes and fixture SDFs')
        cache = []
        for fixture in fixture_meshes:
            origin = np.asarray(fixture['origin'])
            spacing = float(fixture['spacing'])
            pos, quat = fixture['static_pose']
            values = fixture['values']
            high = origin + (np.asarray(values.shape) - 1.000002) * spacing
            exact = analytic_board_sdf if fixture.get('name') == 'pegboard' else None
            cache.append((np.asarray(pos), Rotation.from_quat(quat).as_matrix(), values, origin, high, spacing, exact))
        self.fixtures = tuple(cache)
        self.fixture_names = tuple(mesh.get('name', str(i)) for i, mesh in enumerate(fixture_meshes))
        self.link_names = tuple(mesh.get('name', str(i)) for i, mesh in enumerate(hand_meshes))
        self.last_fixture_blocker = None
        self.bores = tuple(bores)
        self.wire_radius_m = float(wire_radius_m)
        self.table_top_m = float(table_top_m)

    def fixture_translation_clearances(self, link_poses, translations, *, refine_below_m):
        """Lower bounds for translated link envelopes against all fixture SDFs."""
        poses = np.asarray(link_poses, dtype=np.float64)
        shifts = np.asarray(translations, dtype=np.float64)
        rot = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
        centers = np.einsum('nij,nj->ni', rot, self.centers) + poses[:, :3]
        posed = centers[None] + shifts[:, None]
        result = np.full(len(shifts), np.inf)
        for fixture in self.fixtures:
            broad = _fixture_clearance_bound(posed.reshape(-1, 3), fixture).reshape(posed.shape[:2])
            broad -= self.radii
            if self.link_covers:
                for link in np.flatnonzero(np.any(broad <= refine_below_m, axis=0)):
                    subcenters, radii = self.link_covers[link]
                    cloud = subcenters @ rot[link].T + poses[link, :3] + shifts[:, None]
                    distances = _fixture_clearance_bound(cloud.reshape(-1, 3), fixture).reshape(cloud.shape[:2])
                    broad[:, link] = (distances - radii).min(axis=1)
            result = np.minimum(result, broad.min(axis=1))
        return result

    def verify(
        self, candidate, predicted, *, nominal, nodes, right_mesh_poses, q, pos, angles,
        q_low, q_high, anchor_pos, anchor_rot, mount_limit, wrist_rate, angular_limit, bore_axis,
        dt_s=1.0 / 60.0, spatial=False, _skip_shared_wire=False, bore_margin_m=0.0,
        diagnose_margin=True, penetration_limit_m=None, allow_fixture_escape=False, bore_escape=False,
    ) -> str | None:
        """Check command bounds and conservative clearance before applying the residual."""
        self.last_fixture_blocker = None
        action = np.asarray(candidate).reshape(24)
        delta = action - nominal
        if type(spatial) is not bool or not np.isfinite(action).all() or np.abs(action).max() > 1.0:
            return 'action_contract'
        if spatial:
            if np.any(np.abs(delta[:12]) > 2e-7):
                return 'action_contract'
        elif (np.any(np.abs(np.r_[delta[:15], delta[18:]]) > 2e-7)
                or np.linalg.norm(delta[RIGHT_TRANSLATION]) > MPC_MAX_RESIDUAL + 1e-6
                or abs(float(delta[RIGHT_TRANSLATION] @ bore_axis)) > 2e-6):
            return 'action_contract'
        next_q = q + action[:12].reshape(2, 6) * (2.0 * dt_s)
        if np.any(next_q < q_low - 1e-5) or np.any(next_q > q_high + 1e-5):
            return 'joint_limit'
        next_angles = angles + action[18:].reshape(2, 3) * dt_s
        if np.any(np.abs(next_angles) > angular_limit + 1e-6):
            return 'joint_limit'
        right_target = pos[1] + action[RIGHT_TRANSLATION] * (dt_s * wrist_rate)
        if right_target[2] < 0.335 or np.any(np.abs(anchor_rot.T @ (right_target - anchor_pos)) > mount_limit):
            return 'wrist_limit'

        poses = np.asarray(right_mesh_poses)
        if poses.shape != (len(self.centers), 7) or not np.isfinite(poses).all():
            return 'missing_native_geometry'
        rot = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
        centers = np.einsum('nij,nj->ni', rot, self.centers) + poses[:, :3]
        # The start-of-window link envelopes stay clear even with the commanded
        # translation, rotation, and finger speed over this one control window.
        shift = right_target - pos[1]
        deformation_budget = (0.16 * np.linalg.norm(action[21:24])
                              + 0.16 * 2.0 * np.abs(action[6:12]).max()) * dt_s
        motion_budget = np.linalg.norm(shift) + deformation_budget
        margin = self.radii + motion_budget + 1e-6
        if np.any(centers[:, 2] - self.table_top_m - margin < 0.0021):
            return 'native_table_sdf'
        for fixture_name, fixture in zip(self.fixture_names, self.fixtures, strict=True):
            broad = _fixture_clearance_bound(centers, fixture) - margin
            for link in np.flatnonzero(broad <= 0.0):
                if self.link_covers:
                    subcenters, subradii = self.link_covers[link]
                    world = subcenters @ rot[link].T + poses[link, :3]
                else:
                    world, subradii = centers[link:link + 1], self.radii[link:link + 1]
                clearance = _fixture_clearance_bound(world, fixture) - subradii
                if np.any(clearance <= motion_budget + 1e-6) and (
                    not allow_fixture_escape or not _fixture_barrier_allows_translation(
                        world, subradii, clearance, fixture, shift, deformation_budget,
                    )
                ):
                    closest = world[np.argmin(clearance)]
                    axes = .0005*np.eye(3)
                    normal = (_fixture_clearance_bound(closest+axes, fixture)
                              - _fixture_clearance_bound(closest-axes, fixture))
                    self.last_fixture_blocker = dict(fixture=fixture_name, link=self.link_names[link],
                                                     clearance_mm=float(1000.*clearance.min()),
                                                     normal_xyz=normal.tolist())
                    return 'native_fixture_sdf'
        if not _skip_shared_wire:
            if predicted is None:
                return 'native_bore_sweep'
            # A valid larger-radius certificate also certifies the physical radius.
            padded = bore_margin_m > 0.0
            limit = self.penetration_limit_m if penetration_limit_m is None else float(penetration_limit_m)
            if not 0. <= limit <= .0015:
                raise ValueError('invalid native sweep limit')
            limits = {'penetration_limit_m': limit} if limit != .00015 else {}
            if bore_escape:
                if float(action[RIGHT_TRANSLATION]@bore_axis) > 1.e-9:
                    return 'native_bore_sweep'
                limits['separating'] = True
            if not predict_bore_motion_clear(nodes, predicted, self.bores,
                                             self.wire_radius_m + (bore_margin_m if padded else 0.0),
                                              **limits):
                if padded and not diagnose_margin:
                    return 'padded_native_bore_sweep'
                if padded and predict_bore_motion_clear(
                        nodes, predicted, self.bores, self.wire_radius_m,
                        **limits):
                    return 'soft_wire_bore_margin'
                return 'native_bore_sweep'
        return None


@dataclass(frozen=True)
class RoutingChoice:
    action: np.ndarray
    reason: str
    elapsed_ms: float
    inference_ms: float = 0.0
    candidates: int = 0
    risk: float | None = None
    uncertainty_m: float | None = None
    continuation: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def applied(self) -> bool:
        return self.reason == 'applied'


class ContinuousBoreInsertion:
    """Align a measured tip outside the entrance and learn radial bias on rim contact."""

    _SPIRAL_MM = (
        (0.0, 0.0), (3.0, 0.0), (0.0, 3.0), (-3.0, 0.0), (0.0, -3.0),
        (3.0, 3.0), (-3.0, 3.0), (3.0, -3.0), (-3.0, -3.0),
        (6.0, 0.0), (0.0, 6.0), (-6.0, 0.0), (6.0, 3.0), (-6.0, 3.0),
        (6.0, -3.0), (-6.0, -3.0), (3.0, 6.0), (-3.0, 6.0),
    )

    def __init__(self):
        self.phase = 'align'
        self.integral_m = np.zeros(3)
        self.radial_step_m = np.zeros(3)
        self.rejected = False
        self.tip_radial_error_m = None
        self.tip_axial_m = None
        self.filtered_tip_offset = None
        self.jump_windows = 0
        self.align_windows = 0
        self.retract_windows = 0
        self.reject_windows = 0
        self.probe_index = 0
        self.bias_offset_m = np.zeros(3)
        self.in_throat = False
        self.throat_entered = False
        self.jam_windows = 0

    def _smooth_tip(self, tip_offset):
        raw = np.asarray(tip_offset, dtype=float)
        if self.filtered_tip_offset is None:
            self.filtered_tip_offset = raw.copy()
            self.jump_windows = 0
            return self.filtered_tip_offset
        diff = raw - self.filtered_tip_offset
        dist = float(np.linalg.norm(diff))
        if dist > .008:
            self.jump_windows += 1
            if self.jump_windows < 3:
                step = diff * (.003 / dist)
            else:
                self.jump_windows = 0
                step = .55 * diff
        else:
            self.jump_windows = 0
            step = diff
        self.filtered_tip_offset = self.filtered_tip_offset + step
        return self.filtered_tip_offset

    def _set_spiral_bias(self, axis):
        ax = np.asarray(axis, dtype=float)
        ax = ax / max(np.linalg.norm(ax), 1.e-9)
        up = np.array([0., 0., 1.]) - ax[2] * ax
        if np.linalg.norm(up) < 1.e-6:
            up = np.array([1., 0., 0.]) - ax[0] * ax
        up /= np.linalg.norm(up)
        e0 = np.cross(ax, up)
        e0 /= max(np.linalg.norm(e0), 1.e-9)
        dx_mm, dz_mm = self._SPIRAL_MM[self.probe_index % len(self._SPIRAL_MM)]
        self.bias_offset_m = .001 * (dx_mm * e0 + dz_mm * up)

    def step(self, tip_offset, *, axis, rim_n, threaded, sweep_certified, rejected,
             crossing_offset=None, in_throat=False, grip_radial_offset=None, tabletop_centered=False):
        smoothed = self._smooth_tip(tip_offset)
        axial = float(smoothed @ axis)
        radial_raw = smoothed - axial * axis
        if grip_radial_offset is not None and not threaded and not tabletop_centered:
            ax = np.asarray(axis, dtype=float)
            ax = ax / max(np.linalg.norm(ax), 1.e-9)
            up = np.array([0., 0., 1.]) - ax[2] * ax
            if np.linalg.norm(up) < 1.e-6:
                up = np.array([1., 0., 0.]) - ax[0] * ax
            up /= np.linalg.norm(up)
            grip_rad = np.asarray(grip_radial_offset, dtype=float)
            grip_rad = grip_rad - float(grip_rad @ ax) * ax
            # Anchor pre-entry around droop-compensated coaxial FK (+6.5mm up) + bounded stereo refinement (<=4.5mm),
            # preventing +-18mm black-wire stereo outliers from dragging the cantilever off the bore aperture.
            tip_ref = radial_raw * min(1., .0045 / max(float(np.linalg.norm(radial_raw)), 1.e-9))
            stereo_w = .50 if self.probe_index == 0 else .20
            radial = (grip_rad - (.0065 * up + self.bias_offset_m)) + stereo_w * tip_ref
        else:
            radial = radial_raw - self.bias_offset_m
        radial = radial - float(radial @ axis) * axis
        error = float(np.linalg.norm(radial))
        self.tip_axial_m, self.tip_radial_error_m = axial, error

        clear_approach = axial <= -.012 and rim_n < .02
        self.reject_windows = self.reject_windows + 1 if rejected else 0
        if not in_throat:
            self.throat_entered = False
        elif rim_n < .15:
            self.throat_entered = True
        self.in_throat = bool(self.throat_entered)
        engaged = bool(threaded or self.throat_entered)
        if engaged:
            self.jam_windows = self.jam_windows + 1 if rim_n >= .65 else 0
            hit_rim = not threaded and self.jam_windows >= 5
            still_retracting = False
            too_close_unaligned = False
        else:
            self.jam_windows = 0
            hard_reject = (self.reject_windows >= 14) if self.phase == 'insert' else bool(rejected)
            hit_rim = not threaded and not clear_approach and (rim_n >= .08 or hard_reject)
            still_retracting = (
                not threaded and self.phase == 'retract'
                and (rim_n >= .03 or (axial > -.009 and self.retract_windows < 9))
            )
            # Keep initial pre-entry retract only when outside clearance zone on first approach.
            too_close_unaligned = (
                not threaded and self.phase != 'insert' and self.probe_index == 0
                and error > .0035 and axial > -.010
            )
        if hit_rim or still_retracting or too_close_unaligned:
            if self.phase == 'insert' and hit_rim and not engaged:
                # Physical rim contact proves the current aim hit the wall; advance spiral probe.
                self.probe_index += 1
                self._set_spiral_bias(axis)
                self.retract_windows = 0
            elif self.phase != 'retract':
                self.retract_windows = 0
            self.phase = 'retract'
            self.throat_entered = False
            self.retract_windows += 1
            self.align_windows = 0
            self.integral_m[:] = 0.
            self.radial_step_m[:] = 0.
            return -.00055 * axis

        if engaged and grip_radial_offset is not None:
            grip_rad = np.asarray(grip_radial_offset, dtype=float)
            grip_rad = grip_rad - float(grip_rad @ axis) * axis
            grip_norm = float(np.linalg.norm(grip_rad))
            # Coaxially center the upstream pinch into the <=8mm tube to minimize wall bending friction
            # and satisfy the causal bore-continuation coaxial aperture check.
            coaxial = -.14 * grip_rad if grip_norm > .004 else np.zeros(3)
            if threaded and crossing_offset is not None:
                c_rad = crossing_offset - float(crossing_offset @ axis) * axis
                servo = -.18 * c_rad + coaxial
            else:
                servo = coaxial
            self.radial_step_m = servo * min(1., .00060 / max(np.linalg.norm(servo), 1.e-9))
        else:
            if threaded and crossing_offset is not None:
                radial = crossing_offset - float(crossing_offset @ axis) * axis
            self.integral_m -= .0015 * radial
            self.integral_m *= min(1., .00030 / max(np.linalg.norm(self.integral_m), 1.e-9))
            servo = -.24 * radial + self.integral_m
            self.radial_step_m = servo * min(1., .00090 / max(np.linalg.norm(servo), 1.e-9))

        if engaged:
            self.phase = 'insert'
            self.align_windows = 0
            self.retract_windows = 0
            if rim_n >= .40:
                # A previously acquired tabletop throat may slide under light
                # friction. Never use the higher outer force cap as authority.
                creep = (tabletop_centered and self.throat_entered and sweep_certified
                         and not rejected and rim_n < .45)
                axial_step = .00025 if creep else 0.
            elif rim_n >= .28:
                axial_step = .00045
            else:
                axial_step = .00075
            return self.radial_step_m + axial_step * axis

        rim_ok = rim_n < .08
        if self.phase == 'insert':
            aligned = rim_ok
        else:
            radial_limit = .0030 if self.probe_index == 0 else .0050
            self.align_windows += 1
            aligned = rim_ok and (threaded or error <= radial_limit or (self.align_windows >= 28 and error <= .014))

        if aligned:
            self.phase = 'insert'
            self.align_windows = 0
            self.retract_windows = 0
            axial_step = .00080
        else:
            self.phase = 'align'
            if not threaded and axial < -.022 and error <= .014 and rim_n < .02:
                axial_step = min(.00055, -.014 - axial)
            else:
                axial_step = 0.
        return self.radial_step_m + axial_step * axis

def project_bore_feed(nominal, axis, recenter, certify, *, forecast_recenter=None, advance=True, allow_retreat=False,
                      compass_step=None):
    """Select the highest-progress certified radial/axial action in a bounded fan."""
    ax = np.asarray(axis, dtype=float)
    ax = ax / max(np.linalg.norm(ax), 1.e-9)
    raw_axial = float(nominal[15:18] @ ax)
    axial = raw_axial if (allow_retreat and raw_axial < 0.) else (max(0., raw_axial) if advance else 0.)
    left_axial = float(nominal[12:15] @ ax)
    radial_candidates = [np.asarray(recenter)]
    if forecast_recenter is not None:
        radial_candidates.append(np.asarray(forecast_recenter))
    radial_candidates.append(.5*radial_candidates[0])
    if compass_step is not None and compass_step > 0.:
        up = np.array([0., 0., 1.]) - ax[2] * ax
        if np.linalg.norm(up) < 1.e-6:
            up = np.array([1., 0., 0.]) - ax[0] * ax
        up /= np.linalg.norm(up)
        e0 = np.cross(ax, up)
        e0 /= max(np.linalg.norm(e0), 1.e-9)
        s7 = .70710678
        dirs = (e0, -e0, up, -up, s7*(e0+up), s7*(-e0+up), s7*(-e0-up), s7*(e0-up))
        for mag in (compass_step, 1.75*compass_step):
            for d in dirs:
                radial_candidates.append(mag * d)
    fractions = (1., .5, 0.) if (allow_retreat and axial < 0.) else ((.75, .50, .25, 0.) if axial > 0. else (0.,))
    for fraction in fractions:
        for radial in radial_candidates:
            candidate = nominal.copy()
            candidate[18:] = 0.
            candidate[12:15] = fraction*left_axial*ax
            candidate[15:18] = fraction*axial*ax + radial-float(radial @ ax)*ax
            if np.linalg.norm(candidate[12:18]) > 1.e-10 and certify(candidate):
                return candidate
    return None


class Route1RimRecovery:
    """A measured retract followed by a bounded radial search at the bore entrance."""

    def __init__(self):
        self.trim = np.zeros(3)
        self.origin = None
        self.probe = None
        self.phase = None
        self.attempts = 0
        self.windows = 0
        self.stall = 0
        self.stall_origin = None
        self.retract_m = .005

    def step(self, wrist, axis, *, rejected, rim_n, supported, prestage=False, pre_entry=False, pause=False):
        wrist = np.asarray(wrist)
        if pause and self.phase is not None:
            # A temporary one-jaw dropout should not compound the requested retreat.
            return None
        if not supported:
            self.phase = self.stall_origin = None
            self.stall = 0
            return None
        if self.phase is None:
            immediate = prestage or pre_entry
            required = (rejected or rim_n >= .12) if immediate else rejected and rim_n >= .10
            if not required:
                self.stall = 0
                return None
            if self.stall == 0 or float((wrist-self.stall_origin)@axis) > .001:
                self.stall_origin = wrist.copy()
                self.stall = 0
            self.stall += 1
            if self.stall < (1 if immediate else 8) or self.attempts >= 5:
                return None
            up = np.array([0.,0.,1.])-axis[2]*axis
            up /= max(np.linalg.norm(up), 1.e-9)
            across = np.cross(axis,up)
            self.probe = (.004*up, .007*up, .004*across, -.004*across, -.004*up)[self.attempts]
            self.origin = wrist.copy()
            self.retract_m = .008 if prestage else .005
            self.phase = 'retract'
            self.attempts += 1
            self.windows = 0
        self.windows += 1
        retract_target = self.origin-self.retract_m*axis
        if self.phase == 'retract' and float((wrist-retract_target)@axis) <= .00035:
            self.phase = 'recenter'
        target = retract_target if self.phase == 'retract' else retract_target+self.probe-self.trim
        shift = target-wrist
        shift -= max(0.,float(shift@axis))*axis
        remaining = np.linalg.norm(shift)
        if self.phase == 'recenter' and remaining <= .00035:
            self.trim = self.probe.copy()
            self.phase = self.stall_origin = None
            self.stall = 0
            return np.zeros(3)
        if self.windows >= 40:
            self.phase = self.stall_origin = None
            self.stall = 0
            return None
        return shift*min(1.,.0008/max(remaining,1.e-9))


@dataclass
class RoutingPolicyMetrics:
    """Measure active decision latency separately from expert-only windows."""

    eligible: int = 0
    sent: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    latency_ms: list[float] = field(default_factory=list)
    inference_ms: list[float] = field(default_factory=list)
    model_decision_ms: list[float] = field(default_factory=list)
    bore_error_mm: list[float] = field(default_factory=list)

    def accept(self, decision: RoutingChoice) -> None:
        self.eligible += 1
        self.sent += int(decision.applied)
        self.reasons[decision.reason] = self.reasons.get(decision.reason, 0) + 1
        self.latency_ms.append(decision.elapsed_ms)
        if decision.inference_ms > 0.0:
            self.inference_ms.append(decision.inference_ms)
            self.model_decision_ms.append(decision.elapsed_ms)

    @staticmethod
    def _percentiles(values: list[float]) -> dict:
        if not values:
            return {'p50': None, 'p95': None, 'samples': 0}
        p50, p95 = np.percentile(values, [50, 95])
        return {'p50': float(p50), 'p95': float(p95), 'samples': len(values)}

    def summary(self) -> dict:
        return {
            'eligible_windows': self.eligible, 'applied_windows': self.sent,
            'decision_counts': self.reasons,
            'fallback_fraction': (self.eligible - self.sent) / self.eligible if self.eligible else None,
            'inference_ms': self._percentiles(self.inference_ms),
            'decision_ms': self._percentiles(self.latency_ms),
            'model_decision_ms': self._percentiles(self.model_decision_ms),
            'observed_tip_bore_radial_error_mm': self._percentiles(self.bore_error_mm),
        }


class RoutingActionProbe:
    """Seeded bursts of small right-wrist deviations for native data collection."""

    def __init__(self, *, seed, probability):
        if not 0. <= probability <= 1.:
            raise ValueError('counterfactual probability must be in [0,1]')
        self.rng = np.random.default_rng(seed)
        self.probability = probability
        self.stage, self.remaining = None, 0
        self.delta = np.zeros(24)

    def propose(self, stage, nominal, axis, anchor_rot):
        if stage != self.stage:
            self.stage, self.remaining = stage, 0
        if stage not in ('route_peg', 'thread_send'):
            return False, nominal
        started = self.remaining == 0 and self.rng.random() < self.probability
        if started:
            axis = axis / np.linalg.norm(axis)
            side = np.array([0., 0., 1.]) if abs(axis[2]) < .95 else np.array([0., 1., 0.])
            across = np.cross(side, axis)
            across /= np.linalg.norm(across)
            up = np.cross(axis, across)
            theta = self.rng.uniform(0., 2 * np.pi)
            radial = np.cos(theta) * across + np.sin(theta) * up
            displacement = self.rng.uniform(.045, .095) * radial + self.rng.uniform(-.055, .055) * axis
            self.delta[15:18] = displacement
            self.delta[21:24] = self.rng.choice((-1., 1.)) * self.rng.uniform(.025, .065) * (anchor_rot.T @ across)
            self.remaining = int(self.rng.integers(5, 16))
        if self.remaining == 0:
            return False, nominal
        self.remaining -= 1
        return started, np.clip(nominal + self.delta, -1., 1.)


class RoutingMPC:
    """Score deterministic radial residuals in one batched, eager candidate forward."""

    def __init__(self, model, *, calibration=None, risk_aware=True, latency_limit_ms=ROUTING_CONTROL_LIMIT_MS):
        if not math.isfinite(latency_limit_ms) or latency_limit_ms <= 0:
            raise ValueError('routing MPC deadline must be positive')
        self.model = model
        self.spatial_actions = getattr(model, 'architecture', 'v1') == 'v2'
        self.calibration = dict(calibration or {})
        self.risk_aware = bool(risk_aware)
        self.latency_limit_ms = float(latency_limit_ms)
        self._device_cache = {}
        self._candidate_graphs = {}
        self.guidance_graphs = {}

    @torch.inference_mode()
    def forecast(self, state, actions):
        # Each replay loads the current state and actions into the captured tensors.
        if not (self.spatial_actions and actions.is_cuda):
            return self.model.forward_candidates(state, actions)
        key = (actions.device, actions.dtype, tuple(actions.shape),
               tuple((name, value.dtype, tuple(value.shape)) for name, value in sorted(state.items())))
        if key not in self._candidate_graphs:
            fixed = {name: torch.empty_like(value) for name, value in state.items()}
            commands = torch.empty_like(actions)
            capture_stream = torch.cuda.Stream(device=actions.device)
            current = torch.cuda.current_stream(actions.device)
            capture_stream.wait_stream(current)
            try:
                with torch.cuda.stream(capture_stream):
                    for name, value in state.items():
                        fixed[name].copy_(value)
                    commands.copy_(actions)
                    self.model.forward_candidates(fixed, commands)
                current.wait_stream(capture_stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode='thread_local'):
                    prediction = self.model.forward_candidates(fixed, commands)
            except RuntimeError:
                current.wait_stream(capture_stream)
                self._candidate_graphs[key] = None
            else:
                self._candidate_graphs[key] = graph, fixed, commands, prediction
        cached = self._candidate_graphs[key]
        if cached is None:
            return self.model.forward_candidates(state, actions)
        graph, fixed, commands, prediction = cached
        for name, value in state.items():
            fixed[name].copy_(value)
        commands.copy_(actions)
        graph.replay()
        return prediction

    @property
    def replayed_candidate_batches(self):
        return sum(graph is not None for graph in self._candidate_graphs.values())

    def _static(self, ref):
        if ref.device not in self._device_cache:
            angles = np.arange(31) * (math.pi * (3.0 - math.sqrt(5.0)))
            norms = np.tile([1.0, 0.65, 0.32], 11)[:31] * MPC_MAX_RESIDUAL
            disk = np.vstack((np.zeros((1, 2)), np.column_stack((np.cos(angles), np.sin(angles))) * norms[:, None]))
            values = (
                ref.new_tensor(disk),
                ref.new_tensor(self.calibration.get('failure_bias', [0.0] * 5)),
                ref.new_tensor(self.calibration.get('failure_active', [True] * 5)),
                ref.new_tensor([1., 0., 0.]),
                ref.new_tensor([0., 1., 0.]),
            )
            self._device_cache[ref.device] = values
        return self._device_cache[ref.device]

    def _scores(self, output, state, axis, center, bore_index, delta, previous, active_pegs,
                expect_crossing, existing_anchor_drift, failure_context, shape_reference=None, *, peg_index=None,
                horizon_mean=None, horizon_sdf=None, bore_margin_m=0., score_constants=None, hard_horizon=None):
        positions = output['positions']
        if horizon_mean is None:
            horizon_mean = positions.mean(dim=1)
        cost = horizon_mean.new_zeros(len(horizon_mean))
        if shape_reference is not None:
            line_shape = ((horizon_mean[:, -1] - shape_reference) ** 2).sum(-1).mean(-1)
            cost = 0.25 * line_shape / 0.008**2
        if peg_index is None:
            tip = horizon_mean[:, :, -1]
            off = tip - center
            radial = off - (off * axis).sum(-1, keepdim=True) * axis
            align = (output['tangents'][:, :, -1, -1, :] * axis).sum(-1).mean(1).clamp(-1.0, 1.0)
            cost = cost + radial.square().sum(-1).mean(-1) / 0.008**2 + 0.28 * (1.0 - align)
        # Sparse horizon slices are a ranking aid. The selected first interval
        # is separately screened in FP64 against the native bore.
        if horizon_sdf is None:
            from dh116.rl.cosserat_fgn import fixture_signed_distance

            late = horizon_mean[:, 1::4]
            fixture = state['fixtures'].expand(late.shape[0], -1, -1)
            sd = fixture_signed_distance(late, fixture)
        else:
            sd = horizon_sdf[:, 1::4]
        penetration = torch.relu(state['material'][0, 0] - sd).amax(dim=(1, 2, 3))
        smooth_weight = 0.006 if self.spatial_actions else 0.14
        score = cost + 120.0 * penetration + smooth_weight * (delta - previous).square().sum(-1) / MPC_MAX_RESIDUAL**2
        if peg_index is None and bore_margin_m > 0.:
            near_rim = torch.relu(state['material'][0, 0] + bore_margin_m - sd[..., 4 + bore_index])
            score = score + 650.0 * near_rim.amax(dim=(1, 2))
        anchor_drift = output['anchor_drift'] + existing_anchor_drift
        score = score + 0.28 * anchor_drift.abs().mean(dim=1).amax(dim=-1) / 0.008

        topo_t = max(0.1, float(self.calibration.get('topology_temperature', 1.0)))
        topo_bias = (score.new_tensor(self.calibration.get('topology_bias', [0.0] * 5))
                     if score_constants is None else score_constants[0])
        topo = torch.sigmoid(output['topology_logits'][:, :, -1].mean(dim=1) / topo_t + topo_bias)
        route_pegs = active_pegs if peg_index is None or peg_index in active_pegs else (*active_pegs, peg_index)
        if route_pegs:
            line = horizon_mean[:, -1]
            for route_index in route_pegs:
                peg = state['fixtures'][0, 1 + route_index]
                a = line[:, :-1] - peg[:3]
                d = line[:, 1:] - line[:, :-1]
                crossing = (a[..., 1] <= 0.0) != (a[..., 1] + d[..., 1] <= 0.0)
                slope = torch.where(d[..., 1].abs() > 1e-8, d[..., 1], 1.)
                intersection = a + (-a[..., 1] / slope).clamp(0., 1.)[..., None] * d
                side_margin = peg[7] * intersection[..., 2] - peg[9] - state['material'][0, 0]
                extent_margin = peg[10] - intersection[..., 0].abs()
                clearance = torch.minimum(side_margin, extent_margin)
                clearance = torch.where(crossing, clearance, -0.02).amax(1)
                score = score + 0.45 * torch.relu(-clearance) / 0.008
                if self.spatial_actions and route_index == peg_index:
                    # Settle onto the prescribed side while staying inside the
                    # physical peg extent. Far staging poses retain their clearance.
                    seat_error = (side_margin - .001).abs()
                    seat_error = torch.where(crossing & (extent_margin > .005), seat_error, .035)
                    score = score + .25 * seat_error.amin(1).clamp_max(.035) / .008
        topology_active = self.calibration.get('topology_active', [True] * 5)
        event_index = bore_index + 3 if peg_index is None else peg_index
        if expect_crossing and topology_active[event_index]:
            crossing_chance = topo[:, event_index]
            if 'topology_direction_logits' in output:
                direction = output['topology_direction_logits'][:, :, -1, event_index]
                signed_index = 1 if peg_index is None else (state['fixtures'][0, 1 + peg_index, 7] > 0).long()
                crossing_chance = crossing_chance * direction.mean(1).softmax(-1)[:, signed_index]
            score = score + 0.6 * (1.0 - crossing_chance)
            if peg_index is None:
                score = score + 0.1 * torch.relu(0.012 - output['exposure'][:, :, -1].mean(1)) / 0.012

        spread = positions[:, :, -1, -1, :].std(dim=1, unbiased=False).norm(dim=-1)
        scale = max(0.0, float(self.calibration.get('uncertainty_scale', 1.0)))
        spread = spread * scale
        risk = score.new_zeros(score.shape)
        if self.risk_aware:
            _, bias, support, _, _ = self._static(state['nodes_xyz'])
            if failure_context is not None:
                context = (score.new_tensor(failure_context) if score_constants is None else score_constants[1])
                support = support * context
            fail_t = max(0.1, float(self.calibration.get('failure_temperature', 1.0)))
            failure = torch.sigmoid(output['failure_logits'].mean(dim=1) / fail_t + bias)
            failure = failure * support
            risk = failure.amax(dim=(1, 2))
            score = score + 1.25 * risk + 0.55 * (spread / 0.008)
        if hard_horizon is not None:
            near_tip = positions[:, :, :hard_horizon, -1, :]
            spread = near_tip.std(dim=1, unbiased=False).norm(dim=-1).amax(dim=1) * scale
            if self.risk_aware:
                risk = failure[:, :hard_horizon].amax(dim=(1, 2))
        return score, risk, spread, positions[:, :, 0]

    @torch.inference_mode()
    def choose(
        self, state, nominal: np.ndarray, *, bore_index: int | None = None, peg_index: int | None = None,
        guard: Callable,
        previous_residual: np.ndarray | None = None, active_pegs=(), expect_crossing=False,
        existing_anchor_drift: float = 0.0, failure_context: tuple[bool, ...] | None = None,
        started_at: float | None = None, command_axis: np.ndarray | None = None, rotation_basis=None, bore_margin_m=0.,
    ) -> RoutingChoice:
        started_at = perf_counter() if started_at is None else started_at
        nominal = np.asarray(nominal, dtype=np.float64)
        fixture_ok = (bore_index in (0, 1) and peg_index is None) or (peg_index in (0, 1, 2) and bore_index is None)
        if (nominal.shape != (24,) or not np.isfinite(nominal).all() or np.abs(nominal).max() > 1.0
                or not fixture_ok):
            raise ValueError('bounded 24D nominal action and exactly one valid routing fixture required')

        ref = state['nodes_xyz']
        if ref.ndim != 3 or ref.shape[0] != 1:
            raise ValueError('MPC requires one observed scene per candidate batch')
        f = state['fixtures'][0, 4 + bore_index if peg_index is None else 1 + peg_index]
        disk, _, _, x_axis, y_axis = self._static(ref)
        axis = torch.nn.functional.normalize(f[3:6], dim=0)
        safe_axis = axis
        if command_axis is not None:
            command_axis = np.asarray(command_axis)
            if command_axis.shape != (3,) or not np.isfinite(command_axis).all() or np.linalg.norm(command_axis) <= 1e-8:
                raise ValueError('finite nonzero command axis required')
            safe_axis = torch.nn.functional.normalize(ref.new_tensor(command_axis), dim=0)
        across = torch.where(safe_axis[0].abs() < 0.99, x_axis, y_axis)
        across = torch.nn.functional.normalize(across - (across * safe_axis).sum() * safe_axis, dim=0)
        up = torch.linalg.cross(across, safe_axis, dim=0)
        delta = disk @ torch.stack((across, up))
        if self.spatial_actions:
            axial = disk[:, 1:2] * .55
            delta = delta * .85 + axial * safe_axis
        base = ref.new_tensor(nominal)
        candidate = base.expand(ROUTING_MPC_CANDIDATES, -1).clone()
        right = base[RIGHT_TRANSLATION]
        feasible_room = (1.0 - right * delta.sign()) / delta.abs().clamp_min(1e-12)
        scale = feasible_room.amin(dim=-1, keepdim=True).clamp(0.0, 1.0)
        candidate[:, RIGHT_TRANSLATION] = (right + scale * delta).clamp(-1.0, 1.0)
        delta = candidate[:, RIGHT_TRANSLATION] - right
        if self.spatial_actions:
            rotation_axis = across if rotation_basis is None else ref.new_tensor(rotation_basis).T @ across
            candidate[:, 21:24] = (base[21:24] + disk[:, :1] * .5 * rotation_axis).clamp(-1., 1.)
        previous = ref.new_zeros(3) if previous_residual is None else ref.new_tensor(previous_residual)

        start = end = None
        if ref.is_cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(ref.device))
        model_start = perf_counter()
        prediction = self.forecast(state, candidate)
        if end is not None:
            end.record(torch.cuda.current_stream(ref.device))
        cpu_inference_ms = (perf_counter() - model_start) * 1e3

        cost, risk, spread, future = self._scores(
            prediction, state, axis, f[:3], bore_index, delta, previous, tuple(active_pegs), expect_crossing,
            existing_anchor_drift, failure_context, peg_index=peg_index, bore_margin_m=bore_margin_m,
        )
        if self.spatial_actions:
            cost = cost + .003 * (candidate[:, 21:24] - base[21:24]).square().sum(-1) / .06**2
            if bore_index is not None:
                tip_axial = (prediction['positions'][:, :, -1, -1].mean(1) - f[:3]) @ axis
                cost = cost + .15 * torch.relu((.012 if expect_crossing else -.004) - tip_axial) / .02
        finite = torch.isfinite(cost) & torch.isfinite(risk) & torch.isfinite(spread)
        score = torch.where(finite, cost, torch.inf)
        # 0 is always the unmodified expert command. Marshal one candidate and
        # its first-step ensemble with one device-to-host copy.
        idx = score.argmin().reshape(1)
        audit = torch.stack((finite[0].to(ref.dtype), finite.index_select(0, idx)[0].to(ref.dtype),
                             score[0], score.index_select(0, idx)[0], risk.index_select(0, idx)[0],
                             spread.index_select(0, idx)[0], idx[0].to(ref.dtype)))
        payload = torch.cat((audit, candidate.index_select(0, idx).flatten(),
                             future.index_select(0, idx).flatten())).cpu().numpy()
        inference_ms = start.elapsed_time(end) if start is not None else cpu_inference_ms
        valid_base, valid_best, base_cost, best_cost, risk_value, spread_value, best = payload[:7]
        candidate_command = nominal.copy()
        candidate_command[RIGHT_TRANSLATION] = payload[7:31][RIGHT_TRANSLATION]
        if self.spatial_actions:
            candidate_command[21:24] = payload[7:31][21:24]

        uncertainty_limit = min(0.012, max(0.001, float(self.calibration.get('uncertainty_limit_m', 0.012))))
        reason = 'applied'
        if not (valid_base and valid_best):
            reason = 'nonfinite_prediction'
        elif self.risk_aware and spread_value > uncertainty_limit:
            reason = 'uncertainty'
        elif self.risk_aware and risk_value > 0.70:
            reason = 'failure_risk'
        elif best == 0 or base_cost - best_cost < 1e-5:
            reason = 'expert_lower_cost'
        elif guard is None:
            reason = 'native_guard_missing'
        elif (perf_counter() - started_at) * 1e3 < self.latency_limit_ms:
            reason = guard(candidate_command, payload[31:].reshape(tuple(future.shape[1:]))) or 'applied'
        elapsed_ms = (perf_counter() - started_at) * 1e3
        if elapsed_ms >= self.latency_limit_ms:
            reason = 'deadline'
        return RoutingChoice(
            candidate_command if reason == 'applied' else nominal.copy(), reason, elapsed_ms, inference_ms,
            ROUTING_MPC_CANDIDATES, float(risk_value) if np.isfinite(risk_value) else None,
            float(spread_value) if np.isfinite(spread_value) else None,
        )


def sag_routing_choice(
    nodes: np.ndarray, nominal: np.ndarray, bore: BoreSpec, gravity_length_m: float, guard: Callable,
    *, started_at: float | None = None,
) -> RoutingChoice:
    """Bounded analytic cantilever compensation with the common native safety guard."""
    started_at = perf_counter() if started_at is None else started_at
    span = float(np.linalg.norm(np.diff(nodes[-7:], axis=0), axis=-1).sum())
    sag = min(0.006, span**4 / (8.0 * max(gravity_length_m, 0.02)**3))
    up = bore.frame[:, 2]
    radial_error = float(np.dot(nodes[-1] - bore.center_m, up))
    adjustment = float(np.clip((sag - radial_error) / 0.06, -MPC_MAX_RESIDUAL, MPC_MAX_RESIDUAL))
    candidate = nominal.copy()
    step = adjustment * up
    room = 1.0 - nominal[RIGHT_TRANSLATION] * np.sign(step)
    adjustment *= float(np.clip(np.min(room / np.maximum(np.abs(step), 1e-12)), 0., 1.))
    candidate[RIGHT_TRANSLATION] = (nominal[RIGHT_TRANSLATION] + adjustment * up).clip(-1., 1.)
    # The analytic correction changes the free end most and vanishes at the
    # nominal fixture-alignment search band. This is a one-window certification input.
    predicted = nodes.copy()
    predicted[-7:] += np.linspace(0.0, 1.0, 7)[:, None] * (adjustment * 0.25 / 60.0) * up
    reason = guard(candidate, predicted) or 'applied'
    elapsed_ms = (perf_counter() - started_at) * 1e3
    if elapsed_ms >= ROUTING_CONTROL_LIMIT_MS:
        reason = 'deadline'
    return RoutingChoice(candidate if reason == 'applied' else nominal.copy(), reason, elapsed_ms, candidates=1)


def load_routing_mpc(path, device, *, variant: str):
    """Load a split-trained checkpoint without importing a training entrypoint."""
    from dh116.rl.cosserat_fgn import CosseratFGN

    data = torch.load(path, map_location='cpu', weights_only=True)
    if data.get('schema') != 'dh116-cosserat-fgn-checkpoint-v1' or data.get('variant') != variant:
        raise ValueError(f'routing MPC checkpoint must have the expected schema and variant {variant}')
    kwargs = dict(data.get('model_kwargs') or {})
    if kwargs.setdefault('variant', variant) != variant:
        raise ValueError('routing MPC checkpoint model variant differs')
    model = CosseratFGN(**kwargs)
    model.load_state_dict(data['model_state_dict'], strict=True)
    model.to(device).eval()
    return RoutingMPC(model, calibration=data.get('calibration'), risk_aware=variant == 'full' or data.get('risk_v2') is True)
