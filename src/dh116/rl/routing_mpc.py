"""Batch residual routing control under the native Isaac geometry and action contracts."""

from dataclasses import dataclass, field
import math
from time import perf_counter
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from dh116.env.routing import RoutingBoardSpec
from dh116.physics.bore import BoreSpec, certify_bore_sweep, trilinear_sdf_sample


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


def predict_bore_motion_clear(
    nodes: np.ndarray,
    predicted: np.ndarray,
    bores: tuple[BoreSpec, ...],
    radius_m: float,
) -> bool:
    """Check the first swept interval for each proposed ensemble member."""
    nodes = np.asarray(nodes, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if predicted.ndim == 2:
        predicted = predicted[None]
    if predicted.ndim != 3 or predicted.shape[1:] != nodes.shape or not np.isfinite(predicted).all():
        return False
    return all(
        certify_bore_sweep(
            member, bore, previous_nodes_world=nodes,
            wire_radius_m=radius_m, penetration_limit_m=0.00015,
        )['max_penetration_upper_bound_m'] <= 0.00015
        for bore in bores for member in predicted
    )


class NativeRightWristGuard:
    """Conservative broad phase over measured collision links and native fixture SDFs."""

    def __init__(self, hand_meshes, fixture_meshes, bores, wire_radius_m, table_top_m=0.300):
        centers, radii = [], []
        for mesh in hand_meshes:
            spacing = float(mesh['spacing'])
            occupied = np.argwhere(mesh['values'] <= 0.0)
            if not len(occupied):
                raise ValueError('native hand mesh has no interior samples')
            occupied = np.asarray(mesh['origin']) + spacing * occupied
            center = (occupied.min(axis=0) + occupied.max(axis=0)) * 0.5
            centers.append(center)
            radii.append(np.linalg.norm(occupied - center, axis=1).max() + 1.75 * spacing)
        self.centers, self.radii = np.asarray(centers), np.asarray(radii)
        if not len(self.centers) or not fixture_meshes:
            raise ValueError('native MPC requires measured hand meshes and fixture SDFs')
        cache = []
        for fixture in fixture_meshes:
            origin = np.asarray(fixture['origin'])
            spacing = float(fixture['spacing'])
            pos, quat = fixture['static_pose']
            values = fixture['values']
            high = origin + (np.asarray(values.shape) - 1.000002) * spacing
            cache.append((np.asarray(pos), Rotation.from_quat(quat).as_matrix(), values, origin, high, spacing))
        self.fixtures = tuple(cache)
        self.bores = tuple(bores)
        self.wire_radius_m = float(wire_radius_m)
        self.table_top_m = float(table_top_m)

    def verify(
        self, candidate, predicted, *, nominal, nodes, right_mesh_poses, q, pos, angles,
        q_low, q_high, anchor_pos, anchor_rot, mount_limit, wrist_rate, angular_limit, bore_axis,
        dt_s=1.0 / 60.0,
    ) -> str | None:
        """Check command bounds and conservative clearance before applying the residual."""
        action = np.asarray(candidate).reshape(24)
        delta = action - nominal
        unchanged = np.r_[delta[:15], delta[18:]]
        if (not np.isfinite(action).all() or np.abs(action).max() > 1.0
                or np.any(np.abs(unchanged) > 2e-7)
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
        motion_budget = np.linalg.norm(action[RIGHT_TRANSLATION]) * (dt_s * wrist_rate)
        motion_budget += (0.16 * np.linalg.norm(action[21:24])
                          + 0.16 * 2.0 * np.abs(action[6:12]).max()) * dt_s
        margin = self.radii + motion_budget + 1e-6
        if np.any(centers[:, 2] - self.table_top_m - margin < 0.0021):
            return 'native_table_sdf'
        for location, to_local, values, lower, upper, spacing in self.fixtures:
            local = (centers - location) @ to_local
            clamped = np.clip(local, lower, upper)
            outside = np.linalg.norm(local - clamped, axis=1)
            sdf = trilinear_sdf_sample(values, lower, spacing, clamped)
            bound = np.where(outside > 0.0, np.maximum(outside, sdf - outside), sdf)
            if np.any(bound - margin - math.sqrt(3.0) * spacing <= 0.0):
                return 'native_fixture_sdf'
        if predicted is None or not predict_bore_motion_clear(nodes, predicted, self.bores, self.wire_radius_m):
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

    @property
    def applied(self) -> bool:
        return self.reason == 'applied'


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


class RoutingMPC:
    """Score deterministic radial residuals in one batched, eager candidate forward."""

    def __init__(self, model, *, calibration=None, risk_aware=True, latency_limit_ms=ROUTING_CONTROL_LIMIT_MS):
        if not math.isfinite(latency_limit_ms) or latency_limit_ms <= 0:
            raise ValueError('routing MPC deadline must be positive')
        self.model = model
        self.calibration = dict(calibration or {})
        self.risk_aware = bool(risk_aware)
        self.latency_limit_ms = float(latency_limit_ms)
        self._device_cache = {}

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
                expect_crossing, existing_anchor_drift, failure_context, shape_reference=None):
        from dh116.rl.cosserat_fgn import fixture_signed_distance

        positions = output['positions']
        horizon_mean = positions.mean(dim=1)
        # The whole line should remain close to the nominal line shape while the
        # distal segment approaches the required bore axis.
        tip = horizon_mean[:, :, -1]
        off = tip - center
        radial = off - (off * axis).sum(-1, keepdim=True) * axis
        align = (output['tangents'][:, :, -1, -1, :] * axis).sum(-1).mean(1).clamp(-1.0, 1.0)
        if shape_reference is None:
            shape_reference = horizon_mean[0, -1]
        line_shape = ((horizon_mean[:, -1] - shape_reference) ** 2).sum(-1).mean(-1)
        cost = (radial.square().sum(-1).mean(-1) / 0.008**2
                + 0.28 * (1.0 - align) + 0.25 * line_shape / 0.008**2)
        # Sparse horizon slices are a ranking aid. The selected first interval
        # is separately screened in FP64 against the native bore.
        late = horizon_mean[:, 1::4]
        fixture = state['fixtures'].expand(late.shape[0], -1, -1)
        sd = fixture_signed_distance(late, fixture)
        penetration = torch.relu(state['material'][0, 0] - sd).amax(dim=(1, 2, 3))
        score = cost + 120.0 * penetration + 0.14 * (delta - previous).square().sum(-1) / MPC_MAX_RESIDUAL**2
        anchor_drift = output['anchor_drift'] + existing_anchor_drift
        score = score + 0.28 * anchor_drift.abs().mean(dim=1).amax(dim=-1) / 0.008

        topo_t = max(0.1, float(self.calibration.get('topology_temperature', 1.0)))
        topo_bias = score.new_tensor(self.calibration.get('topology_bias', [0.0] * 5))
        topo = torch.sigmoid(output['topology_logits'][:, :, -1].mean(dim=1) / topo_t + topo_bias)
        if active_pegs:
            # For a peg already crossed, score retaining its measured routing
            # side. A new crossing-event probability is not a retention target.
            line = horizon_mean[:, -1]
            for peg_index in active_pegs:
                peg = state['fixtures'][0, 1 + peg_index]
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
        topology_active = self.calibration.get('topology_active', [True] * 5)
        if expect_crossing and topology_active[bore_index + 3]:
            crossing_chance = topo[:, bore_index + 3]
            if 'topology_direction_logits' in output:
                direction = output['topology_direction_logits'][:, :, -1, bore_index + 3]
                crossing_chance = crossing_chance * direction.mean(1).softmax(-1)[:, 1]
            score = score + 0.6 * (1.0 - crossing_chance)
            score = score + 0.1 * torch.relu(0.012 - output['exposure'][:, :, -1].mean(1)) / 0.012

        spread = positions[:, :, -1, -1, :].std(dim=1, unbiased=False).norm(dim=-1)
        scale = max(0.0, float(self.calibration.get('uncertainty_scale', 1.0)))
        spread = spread * scale
        risk = score.new_zeros(score.shape)
        if self.risk_aware:
            _, bias, support, _, _ = self._static(state['nodes_xyz'])
            if failure_context is not None:
                support = support * score.new_tensor(failure_context)
            fail_t = max(0.1, float(self.calibration.get('failure_temperature', 1.0)))
            failure = torch.sigmoid(output['failure_logits'].mean(dim=1) / fail_t + bias)
            risk = (failure * support).amax(dim=(1, 2))
            score = score + 1.25 * risk + 0.55 * (spread / 0.008)
        return score, risk, spread, positions[:, :, 0]

    @torch.inference_mode()
    def choose(
        self, state, nominal: np.ndarray, *, bore_index: int, guard: Callable,
        previous_residual: np.ndarray | None = None, active_pegs=(), expect_crossing=False,
        existing_anchor_drift: float = 0.0, failure_context: tuple[bool, ...] | None = None,
        started_at: float | None = None,
    ) -> RoutingChoice:
        started_at = perf_counter() if started_at is None else started_at
        nominal = np.asarray(nominal, dtype=np.float64)
        if (nominal.shape != (24,) or not np.isfinite(nominal).all() or np.abs(nominal).max() > 1.0
                or bore_index not in (0, 1)):
            raise ValueError('bounded 24D nominal action and valid bore slot required')

        ref = state['nodes_xyz']
        if ref.ndim != 3 or ref.shape[0] != 1:
            raise ValueError('MPC requires one observed scene per candidate batch')
        f = state['fixtures'][0, 4 + bore_index]
        disk, _, _, x_axis, y_axis = self._static(ref)
        axis = torch.nn.functional.normalize(f[3:6], dim=0)
        across = torch.where(axis[0].abs() < 0.99, x_axis, y_axis)
        across = torch.nn.functional.normalize(across - (across * axis).sum() * axis, dim=0)
        up = torch.linalg.cross(across, axis, dim=0)
        delta = disk @ torch.stack((across, up))
        base = ref.new_tensor(nominal)
        candidate = base.expand(ROUTING_MPC_CANDIDATES, -1).clone()
        right = base[RIGHT_TRANSLATION]
        feasible_room = (1.0 - right * delta.sign()) / delta.abs().clamp_min(1e-12)
        scale = feasible_room.amin(dim=-1, keepdim=True).clamp(0.0, 1.0)
        candidate[:, RIGHT_TRANSLATION] = (right + scale * delta).clamp(-1.0, 1.0)
        delta = candidate[:, RIGHT_TRANSLATION] - right
        previous = ref.new_zeros(3) if previous_residual is None else ref.new_tensor(previous_residual)

        start = end = None
        if ref.is_cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(ref.device))
        model_start = perf_counter()
        prediction = self.model.forward_candidates(state, candidate)
        if end is not None:
            end.record(torch.cuda.current_stream(ref.device))
        cpu_inference_ms = (perf_counter() - model_start) * 1e3

        cost, risk, spread, future = self._scores(
            prediction, state, axis, f[:3], bore_index, delta, previous, tuple(active_pegs), expect_crossing,
            existing_anchor_drift, failure_context,
        )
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
    return RoutingMPC(model, calibration=data.get('calibration'), risk_aware=variant == 'full')
