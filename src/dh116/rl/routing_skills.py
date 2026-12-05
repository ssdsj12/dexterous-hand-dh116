"""Local routing skills and the deployment-only stereo observation contract."""

from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from dh116.rl.cosserat_fgn import fixture_signed_distance
from dh116.rl.routing_mpc import RoutingChoice
from dh116.rl.student_model import StereoEncoder

SKILL_STAGES = ('thread_send', 'thread_bypass', 'thread_receive', 'thread_pull')
SKILL_VARIANTS = ('bc', 'dagger', 'chunk', 'diffusion', 'stereo')
SKILL_CONDITION_SIZE = 155
SKILL_CHECKPOINT_SCHEMA = 'dh116-routing-skill-v1'
LEGACY_ACTION_LAYOUT = 'canonical24_v1'
LOCAL_RESIDUAL_LAYOUT = 'fixture_wrist_rotvec_feed_v2'
ACTION_DIMS = {LEGACY_ACTION_LAYOUT: 24, LOCAL_RESIDUAL_LAYOUT: 7}
CHUNK_HORIZON = 8
DIFFUSION_CANDIDATES = 8
GUIDED_EXECUTION_WINDOWS = 3
GUIDED_BORE_MARGIN_M = 0.00040
GUIDED_HANDOFF_RESERVE_M = 0.006
STEREO_SIZE = (64, 96)
DIFFUSION_PARAMETERIZATION = 'velocity_ddim_v1'
STEREO_FIELDS = frozenset((
    'left_rgb', 'right_rgb', 'image_valid', 'intrinsics', 'world_from_camera',
    'proprio', 'subgoal', 'wire',
))


class GuidedRoutingHorizon:
    """Keep at most two queued commands after the first guarded action."""

    def __init__(self):
        self.clear()

    def clear(self):
        self._plan = None

    def start(self, window, stage_key, continuation):
        self._plan = window + 1, stage_key, *continuation

    def ready(self, window, stage_key):
        if self._plan is not None and self._plan[:2] != (window, stage_key):
            self.clear()
        return self._plan is not None

    def take(self, window, stage_key, nominal, axis, nodes, guard, *, keep_left_lift=False, keep_left_escape=False):
        if not self.ready(window, stage_key):
            raise ValueError('no consecutive guided action is available')
        _, _, commands, displacements = self._plan
        action = commands[0].astype(np.float64, copy=True)
        action[:12] = nominal[:12]
        action[18:21] = nominal[18:21]
        left_command = action[12:15].copy()
        action[12:15] = nominal[12:15] + axis * ((left_command - nominal[12:15]) @ axis)
        if keep_left_escape:
            action[12:15] = left_command
        elif keep_left_lift:
            action[14] = left_command[2]
        np.clip(action, -1., 1., out=action)
        reason = guard(action, np.asarray(nodes, dtype=np.float64)[None] + displacements[0])
        if reason is not None or len(commands) == 1:
            self.clear()
        else:
            self.start(window, stage_key, (commands[1:], displacements[1:]))
        return action, reason or 'applied'


def guided_hold_action(nominal, axis):
    """Brake the learned wrist and feed channels while maintaining live grip."""
    hold = nominal.copy()
    hold[12:15] -= axis * (hold[12:15] @ axis)
    hold[15:18] = 0.
    hold[21:24] = 0.
    return hold


def _overhang_lift(nodes, material_s, grasp_s, axis, target_offset, bore_center, clearance):
    """Estimate downward bend relative to the grasp in the bore cross-section."""
    up = np.array([0., 0., 1.]) - axis[2] * axis
    vertical = np.linalg.norm(up)
    if vertical < 1.e-6 or clearance <= 0.:
        return up, 0.
    up /= vertical
    index = np.searchsorted(material_s, grasp_s).clip(1, len(material_s) - 1)
    start, end = material_s[index - 1:index + 1]
    fraction = np.clip((grasp_s - start) / max(end - start, 1.e-12), 0., 1.)
    grasp = nodes[index - 1] + fraction * (nodes[index] - nodes[index - 1])
    drop = (grasp - bore_center - target_offset) @ up
    below_center = max(0., -float(target_offset @ up))
    lift = min(.25 * max(0., drop - .00075), .35 * clearance, below_center + .00035)
    return up, lift


def guided_shield_primitives(
    grip, nodes, velocity, material_s, *, left_grasp_s, right_grasp_s, bore_center, bore_axis,
    wrist_step_m, bore_half_thickness_m=0., bore_lateral=None, bore_clearance_m=.003,
    dt_s=1. / 60., compact_rescue_only=False, stalled_recenter=False,
    right_wrist_pos=None, right_wrist_rot=None, right_anchor_rot=None, left_follow_scale=1.0,
    left_keepout=None, left_feed_direction=None, adapt_tip_axis=False, advance_seated_sleeve=False,
    left_peg_support=None, allow_feed=True, project_action=None,
):
    """Build an ordered escape fan and one-step FP64 tube forecasts."""
    nodes = np.asarray(nodes, dtype=np.float64)
    coast = nodes + np.asarray(velocity, dtype=np.float64) * dt_s
    material_s = np.asarray(material_s, dtype=np.float64)
    axis = np.asarray(bore_axis, dtype=np.float64)
    hold = np.zeros(24, dtype=np.float64)
    hold[:12] = grip
    if (np.isfinite(coast).all() and left_grasp_s is not None and right_grasp_s is not None
            and np.isfinite((left_grasp_s, right_grasp_s)).all() and right_grasp_s > left_grasp_s):
        right_weight = np.clip((material_s - left_grasp_s) / (right_grasp_s - left_grasp_s), 0., 1.)
        if left_peg_support is not None and not compact_rescue_only:
            action = hold.copy()
            action[12:15] = left_peg_support
            if project_action is not None:
                action = project_action(action)
            displacement = (1. - right_weight[:, None]) * wrist_step_m * action[12:15]
            yield 'guided_shield_support_peg', action, coast[None] + np.array([.5, 1.])[:, None, None] * displacement
        offset = coast - bore_center
        axial = offset @ axis
        crossings = np.flatnonzero((axial[:-1] <= 0.) & (axial[1:] > 0.) & (material_s[1:] >= right_grasp_s))
        if crossings.size:
            index = crossings[-1]
            fraction = -axial[index] / (axial[index + 1] - axial[index])
            target_offset = offset[index] + fraction * (offset[index + 1] - offset[index])
        else:
            target_offset = offset[-1]
        radial = target_offset - (target_offset @ axis) * axis
        length = np.linalg.norm(radial)
        recenter = -radial * min(1., .002 / max(length, 1.e-12))
        tip = nodes[-1] - bore_center
        tip_axial = float(tip @ axis)
        tip_radial = np.linalg.norm(tip - tip_axial * axis)
        tangent = nodes[-1] - nodes[-2]
        side = np.cross(axis, tangent)
        side_norm = np.linalg.norm(side)
        if side_norm <= 1.e-8:
            lateral = (np.eye(3)[np.argmin(np.abs(axis))] if bore_lateral is None
                       else np.asarray(bore_lateral, dtype=np.float64))
            side = lateral - (lateral @ axis) * axis
            side_norm = np.linalg.norm(side)
        side_step = (0.0015 / side_norm) * side
        moves = []
        pitch = np.zeros(3)
        pitch_command = np.zeros(3)
        # Once the free tip is beyond the lip, use the crossing section.
        tip_beyond_exit = tip_axial >= bore_half_thickness_m + .002 and crossings.size > 0
        tip_centered = tip_radial < .002 or tip_beyond_exit
        near = -bore_half_thickness_m - .025 <= tip_axial < (
            bore_half_thickness_m + .030 + GUIDED_HANDOFF_RESERVE_M)
        if (
            adapt_tip_axis and not compact_rescue_only and bore_half_thickness_m > 0.
            and -.046 <= tip_axial <= .002 and tip_radial <= .012
            and right_wrist_pos is not None and right_wrist_rot is not None and right_anchor_rot is not None
        ):
            tip_tangent = coast[-1] - coast[-3]
            turn = np.cross(tip_tangent, axis)
            turn_norm = float(np.linalg.norm(turn))
            if turn_norm > 1.e-8 and tip_tangent @ axis < .76 * np.linalg.norm(tip_tangent):
                # Rotate while advancing gently when the observed tangent still
                # points into the chamfer. Certify the swept wire with the rotation.
                omega = (.75 * dt_s / turn_norm) * turn
                rotation_step = np.cross(omega, coast - right_wrist_pos)
                end_shift = rotation_step[-1]
                in_funnel = (
                    tip_radial <= bore_clearance_m + .004
                    and tip_tangent @ axis > .15 * np.linalg.norm(tip_tangent)
                )
                advance = wrist_step_m * (.20 if tip_axial < -.012 else .12 if in_funnel else 0.) if allow_feed else 0.
                up, lift = _overhang_lift(coast, material_s, right_grasp_s, axis, target_offset,
                                          bore_center, bore_clearance_m)
                compensation = recenter + advance * axis + (lift * up if in_funnel and allow_feed else 0.) - end_shift
                compensation *= min(1., wrist_step_m / max(np.linalg.norm(compensation), 1.e-12))
                local_wrist = right_anchor_rot.T @ right_wrist_rot
                aimed = right_anchor_rot.T @ Rotation.from_rotvec(omega).as_matrix() @ right_wrist_rot
                angles = Rotation.from_matrix(aimed).as_euler('XYZ')
                angles -= Rotation.from_matrix(local_wrist).as_euler('XYZ')
                action = hold.copy()
                action[15:18] = compensation / wrist_step_m
                action[21:24] = ((angles + np.pi) % (2. * np.pi) - np.pi) / dt_s
                displacement = right_weight[:, None] * (compensation + rotation_step)
                yield 'guided_shield_align_tip_axis', action, coast[None] + np.array([.5, 1.])[:, None, None] * displacement
        if allow_feed and not compact_rescue_only and bore_half_thickness_m > 0. and near and tangent @ axis > 0.:
            up, sag_lift = _overhang_lift(
                coast, material_s, right_grasp_s, axis, target_offset, bore_center, bore_clearance_m,
            )
            reach = min(1.5 * bore_clearance_m, bore_clearance_m + .0015)
            sag_feed = sag_lift > .00015 and length <= reach and (tip_radial <= reach or tip_beyond_exit)
            centered_feed = tip_centered and length < .002 and tip_axial >= -bore_half_thickness_m
            # Once the sleeve section is clear, an emerging tip can hang
            # freely. Test forward-only motion before bending that section.
            sleeve_progress = tip_beyond_exit and (
                (advance_seated_sleeve and length < .83 * bore_clearance_m)
                or (stalled_recenter and length < .55 * bore_clearance_m)
            )
            if sleeve_progress:
                moves.append(('guided_shield_progress_sleeve', .22 * wrist_step_m, np.zeros(3)))
            if left_feed_direction is not None and not centered_feed and length <= bore_clearance_m + .002:
                # Try a short supported advance rather than waiting for perfect alignment.
                moves.append(('guided_shield_progress_supported', .20 * wrist_step_m, recenter))
            if centered_feed and not (sag_feed and stalled_recenter):
                moves.append(('guided_shield_progress', .30 * wrist_step_m, recenter))
            if sag_feed:
                correction = recenter + sag_lift * up
                if right_wrist_pos is not None and right_wrist_rot is not None and right_anchor_rot is not None:
                    # Limit wrist pitch to a small fraction of the window's angular travel.
                    lever = max(.035, float(np.linalg.norm(coast[-1] - right_wrist_pos)))
                    pitch = min(.18 * dt_s, .4 * sag_lift / lever) * np.cross(axis, up)
                    wrist = right_anchor_rot.T @ right_wrist_rot
                    tilted = right_anchor_rot.T @ Rotation.from_rotvec(pitch).as_matrix() @ right_wrist_rot
                    pitch_command = (Rotation.from_matrix(tilted).as_euler('XYZ')
                                     - Rotation.from_matrix(wrist).as_euler('XYZ'))
                    pitch_command = (pitch_command + np.pi) % (2. * np.pi) - np.pi
                    pitch_command /= dt_s
                moves.extend((
                    ('guided_shield_progress_sag', .30 * wrist_step_m, correction),
                    ('guided_shield_progress_sag_slow', .18 * wrist_step_m, .70 * correction),
                ))
                if stalled_recenter:
                    moves.append(('guided_shield_progress_sag_small', .12 * wrist_step_m, .40 * correction))
            if sag_lift > .00015 and not tip_beyond_exit and length <= reach:
                recenter = recenter + .30 * sag_lift * up
        if length >= 1.e-6:
            moves.append(('guided_shield_recenter', 0., recenter))
        moves.extend((
            ('guided_shield_retreat', -.005, recenter),
            ('guided_shield_retreat_side_positive', -.005, side_step),
            ('guided_shield_retreat_side_negative', -.005, -side_step),
            ('guided_shield_retreat_axial', -.008, np.zeros(3)),
        ))
        if compact_rescue_only:
            # A short fixture can block the left wrist during coordinated
            # retreat. Certify alternatives around the right wrist alone.
            centered = -radial * min(1., .004 / max(length, 1.e-12))
            moves = [
                ('guided_shield_retreat_compact_center', 0., centered),
                ('guided_shield_retreat_compact_back', -.003, centered),
                ('guided_shield_retreat_compact_side_positive', -.003, 2. * side_step),
                ('guided_shield_retreat_compact_side_negative', -.003, -2. * side_step),
            ]
            lateral = side if bore_lateral is None else np.asarray(bore_lateral, dtype=np.float64)
            lateral = lateral - (lateral @ axis) * axis
            lateral /= np.linalg.norm(lateral)
            vertical = np.cross(lateral, axis)
            for index, angle in enumerate(np.arange(16) * (np.pi / 8.)):
                direction = np.cos(angle) * lateral + np.sin(angle) * vertical
                moves.append((f'guided_shield_retreat_compact_radial_{index}', 0., .004 * direction))
                if allow_feed:
                    moves.append((f'guided_shield_retreat_compact_advance_{index}', .002, .003 * direction))
        reasons, feed, offsets = zip(*moves, strict=True)
        feed = np.asarray(feed, dtype=np.float64)
        right_steps = np.stack(offsets) + feed[:, None] * axis
        scale = np.minimum(1., wrist_step_m / np.maximum(np.linalg.norm(right_steps, axis=1), 1.e-12))
        right_steps *= scale[:, None]
        if compact_rescue_only:
            left_steps = np.zeros_like(right_steps)
        elif left_feed_direction is not None:
            left_steps = (.85 * left_follow_scale * np.maximum(0., feed) * scale)[:, None] * left_feed_direction
        else:
            left_steps = (.65 * left_follow_scale * feed * scale)[:, None] * axis
        if left_keepout is not None and not compact_rescue_only:
            speed = np.linalg.norm(left_keepout)
            direction = np.asarray(left_keepout) / max(speed, 1.e-12)
            projected = np.maximum(0., wrist_step_m * speed - left_steps @ direction)
            left_steps += projected[:, None] * direction
            np.clip(left_steps, -wrist_step_m, wrist_step_m, out=left_steps)
        tilted_steps = (np.asarray(reasons) == 'guided_shield_progress_sag') & (right_wrist_pos is not None)

        # Compare clamped translations before constructing the sweep forecasts.
        # Keep pitch distinct and certify the exact hold separately.
        steps = np.concatenate((left_steps, right_steps), axis=1)
        delta = steps[:, None] - steps[None]
        close = np.einsum('ijk,ijk->ij', delta, delta) <= (.000025 ** 2)
        directions = np.sign(feed)
        near = np.tril(close & (directions[:, None] == directions[None])
                       & ~tilted_steps[:, None] & ~tilted_steps[None], k=-1)
        keep = np.ones(len(moves), dtype=bool)
        for index in np.flatnonzero(near.any(axis=1)):
            keep[index] = not (near[index] & keep).any()

        for index in np.flatnonzero(keep):
            reason, left, right = reasons[index], left_steps[index], right_steps[index]
            action = hold.copy()
            action[12:15] = left / wrist_step_m
            action[15:18] = right / wrist_step_m
            tilted = tilted_steps[index]
            if tilted:
                action[21:24] = pitch_command
            if project_action is not None:
                action = project_action(action)
                left,right = wrist_step_m*action[12:15],wrist_step_m*action[15:18]
                if reason.startswith('guided_shield_progress') and right@axis <= 1.e-10:
                    reason = 'guided_shield_recenter'
            displacement = left + right_weight[:,None]*(right-left)
            if tilted:
                ratio = np.linalg.norm(action[21:24])/max(np.linalg.norm(pitch_command),1.e-12)
                displacement += right_weight[:,None]*np.cross(ratio*pitch,coast-right_wrist_pos)
            forecast = coast[None] + np.array([.5,1.])[:,None,None]*displacement[None]
            yield reason, action, forecast
    if not compact_rescue_only:
        yield 'guided_shield_hold', hold, coast[None]


def resolve_guided_action(primitives, physical_guard, *, prefilter=None, progress_axis=None):
    """Prefilter forward motion and exactly certify each surviving command."""
    candidates = tuple(primitives)
    eligible = np.ones(len(candidates), dtype=bool)
    if prefilter is not None and len(candidates) > 1:
        forward = [i for i, (_, action, _) in enumerate(candidates)
                   if progress_axis is None or float(action[15:18] @ progress_axis) > 1.e-10]
        if forward:
            forecasts = [candidates[i][2] for i in forward]
            bounds = np.cumsum([len(forecast) for forecast in forecasts])
            members = prefilter(np.concatenate(forecasts))
            eligible[forward] = np.logical_and.reduceat(members, np.r_[0, bounds[:-1]])
    rejected = {}
    for may_clear, (reason, action, forecast) in zip(eligible, candidates, strict=True):
        if not may_clear:
            rejected[reason] = 'native_bore_sweep_sample'
            continue
        failure = physical_guard(action, forecast)
        if failure is None:
            return action, reason, rejected
        rejected[reason] = failure
    return np.zeros(24, dtype=np.float64), 'guided_shield_stop', rejected


class RoutingRecoveryGate:
    """Debounce recoveries independently of one-window safety rejection."""

    def __init__(self):
        self.stage = None
        self.window = -2
        self.high_windows = 0
        self.clear_windows = 0
        self.active = False

    def update(self, window, stage, *, high, keep):
        if stage != self.stage or window != self.window + 1:
            self.high_windows = self.clear_windows = 0
            self.active = False
        self.stage, self.window = stage, window
        self.high_windows = self.high_windows + 1 if high else 0
        self.clear_windows = 0 if keep else self.clear_windows + 1
        if self.active:
            self.active = self.clear_windows < 2
        else:
            self.active = self.high_windows >= 3
        return self.active


def world_to_fixture_frame(center_m, axis_xyz):
    """Return world-from-fixture rotation with +Y along the fixture's directed axis."""
    center = np.asarray(center_m, dtype=np.float64)
    axis = np.asarray(axis_xyz, dtype=np.float64)
    if (center.shape != axis.shape or center.ndim == 0 or center.shape[-1] != 3
            or not np.isfinite(center).all() or not np.isfinite(axis).all()):
        raise ValueError('finite fixture center and axis [..., 3] are required')
    length = np.linalg.norm(axis, axis=-1, keepdims=True)
    if np.any(length < 1e-10):
        raise ValueError('fixture axis must be nonzero')
    forward = axis / length
    up = np.where(np.abs(forward[..., 2:3]) > 0.9999, [1., 0., 0.], [0., 0., 1.])
    across = np.cross(forward, up)
    across /= np.linalg.norm(across, axis=-1, keepdims=True)
    return np.stack((across, forward, np.cross(across, forward)), axis=-1)


def _rotate_action(action, frame, *, to_world):
    # Canonical wrist translations are world-axis offsets. The last six values
    # are intrinsic mount Euler joint rates, like the twelve finger joint rates.
    if action.shape[-1] != 24 or frame.shape[-2:] != (3, 3):
        raise ValueError('canonical [..., 24] action and [..., 3, 3] fixture frame required')
    if torch.is_tensor(action):
        frame = torch.as_tensor(frame, dtype=action.dtype, device=action.device)
        rotated = action.clone()
    else:
        action = np.asarray(action)
        frame = np.asarray(frame, dtype=action.dtype)
        rotated = action.copy()
    if to_world:
        frame = frame.swapaxes(-1, -2)
    translated = action[..., 12:18].reshape(*action.shape[:-1], 2, 3) @ frame
    rotated[..., 12:18] = translated.reshape(*action.shape[:-1], 6)
    return rotated


def world_to_fixture_action(action, frame):
    """Encode the two wrist translation vectors in fixture coordinates."""
    return _rotate_action(action, frame, to_world=False)


def fixture_to_world_action(action, frame):
    """Decode canonical control with world-frame translations and intrinsic joint rates."""
    return _rotate_action(action, frame, to_world=True)



def _intrinsic_xyz(matrix):
    if torch.is_tensor(matrix):
        pitch = torch.atan2(matrix[..., 0, 2], torch.hypot(matrix[..., 0, 0], matrix[..., 0, 1]))
        return torch.stack((torch.atan2(-matrix[..., 1, 2], matrix[..., 2, 2]),
                            pitch, torch.atan2(-matrix[..., 0, 1], matrix[..., 0, 0])), dim=-1)
    pitch = np.arctan2(matrix[..., 0, 2], np.hypot(matrix[..., 0, 0], matrix[..., 0, 1]))
    return np.stack((np.arctan2(-matrix[..., 1, 2], matrix[..., 2, 2]),
                     pitch, np.arctan2(-matrix[..., 0, 1], matrix[..., 0, 0])), axis=-1)


def _increment_rotation(rotvec):
    if not torch.is_tensor(rotvec):
        return Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(*rotvec.shape[:-1], 3, 3)
    x, y, z = rotvec.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*x.shape, 3, 3)
    theta = torch.linalg.vector_norm(rotvec, dim=-1)[..., None, None]
    identity = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device)
    return identity + torch.sinc(theta / torch.pi) * skew + 0.5 * torch.sinc(theta / (2. * torch.pi)).square() * (skew @ skew)


def encode_routing_residual(canonical_action, frame, right_wrist_rot, right_anchor_rot, *, rotation_increment_rad=1. / 60.):
    """Encode one control tick in fixture XYZ, local rotvec, and common axial feed."""
    action = np.asarray(canonical_action, dtype=np.float64)
    frame = np.asarray(frame)
    wrist = np.asarray(right_wrist_rot)
    anchor = np.asarray(right_anchor_rot)
    if action.shape[-1] != 24 or any(m.shape[-2:] != (3, 3) for m in (frame, wrist, anchor)):
        raise ValueError('expected canonical controls and 3×3 wrist/anchor/fixture rotations')
    if not np.isfinite(rotation_increment_rad) or not rotation_increment_rad > 0.:
        raise ValueError('rotation increment scale must be positive')
    local = world_to_fixture_action(action, frame)[..., 12:18].reshape(*action.shape[:-1], 2, 3)
    result = np.empty((*action.shape[:-1], 7), dtype=np.float64)
    result[..., :3] = local[..., 1, :]
    result[..., 1] = 0.5 * (local[..., 1, 1] - local[..., 0, 1])
    result[..., 6] = 0.5 * (local[..., 1, 1] + local[..., 0, 1])
    local_angles = _intrinsic_xyz(anchor.swapaxes(-1, -2) @ wrist)
    target = local_angles + rotation_increment_rad * action[..., 21:24]
    new_wrist = anchor @ Rotation.from_euler('XYZ', target.reshape(-1, 3)).as_matrix().reshape(*target.shape[:-1], 3, 3)
    change = (new_wrist @ wrist.swapaxes(-1, -2)).reshape(-1, 3, 3)
    rotvec = Rotation.from_matrix(change).as_rotvec().reshape(*target.shape)
    result[..., 3:6] = ((rotvec[..., None, :] @ frame)[..., 0, :] / rotation_increment_rad)
    return result


def apply_routing_residual(residual, nominal, frame, right_wrist_rot, right_anchor_rot, *,
                           rotation_increment_rad=1. / 60.):
    """Decode fixture increments into the existing 24D control and retain expert-owned axes."""
    if torch.is_tensor(residual):
        def array(value):
            return torch.as_tensor(value, dtype=residual.dtype, device=residual.device)
        control = array(nominal).expand(*residual.shape[:-1], 24).clone()
        sine, cosine, angle = torch.sin, torch.cos, torch.atan2
    else:
        residual = np.asarray(residual)
        array = np.asarray
        control = np.broadcast_to(nominal, (*residual.shape[:-1], 24)).copy()
        sine, cosine, angle = np.sin, np.cos, np.arctan2
    frame, wrist, anchor = (array(value) for value in (frame, right_wrist_rot, right_anchor_rot))
    if residual.shape[-1] != 7 or any(m.shape[-2:] != (3, 3) for m in (frame, wrist, anchor)):
        raise ValueError('expected seven residual channels and 3×3 wrist/anchor/fixture rotations')
    if not np.isfinite(rotation_increment_rad) or not rotation_increment_rad > 0.:
        raise ValueError('rotation increment scale must be positive')
    local = world_to_fixture_action(control, frame)
    local[..., 13] = residual[..., 6] - residual[..., 1]
    local[..., 15] = residual[..., 0]
    local[..., 16] = residual[..., 6] + residual[..., 1]
    local[..., 17] = residual[..., 2]
    control = fixture_to_world_action(local, frame)
    world_rotvec = (residual[..., None, 3:6] @ frame.swapaxes(-1, -2))[..., 0, :] * rotation_increment_rad
    target = _increment_rotation(world_rotvec) @ wrist
    local_anchor = anchor.swapaxes(-1, -2)
    delta = _intrinsic_xyz(local_anchor @ target) - _intrinsic_xyz(local_anchor @ wrist)
    control[..., 21:24] = angle(sine(delta), cosine(delta)) / rotation_increment_rad
    return control


def augment_routing_stereo(observation, *, generator=None):
    """Vary appearance with shared bench texture and lighting, and independent camera noise."""
    if observation.keys() != STEREO_FIELDS:
        raise ValueError('stereo appearance augmentation accepts only deployment sensor fields')
    pair = torch.stack((observation['left_rgb'], observation['right_rgb']), dim=1)
    if pair.dtype != torch.uint8 or pair.ndim != 5:
        raise ValueError('paired uint8 [batch, camera, channel, height, width] RGB required')
    n, _, _, h, w = pair.shape
    device = pair.device

    def random(shape):
        return torch.rand(shape, device=device, generator=generator)

    pixels = pair.float() / 255.
    shared = (n, 1, 1, 1, 1)
    # Mix only into smooth neutral areas, preserving high-frequency hand/fixture
    # edges and the orange cable from the original sensor pair.
    base = pixels.mean(dim=2, keepdim=True)
    avg = torch.nn.functional.avg_pool2d(base.flatten(0, 1), 3, stride=1, padding=1,
                                         count_include_pad=False).reshape_as(base)
    saturation = (pixels.amax(dim=2, keepdim=True) - pixels.amin(dim=2, keepdim=True))
    bench = (saturation < 0.07) & ((base - avg).abs() < 0.035) & (base > 0.19) & (base < 0.84)
    coarse = random((n, 1, 4, 6))
    smooth = torch.nn.functional.interpolate(coarse, (h, w), mode='bilinear', align_corners=False)
    texture = (0.32 + 0.38 * smooth + 0.09 * (random((n, 1, h, w)) - 0.5))[:, None]
    tint = 0.86 + 0.28 * random((n, 1, 3, 1, 1))
    pixels = torch.lerp(pixels, (texture * tint), bench * (0.15 + 0.40 * random(shared)))
    temperature = 0.19 * (random(shared) - 0.5) * pixels.new_tensor([-1., 0., 1.])[None, None, :, None, None]
    gain = 0.78 + 0.40 * random(shared)
    contrast = 0.75 + 0.50 * random(shared)
    pixels = (0.5 + (pixels - 0.5) * contrast) * gain + temperature + 0.14 * (random(shared) - 0.5)
    blurred = torch.nn.functional.avg_pool2d(pixels.flatten(0, 1), 3, stride=1, padding=1,
                                             count_include_pad=False).reshape_as(pixels)
    pixels = torch.lerp(pixels, blurred, 0.65 * random(shared))
    pixels += (random(pixels.shape) - 0.5) * 0.075 * random(shared)
    py, px = torch.meshgrid(torch.arange(h, device=device) / h, torch.arange(w, device=device) / w, indexing='ij')
    occluder = ((py - random(shared)).abs() <= 0.025 + 0.065 * random(shared)) & (
        (px - random(shared)).abs() <= 0.025 + 0.070 * random(shared))
    occluder &= random(shared) < 0.45
    pixels = torch.where(occluder, 0.15 + 0.60 * random((n, 1, 3, 1, 1)), pixels)
    edited = (255. * pixels.clamp(0., 1.)).round().to(torch.uint8)
    return dict(observation, left_rgb=edited[:, 0], right_rgb=edited[:, 1])


def _proprioception(wrist_pos, wrist_rot, active_q, center, frame):
    wrist_pos = np.asarray(wrist_pos)
    q = np.asarray(wrist_rot)
    joints = np.asarray(active_q)
    if q.shape[-2:] == (2, 4):
        axes = Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix()
        axes = axes.reshape(*q.shape[:-2], 2, 3, 3)
    elif q.shape[-3:] == (2, 3, 3):
        axes = q
    else:
        raise ValueError('wrist rotations require two WXYZ quaternions or rotation matrices')
    pos = (wrist_pos - center[..., None, :]) @ frame
    orientations = (frame.swapaxes(-1, -2)[..., None, :, :] @ axes)[..., :2]
    prefix = wrist_pos.shape[:-2]
    return np.concatenate((5. * pos.reshape(*prefix, 6), orientations.reshape(*prefix, 12),
                           joints.reshape(*prefix, 12) / np.pi), axis=-1)


def _stage_features(stage):
    labels = np.asarray(stage)
    features = labels[..., None] == np.asarray(SKILL_STAGES)
    if not features.any(axis=-1).all():
        raise ValueError('unknown routing skill stage')
    return features


def skill_condition(state, *, center_m, axis_xyz, stage, axial_thickness_m=0., include_contacts=True):
    """Pack known simulator state for the privileged training and control baselines."""
    center = np.asarray(center_m)
    frame = world_to_fixture_frame(center, axis_xyz)
    nodes = np.asarray(state['nodes_xyz'])
    xyz_indices = np.round(np.linspace(0, nodes.shape[-2] - 1, 17)).astype(np.intp)
    spatial = np.take(nodes, xyz_indices, axis=-2)
    velocities = np.take(np.asarray(state['nodes_vel']), xyz_indices, axis=-2)
    positions = (spatial - center[..., None, :]) @ frame
    velocities = velocities @ frame
    # Compact inputs measure axial positions from the bore entry plane.
    half_thickness = 0.5 * np.asarray(axial_thickness_m, dtype=float)
    positions[..., 1] += half_thickness[..., None]
    origin = center - half_thickness[..., None] * frame[..., :, 1]
    proprio = _proprioception(state['wrist_pos'], state['wrist_rot'], state['active_q'], origin, frame)
    prefix = nodes.shape[:-2]
    omega = (np.asarray(state['wrist_angular_vel']) @ frame).reshape(*prefix, 6)
    contacts = np.zeros((*prefix, 12))
    if include_contacts:
        contacts = np.concatenate((np.asarray(state['per_finger_n']).reshape(*prefix, 10),
                                   np.asarray(state['palm_n']).reshape(*prefix, 2)), axis=-1)
    gravity_length = np.asarray(state['material'])[..., 1:2]
    values = np.concatenate((5. * positions.reshape(*prefix, 51), 2. * velocities.reshape(*prefix, 51),
                             proprio, 0.05 * omega, np.log1p(np.clip(contacts, 0, 30)),
                             4. * gravity_length, _stage_features(stage)), axis=-1)
    if values.shape[-1] != SKILL_CONDITION_SIZE or not np.isfinite(values).all():
        raise ValueError('invalid routing skill features')
    return np.asarray(values, dtype=np.float32)


def stereo_observation(*, left_rgb, right_rgb, image_valid, intrinsics, world_from_camera,
                       wrist_pos, wrist_rot, active_q, stage, estimate, slot):
    """Build a Student observation from actual cameras, reconstructed geometry, and encoders."""
    bore = next((item for item in estimate.bores if item.slot == slot and item.valid), None)
    if bore is None or bore.center_m is None or bore.axis_xyz is None:
        return None
    center = np.asarray(bore.center_m)
    frame = world_to_fixture_frame(center, bore.axis_xyz)
    h, w = STEREO_SIZE
    views = []
    new_intrinsics = np.array(intrinsics, dtype=np.float32, copy=True)
    for side, rgb in enumerate((left_rgb, right_rgb)):
        rgb = rgb.detach() if torch.is_tensor(rgb) else torch.as_tensor(np.ascontiguousarray(rgb))
        if rgb.ndim == 3 and rgb.shape[0] != 3 and rgb.shape[-1] == 3:
            rgb = rgb.permute(2, 0, 1)
        if rgb.ndim != 3 or rgb.shape[0] != 3:
            raise ValueError('routing stereo RGB must have three channels')
        height, width = rgb.shape[-2:]
        if rgb.dtype == torch.uint8:
            pixels = rgb.float()
        else:
            if not bool((torch.isfinite(rgb) & (rgb >= 0.) & (rgb <= 1.)).all()):
                raise ValueError('floating routing stereo RGB must be finite in [0, 1]')
            pixels = rgb.float() * 255.
        small = torch.nn.functional.interpolate(pixels[None], size=(h, w), mode='area')[0]
        views.append(small.round().to(torch.uint8).contiguous().cpu().numpy())
        # Normalize by the native camera resolution, equivalent to resizing K
        # and dividing the resized focal/center terms by the new dimensions.
        new_intrinsics[side, 0] /= width
        new_intrinsics[side, 1] /= height
    poses = np.array(world_from_camera, dtype=np.float32, copy=True)
    poses[:, :3, :3] = frame.T @ poses[:, :3, :3]
    poses[:, :3, 3] = 5. * ((poses[:, :3, 3] - center) @ frame)
    wire = estimate.wire
    tip_ok = wire.tip_valid and wire.tip_m is not None and wire.tip_tangent_xyz is not None
    tip = ((wire.tip_m - center) @ frame) * 5. if tip_ok else np.zeros(3)
    tangent = wire.tip_tangent_xyz @ frame if tip_ok else np.zeros(3)
    points = np.asarray(wire.points_m)
    midpoint = ((points.mean(axis=0) - center) @ frame) * 5. if wire.valid and len(points) else np.zeros(3)
    return {
        'left_rgb': views[0], 'right_rgb': views[1], 'image_valid': np.asarray(image_valid, dtype=bool),
        'intrinsics': new_intrinsics, 'world_from_camera': poses,
        'proprio': _proprioception(wrist_pos, wrist_rot, active_q, center, frame).astype(np.float32),
        'subgoal': np.r_[_stage_features(stage), bore.confidence].astype(np.float32),
        'wire': np.r_[tip, tangent, midpoint, wire.visible_length_m, wire.confidence, tip_ok, wire.valid].astype(np.float32),
    }


class RoutingSkillActor(nn.Module):
    """Single-step BC or rolling H8 action prediction with a masked recovery head."""

    def __init__(self, horizon=1, hidden=192, *, action_layout=LEGACY_ACTION_LAYOUT):
        super().__init__()
        if horizon not in (1, CHUNK_HORIZON):
            raise ValueError('routing skill horizon must be 1 or 8')
        self.horizon = horizon
        self.action_layout = action_layout
        self.action_dim = ACTION_DIMS[action_layout]
        self.encoder = nn.Sequential(nn.Linear(SKILL_CONDITION_SIZE, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden), nn.SiLU())
        self.action_head = nn.Linear(hidden, horizon * self.action_dim)
        self.recovery_head = nn.Linear(hidden, horizon)

    def forward(self, condition):
        hidden = self.encoder(condition)
        actions = 2. * self.action_head(hidden).tanh().reshape(-1, self.horizon, self.action_dim)
        return actions, self.recovery_head(hidden)


class RoutingDDIM(nn.Module):
    """Four-step conditional DDIM over horizon-8 normalized action blocks."""

    def __init__(self, hidden=192, steps=4, *, action_layout=LEGACY_ACTION_LAYOUT):
        super().__init__()
        if not 4 <= steps <= 8:
            raise ValueError('DDIM requires 4–8 steps')
        self.steps = steps
        self.schedule = tuple(np.rint(np.linspace(64, 0, steps + 1)).astype(int).tolist())
        self.action_layout = action_layout
        self.action_dim = ACTION_DIMS[action_layout]
        self.condition = nn.Sequential(nn.Linear(SKILL_CONDITION_SIZE, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.denoiser = nn.Sequential(nn.Linear(hidden + CHUNK_HORIZON * self.action_dim + 2, hidden), nn.SiLU(),
                                      nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, CHUNK_HORIZON * self.action_dim))
        grid = torch.linspace(0., 1., 65)
        alpha = torch.cos(((grid + 0.008) / 1.008) * (torch.pi / 2.)).square()
        self.register_buffer('alpha', (alpha / alpha[0]).clamp(1e-4, 1.0))

    def _predict(self, condition, noisy, t):
        phase = t.to(noisy.dtype)[:, None] * (torch.pi / 64.)
        values = torch.cat((condition, noisy.flatten(1), phase.cos(), phase.sin()), dim=-1)
        return self.denoiser(values).reshape_as(noisy)

    def training_loss(self, condition, actions, mask):
        t = torch.randint(1, 65, (len(condition),), device=condition.device)
        alpha = self.alpha[t, None, None]
        noise = torch.randn_like(actions)
        signal, sigma = alpha.sqrt(), (1. - alpha).sqrt()
        clean = actions / 2.
        noisy = torch.where(mask[..., None], signal * clean + sigma * noise, 0.)
        target = signal * noise - sigma * clean
        velocity = self._predict(self.condition(condition), noisy, t)
        return ((velocity - target).square() * mask[..., None]).sum() / (self.action_dim * mask.sum().clamp_min(1))

    @torch.no_grad()
    def propose(self, condition, *, generator=None, candidates=DIFFUSION_CANDIDATES, guidance=None,
                initial_noise=None, physics_candidate=False):
        if condition.shape != (1, SKILL_CONDITION_SIZE) or not 1 <= candidates <= DIFFUSION_CANDIDATES:
            raise ValueError('DDIM requires one fixture observation and a bounded candidate count')
        encoded = self.condition(condition).expand(candidates, -1)
        sample = initial_noise
        if sample is None:
            sample = torch.randn(candidates, CHUNK_HORIZON, self.action_dim, dtype=condition.dtype,
                                 device=condition.device, generator=generator)
        physics = torch.zeros_like(sample[:1]) if physics_candidate else None
        if physics_candidate and guidance is None:
            raise ValueError('the zero-speed proposal requires physics guidance')
        for current, previous in zip(self.schedule, self.schedule[1:]):
            t = torch.full((candidates,), current, device=sample.device, dtype=torch.long)
            velocity = self._predict(encoded, sample, t)
            alpha, prior = self.alpha[current], self.alpha[previous]
            signal, sigma = alpha.sqrt(), (1. - alpha).sqrt()
            clean = (signal * sample - sigma * velocity).clamp(-1., 1.)
            noise = sigma * sample + signal * velocity
            if guidance is not None:
                estimate = 2. * clean
                if physics is not None:
                    estimate = torch.cat((estimate, physics), dim=0)
                refined = guidance.denoise_step(estimate, last=previous == 0)
                clean = .5 * refined[:candidates]
                if physics is not None:
                    physics = refined[-1:]
            sample = prior.sqrt() * clean + (1. - prior).sqrt() * noise
        return 2. * sample if physics is None else torch.cat((2. * sample, physics), dim=0)


class RoutingStereoStudent(nn.Module):
    """Stereo RGB and camera/proprio conditioning with a supervision-only force output."""

    def __init__(self, embed_dim=32, hidden=128, *, action_layout=LEGACY_ACTION_LAYOUT):
        super().__init__()
        self.action_layout = action_layout
        self.action_dim = ACTION_DIMS[action_layout]
        self.horizon = CHUNK_HORIZON if action_layout == LOCAL_RESIDUAL_LAYOUT else 1
        self.visual = StereoEncoder(embed_dim=embed_dim, num_heads=4)
        self.condition = nn.Sequential(nn.Linear(embed_dim + 18 + 32 + 30 + 5 + 13, hidden),
                                       nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.actor = nn.Linear(hidden, self.horizon * self.action_dim)
        self.contact = nn.Linear(hidden, 12)

    def forward(self, observation):
        if not isinstance(observation, dict) or observation.keys() != STEREO_FIELDS:
            raise ValueError('routing Stereo Student expects the deployment sensor fields; privileged inputs are forbidden')
        left, right = (observation[key] for key in ('left_rgb', 'right_rgb'))
        if left.dtype != torch.uint8 or right.dtype != torch.uint8:
            raise ValueError('routing stereo image observations must be uint8')
        tokens, keep = self.visual(left.float() / 255., right.float() / 255., observation['image_valid'])
        pooled = (tokens * keep[..., None]).sum(dim=1) / keep.sum(dim=1, keepdim=True).clamp_min(1)
        fields = ('intrinsics', 'world_from_camera', 'proprio', 'subgoal', 'wire')
        condition = self.condition(torch.cat((pooled, *(observation[key].flatten(1) for key in fields)), dim=-1))
        return 2. * self.actor(condition).tanh().reshape(-1, self.horizon, self.action_dim), self.contact(condition)


def make_routing_skill(variant, *, action_layout=LEGACY_ACTION_LAYOUT):
    if action_layout not in ACTION_DIMS:
        raise ValueError(f'unknown routing action layout: {action_layout}')
    if variant == 'stereo':
        return RoutingStereoStudent(action_layout=action_layout)
    if variant == 'diffusion':
        return RoutingDDIM(action_layout=action_layout)
    if variant in ('bc', 'dagger', 'chunk'):
        return RoutingSkillActor(CHUNK_HORIZON if variant == 'chunk' else 1, action_layout=action_layout)
    raise ValueError(f'unknown routing skill variant: {variant}')


def load_routing_skill(path, device, *, variant=None):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('schema') != SKILL_CHECKPOINT_SCHEMA:
        raise ValueError('unknown routing skill checkpoint schema')
    saved_variant = checkpoint['variant']
    if variant is not None and saved_variant != variant:
        raise ValueError(f'routing skill checkpoint is {saved_variant}, expected {variant}')
    if saved_variant == 'diffusion' and checkpoint.get('parameterization') != DIFFUSION_PARAMETERIZATION:
        raise ValueError('routing DDIM checkpoint requires the current velocity parameterization')
    model = make_routing_skill(saved_variant, action_layout=checkpoint.get('action_layout', LEGACY_ACTION_LAYOUT)).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    if saved_variant == 'chunk':
        threshold = float(checkpoint.get('recovery_threshold', .65))
        if not 0. < threshold < 1.:
            raise ValueError('routing recovery threshold must be in (0,1)')
        model.recovery_threshold = threshold
    return model.eval()


DIFFUSION_SENSOR_FIELDS = frozenset((
    'nodes_xyz', 'nodes_vel', 'wrist_pos', 'wrist_rot', 'wrist_angular_vel', 'active_q',
    'rest_material_s', 'pad_poses', 'pad_contact_xyz', 'fixtures', 'material',
    'left_follow_scale', 'left_keepout',
))


def diffusion_sensor_state(observation):
    """Populate the legacy model's missing force channels without consuming force labels."""
    if observation.keys() - DIFFUSION_SENSOR_FIELDS:
        raise ValueError('privileged or unknown diffusion observations')
    state = dict(observation)
    nodes = state['nodes_xyz']
    centers = state.get('pad_contact_xyz', state['pad_poses'][..., :3])
    offsets = nodes[:, :, None, None] - centers[:, None]
    distance_sq = offsets.square().sum(-1).amin(dim=1)
    proximity = torch.exp(-distance_sq / .025**2)
    state.update(
        per_finger_n=nodes.new_zeros((len(nodes), 2, 5)),
        palm_n=nodes.new_zeros((len(nodes), 2)),
        contact_normal=nodes.new_zeros((len(nodes), 2, 6, 3)),
        pad_contact_proximity=proximity,
    )
    left_pocket = centers[:, 0, 5]
    nearest = (nodes - left_pocket[:, None]).square().sum(-1).argmin(dim=1)
    state['anchor_s'] = state['rest_material_s'].gather(1, nearest[:, None]).squeeze(1)
    state['anchor_xyz'] = nodes.gather(1, nearest[:, None, None].expand(-1, 1, 3)).squeeze(1)
    return state


def _diffusion_feed_loss(positions, state, fixture, axis, stage, *, exposure_margin_m=0.):
    tip = positions[..., -1, :]
    axial = (tip - fixture[:3]) @ axis
    initial = (state['nodes_xyz'][0, -1] - fixture[:3]) @ axis
    if stage == 'thread_send':
        # Recede toward the exposure gate without requiring the whole target in one horizon.
        target = torch.minimum(initial + .012, fixture[10] + .030 + exposure_margin_m)
    elif stage == 'thread_pull':
        target = initial + .008
    else:
        target = initial
    return torch.relu((target - axial[..., -1]) / .008).square()


def _guided_bore_penalty(clearance, radius, *, bore_index):
    # Point predictions retain a buffer before the wire surface reaches the bore SDF.
    bore_clearance = clearance[..., 4 + bore_index]
    deficit = torch.relu((radius + GUIDED_BORE_MARGIN_M - bore_clearance) / .0015)
    return deficit.square().amax(dim=(1, 2))


class PhysicsGuidance:
    """One encoded sensor frame, reused across differentiable DDIM updates and ranking."""

    def __init__(self, model, state, decode, *, bore_index, stage, calibration=None, noisy_observation=False):
        if model.architecture != 'v2' or not model.interactions or not model.action_chunk:
            raise ValueError('physics guidance requires the action-conditioned full Cosserat-FGN v2')
        self.state, self.model, self.decode = state, model, decode
        self.bore_index, self.stage = bore_index, stage
        self.noisy_observation = noisy_observation
        self.fixture = state['fixtures'][0, 4 + bore_index]
        self.axis = torch.nn.functional.normalize(self.fixture[3:6], dim=-1)
        calibration = calibration or {}
        self.risk_t = max(.1, float(calibration.get('failure_temperature', 1.)))
        self.risk_bias = float(calibration.get('failure_bias', [0.] * 5)[4])
        self.risk_weight = float(calibration.get('failure_active', [True] * 5)[4])
        self.spread_scale = max(0., float(calibration.get('uncertainty_scale', 1.)))
        with torch.no_grad():
            self.encoded = model._encode(state)

    def cost(self, local):
        # Use a multi-window prefix for each reverse step. Ranking certifies the full H8 forecast.
        return self._cost_canonical(self.decode(local[:, :4]))

    def _cost_canonical(self, canonical):
        forecast = self.model._decode_v2(self.encoded, self.state, canonical, guidance_only=True)
        ensemble = forecast['positions']
        average = ensemble.mean(dim=1)
        tip = average[..., -1, :]
        offset = tip - self.fixture[:3]
        radial = offset - (offset @ self.axis)[..., None] * self.axis
        tangent = torch.nn.functional.normalize(tip[:, -1] - average[:, -1, -2], dim=-1)
        near_opening = 1. + torch.exp(-(offset @ self.axis).abs() / .020)
        align = (near_opening * radial.square().sum(-1)).mean(-1) / .008**2
        align = align + .28 * (1. - tangent @ self.axis)
        advance = _diffusion_feed_loss(
            average, self.state, self.fixture, self.axis, self.stage, exposure_margin_m=GUIDED_HANDOFF_RESERVE_M,
        )
        sdf = fixture_signed_distance(average[:, 1::2], self.state['fixtures'].expand(len(canonical), -1, -1))
        radius = self.state['material'][0, 0]
        penetration = torch.relu((radius - sdf) / .004)
        bore_penalty = _guided_bore_penalty(sdf, radius, bore_index=self.bore_index)
        slip = (forecast['anchor_drift'] / .008).square().mean(dim=(1, 2))
        snag = torch.sigmoid(forecast['failure_logits'][..., 4] / self.risk_t + self.risk_bias).mean(dim=(1, 2))
        variance = ensemble[:, :, -1, -1].var(dim=1, unbiased=False).sum(-1) * self.spread_scale**2
        measured_tip_axial = (self.state['nodes_xyz'][0, -1] - self.fixture[:3]) @ self.axis
        in_bore = ((measured_tip_axial >= -self.fixture[10])
                   & (measured_tip_axial < self.fixture[10] + .030 + GUIDED_HANDOFF_RESERVE_M))
        advance_weight = 1.15 + .65 * in_bore if self.stage == 'thread_send' else 1.15
        return (align + advance_weight * advance + 1.4 * penetration.square().amax(dim=(1, 2, 3))
                + 3. * bore_penalty + .25 * slip + .7 * self.risk_weight * snag + .35 * variance / .008**2)

    def step(self, local, scale, *, gradient_cap=1.):
        with torch.enable_grad():
            action = local.detach().requires_grad_()
            gradient, = torch.autograd.grad(self.cost(action).sum(), action)
        with torch.no_grad():
            gradient = torch.nan_to_num(gradient, nan=0., posinf=0., neginf=0.)
            length = torch.linalg.vector_norm(gradient, dim=(1, 2), keepdim=True)
            step = gradient * (gradient_cap / length.clamp_min(gradient_cap))
            return (action - scale * step).clamp(-2., 2.)

    def denoise_step(self, local, *, last):
        # Noisy pose and tip estimates can amplify the gradient near the bore rim.
        if self.noisy_observation:
            return self.step(local, .055 if last else .080, gradient_cap=.65)
        return self.step(local, .075 if last else .105)

    def forecast(self, actions):
        return self.model._decode(self.encoded, self.state, actions)


def _choose_pure_ddim(chunks, state, nominal, guard, started_at, deadline_ms):
    # The same FP64 native guard gets a kinematic swept interval, independent of FGN.
    projected = state['nodes_xyz'][0] + state['nodes_vel'][0] / 60.
    batch = chunks[:, 0]
    payload = torch.cat((batch.flatten(), projected.flatten())).cpu().numpy()
    controls = payload[:batch.numel()].reshape(len(batch), 24)
    future = payload[batch.numel():].reshape(tuple(projected.shape))
    reason = 'deadline'
    command = nominal
    for action in controls[:2]:
        if (perf_counter() - started_at) * 1000. >= deadline_ms - 2.:
            break
        reason = guard(action.astype(np.float64), future) or 'applied'
        if reason == 'applied':
            command = action
            break
    elapsed = (perf_counter() - started_at) * 1000.
    if elapsed >= deadline_ms:
        command, reason = nominal, 'deadline'
    return RoutingChoice(command.copy(), reason, elapsed, elapsed, len(chunks))


def _guided_approach_commands(chunks, state, bore_index):
    # Measure clearance on the cable segments inside the bore. A free end below
    # the exit should not halt progress when the loaded section is still centered.
    fixture = state['fixtures'][0, 4 + bore_index]
    axis = torch.nn.functional.normalize(fixture[3:6], dim=-1)
    offsets = state['nodes_xyz'][0, -20:] - fixture[:3]
    axial = offsets @ axis
    radial = offsets - axial[:, None] * axis
    half = fixture[10]
    tip_radial = torch.linalg.vector_norm(radial[-1])
    axial_tip = axial[-1]
    has_section = False
    if len(offsets) > 1:
        start, end = axial[:-1], axial[1:]
        delta = end - start
        intersects = (torch.minimum(start, end) <= half) & (torch.maximum(start, end) >= -half)
        denominator = torch.where(delta.abs() > 1.e-8, delta, 1.)
        lower = torch.minimum((-half - start) / denominator, (half - start) / denominator).clamp(0., 1.)
        upper = torch.maximum((-half - start) / denominator, (half - start) / denominator).clamp(0., 1.)
        lower = torch.where(delta.abs() > 1.e-8, lower, 0.)
        upper = torch.where(delta.abs() > 1.e-8, upper, 1.)
        shift = radial[1:] - radial[:-1]
        clipped_ends = radial[:-1] + torch.stack((lower, upper))[..., None] * shift
        section_radial = torch.linalg.vector_norm(clipped_ends, dim=-1).amax(dim=0)
        tube_radial = torch.where(intersects, section_radial, 0.).amax()
        has_section = intersects.any()
        tip_radial = torch.where(has_section, tube_radial, tip_radial)
    room = fixture[8] - state['material'][0, 0] - GUIDED_BORE_MARGIN_M
    gain = ((room - tip_radial) / .001).clamp(0., 1.)
    target = half + .030 + GUIDED_HANDOFF_RESERVE_M
    near = (axial_tip >= -.023) & (axial_tip <= target) & ((axial_tip <= half) | has_section)
    translation = chunks[..., 12:18].reshape(*chunks.shape[:-1], 2, 3)
    axial_motion = translation @ axis
    positive = axial_motion.clamp_min(0.)
    limited = axial_motion - torch.where(near, 1. - gain, 0.) * positive
    # Small independent forward intent within the clear aperture, while preserving
    # explicit reverse commands and leaving FP64 continuous acceptance to the guard.
    advance_floor = .16 * torch.stack((.65 * gain, gain))
    limited = torch.where(near & (axial_motion > -.045), torch.maximum(limited, advance_floor), limited)
    follow_scale = state.get('left_follow_scale')
    if follow_scale is not None:
        scale = follow_scale.reshape(-1)[0].clamp(0., 1.)
        limited = torch.stack((limited[..., 0] * scale, limited[..., 1]), dim=-1)
    out = chunks.clone()
    out[..., 12:18] = (translation + (limited - axial_motion)[..., None] * axis).flatten(-2).clamp(-1., 1.)
    if 'wrist_pos' in state:
        pegs = state['fixtures'][0, 1:4]
        short_peg = (pegs[:, 6] == 1.) & (pegs[:, 9] <= .07)
        left_z = state['wrist_pos'][0, 0, 2]
        support_z = torch.where(short_peg, pegs[:, 2] - .030, left_z).amax()
        # Raise the supporting pocket over the short peg's envelope while feeding.
        lift = ((support_z - left_z) * 12.).clamp(0., .16)
        out[..., 14] = (out[..., 14] + torch.where(axial_tip >= -.026, lift, 0.)).clamp(-1., 1.)
    keepout = state.get('left_keepout')
    if keepout is not None:
        keepout = keepout[0]
        speed = torch.linalg.vector_norm(keepout)
        direction = keepout / speed.clamp_min(1.e-8)
        left = out[..., 12:15].clone()
        out[..., 12:15] = (left + (speed - left @ direction).clamp_min(0.)[..., None] * direction).clamp(-1., 1.)
    return out


def _diffusion_bore_clear(intrusion, *, guided):
    safety_horizon = intrusion[:, :GUIDED_EXECUTION_WINDOWS] if guided else intrusion
    return safety_horizon.amax(dim=(1, 2)) <= .00015


def _rank_diffusion_candidates(chunks, fgn_mpc, fgn_state, nominal_tensor, guidance, *, stage,
                               bore_index, active_pegs, expect_crossing, existing_anchor_drift,
                               mode, compare_to_expert, count, score_constants=None):
    fixture = fgn_state['fixtures'][0, 4 + bore_index]
    axis = torch.nn.functional.normalize(fixture[3:6], dim=-1)
    if compare_to_expert:
        chunks = torch.cat((chunks, nominal_tensor[None, None].expand(1, CHUNK_HORIZON, -1)))
    delta = chunks[:, 0, 15:18] - nominal_tensor[15:18]
    prediction = fgn_mpc.forecast(fgn_state, chunks) if guidance is None else guidance.forecast(chunks)
    failure_context = (
        stage == 'thread_bypass', stage == 'thread_bypass', stage != 'thread_send',
        abs(existing_anchor_drift) <= 0.008, True,
    )
    shape_reference = fgn_state['nodes_xyz'][0] + (CHUNK_HORIZON / 60.) * fgn_state['nodes_vel'][0]
    positions = prediction['positions'].mean(dim=1)
    fixture_batch = fgn_state['fixtures'].expand(len(chunks), -1, -1)
    clearance = fixture_signed_distance(positions, fixture_batch)
    score, risk, spread, future = fgn_mpc._scores(
        prediction, fgn_state, axis, fixture[:3], bore_index, delta, delta.new_zeros(3),
        tuple(active_pegs), expect_crossing, existing_anchor_drift, failure_context, shape_reference,
        horizon_mean=positions, horizon_sdf=clearance, score_constants=score_constants,
        hard_horizon=GUIDED_EXECUTION_WINDOWS if mode == 'physics_guided_diffusion' else None,
    )
    if mode is not None:
        score = score + .85 * _diffusion_feed_loss(
            positions, fgn_state, fixture, axis, stage,
            exposure_margin_m=GUIDED_HANDOFF_RESERVE_M if guidance is not None else 0.,
        )
    if stage != 'thread_send':
        exposure = prediction['exposure'].mean(dim=1)
        score += 1.2 * torch.relu(exposure[:, :1] - exposure).amax(-1) / 0.004
    # Horizon SDF estimates improve ranking. The committed first command must
    # pass the separate native continuous sweep on every ensemble prediction.
    intrusion = torch.relu(fgn_state['material'][0, 0] - clearance)
    score += 150.0 * intrusion.amax(dim=(1, 2, 3))
    if guidance is not None:
        score += 3. * _guided_bore_penalty(clearance, fgn_state['material'][0, 0], bore_index=bore_index)
    horizon_clear = _diffusion_bore_clear(
        intrusion[..., 4 + bore_index], guided=mode == 'physics_guided_diffusion',
    )
    changes = torch.diff(chunks, dim=1, prepend=nominal_tensor[None, None].expand(len(chunks), 1, -1))
    score += 0.08 * changes.square().mean(dim=(1, 2))
    finite = torch.isfinite(score) & torch.isfinite(risk) & torch.isfinite(spread)
    eligible = finite & horizon_clear
    if compare_to_expert:
        improves = ~eligible[-1] | (score < score[-1] - 1e-5)
    else:
        improves = torch.ones_like(eligible)
    # Risk-first ordering limits the number of native sweeps per control window.
    uncertainty_limit = min(0.012, max(0.001, float(fgn_mpc.calibration.get('uncertainty_limit_m', 0.012))))
    shortlist = eligible & improves
    if (compare_to_expert or mode == 'physics_guided_diffusion') and fgn_mpc.risk_aware:
        shortlist = shortlist & (risk <= 0.70) & (spread <= uncertainty_limit)
    # A risky low-cost proposal must not crowd a safe alternative out of the shortlist.
    ordered_score = torch.where(shortlist, score, torch.inf)
    ranked = ordered_score[:count].argsort(stable=True)
    ordered = ranked[:1 if mode is not None else 2] if compare_to_expert else ranked
    if mode == 'physics_guided_diffusion':
        commands = chunks[:, :GUIDED_EXECUTION_WINDOWS]
        ensemble = prediction['positions'][:, :, :GUIDED_EXECUTION_WINDOWS]
        # The first command is screened against the first ensemble interval.
        # Later intervals are translated onto fresh measured nodes before use.
        displacements = torch.diff(ensemble, dim=2).transpose(1, 2)
        payload = (commands.flatten(1), future.flatten(1), displacements.flatten(1))
        ordered = ordered[:2]
    else:
        payload = (chunks[:, 0], future.flatten(1))
    payload = torch.cat((finite[:, None], horizon_clear[:, None], improves[:, None],
                         risk[:, None], spread[:, None], *payload), dim=1)
    return payload.index_select(0, ordered), uncertainty_limit


def _guided_cuda_payload(model, mpc, state, condition, controls, *, stage, bore_index, active_pegs,
                         expect_crossing, generator, noisy_observation=False):
    nominal, frame, wrist, anchor = controls
    noise = torch.randn(6, CHUNK_HORIZON, model.action_dim, dtype=condition.dtype,
                        device=condition.device, generator=generator)
    inputs = (*state.values(), condition, nominal, frame, wrist, anchor, noise)
    key = (condition.device, stage, bore_index, active_pegs, expect_crossing, noisy_observation,
           tuple((name, value.shape, value.dtype) for name, value in state.items()))

    def run(values, constants=None):
        # Capture proximity and anchor geometry with the policy. Only the raw
        # measured tensors need copies between control windows.
        obs = diffusion_sensor_state(dict(zip(state, values[:-6], strict=True)))
        cond, base, basis, hand, mount, sample = values[-6:]

        def decode(proposals):
            commands = apply_routing_residual(proposals, base, basis, hand, mount).clamp(-1., 1.)
            if stage == 'thread_send':
                commands = _guided_approach_commands(commands, obs, bore_index)
            return commands

        guidance = PhysicsGuidance(mpc.model, obs, decode, bore_index=bore_index, stage=stage,
                                   calibration=mpc.calibration, noisy_observation=noisy_observation)
        proposals = model.propose(cond, candidates=6, initial_noise=sample, guidance=guidance, physics_candidate=True)
        return _rank_diffusion_candidates(
            decode(proposals), mpc, obs, base, guidance, stage=stage, bore_index=bore_index,
            active_pegs=active_pegs, expect_crossing=expect_crossing, existing_anchor_drift=0.,
            mode='physics_guided_diffusion', compare_to_expert=False, count=len(proposals), score_constants=constants,
        )

    cache = mpc.guidance_graphs
    if key not in cache:
        score_constants = (condition.new_tensor(mpc.calibration.get('topology_bias', [0.] * 5)),
                           condition.new_tensor([stage == 'thread_bypass', stage == 'thread_bypass',
                                                 stage != 'thread_send', True, True]))
        fixed = tuple(torch.empty_like(value) for value in inputs)
        current = torch.cuda.current_stream(condition.device)
        capture = torch.cuda.Stream(device=condition.device)
        capture.wait_stream(current)
        try:
            with torch.cuda.stream(capture):
                for buffer, value in zip(fixed, inputs, strict=True):
                    buffer.copy_(value)
                run(fixed, score_constants)
            current.wait_stream(capture)
            graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(
                graph, stream=capture, capture_error_mode='thread_local',
            ), torch.inference_mode(False):
                payload, uncertainty_limit = run(fixed, score_constants)
        except RuntimeError as exc:
            current.wait_stream(capture)
            import logging

            logging.getLogger(__name__).warning('Guided DDIM capture unavailable: %s', exc, exc_info=True)
            cache[key] = None
        else:
            cache[key] = graph, fixed, payload, uncertainty_limit
    entry = cache[key]
    if entry is None:
        return run(inputs)
    graph, fixed, payload, uncertainty_limit = entry
    for buffer, value in zip(fixed, inputs, strict=True):
        buffer.copy_(value)
    with torch.inference_mode():
        graph.replay()
    return payload, uncertainty_limit


@torch.no_grad()
def choose_diffusion(model, condition, frame, fgn_mpc, fgn_state, nominal, *, stage, bore_index,
                     guard, project_chunk=None, decode_chunk=None, active_pegs=(), expect_crossing=False,
                     existing_anchor_drift=0., started_at=None, generator=None, deadline_ms=None,
                     nominal_tensor=None, mode=None, decode_tensors=None, noisy_observation=False, prepare=False,
                     bore_prefilter=None):
    """Sample receding-horizon proposals and execute a guarded first control."""
    started_at = perf_counter() if started_at is None else started_at
    if deadline_ms is None:
        deadline_ms = fgn_mpc.latency_limit_ms if fgn_mpc is not None else 16.7
    if mode not in (None, 'unguided_diffusion', 'diffusion', 'physics_guided_diffusion'):
        raise ValueError('unknown diffusion control mode')
    if stage not in SKILL_STAGES or bore_index not in (0, 1):
        raise ValueError('an active bore skill is required for diffusion control')
    if guard is None:
        return RoutingChoice(nominal.copy(), 'native_guard_missing', (perf_counter() - started_at) * 1000)
    pure = mode == 'unguided_diffusion'
    guided = mode == 'physics_guided_diffusion'
    use_graph = guided and condition.is_cuda and decode_tensors is not None
    if mode is not None and not use_graph:
        fgn_state = diffusion_sensor_state(fgn_state)
    compare_to_expert = not (pure or guided) and getattr(fgn_mpc.model, 'architecture', 'v1') == 'v2'
    sample_count = 6 if compare_to_expert or pure or guided else DIFFUSION_CANDIDATES
    count = sample_count + int(guided)
    if model.action_layout == LOCAL_RESIDUAL_LAYOUT and decode_chunk is None:
        raise ValueError('7D diffusion requires a native canonical action decoder')

    def decode(proposals):
        controls = (fixture_to_world_action(proposals, frame) if decode_chunk is None
                    else decode_chunk(proposals)).clamp(-1., 1.)
        if guided and stage == 'thread_send':
            controls = _guided_approach_commands(controls, fgn_state, bore_index)
        return controls if project_chunk is None else project_chunk(controls)

    if prepare:
        if use_graph:
            for crossing in (False, True):
                _guided_cuda_payload(
                    model, fgn_mpc, fgn_state, condition, decode_tensors, stage=stage,
                    bore_index=bore_index, active_pegs=tuple(active_pegs), expect_crossing=crossing,
                    generator=generator, noisy_observation=noisy_observation,
                )
        return RoutingChoice(nominal.copy(), 'guided_preflight', (perf_counter() - started_at) * 1000.)

    first = end = None
    if condition.is_cuda:
        first, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        first.record()
    infer_started = perf_counter()
    if use_graph:
        payload, uncertainty_limit = _guided_cuda_payload(
            model, fgn_mpc, fgn_state, condition, decode_tensors, stage=stage, bore_index=bore_index,
            active_pegs=tuple(active_pegs), expect_crossing=expect_crossing, generator=generator,
            noisy_observation=noisy_observation,
        )
    else:
        guidance = None
        sampling = {'candidates': sample_count} if sample_count != DIFFUSION_CANDIDATES else {}
        if mode == 'physics_guided_diffusion':
            guidance = PhysicsGuidance(fgn_mpc.model, fgn_state, decode, bore_index=bore_index,
                                       stage=stage, calibration=fgn_mpc.calibration, noisy_observation=noisy_observation)
            sampling.update(guidance=guidance, physics_candidate=True)
        proposals = model.propose(condition, generator=generator, **sampling)
        chunks = decode(proposals)
        if chunks.shape != (count, CHUNK_HORIZON, 24):
            raise ValueError('decoded diffusion candidates must be canonical 24D action chunks')
        if pure:
            return _choose_pure_ddim(chunks, fgn_state, nominal, guard, started_at, deadline_ms)
        nominal_tensor = chunks.new_tensor(nominal) if nominal_tensor is None else nominal_tensor
        payload, uncertainty_limit = _rank_diffusion_candidates(
            chunks, fgn_mpc, fgn_state, nominal_tensor, guidance, stage=stage,
            bore_index=bore_index, active_pegs=active_pegs, expect_crossing=expect_crossing,
            existing_anchor_drift=existing_anchor_drift, mode=mode, compare_to_expert=compare_to_expert, count=count,
        )
    if end is not None:
        end.record()
    cpu_inference = (perf_counter() - infer_started) * 1000.
    payload = payload.cpu().numpy()
    model_ms = first.elapsed_time(end) if first is not None else cpu_inference
    reason = 'nonfinite_prediction'
    risk_value = spread_value = continuation = None
    command = nominal
    guard_reserve_ms = (4.0 if mode is not None else 2.0) if compare_to_expert else 0.0
    node_count = fgn_state['nodes_xyz'].shape[-2]
    may_clear = np.ones(len(payload), dtype=bool)
    if guided:
        command_end = 5 + GUIDED_EXECUTION_WINDOWS * 24
        ensemble_size = fgn_mpc.model.ensemble
        forecast_end = command_end + ensemble_size * node_count * 3
        if bore_prefilter is not None:
            eligible = payload[:, :3].all(axis=1)
            if fgn_mpc.risk_aware:
                eligible &= (payload[:, 3] <= .70) & (payload[:, 4] <= uncertainty_limit)
            if eligible.any():
                forecasts = payload[eligible, command_end:forecast_end].reshape(-1, node_count, 3)
                # A sampled witness rejects a proposal. Passing this pass never
                # substitutes for the native continuous and wrist certificates.
                may_clear[eligible] = bore_prefilter(forecasts).reshape(-1, ensemble_size).all(axis=1)
    for row, has_no_witness in zip(payload, may_clear, strict=True):
        if (perf_counter() - started_at) * 1000. >= deadline_ms - guard_reserve_ms:
            reason = 'deadline'
            break
        valid, clear, beats_nominal, risk_score, spread_score = row[:5]
        if not valid:
            continue
        if not clear:
            if reason == 'nonfinite_prediction':
                reason = 'predicted_bore_horizon'
            continue
        if not beats_nominal:
            if reason == 'nonfinite_prediction':
                reason = 'expert_lower_cost'
            continue
        risk_value, spread_value = float(risk_score), float(spread_score)
        if fgn_mpc.risk_aware and spread_value > uncertainty_limit:
            reason = 'uncertainty'
        elif fgn_mpc.risk_aware and risk_value > 0.70:
            reason = 'failure_risk'
        elif not has_no_witness:
            reason = 'padded_native_bore_sweep'
        else:
            if guided:
                actions = row[5:command_end].reshape(GUIDED_EXECUTION_WINDOWS, 24)
                forecast = row[command_end:forecast_end].reshape(-1, node_count, 3)
                displacements = row[forecast_end:].reshape(GUIDED_EXECUTION_WINDOWS - 1, -1, node_count, 3)
            else:
                actions = row[None, 5:29]
                forecast = row[29:].reshape(-1, node_count, 3)
            proposed = actions[0].astype(np.float64)
            reason = guard(proposed, forecast) or 'applied'
            if reason == 'applied':
                command = proposed
                if guided:
                    continuation = actions[1:].copy(), displacements.copy()
                break
    elapsed = (perf_counter() - started_at) * 1000.
    if elapsed >= deadline_ms:
        command, reason, continuation = nominal, 'deadline', None
    return RoutingChoice(command.copy(), reason, elapsed, model_ms, count, risk_value, spread_value, continuation)
